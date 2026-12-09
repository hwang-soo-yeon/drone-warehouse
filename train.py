"""Train and evaluate a centralized, unmasked DQN on the drone warehouse."""

import argparse
import csv
import json
import platform
import time
from datetime import datetime
from pathlib import Path

import gymnasium as gym
import numpy as np
import rware  # noqa: F401 - register the warehouse environments
import stable_baselines3
import torch
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback

from rware.utils.wrappers import CentralizedWarehouse
from rware.warehouse import Action, RewardType
from training_wrappers import (CostScale, NormalizeObservation, PotentialShaping,
                               step_shaping)

GAMMA = 0.99


class EpisodeStatistics(gym.Wrapper):
    """Attach delivery, blocking and unshaped-reward totals to each episode's final info.

    ``episode_requested_pickup`` is True when a drone carried a requested shelf at
    the end of any step of the episode.
    """

    def reset(self, **kwargs):
        self.blocked_moves = 0
        self.unshaped_reward = 0.0
        self.requested_pickup = False
        return self.env.reset(**kwargs)

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        self.blocked_moves += sum(info["blocked_moves"])
        self.unshaped_reward += reward - step_shaping(info)
        warehouse = self.unwrapped
        requested = set(warehouse.request_queue)
        self.requested_pickup |= any(agent.carrying_shelf in requested
                                     for agent in warehouse.agents)
        if terminated or truncated:
            info = dict(info)
            info["deliveries"] = self.unwrapped.deliveries_completed
            info["episode_blocked_moves"] = self.blocked_moves
            info["episode_unshaped_reward"] = self.unshaped_reward
            info["episode_requested_pickup"] = self.requested_pickup
            info["success"] = terminated
        return observation, reward, terminated, truncated, info


def make_env(config, render_mode=None):
    # column_height is passed only when set, so older configs build the registered layout
    layout = ({"column_height": config["column_height"]}
              if config.get("column_height") is not None else {})
    env = gym.make(
        config["env_id"],
        **layout,
        target_deliveries=config["target_deliveries"],
        max_steps=config["max_steps"],
        max_inactivity_steps=None,
        reward_type=RewardType.INDIVIDUAL,
        request_queue_size=config.get("request_queue_size", 2),
        render_mode=render_mode,
        disable_env_checker=True,
    )
    env = CostScale(env, config.get("cost_scale", 1.0))
    if config.get("shaping_scale", 0.0) > 0:
        env = PotentialShaping(env, config["shaping_scale"], config.get("gamma", GAMMA))
    env = CentralizedWarehouse(env)
    if config.get("normalize_obs", False):
        env = NormalizeObservation(env)
    return EpisodeStatistics(env)


def run_episode(model, env, seed, render=False, delay=0.1, log_every=0):
    observation, _ = env.reset(seed=seed)
    total_reward = 0.0
    steps = 0
    if render:
        env.render()
    while True:
        # Deliberately ignore action masks: this is a vanilla DQN baseline.
        action, _ = model.predict(observation, deterministic=True)
        observation, reward, terminated, truncated, info = env.step(int(action))
        total_reward += reward
        steps += 1
        if log_every and (steps == 1 or steps % log_every == 0 or terminated or truncated):
            actions = env.get_wrapper_attr("joint_to_agent_actions")(int(action))
            action_names = ", ".join(Action(a).name for a in actions)
            positions = [(int(a.x), int(a.y), int(a.z)) for a in env.unwrapped.agents]
            print(f"  step={steps} actions=({action_names}) positions={positions} "
                  f"reward={total_reward:.2f} deliveries={env.unwrapped.deliveries_completed}",
                  flush=True)
        if render:
            env.render()
            time.sleep(delay)
        if terminated or truncated:
            # "reward" excludes potential-based shaping; "shaped_reward" includes it.
            return {
                "reward": info["episode_unshaped_reward"],
                "shaped_reward": total_reward,
                "length": steps,
                "deliveries": info["deliveries"],
                "blocked_moves": info["episode_blocked_moves"],
                "success": info["success"],
                "requested_pickup": info["episode_requested_pickup"],
            }


EVAL_KEYS = ("reward", "shaped_reward", "length", "deliveries", "blocked_moves", "success",
             "requested_pickup")
EPISODE_COLUMNS = ("timesteps", "episode", "return", "unshaped_return", "length", "deliveries",
                   "blocked_moves", "requested_pickup", "success", "seconds")


class TrainingMetrics(BaseCallback):
    """Log episode totals and periodically evaluate on separate fixed seeds.

    Every training episode is appended to ``episodes.csv`` and every evaluation
    to ``evaluations.csv``, both indexed by environment steps.
    """

    def __init__(self, eval_env, eval_freq, eval_episodes, eval_seed, output_dir):
        super().__init__()
        self.eval_env = eval_env
        self.eval_freq = eval_freq
        self.eval_episodes = eval_episodes
        self.eval_seed = eval_seed
        self.output_dir = output_dir
        self.best_reward = -float("inf")
        self.episodes = 0

    def _on_training_start(self):
        self.start = time.perf_counter()
        self.episode_file = open(self.output_dir / "episodes.csv", "w", newline="",
                                 encoding="utf-8")
        self.eval_file = open(self.output_dir / "evaluations.csv", "w", newline="",
                              encoding="utf-8")
        self.episode_log = csv.writer(self.episode_file)
        self.episode_log.writerow(EPISODE_COLUMNS)
        self.eval_log = csv.writer(self.eval_file)
        self.eval_log.writerow(("timesteps", "episodes", *EVAL_KEYS, "seconds"))

    def _on_training_end(self):
        self.episode_file.close()
        self.eval_file.close()

    def _on_step(self):
        for info, done in zip(self.locals["infos"], self.locals["dones"]):
            if done:
                self.episodes += 1
                monitor = info.get("episode", {})
                self.episode_log.writerow((
                    self.num_timesteps, self.episodes, round(float(monitor.get("r", np.nan)), 4),
                    round(info["episode_unshaped_reward"], 4), monitor.get("l"),
                    info["deliveries"], info["episode_blocked_moves"],
                    int(info["episode_requested_pickup"]), int(info["success"]),
                    round(time.perf_counter() - self.start, 1)))
                self.logger.record_mean("warehouse/requested_pickup",
                                        float(info["episode_requested_pickup"]))
                self.logger.record_mean("warehouse/deliveries", info["deliveries"])
                self.logger.record_mean("warehouse/blocked_moves", info["episode_blocked_moves"])
                self.logger.record_mean("warehouse/success", float(info["success"]))
                self.logger.record_mean("warehouse/unshaped_reward",
                                        info["episode_unshaped_reward"])

        if self.n_calls % self.eval_freq == 0:
            results = [run_episode(self.model, self.eval_env, self.eval_seed + i)
                       for i in range(self.eval_episodes)]
            means = {key: float(np.mean([r[key] for r in results])) for key in EVAL_KEYS}
            for key, value in means.items():
                self.logger.record(f"evaluation/{key}", value)
            seconds = time.perf_counter() - self.start
            self.logger.record("time/training_seconds", seconds)
            self.eval_log.writerow((self.num_timesteps, self.episodes,
                                    *(means[k] for k in EVAL_KEYS), round(seconds, 1)))
            self.episode_file.flush()
            self.eval_file.flush()
            mean_reward = means["reward"]
            print(f"Evaluation at {self.num_timesteps} steps: "
                  f"reward={mean_reward:.2f}, "
                  f"deliveries={np.mean([r['deliveries'] for r in results]):.2f}, "
                  f"success={np.mean([r['success'] for r in results]):.0%}, "
                  f"time={seconds:.0f}s", flush=True)
            if mean_reward > self.best_reward:
                self.best_reward = mean_reward
                self.model.save(self.output_dir / "best_model")
            self.logger.dump(self.num_timesteps)
        return True


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def non_negative_float(value):
    number = float(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return number


def exploration_fraction(value):
    fraction = float(value)
    if not 0 < fraction <= 1:
        raise argparse.ArgumentTypeError("must be greater than 0 and at most 1")
    return fraction


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train", help="train a new DQN")
    train.add_argument("--total-timesteps", type=positive_int, default=200_000)
    train.add_argument("--exploration-fraction", type=exploration_fraction, default=0.1,
                       help="fraction of training over which exploration decreases (default: 0.1)")
    train.add_argument("--target-update-interval", type=positive_int, default=10_000,
                       help="environment steps between target-network updates "
                            "(default: 10000, the library default)")
    train.add_argument("--train-freq", type=positive_int, default=4,
                       help="environment steps between gradient updates "
                            "(default: 4, the library default)")
    train.add_argument("--drones", type=int, choices=(1, 2, 3), default=1,
                       help="number of drones (default: 1)")
    train.add_argument("--cost-scale", type=non_negative_float, default=1.0,
                       help="multiplier for action and blocked-move costs; "
                            "0 leaves only delivery rewards (default: 1)")
    train.add_argument("--normalize-obs", action="store_true",
                       help="scale every observation entry to [0, 1] by its own bound")
    train.add_argument("--shaping-scale", type=non_negative_float, default=0.0,
                       help="potential-based shaping toward requested shelves and goals; "
                            "0 disables it (default: 0)")
    train.add_argument("--target-deliveries", type=positive_int, default=3, help="K")
    train.add_argument("--max-steps", type=positive_int, default=500, help="N")
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--eval-freq", type=positive_int, default=10_000)
    train.add_argument("--eval-episodes", type=positive_int, default=5)
    train.add_argument("--output-dir", type=Path, default=None)
    evaluate = sub.add_parser("evaluate", help="run a saved model")
    evaluate.add_argument("run_dir", type=Path, help="directory created by the train command")
    evaluate.add_argument("--model", choices=("best", "final"), default="final")
    evaluate.add_argument("--episodes", type=positive_int, default=5)
    evaluate.add_argument("--seed", type=int, default=100_000)
    evaluate.add_argument("--render", action="store_true", help="open the warehouse viewer")
    evaluate.add_argument("--delay", type=float, default=0.1, help="seconds between rendered steps")
    evaluate.add_argument("--trace", action="store_true", help="print every action instead of every 25 steps")
    return parser.parse_args()


def train(args):
    output_dir = args.output_dir or Path("runs") / datetime.now().strftime("dqn-%Y%m%d-%H%M%S")
    output_dir.mkdir(parents=True, exist_ok=False)
    config = {
        "env_id": f"rware-tiny-{args.drones}ag-v2",
        "request_queue_size": 2,
        "target_deliveries": args.target_deliveries,
        "max_steps": args.max_steps,
        "seed": args.seed,
        "total_timesteps": args.total_timesteps,
        "gamma": GAMMA,
        "exploration_fraction": args.exploration_fraction,
        "exploration_initial_eps": 1.0,
        "exploration_final_eps": 0.05,
        "target_update_interval": args.target_update_interval,
        "train_freq": args.train_freq,
        "eval_freq": args.eval_freq,
        "eval_episodes": args.eval_episodes,
        "eval_seed": args.seed + 10_000,
        "reward_type": "INDIVIDUAL (summed for the team)",
        "cost_scale": args.cost_scale,
        "normalize_obs": args.normalize_obs,
        "shaping_scale": args.shaping_scale,
        "action_masking": False,
        "algorithm": "Stable-Baselines3 vanilla DQN",
        "stable_baselines3_version": stable_baselines3.__version__,
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
    }
    (output_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    env = make_env(config)
    eval_env = make_env(config)
    try:
        model = DQN("MlpPolicy", env, seed=args.seed, verbose=1, gamma=config["gamma"],
                    tensorboard_log=str(output_dir / "tensorboard"),
                    exploration_fraction=config["exploration_fraction"],
                    exploration_initial_eps=config["exploration_initial_eps"],
                    exploration_final_eps=config["exploration_final_eps"],
                    target_update_interval=config["target_update_interval"],
                    train_freq=config["train_freq"])
        callback = TrainingMetrics(eval_env, args.eval_freq, args.eval_episodes,
                                   config["eval_seed"], output_dir)
        print(f"Saving run to {output_dir}")
        model.learn(total_timesteps=args.total_timesteps, callback=callback)
        model.save(output_dir / "final_model")
        print(f"Saved final model to {output_dir / 'final_model.zip'}")
    finally:
        env.close()
        eval_env.close()


def evaluate(args):
    if args.delay < 0:
        raise ValueError("--delay must be non-negative")
    config = json.loads((args.run_dir / "config.json").read_text(encoding="utf-8"))
    model = DQN.load(args.run_dir / f"{args.model}_model.zip")
    env = make_env(config, render_mode="human" if args.render else None)
    try:
        for i in range(args.episodes):
            print(f"Starting episode {i + 1} (seed {args.seed + i})", flush=True)
            result = run_episode(model, env, args.seed + i, args.render, args.delay,
                                 log_every=1 if args.trace else 25)
            print(f"Episode {i + 1} (seed {args.seed + i}): {result}", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    args = parse_args()
    train(args) if args.command == "train" else evaluate(args)
