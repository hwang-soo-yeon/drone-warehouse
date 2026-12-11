"""Train and evaluate a centralized DQN on the drone warehouse."""

import argparse
import csv
import dataclasses
import json
import platform
import time
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path

import gymnasium as gym
import numpy as np
import rware  # noqa: F401 - register the warehouse environments
import stable_baselines3
import torch
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback

from masked_dqn import MaskedDQN, MaskedDQNPolicy
from rware.utils.run_env import make_run_env
from rware.utils.wrappers import CentralizedWarehouse
from training_wrappers import (CostScale, NormalizeObservation, PotentialShaping,
                               step_shaping)

GAMMA = 0.99
DEMO_LAYOUT = "X.X\n...\n.g."
DEMO_LAYOUTS = {
    "demo": DEMO_LAYOUT,
    "demo-5x5": ".....\n.X.X.\n.....\n.....\n..g..",
    "barrier": "X.X\n...\nXXX\n...\n.g.",
    # OSKAR's two-drone map (upstream/dqn-training): two goals, two active requests
    "barrier-two-goals": "X.X\n...\nXXX\n...\ng.g",
}
TWO_REQUEST_LAYOUTS = ("barrier-two-goals",)


class EpisodeStatistics(gym.Wrapper):
    """Attach delivery, blocking and unshaped-reward totals to each episode's final info.

    ``episode_requested_pickup`` is True when a drone carried a requested shelf at
    the end of any step of the episode. ``episode_requests`` lists the requests
    of the episode in the order they were made, each as {"shelf": shelf ID,
    "row": the shelf's row when it was requested, "delivered": bool}; a request
    leaves the queue only when it is delivered. (Shelves can be put back in
    another storage cell, so an ID does not fix the row.)
    """

    def reset(self, **kwargs):
        self.blocked_moves = 0
        self.unshaped_reward = 0.0
        self.requested_pickup = False
        result = self.env.reset(**kwargs)
        self.requests = []
        self.active = {}
        self._track_requests()
        return result

    def _track_requests(self):
        queue = self.unwrapped.request_queue
        current = {shelf.id for shelf in queue}
        for shelf in [shelf for shelf in self.active if shelf not in current]:
            self.requests[self.active.pop(shelf)]["delivered"] = True
        for shelf in queue:
            if shelf.id not in self.active:
                self.active[shelf.id] = len(self.requests)
                self.requests.append({"shelf": shelf.id, "row": int(shelf.y),
                                      "delivered": False})

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        self.blocked_moves += sum(info["blocked_moves"])
        self.unshaped_reward += reward - step_shaping(info)
        warehouse = self.unwrapped
        requested = set(warehouse.request_queue)
        self.requested_pickup |= any(agent.carrying_shelf in requested
                                     for agent in warehouse.agents)
        self._track_requests()
        if terminated or truncated:
            info = dict(info)
            info["deliveries"] = warehouse.deliveries_completed
            info["episode_blocked_moves"] = self.blocked_moves
            info["episode_unshaped_reward"] = self.unshaped_reward
            info["episode_requested_pickup"] = self.requested_pickup
            info["episode_requests"] = [dict(request) for request in self.requests]
            info["success"] = terminated
        return observation, reward, terminated, truncated, info


class TrainingRecorder(gym.Wrapper):
    """Save selected training episodes as their reset state and actions."""

    def __init__(self, env, path, record_every):
        super().__init__(env)
        self.path = path
        self.record_every = record_every
        self.episode = 0
        self.total_steps = 0
        self.saved_delivery = False

    def reset(self, *, seed=None, options=None):
        self.seed = seed
        self.rng_state = self.unwrapped.np_random.bit_generator.state if seed is None else None
        self.start_step = self.total_steps
        self.actions = []
        observation, info = self.env.reset(seed=seed, options=options)
        self.episode += 1
        return observation, info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        self.actions.append(int(action))
        self.total_steps += 1
        if terminated or truncated:
            deliveries = info["deliveries"]
            first_delivery = deliveries > 0 and not self.saved_delivery
            if self.episode == 1 or self.episode % self.record_every == 0 or first_delivery:
                record = {"episode": self.episode, "start_step": self.start_step,
                          "seed": self.seed, "rng_state": self.rng_state,
                          "actions": self.actions, "deliveries": deliveries}
                with self.path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(record) + "\n")
                self.saved_delivery |= deliveries > 0
        return observation, reward, terminated, truncated, info


def make_warehouse(config, render_mode=None):
    """The per-drone warehouse of a run configuration (``make_run_env``).

    ``column_height`` is not an option of ``make_run_env``; when a config sets it,
    it is added to the registered environment's arguments. Without it the
    registered layout is built, as before the option existed.
    """
    if config.get("column_height") is not None:
        spec = gym.spec(config["env_id"])
        spec = dataclasses.replace(spec, kwargs={**spec.kwargs,
                                                 "column_height": config["column_height"]})
        config = {**config, "env_id": spec}
    return make_run_env(config, render_mode)


def make_env(config, render_mode=None, observe_action_mask=None):
    """Centralized environment with the run's reward and observation options.

    ``observe_action_mask`` appends the action mask to the observation (the
    masked DQN reads it from there); by default it follows ``action_masking``.
    REINFORCE passes False and reads ``action_masks()`` directly.
    """
    if observe_action_mask is None:
        observe_action_mask = config.get("action_masking", False)
    env = CostScale(make_warehouse(config, render_mode), config.get("cost_scale", 1.0))
    if config.get("shaping_scale", 0.0) > 0:
        env = PotentialShaping(env, config["shaping_scale"], config.get("gamma", GAMMA))
    env = CentralizedWarehouse(env, include_action_mask=observe_action_mask,
                               include_request_features=config.get("request_features", False),
                               include_task_target_features=config.get("task_target_features",
                                                                       False))
    if config.get("normalize_obs", False):
        env = NormalizeObservation(env)
    return EpisodeStatistics(env)


def run_episode(model, env, seed, render=False, delay=0.1, log_every=0, requested_box_id=None):
    def greedy_action(observation):
        action, _ = model.predict(observation, deterministic=True)
        return action

    return play_episode(env, seed, greedy_action, render, delay, log_every, requested_box_id)


def play_episode(env, seed, select_action, render, delay, log_every, requested_box_id=None):
    options = {"requested_box_id": requested_box_id} if requested_box_id is not None else None
    observation, _ = env.reset(seed=seed, options=options)
    total_reward = 0.0
    steps = 0
    if log_every:
        warehouse = env.unwrapped
        poses = [(int(a.x), int(a.y), int(a.z), a.dir.name) for a in warehouse.agents]
        requests = [(box.id, int(box.x), int(box.y)) for box in warehouse.request_queue]
        print(f"  step=0 starts={poses} goals={warehouse.goals} requests={requests}", flush=True)
    if render:
        env.render()
        time.sleep(delay)
    while True:
        action = int(select_action(observation))
        observation, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        steps += 1
        if log_every and (steps == 1 or steps % log_every == 0 or terminated or truncated):
            actions = env.get_wrapper_attr("joint_to_agent_actions")(int(action))
            action_names = ", ".join(env.unwrapped.action_type(a).name for a in actions)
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
    of the main start mode to ``evaluations.csv``, both indexed by environment
    steps. ``eval_envs`` maps a log prefix to an evaluation environment.
    """

    def __init__(self, eval_envs, eval_freq, eval_episodes, eval_seed, output_dir):
        super().__init__()
        self.eval_envs = eval_envs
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
            seconds = time.perf_counter() - self.start
            self.logger.record("time/training_seconds", seconds)
            for prefix, env in self.eval_envs.items():
                results = [run_episode(self.model, env, self.eval_seed + i)
                           for i in range(self.eval_episodes)]
                means = {key: float(np.mean([r[key] for r in results])) for key in EVAL_KEYS}
                for key, value in means.items():
                    self.logger.record(f"{prefix}/{key}", value)
                print(f"{prefix} at {self.num_timesteps} steps: "
                      f"reward={means['reward']:.2f}, "
                      f"deliveries={means['deliveries']:.2f}, success={means['success']:.0%}, "
                      f"time={seconds:.0f}s", flush=True)
                if prefix == "evaluation":
                    self.eval_log.writerow((self.num_timesteps, self.episodes,
                                            *(means[k] for k in EVAL_KEYS), round(seconds, 1)))
                    if means["reward"] > self.best_reward:
                        self.best_reward = means["reward"]
                        self.model.save(self.output_dir / "best_model")
            self.episode_file.flush()
            self.eval_file.flush()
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


START_MODES = ("random", "easy", "adjacent", "two-step", "across-corridor")


def add_environment_arguments(parser):
    """Environment, reward and observation options shared by train.py and train_reinforce.py."""
    parser.add_argument("--drones", type=int, choices=(1, 2, 3), default=1,
                        help="number of drones (default: 1)")
    parser.add_argument("--layout", choices=("tiny", *DEMO_LAYOUTS), default="tiny",
                        help="demo (3x3), demo-5x5 and barrier are small maps with one active "
                             "request; barrier-two-goals has two goals and two active requests "
                             "on random starts, as in OSKAR's branch")
    parser.add_argument("--request-pool", type=positive_int, nargs="+",
                        help="limit requests to these box IDs on random starts")
    parser.add_argument("--layout-string", default=None,
                        help="custom warehouse map passed to the environment's layout argument "
                             "(X shelf, . aisle, g goal; rows separated by \\n); one active "
                             "request, as with demo")
    parser.add_argument("--column-height", type=positive_int, default=None,
                        help="shelves per storage column of the tiny layout; a smaller value "
                             "gives a smaller warehouse (default: 8)")
    parser.add_argument("--action-mode", choices=("rotation", "compass"), default="rotation",
                        help="compass uses direct north, south, west and east moves")
    parser.add_argument("--action-cost-mode", choices=("standard", "uniform"), default="standard",
                        help="uniform charges a base cost of 0.01 for every action")
    parser.add_argument("--request-features", action="store_true",
                        help="include the offset to the requested box and whether the drone carries it")
    parser.add_argument("--task-target-features", action="store_true",
                        help="include the direction and phase for pickup, delivery, or unloading")
    parser.add_argument("--start-mode", choices=START_MODES, default="random",
                        help="across-corridor starts loaded on the aisle opposite the requested shelf")
    parser.add_argument("--cost-scale", type=non_negative_float, default=1.0,
                        help="multiplier for action and invalid-action costs; "
                             "0 leaves only delivery rewards (default: 1)")
    parser.add_argument("--normalize-obs", action="store_true",
                        help="scale every observation entry to [0, 1] by its own bound")
    parser.add_argument("--shaping-scale", type=non_negative_float, default=0.0,
                        help="potential-based shaping toward requested shelves and goals; "
                             "0 disables it (default: 0)")
    parser.add_argument("--target-deliveries", type=positive_int,
                        help="K: deliveries to end an episode "
                             "(defaults to 1 for demo or loaded starts, otherwise 3)")
    parser.add_argument("--max-steps", type=positive_int, default=500, help="N")


def check_environment_arguments(parser, args):
    loaded_start = args.start_mode != "random"
    if args.layout in DEMO_LAYOUTS and args.start_mode == "across-corridor":
        parser.error(f"--layout {args.layout} has no suitable across-corridor starts")
    if loaded_start and args.request_pool is not None:
        parser.error("--request-pool requires --start-mode random")
    if args.layout_string is not None:
        args.layout_string = args.layout_string.replace("\\n", "\n")
        if args.layout != "tiny":
            parser.error("--layout-string replaces --layout; do not combine them")
        if args.start_mode == "across-corridor":
            parser.error("--layout-string supports random, easy, adjacent and two-step starts")
    small_map = args.layout in DEMO_LAYOUTS or args.layout_string is not None
    if small_map and args.column_height is not None:
        parser.error("--column-height applies to the tiny layout only")
    if args.target_deliveries is None:
        args.target_deliveries = 1 if loaded_start or small_map else 3
    if loaded_start and (args.drones != 1 or args.target_deliveries != 1):
        parser.error(f"--start-mode {args.start_mode} requires --drones 1 and --target-deliveries 1")


def environment_config(args, action_masking):
    """Run-configuration entries read by ``make_env``."""
    loaded_start = args.start_mode != "random"
    layout = getattr(args, "layout_string", None)
    if layout is None:
        layout = DEMO_LAYOUTS.get(args.layout)
    return {
        "env_id": f"rware-tiny-{args.drones}ag-v2",
        "layout_name": "custom" if getattr(args, "layout_string", None) else args.layout,
        "layout": layout,
        "column_height": args.column_height,
        "action_mode": args.action_mode,
        "action_cost_mode": args.action_cost_mode,
        "start_mode": args.start_mode,
        "request_queue_size": (2 if not loaded_start and (layout is None or args.layout
                                                           in TWO_REQUEST_LAYOUTS) else 1),
        "request_pool": getattr(args, "request_pool", None),
        "target_deliveries": args.target_deliveries,
        "max_steps": args.max_steps,
        "reward_type": "INDIVIDUAL (summed for the team)",
        "action_masking": action_masking,
        "request_features": args.request_features,
        "task_target_features": getattr(args, "task_target_features", False),
        "penalize_invalid_actions": not action_masking,
        "cost_scale": args.cost_scale,
        "normalize_obs": args.normalize_obs,
        "shaping_scale": args.shaping_scale,
        "gamma": GAMMA,
    }


def eval_start_modes(start_mode):
    return [start_mode, "random"] if start_mode != "random" else ["random"]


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
    add_environment_arguments(train)
    train.add_argument("--action-masking", action="store_true",
                       help="mask invalid actions in DQN and disable the extra invalid-action penalty")
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--eval-freq", type=positive_int, default=10_000)
    train.add_argument("--eval-episodes", type=positive_int, default=5)
    train.add_argument("--record-every", type=positive_int,
                       help="record the first episode, first episode with a delivery, and every Nth episode")
    train.add_argument("--output-dir", type=Path, default=None)
    evaluate = sub.add_parser("evaluate", help="run a saved model")
    evaluate.add_argument("run_dir", type=Path, help="directory created by the train command")
    evaluate.add_argument("--model", choices=("best", "final"), default="final")
    evaluate.add_argument("--start-mode", choices=START_MODES,
                          help="override the start mode saved in the run configuration")
    evaluate.add_argument("--episodes", type=positive_int, default=5)
    evaluate.add_argument("--seed", type=int, default=100_000)
    evaluate.add_argument("--request-boxes", type=positive_int, nargs="+",
                          help="evaluate each box ID as the initial request on the same seeds")
    replay = sub.add_parser("replay", help="list or play recorded training episodes")
    replay.add_argument("run_dir", type=Path, help="directory created with train --record-every")
    replay.add_argument("--episodes", type=positive_int, nargs="+",
                        help="training episode numbers to play (omit to list available episodes)")
    for playback in (evaluate, replay):
        playback.add_argument("--render", action="store_true", help="open the warehouse viewer")
        playback.add_argument("--delay", type=float, default=0.1,
                              help="seconds to display the initial state and each step")
        playback.add_argument("--trace", action="store_true", help="print every action instead of every 25 steps")
    args = parser.parse_args()
    if args.command in ("evaluate", "replay") and not 0 <= args.delay < float("inf"):
        sub.choices[args.command].error("--delay must be a finite, non-negative number")
    if args.command == "train":
        check_environment_arguments(train, args)
    return args


def train(args):
    output_dir = args.output_dir or Path("runs") / datetime.now().strftime("dqn-%Y%m%d-%H%M%S")
    output_dir.mkdir(parents=True, exist_ok=False)
    config = {
        **environment_config(args, args.action_masking),
        "seed": args.seed,
        "total_timesteps": args.total_timesteps,
        "exploration_fraction": args.exploration_fraction,
        "exploration_initial_eps": 1.0,
        "exploration_final_eps": 0.05,
        "target_update_interval": args.target_update_interval,
        "train_freq": args.train_freq,
        "eval_freq": args.eval_freq,
        "eval_episodes": args.eval_episodes,
        "record_every": args.record_every,
        "eval_seed": args.seed + 10_000,
        "eval_start_modes": eval_start_modes(args.start_mode),
        "algorithm": ("Stable-Baselines3 masked DQN" if args.action_masking
                      else "Stable-Baselines3 vanilla DQN"),
        "stable_baselines3_version": stable_baselines3.__version__,
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
    }
    (output_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    with ExitStack() as envs:
        env = make_env(config)
        envs.callback(env.close)
        if args.record_every is not None:
            env = TrainingRecorder(env, output_dir / "training_episodes.jsonl", args.record_every)
        eval_envs = {}
        for mode in config["eval_start_modes"]:
            prefix = "evaluation" if mode == args.start_mode else f"evaluation_{mode}"
            eval_env = make_env({**config, "start_mode": mode})
            envs.callback(eval_env.close)
            eval_envs[prefix] = eval_env
        algorithm = MaskedDQN if args.action_masking else DQN
        policy = MaskedDQNPolicy if args.action_masking else "MlpPolicy"
        model = algorithm(policy, env, seed=args.seed, verbose=1, gamma=config["gamma"],
                          tensorboard_log=str(output_dir / "tensorboard"),
                          exploration_fraction=config["exploration_fraction"],
                          exploration_initial_eps=config["exploration_initial_eps"],
                          exploration_final_eps=config["exploration_final_eps"],
                          target_update_interval=config["target_update_interval"],
                          train_freq=config["train_freq"])
        callback = TrainingMetrics(eval_envs, args.eval_freq, args.eval_episodes,
                                   config["eval_seed"], output_dir)
        print(f"Saving run to {output_dir}")
        model.learn(total_timesteps=args.total_timesteps, callback=callback)
        model.save(output_dir / "final_model")
        print(f"Saved final model to {output_dir / 'final_model.zip'}")


def evaluate(args):
    config = json.loads((args.run_dir / "config.json").read_text(encoding="utf-8"))
    if args.start_mode is not None:
        config["start_mode"] = args.start_mode
    if args.request_boxes and (config.get("start_mode", "random") != "random"
                               or config.get("request_queue_size", 2) != 1):
        raise SystemExit("--request-boxes requires random starts and one active request.")
    algorithm = MaskedDQN if config.get("action_masking", False) else DQN
    model = algorithm.load(args.run_dir / f"{args.model}_model.zip")
    env = make_env(config, render_mode="human" if args.render else None)
    try:
        evaluate_episodes(lambda: model, env, args)
    finally:
        env.close()


def evaluate_episodes(get_agent, env, args, reseed=None):
    """Run ``args.episodes`` greedy episodes per initial request box and print them.

    ``reseed(seed)``, if given, is called before each episode (used by agents
    that sample with their own generator).
    """
    for box_id in args.request_boxes or [None]:
        results = []
        for i in range(args.episodes):
            seed = args.seed + i
            label = f"seed {seed}" if box_id is None else f"seed {seed}, initial request box {box_id}"
            print(f"Starting episode {i + 1} ({label})", flush=True)
            if reseed is not None:
                reseed(seed)
            result = run_episode(get_agent(), env, seed, args.render, args.delay,
                                 log_every=1 if args.trace else 25, requested_box_id=box_id)
            print(f"Episode {i + 1} ({label}): {result}", flush=True)
            results.append(result)
        if box_id is not None:
            successes = sum(result["success"] for result in results)
            print(f"Initial request box {box_id}: {successes}/{args.episodes} successful episodes",
                  flush=True)


def replay(args):
    path = args.run_dir / "training_episodes.jsonl"
    if not path.is_file():
        raise SystemExit(f"No completed training episodes recorded in {args.run_dir}. "
                         "Use train --record-every to capture episodes for replay.")
    with path.open(encoding="utf-8") as stream:
        records = {r["episode"]: r for r in map(json.loads, stream)}
    if args.episodes is None:
        for number, record in records.items():
            print(f"Episode {number}: starts at training step {record['start_step']}, "
                  f"length={len(record['actions'])}, deliveries={record['deliveries']}")
        return
    missing = [number for number in args.episodes if number not in records]
    if missing:
        raise SystemExit(f"Episodes not recorded: {missing}. Omit --episodes to list recordings.")

    config = json.loads((args.run_dir / "config.json").read_text(encoding="utf-8"))
    env = make_env(config, render_mode="human" if args.render else None)
    try:
        for number in args.episodes:
            record = records[number]
            if record["seed"] is None:
                env.unwrapped.np_random.bit_generator.state = record["rng_state"]
            actions = iter(record["actions"])
            print(f"Training episode {number} (starts at step {record['start_step']})", flush=True)
            try:
                result = play_episode(env, record["seed"], lambda _: next(actions),
                                      args.render, args.delay, 1 if args.trace else 25)
            except StopIteration:
                raise SystemExit(f"Replay diverged from the recording in episode {number}.") from None
            if (result["length"] != len(record["actions"])
                    or result["deliveries"] != record["deliveries"]):
                raise SystemExit(f"Replay diverged from the recording in episode {number}.")
            print(f"Training episode {number}: {result}", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    args = parse_args()
    {"train": train, "evaluate": evaluate, "replay": replay}[args.command](args)
