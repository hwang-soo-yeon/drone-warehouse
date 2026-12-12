"""Train and evaluate a centralized REINFORCE policy on the drone warehouse.

The environment, its wrappers, the evaluation episodes and the run folder layout
are shared with ``train.py`` so that REINFORCE and DQN runs are comparable.

With ``--action-mask`` the logits of joint actions that
``CentralizedWarehouse.action_masks()`` marks invalid are set to -inf before
sampling, and the same masks are used for log pi(a|s) and the entropy in the
update. Without it (the default) the policy is unmasked, as in earlier runs.
"""

import argparse
import csv
import json
import shutil
import platform
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.tensorboard import SummaryWriter

from train import (EVAL_KEYS, GAMMA, add_environment_arguments, check_environment_arguments,
                   environment_config, eval_start_modes, evaluate_episodes, make_env,
                   non_negative_float, positive_int, run_episode)
from training_wrappers import step_shaping



def mlp(observation_size, hidden_size, output_size):
    """ReLU MLP. ``hidden_size``: an int n means two hidden layers of n units (the stored
    form of the default 64-64), a list gives the size of each hidden layer."""
    sizes = [hidden_size, hidden_size] if isinstance(hidden_size, int) else list(hidden_size)
    layers, previous = [], observation_size
    for size in sizes:
        layers += [nn.Linear(previous, size), nn.ReLU()]
        previous = size
    return nn.Sequential(*layers, nn.Linear(previous, output_size))


class PolicyNetwork(nn.Module):
    """ReLU MLP (default two hidden layers of 64 units) and a softmax over the joint actions."""

    def __init__(self, observation_size, action_count, hidden_size=64):
        super().__init__()
        self.layers = mlp(observation_size, hidden_size, action_count)

    def forward(self, observation):
        """Return the action logits; the softmax is applied by ``Categorical``."""
        return self.layers(observation)

    def distribution(self, observation, mask=None):
        """Categorical policy; with a boolean ``mask``, invalid actions get logit -inf."""
        return torch.distributions.Categorical(logits=masked_logits(self(observation), mask))


def masked_logits(logits, mask):
    """Set the logits where ``mask`` is False to -inf; ``mask=None`` leaves them unchanged."""
    if mask is None:
        return logits
    mask = torch.as_tensor(mask, dtype=torch.bool)
    if not bool(mask.any(dim=-1).all()):
        raise ValueError("every action is masked in some state")
    return logits.masked_fill(~mask, float("-inf"))


class ValueNetwork(nn.Module):
    """State-value baseline b(s): the policy's hidden layers, one output."""

    def __init__(self, observation_size, hidden_size=64):
        super().__init__()
        self.layers = mlp(observation_size, hidden_size, 1)

    def forward(self, observation):
        return self.layers(observation).squeeze(-1)


class ValueBaseline:
    """b(s_t) from a value network fitted to the returns G_t by mean squared error.

    ``values`` returns b(s_t) for the episode's states without gradients, so the
    policy loss treats it as a constant; ``update`` takes one Adam step on
    mean_t (b(s_t) - G_t)^2 after the policy update and returns that loss
    (Sutton & Barto 2018, section 13.4).
    """

    def __init__(self, observation_size, hidden_size, learning_rate):
        self.network = ValueNetwork(observation_size, hidden_size)
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=learning_rate)

    @torch.no_grad()
    def values(self, observations):
        return self.network(observations).double().numpy()

    def update(self, observations, returns):
        target = torch.as_tensor(returns, dtype=torch.float32)
        loss = ((self.network(observations) - target) ** 2).mean()
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item()


class PolicyAgent:
    """Adapt the policy network to the ``predict`` interface used by ``run_episode``.

    ``mode`` is ``"greedy"`` (most probable action) or ``"sample"`` (draw from the
    policy with a generator reseeded for every evaluation episode). The
    ``deterministic`` argument passed by ``run_episode`` is ignored: the mode is
    fixed in the run configuration. ``mask_fn``, if given, returns the action
    mask of the environment's current state (``action_masks`` of
    ``CentralizedWarehouse``); invalid actions then have probability 0.
    """

    def __init__(self, policy, mode, mask_fn=None):
        if mode not in ("greedy", "sample"):
            raise ValueError(f"unknown evaluation policy {mode!r}")
        self.policy = policy
        self.mode = mode
        self.mask_fn = mask_fn
        self.generator = torch.Generator()

    def reseed(self, seed):
        self.generator.manual_seed(seed)

    @torch.no_grad()
    def predict(self, observation, deterministic=True):
        mask = None if self.mask_fn is None else self.mask_fn()
        probabilities = self.policy.distribution(torch.as_tensor(observation), mask).probs
        if self.mode == "greedy":
            return int(torch.argmax(probabilities)), None
        return int(torch.multinomial(probabilities, 1, generator=self.generator)), None


def discounted_returns(rewards, gamma):
    """G_t = sum_{k >= t} gamma^(k - t) r_k for one finished episode."""
    returns = np.zeros(len(rewards), dtype=np.float64)
    running = 0.0
    for t in reversed(range(len(rewards))):
        running = rewards[t] + gamma * running
        returns[t] = running
    return returns


class TimeStepBaseline:
    """Per-time-step exponential moving average of past returns.

    ``values(T)`` returns b_0..b_{T-1} built only from earlier episodes (0 for a
    time step never reached before). ``update`` is called after the policy
    update; the first return seen at a time step initializes its average.
    """

    def __init__(self, max_steps, rate):
        self.rate = rate
        self.mean = np.zeros(max_steps, dtype=np.float64)
        self.seen = np.zeros(max_steps, dtype=bool)

    def values(self, length):
        return self.mean[:length].copy()

    def update(self, returns):
        length = len(returns)
        seen = self.seen[:length]
        mean = self.mean[:length]
        mean[~seen] = returns[~seen]
        mean[seen] += self.rate * (returns[seen] - mean[seen])
        seen[:] = True


def batch_mean_baseline(returns_per_episode):
    """b_t for each episode: mean of G_t over the batch's episodes that reached step t.

    A time step reached by only one episode gets b_t = G_t (zero advantage).
    """
    longest = max(len(returns) for returns in returns_per_episode)
    total = np.zeros(longest)
    count = np.zeros(longest)
    for returns in returns_per_episode:
        total[:len(returns)] += returns
        count[:len(returns)] += 1
    mean = total / np.maximum(count, 1)
    return [mean[:len(returns)].copy() for returns in returns_per_episode]


def reinforce_loss(policy, observations, actions, returns, baseline, gamma, masks=None,
                   advantages=None, discount_weight=True):
    """-sum_t gamma^t (G_t - b_t) log pi(a_t | s_t); G_t and b_t are constants.

    ``masks`` (one boolean row per step, or None) are the action masks the
    actions were sampled with; pi is then the masked policy. ``advantages``,
    if given, replaces G_t - b_t (for example normalized advantages).
    ``discount_weight=False`` drops the gamma^t factor (G_t stays discounted),
    as most implementations do.
    """
    log_probabilities = policy.distribution(observations, masks).log_prob(actions)
    if advantages is None:
        advantages = returns - baseline
    advantages = torch.as_tensor(advantages, dtype=torch.float32)
    if not discount_weight:
        return -(advantages * log_probabilities).sum()
    discounts = torch.as_tensor(gamma ** np.arange(len(returns)), dtype=torch.float32)
    return -(discounts * advantages * log_probabilities).sum()


def normalize_advantages(returns_per_episode, baselines):
    """(G_t - b_t) of every episode, standardized over all steps of the batch."""
    raw = [returns - baseline for returns, baseline in zip(returns_per_episode, baselines)]
    flat = np.concatenate(raw)
    mean, std = flat.mean(), flat.std()
    return [(advantage - mean) / (std + 1e-8) for advantage in raw]


def episode_loss(policy, observations, actions, returns, baseline, gamma, masks=None,
                 entropy_coef=0.0, advantages=None, discount_weight=True):
    """``reinforce_loss`` minus ``entropy_coef * sum_t H(pi(.|s_t))`` for one episode."""
    loss = reinforce_loss(policy, observations, actions, returns, baseline, gamma, masks,
                          advantages, discount_weight)
    if entropy_coef > 0:
        loss = loss - entropy_coef * policy.distribution(observations, masks).entropy().sum()
    return loss


def initial_potential(env):
    """Summed shaping potential of the state just after reset (0 without shaping)."""
    try:
        return float(sum(env.get_wrapper_attr("potentials")))
    except AttributeError:
        return 0.0


def evaluate_policy(agent, env, seed, episodes, requested_box_id=None):
    results = []
    for i in range(episodes):
        agent.reseed(seed + i)
        results.append(run_episode(agent, env, seed + i, requested_box_id=requested_box_id))
    return {key: float(np.mean([r[key] for r in results])) for key in EVAL_KEYS}


def save_policy(policy, path, config, value_baseline=None):
    extra = {} if value_baseline is None else {
        "value_state_dict": value_baseline.network.state_dict()}
    torch.save({**extra, "state_dict": policy.state_dict(),
                "observation_size": policy.layers[0].in_features,
                "action_count": policy.layers[-1].out_features,
                "hidden_size": config["hidden_size"]}, path)


def load_policy(path):
    checkpoint = torch.load(path, map_location="cpu")
    policy = PolicyNetwork(checkpoint["observation_size"], checkpoint["action_count"],
                           checkpoint["hidden_size"])
    policy.load_state_dict(checkpoint["state_dict"])
    policy.eval()
    return policy


def probability(value):
    number = float(value)
    if not 0 < number <= 1:
        raise argparse.ArgumentTypeError("must be greater than 0 and at most 1")
    return number


def positive_float(value):
    number = float(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train", help="train a new REINFORCE policy")
    train.add_argument("--total-timesteps", type=positive_int, default=200_000,
                       help="environment steps (default: 200000)")
    train.add_argument("--hidden", type=positive_int, nargs="+", default=[64, 64],
                       help="hidden layer sizes of the policy (and value) network "
                            "(default: 64 64)")
    train.add_argument("--snapshot-steps", type=positive_int, nargs="+", default=[],
                       help="also save, at each of these step counts, the policy as "
                            "final_model_<N>.pt (the final model of an N-step run with "
                            "--batch-episodes 1) and the best model so far as best_model_<N>.pt")
    train.add_argument("--learning-rate", type=positive_float, default=1e-3,
                       help="Adam learning rate (default: 0.001)")
    train.add_argument("--lr-decay", choices=("none", "linear"), default="none",
                       help="none: fixed learning rate (default); linear: the policy's learning "
                            "rate falls linearly with the steps taken, from --learning-rate "
                            "at step 0 to --lr-final at --total-timesteps")
    train.add_argument("--lr-final", type=positive_float, default=1e-4,
                       help="learning rate at the end of training with --lr-decay linear "
                            "(default: 0.0001)")
    train.add_argument("--baseline", choices=("moving-average", "value", "batch-mean"),
                       default="moving-average",
                       help="moving-average: per-time-step average of past returns; "
                            "value: state-value network b(s_t); batch-mean: per-time-step "
                            "mean of G_t over the episodes of the update batch "
                            "(needs --batch-episodes 2 or more) (default: moving-average)")
    train.add_argument("--batch-episodes", type=positive_int, default=1,
                       help="finished episodes per policy update; the loss is the mean of "
                            "their episode losses (default: 1)")
    train.add_argument("--entropy-coef", type=non_negative_float, default=0.0,
                       help="weight of the entropy bonus: the loss subtracts coef * "
                            "sum_t H(pi(.|s_t)) per episode (default: 0, no bonus)")
    train.add_argument("--normalize-advantages", action="store_true",
                       help="standardize G_t - b_t over all steps of each update batch "
                            "(mean 0, std 1); off by default")
    train.add_argument("--no-discount-weight", action="store_true",
                       help="drop the gamma^t factor in front of each step's term of the loss "
                            "(G_t stays discounted); by default the loss keeps it")
    train.add_argument("--request-box", type=positive_int, default=None,
                       help="fix the initial request to this shelf ID in training and in the "
                            "checkpoint evaluations (with K = 1 the only request served)")
    train.add_argument("--baseline-rate", type=probability, default=0.05,
                       help="moving-average rate of the time-step baseline (default: 0.05)")
    train.add_argument("--eval-policy", choices=("greedy", "sample"), default="greedy",
                       help="evaluate with the most probable action or a sampled one "
                            "(default: greedy)")
    train.add_argument("--best-by", choices=("eval", "sample"), default="eval",
                       help="eval: keep the checkpoint with the best mean reward of the "
                            "--eval-policy evaluation (default); sample: additionally evaluate "
                            "the sampled policy on --sample-eval-episodes episodes at every "
                            "checkpoint and keep the best of those")
    train.add_argument("--sample-eval-episodes", type=positive_int, default=20,
                       help="episodes of the sampled evaluation for --best-by sample "
                            "(default: 20)")
    add_environment_arguments(train)
    train.add_argument("--action-mask", action="store_true",
                       help="sample only joint actions that action_masks() marks valid "
                            "(logits of the others set to -inf), use the same masks in the "
                            "update, and disable the extra invalid-action penalty as the "
                            "masked DQN does; off by default")
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--eval-freq", type=positive_int, default=10_000)
    train.add_argument("--eval-episodes", type=positive_int, default=5)
    train.add_argument("--output-dir", type=Path, default=None)
    evaluate = sub.add_parser("evaluate", help="run a saved policy")
    evaluate.add_argument("run_dir", type=Path, help="directory created by the train command")
    evaluate.add_argument("--model", choices=("best", "final"), default="final")
    evaluate.add_argument("--start-mode", choices=("random", "easy", "adjacent", "two-step",
                                                   "across-corridor"),
                          help="override the start mode saved in the run configuration")
    evaluate.add_argument("--episodes", type=positive_int, default=5)
    evaluate.add_argument("--seed", type=int, default=100_000)
    evaluate.add_argument("--request-boxes", type=positive_int, nargs="+",
                          help="evaluate each box ID as the initial request on the same seeds")
    evaluate.add_argument("--policy", choices=("greedy", "sample"), default=None,
                          help="override the evaluation policy stored in config.json")
    evaluate.add_argument("--render", action="store_true", help="open the warehouse viewer")
    evaluate.add_argument("--delay", type=float, default=0.1, help="seconds between rendered steps")
    evaluate.add_argument("--trace", action="store_true", help="print every action instead of every 25 steps")
    args = parser.parse_args()
    if args.command == "train":
        check_environment_arguments(train, args)
        if args.baseline == "batch-mean" and args.batch_episodes < 2:
            train.error("--baseline batch-mean needs --batch-episodes 2 or more")
    return args


def train(args):
    hidden_layers = list(args.hidden)
    # the default 64-64 is stored as 64, as before the option existed
    hidden_size = 64 if hidden_layers == [64, 64] else hidden_layers
    output_dir = args.output_dir or Path("runs") / datetime.now().strftime("reinforce-%Y%m%d-%H%M%S")
    output_dir.mkdir(parents=True, exist_ok=False)
    config = {
        **environment_config(args, args.action_mask),
        "seed": args.seed,
        "total_timesteps": args.total_timesteps,
        "learning_rate": args.learning_rate,
        "optimizer": "Adam",
        **({"lr_decay": "linear", "lr_final": args.lr_final,
            "lr_decay_description": "policy learning rate at each update: learning_rate + "
                                    "(lr_final - learning_rate) * steps taken / total_timesteps"}
           if args.lr_decay == "linear" else {}),
        "hidden_size": hidden_size,
        "policy_network": (f"MLP, hidden layers {'-'.join(map(str, hidden_layers))} ReLU, "
                           "softmax over joint actions" if args.hidden != [64, 64] else
                           "MLP, two hidden layers of 64 ReLU units, softmax over joint actions"),
        "loss": ("mean over the batch's episodes of -sum_t gamma^t (G_t - b_t) "
                 "log pi(a_t|s_t) - entropy_coef * sum_t H(pi(.|s_t)); one update per "
                 "batch of finished episodes"),
        "batch_episodes": args.batch_episodes,
        "entropy_coef": args.entropy_coef,
        **({"normalize_advantages": True} if args.normalize_advantages else {}),
        **({"discount_weight": False} if args.no_discount_weight else {}),
        **({"request_box": args.request_box} if args.request_box is not None else {}),
        "baseline": args.baseline,
        "baseline_description": {
            "moving-average": "per-time-step exponential moving average of past returns, "
                              "constant in the loss",
            "value": "state-value network b(s_t), MLP 64-64 ReLU, fitted to G_t by MSE with "
                     "Adam (same learning rate, one step per episode), constant in the policy "
                     "loss",
            "batch-mean": "per-time-step mean of G_t over the episodes of the update batch "
                          "that reached the step, constant in the loss",
        }[args.baseline],
        "baseline_rate": args.baseline_rate if args.baseline == "moving-average" else None,
        "eval_freq": args.eval_freq,
        "eval_episodes": args.eval_episodes,
        "eval_seed": args.seed + 10_000,
        "eval_start_modes": eval_start_modes(args.start_mode),
        "eval_policy": args.eval_policy,
        "best_by": args.best_by,
        "snapshot_steps": args.snapshot_steps,
        "sample_eval_episodes": args.sample_eval_episodes if args.best_by == "sample" else None,
        "action_masking_description": (
            "joint mask from CentralizedWarehouse.action_masks() (product of the per-drone "
            "masks, row-major); invalid logits set to -inf for sampling, evaluation, "
            "log pi and entropy" if args.action_mask else None),
        "algorithm": {"moving-average": "REINFORCE with time-step baseline (PyTorch)",
                      "value": "REINFORCE with state-value baseline (PyTorch)",
                      "batch-mean": "REINFORCE with batch-mean baseline (PyTorch)"}[args.baseline],
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
    }
    (output_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    # the mask is read from action_masks(), not appended to the observation
    env = make_env(config, observe_action_mask=False)
    eval_envs = {("evaluation" if mode == args.start_mode else f"evaluation_{mode}"):
                 make_env({**config, "start_mode": mode}, observe_action_mask=False)
                 for mode in config["eval_start_modes"]}
    policy = PolicyNetwork(env.observation_space.shape[0], int(env.action_space.n),
                           config["hidden_size"])
    optimizer = torch.optim.Adam(policy.parameters(), lr=args.learning_rate)
    value_baseline = baseline = None
    if args.baseline == "value":
        value_baseline = ValueBaseline(env.observation_space.shape[0], config["hidden_size"],
                                       args.learning_rate)
    elif args.baseline == "moving-average":
        baseline = TimeStepBaseline(args.max_steps, args.baseline_rate)
    get_masks = env.get_wrapper_attr("action_masks") if args.action_mask else None
    agents = {prefix: PolicyAgent(policy, args.eval_policy,
                                  eval_env.get_wrapper_attr("action_masks")
                                  if args.action_mask else None)
              for prefix, eval_env in eval_envs.items()}
    sample_agent = None
    if args.best_by == "sample":
        sample_agent = PolicyAgent(policy, "sample",
                                   eval_envs["evaluation"].get_wrapper_attr("action_masks")
                                   if args.action_mask else None)
        sample_eval_file = open(output_dir / "evaluations_sample.csv", "w", newline="",
                                encoding="utf-8")
        sample_eval_log = csv.writer(sample_eval_file)
        sample_eval_log.writerow(("timesteps", "episodes", *EVAL_KEYS, "seconds"))
    writer = SummaryWriter(str(output_dir / "tensorboard"))
    episode_file = open(output_dir / "episodes.csv", "w", newline="", encoding="utf-8")
    eval_file = open(output_dir / "evaluations.csv", "w", newline="", encoding="utf-8")
    episode_log = csv.writer(episode_file)
    # shaping_* columns: G^F_t is the discounted return of the shaping rewards alone and
    # G^E_t = G_t - G^F_t; shaping_end_term = gamma^T Phi(s_T) = G^F_0 + Phi(s_0).
    episode_log.writerow(("timesteps", "episode", "return", "unshaped_return", "length",
                          "requested_pickup", "shaping_G0", "env_G0", "mean_abs_shaping_G",
                          "mean_abs_env_G", "shaping_end_term", "deliveries",
                          "blocked_moves", "success", "loss", "value_loss", "entropy",
                          "seconds"))
    eval_log = csv.writer(eval_file)
    eval_log.writerow(("timesteps", "episodes", *EVAL_KEYS, "seconds"))
    best_reward = -float("inf")
    start = time.perf_counter()
    print(f"Saving run to {output_dir}")

    def evaluate_now(timesteps, episodes_done):
        nonlocal best_reward
        policy.eval()
        results = {prefix: evaluate_policy(agents[prefix], eval_env, config["eval_seed"],
                                           args.eval_episodes, args.request_box)
                   for prefix, eval_env in eval_envs.items()}
        if sample_agent is not None:
            # the sampled policy reseeds its own generator per episode, so this does not
            # change the training run
            results["evaluation_sample"] = evaluate_policy(
                sample_agent, eval_envs["evaluation"], config["eval_seed"],
                args.sample_eval_episodes, args.request_box)
        policy.train()
        seconds = time.perf_counter() - start
        writer.add_scalar("time/training_seconds", seconds, timesteps)
        for prefix, result in results.items():
            for key, value in result.items():
                writer.add_scalar(f"{prefix}/{key}", value, timesteps)
            label = "Evaluation" if prefix == "evaluation" else prefix
            print(f"{label} at {timesteps} steps: reward={result['reward']:.2f}, "
                  f"deliveries={result['deliveries']:.2f}, "
                  f"blocked={result['blocked_moves']:.1f}, length={result['length']:.0f}, "
                  f"success={result['success']:.0%}, time={seconds:.0f}s", flush=True)
        result = results["evaluation"]
        eval_log.writerow((timesteps, episodes_done, *(result[k] for k in EVAL_KEYS),
                           round(seconds, 1)))
        eval_file.flush()
        if sample_agent is not None:
            result = results["evaluation_sample"]
            sample_eval_log.writerow((timesteps, episodes_done,
                                      *(result[k] for k in EVAL_KEYS), round(seconds, 1)))
            sample_eval_file.flush()
        if result["reward"] > best_reward:
            best_reward = result["reward"]
            save_policy(policy, output_dir / "best_model.pt", config, value_baseline)

    def update(batch):
        """One policy update on finished episodes; returns (loss, value losses)."""
        for episode in batch:
            episode["returns"] = discounted_returns(episode["rewards"], config["gamma"])
            episode["observations"] = torch.as_tensor(np.asarray(episode["observations"]))
            episode["masks"] = (None if get_masks is None
                                else torch.as_tensor(np.asarray(episode["masks"])))
        if args.baseline == "batch-mean":
            baselines = batch_mean_baseline([episode["returns"] for episode in batch])
        elif value_baseline is not None:
            baselines = [value_baseline.values(episode["observations"]) for episode in batch]
        else:
            baselines = [baseline.values(len(episode["returns"])) for episode in batch]
        advantages = [None] * len(batch)
        if args.normalize_advantages:
            advantages = normalize_advantages([episode["returns"] for episode in batch],
                                              baselines)
        losses = []
        for episode, baseline_values, advantage in zip(batch, baselines, advantages):
            losses.append(episode_loss(policy, episode["observations"],
                                       torch.as_tensor(episode["actions"]),
                                       episode["returns"], baseline_values, config["gamma"],
                                       episode["masks"], args.entropy_coef, advantage,
                                       not args.no_discount_weight))
        loss = losses[0] if len(losses) == 1 else torch.stack(losses).mean()
        if args.lr_decay == "linear":
            for group in optimizer.param_groups:
                group["lr"] = args.learning_rate + (args.lr_final - args.learning_rate) * (
                    min(timesteps, args.total_timesteps) / args.total_timesteps)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        value_losses = []
        for episode in batch:
            if baseline is not None:
                baseline.update(episode["returns"])
            if value_baseline is not None:
                value_losses.append(value_baseline.update(episode["observations"],
                                                          episode["returns"]))
            else:
                value_losses.append(float("nan"))
        return loss, value_losses

    def log_episode(episode, loss, value_loss):
        with torch.no_grad():
            entropy = float(policy.distribution(episode["observations"], episode["masks"])
                            .entropy().mean())
        rewards, info, steps = episode["rewards"], episode["info"], episode["timesteps"]
        returns = episode["returns"]
        episode_return = float(sum(rewards))
        shaping_returns = discounted_returns(episode["shaping"], config["gamma"])
        env_returns = returns - shaping_returns
        if value_baseline is not None:
            writer.add_scalar("train/value_loss", value_loss, steps)
        writer.add_scalar("rollout/episode_return", episode_return, steps)
        writer.add_scalar("rollout/unshaped_return", info["episode_unshaped_reward"], steps)
        writer.add_scalar("rollout/episode_length", len(rewards), steps)
        writer.add_scalar("warehouse/deliveries", info["deliveries"], steps)
        writer.add_scalar("warehouse/blocked_moves", info["episode_blocked_moves"], steps)
        writer.add_scalar("warehouse/success", float(info["success"]), steps)
        writer.add_scalar("train/loss", loss.item(), steps)
        writer.add_scalar("train/entropy", entropy, steps)
        episode_log.writerow((steps, episode["number"], round(episode_return, 4),
                              round(info["episode_unshaped_reward"], 4), len(rewards),
                              int(info["episode_requested_pickup"]),
                              round(shaping_returns[0], 4), round(env_returns[0], 4),
                              round(float(np.abs(shaping_returns).mean()), 4),
                              round(float(np.abs(env_returns).mean()), 4),
                              round(shaping_returns[0] + episode["start_potential"], 6),
                              info["deliveries"], info["episode_blocked_moves"],
                              int(info["success"]), round(loss.item(), 4),
                              round(value_loss, 4), round(entropy, 4),
                              round(time.perf_counter() - start, 1)))

    snapshots, snapshot_due = set(args.snapshot_steps), None

    def save_snapshot(steps):
        save_policy(policy, output_dir / f"final_model_{steps}.pt", config, value_baseline)
        shutil.copyfile(output_dir / "best_model.pt", output_dir / f"best_model_{steps}.pt")
        print(f"Saved snapshot at {steps} steps ({episodes} episodes)", flush=True)

    try:
        timesteps = 0
        episodes = 0
        batch = []
        reset_options = ({"requested_box_id": args.request_box}
                         if args.request_box is not None else None)
        observation, _ = env.reset(seed=args.seed, options=reset_options)
        while timesteps < args.total_timesteps:
            episode = {"observations": [], "actions": [], "masks": [], "rewards": [],
                       "shaping": [], "start_potential": initial_potential(env)}
            while True:
                mask = None if get_masks is None else get_masks()
                with torch.no_grad():
                    action = int(policy.distribution(torch.as_tensor(observation), mask).sample())
                episode["observations"].append(observation)
                episode["actions"].append(action)
                episode["masks"].append(mask)
                observation, reward, terminated, truncated, info = env.step(action)
                episode["rewards"].append(reward)
                episode["shaping"].append(step_shaping(info))
                timesteps += 1
                if timesteps % args.eval_freq == 0:
                    evaluate_now(timesteps, episodes)
                if timesteps in snapshots:
                    # an N-step run stops here; an episode still running is not learned
                    # from, so the weights now are its final weights; an episode that
                    # ends exactly at step N is, so the snapshot waits for its update
                    snapshot_due = timesteps
                    if not (terminated or truncated):
                        save_snapshot(snapshot_due)
                        snapshot_due = None
                if terminated or truncated or timesteps >= args.total_timesteps:
                    break
            if terminated or truncated:
                episodes += 1
                episode.update(info=info, timesteps=timesteps, number=episodes)
                batch.append(episode)
            # the step budget may end mid-episode: that episode has no return to learn
            # from, and the finished episodes of a last, smaller batch are still used
            budget_left = timesteps < args.total_timesteps
            if batch and (len(batch) == args.batch_episodes or not budget_left):
                loss, value_losses = update(batch)
                for finished, value_loss in zip(batch, value_losses):
                    log_episode(finished, loss, value_loss)
                batch = []
            if snapshot_due is not None:
                save_snapshot(snapshot_due)
                snapshot_due = None
            if not budget_left:
                break
            observation, _ = env.reset(options=reset_options)

        save_policy(policy, output_dir / "final_model.pt", config, value_baseline)
        print(f"Saved final model to {output_dir / 'final_model.pt'} "
              f"after {episodes} episodes and {time.perf_counter() - start:.0f}s")
    finally:
        writer.close()
        episode_file.close()
        eval_file.close()
        if sample_agent is not None:
            sample_eval_file.close()
        env.close()
        for eval_env in eval_envs.values():
            eval_env.close()


def evaluate(args):
    if args.delay < 0:
        raise ValueError("--delay must be non-negative")
    config = json.loads((args.run_dir / "config.json").read_text(encoding="utf-8"))
    if args.start_mode is not None:
        config["start_mode"] = args.start_mode
    if args.request_boxes and (config.get("start_mode", "random") != "random"
                               or config.get("request_queue_size", 2) != 1):
        raise SystemExit("--request-boxes requires random starts and one active request.")
    mode = args.policy or config["eval_policy"]
    env = make_env(config, render_mode="human" if args.render else None,
                   observe_action_mask=False)
    mask_fn = env.get_wrapper_attr("action_masks") if config.get("action_masking") else None
    agent = PolicyAgent(load_policy(args.run_dir / f"{args.model}_model.pt"), mode, mask_fn)
    print(f"Evaluating the {mode} policy", flush=True)
    try:
        evaluate_episodes(lambda: agent, env, args, reseed=agent.reseed)
    finally:
        env.close()


if __name__ == "__main__":
    args = parse_args()
    train(args) if args.command == "train" else evaluate(args)
