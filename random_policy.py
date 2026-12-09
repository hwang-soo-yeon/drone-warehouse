"""Measure a uniform random policy on the drone warehouse, with or without action masking.

Without ``--action-mask`` every joint action is drawn with equal probability;
with it, the draw is uniform over the joint actions that
``CentralizedWarehouse.action_masks()`` marks valid, which is what a masked
REINFORCE policy with equal logits samples. The environment and episode
statistics are those of ``train.py``, with the same layout, action and cost
options; as in masked training runs, ``--action-mask`` also turns off the
environment's extra invalid-action penalty. Reward is the environment's own
(no shaping).

Episode i is reset with seed ``--seed + i``; actions come from a NumPy
generator seeded with ``--seed``.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from train import (add_environment_arguments, check_environment_arguments, environment_config,
                   make_env, positive_int)


def run(config, episodes, seed, action_mask):
    env = make_env(config, observe_action_mask=False)
    get_masks = env.get_wrapper_attr("action_masks")
    action_count = int(env.action_space.n)
    rng = np.random.default_rng(seed)
    rows = []
    try:
        for i in range(episodes):
            env.reset(seed=seed + i)
            invalid = steps = 0
            while True:
                mask = get_masks()
                if action_mask:
                    action = int(rng.choice(np.flatnonzero(mask)))
                else:
                    action = int(rng.integers(action_count))
                invalid += int(not mask[action])
                _, _, terminated, truncated, info = env.step(action)
                steps += 1
                if terminated or truncated:
                    break
            rows.append({"deliveries": info["deliveries"], "success": int(info["success"]),
                         "requested_pickup": int(info["episode_requested_pickup"]),
                         "blocked_moves": info["episode_blocked_moves"],
                         "reward": info["episode_unshaped_reward"], "length": steps,
                         "invalid_actions": invalid, "requests": info["episode_requests"]})
    finally:
        env.close()
    return rows


def wilson_interval(successes, total, z=1.96):
    """95% Wilson score interval for a binomial proportion."""
    p = successes / total
    centre = (p + z * z / (2 * total)) / (1 + z * z / total)
    half = z * np.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return max(0.0, centre - half), min(1.0, centre + half)


def summarize(rows):
    count = len(rows)
    delivered = sum(r["deliveries"] > 0 for r in rows)
    low, high = wilson_interval(delivered, count)
    steps = sum(r["length"] for r in rows)
    return {
        "episodes": count,
        "steps": steps,
        "episodes_with_delivery": int(delivered),
        "delivery_rate": delivered / count,
        "delivery_rate_95ci": [low, high],
        "successful_episodes": sum(r["success"] for r in rows),
        "deliveries": int(sum(r["deliveries"] for r in rows)),
        "requested_pickup_rate": sum(r["requested_pickup"] for r in rows) / count,
        "blocked_moves_per_episode": float(np.mean([r["blocked_moves"] for r in rows])),
        "invalid_action_rate": sum(r["invalid_actions"] for r in rows) / steps,
        "mean_length": steps / count,
        "mean_reward": float(np.mean([r["reward"] for r in rows])),
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_environment_arguments(parser)
    parser.set_defaults(target_deliveries=1, max_steps=100)
    parser.add_argument("--episodes", type=positive_int, default=2000)
    parser.add_argument("--seed", type=int, default=42, help="seed of the first episode")
    parser.add_argument("--action-mask", action="store_true",
                        help="draw uniformly from the valid joint actions only")
    parser.add_argument("--by-request", action="store_true",
                        help="also count requests and deliveries per requested shelf ID "
                             "and per row of the shelf when requested")
    parser.add_argument("--output", type=Path, default=None, help="write the summary JSON here")
    args = parser.parse_args()
    check_environment_arguments(parser, args)
    return args


def first_request_counts(rows):
    """{row of the first requested shelf: episodes, successes, success rate and 95% CI}."""
    counts = {}
    for row in rows:
        entry = counts.setdefault(row["requests"][0]["row"], [0, 0])
        entry[0] += 1
        entry[1] += row["success"]
    return {value: {"episodes": n, "successes": k, "success_rate": k / n,
                    "success_rate_95ci": list(wilson_interval(k, n))}
            for value, (n, k) in sorted(counts.items())}


def main():
    args = parse_args()
    config = environment_config(args, args.action_mask)
    rows = run(config, args.episodes, args.seed, args.action_mask)
    custom = args.layout_string is not None
    summary = {"drones": args.drones, "layout": "custom" if custom else args.layout,
               **({"layout_string": args.layout_string} if custom else {}),
               "column_height": (None if custom
                                 else args.column_height or (8 if args.layout == "tiny" else None)),
               "action_mode": args.action_mode, "action_cost_mode": args.action_cost_mode,
               "start_mode": args.start_mode, "target_deliveries": args.target_deliveries,
               "max_steps": args.max_steps, "seed": args.seed,
               "action_mask": args.action_mask, "cost_scale": args.cost_scale,
               **summarize(rows)}
    if args.by_request:
        from rule_policy import request_counts
        summary["requests_by_shelf"] = request_counts(rows)
        summary["requests_by_row"] = request_counts(rows, "row")
        summary["first_request_by_row"] = first_request_counts(rows)
    text = json.dumps(summary, indent=2)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
