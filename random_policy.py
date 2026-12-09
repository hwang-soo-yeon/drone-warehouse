"""Measure a uniform random policy on the drone warehouse, with or without action masking.

Without ``--action-mask`` every joint action is drawn with equal probability;
with it, the draw is uniform over the joint actions that
``CentralizedWarehouse.action_masks()`` marks valid, which is what a masked
REINFORCE policy with equal logits samples. The environment and episode
statistics are those of ``train.py`` (cost scale 1, no shaping, no observation
change), so the numbers are comparable with the training runs.

Episode i is reset with seed ``--seed + i``; actions come from a NumPy
generator seeded with ``--seed``.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from train import make_env, positive_int


def run(drones, target_deliveries, max_steps, episodes, seed, action_mask, column_height=None):
    env = make_env({"env_id": f"rware-tiny-{drones}ag-v2", "target_deliveries": target_deliveries,
                    "max_steps": max_steps, "cost_scale": 1.0, "column_height": column_height})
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
                         "invalid_actions": invalid})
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
    parser.add_argument("--drones", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--column-height", type=positive_int, default=None,
                        help="shelves per storage column (default: the tiny layout, 8)")
    parser.add_argument("--target-deliveries", type=positive_int, default=1, help="K")
    parser.add_argument("--max-steps", type=positive_int, default=100, help="N")
    parser.add_argument("--episodes", type=positive_int, default=2000)
    parser.add_argument("--seed", type=int, default=42, help="seed of the first episode")
    parser.add_argument("--action-mask", action="store_true",
                        help="draw uniformly from the valid joint actions only")
    parser.add_argument("--output", type=Path, default=None, help="write the summary JSON here")
    return parser.parse_args()


def main():
    args = parse_args()
    rows = run(args.drones, args.target_deliveries, args.max_steps, args.episodes, args.seed,
               args.action_mask, args.column_height)
    summary = {"drones": args.drones, "column_height": args.column_height or 8, "target_deliveries": args.target_deliveries,
               "max_steps": args.max_steps, "seed": args.seed,
               "action_mask": args.action_mask, **summarize(rows)}
    text = json.dumps(summary, indent=2)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
