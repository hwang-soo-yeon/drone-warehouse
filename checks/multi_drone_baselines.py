"""Random and rule-based references with several drones: success, blocked moves split by
cause, and deadlocks.

A move (compass move, ASCEND or DESCEND) is blocked when the drone's (x, y, z) does not
change. The environment's action mask marks what the state alone rules out (walls, the
grid edge, a stationary shelf in front of a loaded drone at ground level, ...) but not
conflicts with other drones, which ``step`` resolves (``get_action_masks`` docstring). So:

- blocked, action valid under the drone's own mask: blocked by another drone
  ("drone-blocked");
- blocked, action masked: blocked by the map ("map-blocked"; only without masking).

Deadlock: a stretch of at least ``--deadlock-steps`` consecutive steps in which no drone
changes (x, y, z), nothing is delivered, and every step has at least one drone-blocked
move. Reported per episode, and whether the episode still succeeded.

Episodes: random policies on seeds seed..seed+episodes-1 (environment draws the request);
the rule policy as ``evaluate --request-boxes B --episodes E --seed S`` does.

usage: python checks/multi_drone_baselines.py ENV-OPTIONS --policy {random,random-mask,rule}
       [--episodes N] [--seed S] [--request-boxes B ...] [--output OUT.json]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rule_policy import RulePolicy, joint_action  # noqa: E402
from train import (add_environment_arguments, check_environment_arguments,  # noqa: E402
                   environment_config, make_env)

MOVE_NAMES = {"NORTH", "SOUTH", "EAST", "WEST", "FORWARD", "ASCEND", "DESCEND"}


def run_episode(env, seed, policy, rng, deadlock_steps, requested_box_id=None):
    options = {"requested_box_id": requested_box_id} if requested_box_id is not None else None
    env.reset(seed=seed, options=options)
    warehouse = env.unwrapped
    action_type = warehouse.action_type
    n_actions = len(action_type)
    get_masks = env.get_wrapper_attr("action_masks")
    rule = RulePolicy(warehouse) if policy == "rule" else None
    drone_blocked = map_blocked = steps = 0
    stretch, stretches = 0, []
    while True:
        own_masks = warehouse.get_action_masks()
        if rule is not None:
            action = joint_action(rule.act(), n_actions)
        elif policy == "random-mask":
            action = int(rng.choice(np.flatnonzero(get_masks())))
        else:
            action = int(rng.integers(env.action_space.n))
        per_drone = np.unravel_index(action, (n_actions,) * warehouse.n_agents)
        before = [(a.x, a.y, a.z) for a in warehouse.agents]
        delivered = warehouse.deliveries_completed
        _, _, terminated, truncated, info = env.step(action)
        steps += 1
        step_drone_blocked = 0
        for index, a in enumerate(per_drone):
            if action_type(int(a)).name not in MOVE_NAMES or not info["blocked_moves"][index]:
                continue
            if own_masks[index, int(a)]:
                step_drone_blocked += 1
            else:
                map_blocked += 1
        drone_blocked += step_drone_blocked
        after = [(a.x, a.y, a.z) for a in warehouse.agents]
        frozen = (after == before and step_drone_blocked > 0
                  and warehouse.deliveries_completed == delivered)
        stretch = stretch + 1 if frozen else 0
        if stretch == deadlock_steps:
            stretches.append(steps - deadlock_steps + 1)
        if terminated or truncated:
            return {"success": int(info["success"]), "deliveries": info["deliveries"],
                    "length": steps, "blocked_moves": info["episode_blocked_moves"],
                    "drone_blocked": drone_blocked, "map_blocked": map_blocked,
                    "deadlock_starts": stretches,
                    "deadlock_at_end": int(stretch >= deadlock_steps)}


def summarize(rows):
    successes = [r for r in rows if r["success"]]
    dead = [r for r in rows if r["deadlock_starts"]]
    return {
        "episodes": len(rows),
        "successes": len(successes),
        "success_rate": len(successes) / len(rows),
        "mean_deliveries": float(np.mean([r["deliveries"] for r in rows])),
        "episodes_with_delivery": sum(r["deliveries"] > 0 for r in rows),
        "delivery_rate": sum(r["deliveries"] > 0 for r in rows) / len(rows),
        "success_mean_length": (float(np.mean([r["length"] for r in successes]))
                                if successes else None),
        "blocked_moves_per_episode": float(np.mean([r["blocked_moves"] for r in rows])),
        "drone_blocked_per_episode": float(np.mean([r["drone_blocked"] for r in rows])),
        "map_blocked_per_episode": float(np.mean([r["map_blocked"] for r in rows])),
        "episodes_with_drone_blocked": sum(r["drone_blocked"] > 0 for r in rows),
        "episodes_with_deadlock": len(dead),
        "deadlock_episodes_failed": sum(not r["success"] for r in dead),
        "deadlock_lasting_to_end": sum(r["deadlock_at_end"] for r in rows),
        "failed_episodes_with_deadlock": sum(1 for r in rows
                                             if not r["success"] and r["deadlock_starts"]),
        "failed_episodes": len(rows) - len(successes),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_environment_arguments(parser)
    parser.add_argument("--policy", choices=("random", "random-mask", "rule"), required=True)
    parser.add_argument("--episodes", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--request-boxes", type=int, nargs="+")
    parser.add_argument("--deadlock-steps", type=int, default=10)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    check_environment_arguments(parser, args)
    # masking only changes which actions the random policy draws; as in random_policy.py
    # the masked run also turns off the invalid-action penalty
    config = environment_config(args, action_masking=args.policy != "random")
    env = make_env(config, observe_action_mask=False)
    rng = np.random.default_rng(args.seed)
    rows, by_box = [], {}
    try:
        for box in args.request_boxes or [None]:
            box_rows = [run_episode(env, args.seed + i, args.policy, rng, args.deadlock_steps, box)
                        for i in range(args.episodes)]
            rows += box_rows
            if box is not None:
                by_box[box] = summarize(box_rows)
    finally:
        env.close()
    summary = {"policy": args.policy, "config": config, "seed": args.seed,
               "deadlock_steps": args.deadlock_steps, **summarize(rows)}
    if by_box:
        summary["by_request_box"] = by_box
    text = json.dumps(summary, indent=2, default=str)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
