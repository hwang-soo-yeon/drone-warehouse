"""Evaluate a rule-based reference policy on the drone warehouse.

Each drone repeats three phases, chosen from what it carries:

- nothing: go to the nearest requested shelf that no drone carries and pick it
  up (TOGGLE_LOAD at ground level);
- a requested shelf: go to the nearest goal cell; the delivery happens on
  arrival;
- a delivered (no longer requested) shelf: go to the nearest empty storage
  cell (not a highway, no stationary shelf) and put the shelf down there,
  since a drone must be empty to pick up the next request.

"Nearest" and every move follow the fewest-actions search used by the shaping
wrapper (``training_wrappers.action_distances``): forward moves, quarter
turns and layer changes, with the loaded-drone restriction on shelf cells.
Of the actions that lower the distance by one, the cheapest is taken.

With several drones, decisions are made in drone order. A target (shelf, goal
or storage cell) taken by a lower-numbered drone is not chosen again; a drone
with no free shelf to fetch waits. A move into the cell that a lower-numbered
drone occupies next, or a swap with it, is replaced by NOOP: the
lower-numbered drone has priority and the other waits.

Evaluation uses the same environment and episode statistics as train.py,
without shaping or observation changes, so ``reward`` is the environment's
own reward.
"""

import argparse
import csv
import json
import platform
from pathlib import Path

import numpy as np

from rware.warehouse import _ACTION_COSTS, Action
from train import make_env
from training_wrappers import (_STEP, _TURN_LEFT, _TURN_RIGHT, action_distances,
                               stationary_shelf_cells)

MOVING = (Action.FORWARD, Action.ASCEND, Action.DESCEND)


def successors(shelf_cells, loaded, state):
    """(action, next state) pairs for the transitions of ``action_distances``."""
    rows, cols = shelf_cells.shape
    x, y, z, d = state
    result = [(Action.LEFT, (x, y, z, _TURN_LEFT[d])),
              (Action.RIGHT, (x, y, z, _TURN_RIGHT[d]))]
    dx, dy = _STEP[d]
    nx, ny = x + dx, y + dy
    if (0 <= nx < cols and 0 <= ny < rows
            and not (loaded and z == 0 and shelf_cells[ny, nx])):
        result.append((Action.FORWARD, (nx, ny, z, d)))
    if not shelf_cells[y, x]:
        result.append((Action.ASCEND if z == 0 else Action.DESCEND, (x, y, 1 - z, d)))
    return result


def first_action(shelf_cells, loaded, state, target):
    """Cheapest first action of a fewest-actions path to ``target`` (x, y at ground level)."""
    distance = action_distances(shelf_cells, loaded, state, {target})
    if distance is None:
        return Action.NOOP, None
    if distance == 0:
        return Action.NOOP, distance
    best = None
    for action, nxt in successors(shelf_cells, loaded, state):
        if action_distances(shelf_cells, loaded, nxt, {target}) == distance - 1:
            if best is None or _ACTION_COSTS[action] < _ACTION_COSTS[best]:
                best = action
    return best, distance


class RulePolicy:
    """Nearest-target, shortest-path policy for all drones of one warehouse."""

    def __init__(self, warehouse):
        self.warehouse = warehouse

    def _targets(self, agent, shelf_cells, claimed):
        """(phase, candidate cells) for one drone."""
        warehouse = self.warehouse
        shelf = agent.carrying_shelf
        if shelf is None:
            carried = {a.carrying_shelf for a in warehouse.agents if a.carrying_shelf}
            cells = [(s.x, s.y) for s in warehouse.request_queue if s not in carried]
            return "pickup", [c for c in cells if c not in claimed]
        if shelf in warehouse.request_queue:
            cells = list(warehouse.goals)
            phase = "deliver"
        else:
            rows, cols = warehouse.grid_size
            cells = [(x, y) for y in range(rows) for x in range(cols)
                     if warehouse.highways[y, x] == 0 and not shelf_cells[y, x]]
            phase = "drop"
        free = [c for c in cells if c not in claimed]
        return phase, free or cells

    def act(self):
        """Per-drone actions for the current state, in drone order."""
        warehouse = self.warehouse
        shelf_cells = stationary_shelf_cells(warehouse)
        agents = sorted(warehouse.agents, key=lambda a: a.id)
        claimed, actions, planned = set(), [], []
        for agent in agents:
            loaded = agent.carrying_shelf is not None
            state = (agent.x, agent.y, agent.z, agent.dir.value)
            phase, cells = self._targets(agent, shelf_cells, claimed)
            options = []
            for cell in sorted(cells):
                distance = action_distances(shelf_cells, loaded, state, {cell})
                if distance is not None:
                    options.append((distance, cell))
            action = Action.NOOP
            if options:
                _, target = min(options)
                claimed.add(target)
                if (agent.x, agent.y, agent.z) == (*target, 0):
                    if phase in ("pickup", "drop"):
                        action = Action.TOGGLE_LOAD
                else:
                    action, _ = first_action(shelf_cells, loaded, state, target)
            current = (agent.x, agent.y, agent.z)
            following = current
            if action in MOVING:
                nxt = dict(successors(shelf_cells, loaded, state))[action]
                following = nxt[:3]
                swap = any(other == following and nxt_other == current
                           for other, nxt_other in planned)
                if swap or any(nxt_other == following for _, nxt_other in planned):
                    action, following = Action.NOOP, current
            planned.append((current, following))
            actions.append(action)
        return tuple(a.value for a in actions)


def joint_action(actions, action_count=len(Action)):
    """Row-major joint index used by CentralizedWarehouse."""
    index = 0
    for action in actions:
        index = index * action_count + action
    return index


def run_episode(env, seed):
    """Run one episode with the rule policy; return the same totals as train.run_episode
    plus the step of every delivery."""
    env.reset(seed=seed)
    warehouse = env.unwrapped
    policy = RulePolicy(warehouse)
    steps, delivered, delivery_steps = 0, 0, []
    while True:
        _, _, terminated, truncated, info = env.step(joint_action(policy.act()))
        steps += 1
        if warehouse.deliveries_completed > delivered:
            delivery_steps += [steps] * (warehouse.deliveries_completed - delivered)
            delivered = warehouse.deliveries_completed
        if terminated or truncated:
            return {
                "reward": info["episode_unshaped_reward"],
                "length": steps,
                "deliveries": info["deliveries"],
                "blocked_moves": info["episode_blocked_moves"],
                "success": info["success"],
                "requested_pickup": info["episode_requested_pickup"],
                "delivery_steps": delivery_steps,
            }


def summarize(results):
    """Totals over episodes; steps per delivery count from the episode start or the
    previous delivery."""
    first = [r["delivery_steps"][0] for r in results if r["delivery_steps"]]
    intervals = [b - a for r in results
                 for a, b in zip([0] + r["delivery_steps"], r["delivery_steps"])]
    return {
        "episodes": len(results),
        "deliveries": sum(r["deliveries"] for r in results),
        "successes": sum(bool(r["success"]) for r in results),
        "mean_deliveries": float(np.mean([r["deliveries"] for r in results])),
        "mean_steps_to_first_delivery": float(np.mean(first)) if first else None,
        "mean_steps_per_delivery": float(np.mean(intervals)) if intervals else None,
        "mean_reward": float(np.mean([r["reward"] for r in results])),
        "std_reward": float(np.std([r["reward"] for r in results])),
        "mean_length": float(np.mean([r["length"] for r in results])),
        "mean_blocked_moves": float(np.mean([r["blocked_moves"] for r in results])),
    }


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--drones", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--target-deliveries", type=positive_int, default=3, help="K")
    parser.add_argument("--max-steps", type=positive_int, default=500, help="N")
    parser.add_argument("--episodes", type=positive_int, default=20)
    parser.add_argument("--seed", type=int, default=10_042, help="seed of the first episode")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="write config.json and episodes.csv here")
    return parser.parse_args()


def main():
    args = parse_args()
    config = {
        "env_id": f"rware-tiny-{args.drones}ag-v2",
        "request_queue_size": 2,
        "target_deliveries": args.target_deliveries,
        "max_steps": args.max_steps,
        "cost_scale": 1.0,
        "normalize_obs": False,
        "shaping_scale": 0.0,
        "episodes": args.episodes,
        "eval_seed": args.seed,
        "reward_type": "INDIVIDUAL (summed for the team)",
        "policy": "rule-based: nearest requested shelf, nearest goal, nearest empty storage "
                  "cell, fewest-actions paths; lower-numbered drone has priority",
        "python_version": platform.python_version(),
    }
    env = make_env(config)
    try:
        results = [run_episode(env, args.seed + i) for i in range(args.episodes)]
    finally:
        env.close()
    for i, result in enumerate(results):
        print(f"seed {args.seed + i}: {result}")
    summary = summarize(results)
    print(json.dumps(summary, indent=2))
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n",
                                                     encoding="utf-8")
        with open(args.output_dir / "episodes.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(("seed", "reward", "length", "deliveries", "blocked_moves",
                             "success", "delivery_steps"))
            for i, r in enumerate(results):
                writer.writerow((args.seed + i, r["reward"], r["length"], r["deliveries"],
                                 r["blocked_moves"], r["success"],
                                 " ".join(map(str, r["delivery_steps"]))))
        (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n",
                                                      encoding="utf-8")


if __name__ == "__main__":
    main()
