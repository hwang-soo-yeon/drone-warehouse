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
turns and layer changes with rotation actions, or the four compass moves and
layer changes with compass actions, with the loaded-drone restriction on
shelf cells. Of the actions that lower the distance by one, the cheapest
under the environment's cost mode is taken.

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

from rware.warehouse import _ACTION_COSTS, Action, CompassAction
from train import (add_environment_arguments, check_environment_arguments,
                   environment_config, make_env)
from training_wrappers import (_STEP, _TURN_LEFT, _TURN_RIGHT, COMPASS_MOVES, action_distances,
                               is_compass, stationary_shelf_cells)

MOVING = (Action.FORWARD, Action.ASCEND, Action.DESCEND,
          *COMPASS_MOVES, CompassAction.ASCEND, CompassAction.DESCEND)
# Direction values in the environment: UP 0, DOWN 1, LEFT 2, RIGHT 3.
_COMPASS_STEPS = {CompassAction.NORTH: _STEP[0], CompassAction.SOUTH: _STEP[1],
                  CompassAction.WEST: _STEP[2], CompassAction.EAST: _STEP[3]}


def successors(shelf_cells, loaded, state, compass=False, layer_changes=True):
    """(action, next state) pairs for the transitions of ``action_distances``."""
    rows, cols = shelf_cells.shape
    x, y, z, d = state
    if compass:
        actions, d = CompassAction, 0
        moves = list(_COMPASS_STEPS.items())
        result = []
    else:
        actions = Action
        moves = [(Action.FORWARD, _STEP[d])]
        result = [(Action.LEFT, (x, y, z, _TURN_LEFT[d])),
                  (Action.RIGHT, (x, y, z, _TURN_RIGHT[d]))]
    for action, (dx, dy) in moves:
        nx, ny = x + dx, y + dy
        if (0 <= nx < cols and 0 <= ny < rows
                and not (loaded and z == 0 and shelf_cells[ny, nx])):
            result.append((action, (nx, ny, z, d)))
    if layer_changes and not shelf_cells[y, x]:
        result.append((actions.ASCEND if z == 0 else actions.DESCEND, (x, y, 1 - z, d)))
    return result


def first_action(shelf_cells, loaded, state, target, compass=False, costs=_ACTION_COSTS,
                 layer_changes=True):
    """Cheapest first action of a fewest-actions path to ``target`` (x, y at ground level).

    ``costs`` maps rotation actions to their cost; a compass move costs as FORWARD.
    """
    noop = CompassAction.NOOP if compass else Action.NOOP
    distance = action_distances(shelf_cells, loaded, state, {target}, compass, layer_changes)
    if distance is None:
        return noop, None
    if distance == 0:
        return noop, distance

    def cost(action):
        return costs[Action.FORWARD if action in COMPASS_MOVES else Action[action.name]]

    best = None
    for action, nxt in successors(shelf_cells, loaded, state, compass, layer_changes):
        if action_distances(shelf_cells, loaded, nxt, {target}, compass,
                            layer_changes) == distance - 1:
            if best is None or cost(action) < cost(best):
                best = action
    return best, distance


class RulePolicy:
    """Nearest-target, shortest-path policy for all drones of one warehouse."""

    def __init__(self, warehouse, ground_only=False):
        """``ground_only`` plans without ASCEND/DESCEND; a drone that cannot reach its
        target on the ground waits (NOOP)."""
        self.warehouse = warehouse
        self.layer_changes = not ground_only
        self.compass = is_compass(warehouse)
        self.actions = warehouse.action_type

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
            state = (agent.x, agent.y, agent.z, 0 if self.compass else agent.dir.value)
            phase, cells = self._targets(agent, shelf_cells, claimed)
            options = []
            for cell in sorted(cells):
                distance = action_distances(shelf_cells, loaded, state, {cell}, self.compass,
                                            self.layer_changes)
                if distance is not None:
                    options.append((distance, cell))
            action = self.actions.NOOP
            if options:
                _, target = min(options)
                claimed.add(target)
                if (agent.x, agent.y, agent.z) == (*target, 0):
                    if phase in ("pickup", "drop"):
                        action = self.actions.TOGGLE_LOAD
                else:
                    action, _ = first_action(shelf_cells, loaded, state, target, self.compass,
                                             warehouse._action_costs, self.layer_changes)
            current = (agent.x, agent.y, agent.z)
            following = current
            if action in MOVING:
                nxt = dict(successors(shelf_cells, loaded, state, self.compass,
                                      self.layer_changes))[action]
                following = nxt[:3]
                swap = any(other == following and nxt_other == current
                           for other, nxt_other in planned)
                if swap or any(nxt_other == following for _, nxt_other in planned):
                    action, following = self.actions.NOOP, current
            planned.append((current, following))
            actions.append(action)
        return tuple(a.value for a in actions)


def joint_action(actions, action_count=len(Action)):
    """Row-major joint index used by CentralizedWarehouse."""
    index = 0
    for action in actions:
        index = index * action_count + action
    return index


def run_episode(env, seed, check_mask=False, requested_box_id=None, ground_only=False):
    """Run one episode with the rule policy; return the same totals as train.run_episode
    plus the step of every delivery. With ``check_mask`` every joint action must be
    valid under ``action_masks()``; ``requested_box_id`` sets the first request, as
    ``train.py evaluate --request-boxes`` does; ``ground_only`` plans without layer
    changes."""
    options = {"requested_box_id": requested_box_id} if requested_box_id is not None else None
    env.reset(seed=seed, options=options)
    warehouse = env.unwrapped
    policy = RulePolicy(warehouse, ground_only)
    get_masks = env.get_wrapper_attr("action_masks")
    steps, delivered, delivery_steps = 0, 0, []
    while True:
        action = joint_action(policy.act(), len(warehouse.action_type))
        if check_mask and not get_masks()[action]:
            raise RuntimeError(f"rule policy chose a masked action at step {steps + 1}")
        _, _, terminated, truncated, info = env.step(action)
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
                "requests": info["episode_requests"],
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


def request_counts(results, key="shelf"):
    """{shelf ID (or row with key="row"): {"requested": n, "delivered": m}} over all
    requests of the episodes; the row is the shelf's row when it was requested."""
    counts = {}
    for result in results:
        for request in result["requests"]:
            entry = counts.setdefault(request[key], {"requested": 0, "delivered": 0})
            entry["requested"] += 1
            entry["delivered"] += request["delivered"]
    return {value: counts[value] for value in sorted(counts)}


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_environment_arguments(parser)
    parser.add_argument("--action-masking", action="store_true",
                        help="run the environment as masked training runs do (no extra "
                             "invalid-action penalty) and check that every action is valid")
    parser.add_argument("--episodes", type=positive_int, default=20)
    parser.add_argument("--ground-only", action="store_true",
                        help="plan without ASCEND/DESCEND; drones wait when a target cannot "
                             "be reached on the ground")
    parser.add_argument("--request-boxes", type=positive_int, nargs="+",
                        help="run the episodes once per box ID as the initial request "
                             "(requires random starts and one active request)")
    parser.add_argument("--seed", type=int, default=10_042, help="seed of the first episode")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="write config.json and episodes.csv here")
    args = parser.parse_args()
    check_environment_arguments(parser, args)
    if args.request_boxes and (args.start_mode != "random"
                               or environment_config(args, False)["request_queue_size"] != 1):
        parser.error("--request-boxes requires random starts and one active request")
    return args


def main():
    args = parse_args()
    config = {
        **environment_config(args, args.action_masking),
        "episodes": args.episodes,
        "eval_seed": args.seed,
        "reward_type": "INDIVIDUAL (summed for the team)",
        "policy": "rule-based: nearest requested shelf, nearest goal, nearest empty storage "
                  "cell, fewest-actions paths; lower-numbered drone has priority"
                  + ("; ground only (no ASCEND/DESCEND)" if args.ground_only else ""),
        "ground_only": args.ground_only,
        "python_version": platform.python_version(),
    }
    if args.request_boxes:
        config["request_boxes"] = args.request_boxes
    boxes = args.request_boxes or [None]
    env = make_env(config)
    try:
        runs = [(box, args.seed + i, run_episode(env, args.seed + i, args.action_masking, box,
                                                 args.ground_only))
                for box in boxes for i in range(args.episodes)]
    finally:
        env.close()
    for box, seed, result in runs:
        label = f"seed {seed}" if box is None else f"seed {seed}, initial request box {box}"
        print(f"{label}: {result}")
    results = [result for _, _, result in runs]
    summary = summarize(results)
    summary["requests_by_shelf"] = request_counts(results)
    summary["requests_by_row"] = request_counts(results, "row")
    if args.request_boxes:
        summary["by_request_box"] = {box: summarize([r for b, _, r in runs if b == box])
                                     for box in args.request_boxes}
    print(json.dumps(summary, indent=2))
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n",
                                                     encoding="utf-8")
        with open(args.output_dir / "episodes.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            box_column = ("request_box",) if args.request_boxes else ()
            writer.writerow(("seed", *box_column, "reward", "length", "deliveries",
                             "blocked_moves", "success", "delivery_steps"))
            for box, seed, r in runs:
                writer.writerow((seed, *((box,) if args.request_boxes else ()), r["reward"],
                                 r["length"], r["deliveries"], r["blocked_moves"], r["success"],
                                 " ".join(map(str, r["delivery_steps"]))))
        (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n",
                                                      encoding="utf-8")


if __name__ == "__main__":
    main()
