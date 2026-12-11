"""Greedy and sampled evaluation of a REINFORCE run's best and final model, per requested box.

For each model and mode: successes per first requested box, mean deliveries, mean length of
successes, distinct (drone positions and carried boxes, request) states per episode (few means
a loop), and how often the first box picked up is the requested one. Sampling reseeds the
policy's generator with the episode seed, as ``train_reinforce.py evaluate`` does.
Also the training curve per tenth of the episodes (K = 3 success, entropy, length).

usage: python checks/greedy_sample_eval.py RUN [RUN ...] [--request-boxes 1 2 3 4 5]
       [--episodes 20] [--seed 100000]
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train import make_env  # noqa: E402
from train_reinforce import PolicyAgent, load_policy  # noqa: E402


def episode(agent, env, seed, box):
    agent.reseed(seed)
    obs, _ = env.reset(seed=seed, options={"requested_box_id": box})
    w = env.unwrapped
    seen, first_pickup, steps = set(), None, 0
    while True:
        requested = w.request_queue[0].id
        before = [d.carrying_shelf for d in w.agents]
        obs, _, terminated, truncated, info = env.step(agent.predict(obs)[0])
        steps += 1
        for held, d in zip(before, w.agents):
            if first_pickup is None and held is None and d.carrying_shelf is not None:
                first_pickup = d.carrying_shelf.id == requested
        seen.add((tuple((d.x, d.y, d.z, d.carrying_shelf.id if d.carrying_shelf else 0)
                        for d in w.agents), w.request_queue[0].id))
        if terminated or truncated:
            return {"success": int(info["success"]), "deliveries": info["deliveries"],
                    "length": steps, "distinct": len(seen), "first_pickup": first_pickup}


def training_curve(run):
    rows = list(csv.DictReader((run / "episodes.csv").open(encoding="utf-8")))
    parts = np.array_split(np.arange(len(rows)), 10)
    mean = lambda key: [round(float(np.mean([float(rows[i][key]) for i in p])), 2) for p in parts]
    return {"episodes": len(rows), "success_per_tenth": mean("success"),
            "entropy_per_tenth": mean("entropy"), "length_per_tenth": mean("length")}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--request-boxes", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=100000)
    args = parser.parse_args()
    for run in args.runs:
        config = json.loads((run / "config.json").read_text(encoding="utf-8"))
        env = make_env(config, observe_action_mask=False)
        print(json.dumps({"run": run.name, **training_curve(run)}), flush=True)
        try:
            for model in ("best", "final"):
                policy = load_policy(run / f"{model}_model.pt")
                for mode in ("greedy", "sample"):
                    agent = PolicyAgent(policy, mode, env.get_wrapper_attr("action_masks"))
                    rows = {box: [episode(agent, env, args.seed + i, box) for i in range(args.episodes)]
                            for box in args.request_boxes}
                    flat = [r for v in rows.values() for r in v]
                    ok = [r["length"] for r in flat if r["success"]]
                    picks = [r["first_pickup"] for r in flat if r["first_pickup"] is not None]
                    print(json.dumps({
                        "run": run.name, "model": model, "mode": mode,
                        "successes_per_box": {b: sum(r["success"] for r in v) for b, v in rows.items()},
                        "successes": len(ok), "episodes": len(flat),
                        "mean_deliveries": round(float(np.mean([r["deliveries"] for r in flat])), 2),
                        "success_mean_length": round(float(np.mean(ok)), 1) if ok else None,
                        "distinct_states_per_episode": round(float(np.mean([r["distinct"] for r in flat])), 1),
                        "first_pickup_requested": f"{sum(picks)}/{len(picks)}"}), flush=True)
        finally:
            env.close()


if __name__ == "__main__":
    main()
