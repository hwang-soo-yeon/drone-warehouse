"""Greedy and sampled evaluation of a REINFORCE run's best and final model, per requested box.

For each model and mode: successes per first requested box, mean deliveries, mean length of
successes, distinct (drone positions and carried boxes, request) states per episode (few means
a loop), and how often the first box picked up is the requested one. Sampling reseeds the
policy's generator with the episode seed, as ``train_reinforce.py evaluate`` does.
Also the training curve per tenth of the episodes (K = 3 success, entropy, length).

``--free-request``: the environment draws every request, including the first (no
``requested_box_id``); episodes on seeds seed..seed+EPISODES-1, e.g. ``--episodes 100`` for
100000-100099. Reports success rate, mean deliveries per episode, mean steps of successful
episodes and re-deliveries (a box delivered again without being put down since its previous
delivery), for the models and for ``--references random-mask rule`` on the same seeds (the
masked random policy draws from a generator seeded with the episode seed).

usage: python checks/greedy_sample_eval.py RUN [RUN ...] [--request-boxes 1 2 3 4 5]
       [--episodes 20] [--seed 100000]
       python checks/greedy_sample_eval.py RUN [RUN ...] --free-request --episodes 100
       [--seed 100000] [--references random-mask rule] [--models best final ...]
       (a RUN folder holding only config.json gives the references alone)
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rule_policy import RulePolicy, joint_action  # noqa: E402
from train import make_env  # noqa: E402
from train_reinforce import PolicyAgent, load_policy  # noqa: E402


def episode(agent, env, seed, box):
    """One episode; ``agent`` is a PolicyAgent, "random-mask" or "rule"; box None = free request."""
    options = None if box is None else {"requested_box_id": box}
    obs, _ = env.reset(seed=seed, options=options)
    w = env.unwrapped
    if agent == "rule":
        rule = RulePolicy(w)
        act = lambda _: joint_action(rule.act(), len(w.action_type))
    elif agent == "random-mask":
        rng, masks = np.random.default_rng(seed), env.get_wrapper_attr("action_masks")
        act = lambda _: int(rng.choice(np.flatnonzero(masks())))
    else:
        agent.reseed(seed)
        act = lambda o: agent.predict(o)[0]
    seen, first_pickup, steps = set(), None, 0
    unbroken, re_deliveries = set(), 0
    while True:
        requested = w.request_queue[0].id
        queue = {s.id for s in w.request_queue}
        delivered = w.deliveries_completed
        before = [d.carrying_shelf for d in w.agents]
        obs, _, terminated, truncated, info = env.step(act(obs))
        steps += 1
        held = {d.carrying_shelf.id for d in w.agents if d.carrying_shelf}
        unbroken &= held  # put down: no longer "never put down"
        if w.deliveries_completed > delivered:
            ids = queue - {s.id for s in w.request_queue}
            re_deliveries += len(ids & unbroken)
            unbroken |= ids & held
        for held, d in zip(before, w.agents):
            if first_pickup is None and held is None and d.carrying_shelf is not None:
                first_pickup = d.carrying_shelf.id == requested
        seen.add((tuple((d.x, d.y, d.z, d.carrying_shelf.id if d.carrying_shelf else 0)
                        for d in w.agents), w.request_queue[0].id))
        if terminated or truncated:
            return {"success": int(info["success"]), "deliveries": info["deliveries"],
                    "length": steps, "distinct": len(seen), "first_pickup": first_pickup,
                    "re_deliveries": re_deliveries}


def training_curve(run):
    rows = list(csv.DictReader((run / "episodes.csv").open(encoding="utf-8")))
    parts = np.array_split(np.arange(len(rows)), 10)
    mean = lambda key: [round(float(np.mean([float(rows[i][key]) for i in p])), 2) for p in parts]
    return {"episodes": len(rows), "success_per_tenth": mean("success"),
            "entropy_per_tenth": mean("entropy"), "length_per_tenth": mean("length")}


def free_summary(rows):
    ok = [r["length"] for r in rows if r["success"]]
    return {"episodes": len(rows), "successes": len(ok),
            "success_rate": round(len(ok) / len(rows), 3),
            "mean_deliveries": round(float(np.mean([r["deliveries"] for r in rows])), 2),
            "success_mean_length": round(float(np.mean(ok)), 1) if ok else None,
            "re_deliveries": sum(r["re_deliveries"] for r in rows)}


def free_request(run, env, args):
    seeds = range(args.seed, args.seed + args.episodes)
    for model in args.models:
        path = run / f"{model}.pt" if (run / f"{model}.pt").exists() else run / f"{model}_model.pt"
        if not path.exists():  # a config-only folder: references only
            continue
        policy = load_policy(path)
        for mode in ("greedy", "sample"):
            agent = PolicyAgent(policy, mode, env.get_wrapper_attr("action_masks"))
            rows = [episode(agent, env, s, None) for s in seeds]
            print(json.dumps({"run": run.name, "model": model, "mode": mode, "first_request": "free",
                              "seeds": f"{args.seed}-{args.seed + args.episodes - 1}",
                              **free_summary(rows)}), flush=True)
    for reference in args.references:
        rows = [episode(reference, env, s, None) for s in seeds]
        print(json.dumps({"run": run.name, "model": reference, "mode": None, "first_request": "free",
                          "seeds": f"{args.seed}-{args.seed + args.episodes - 1}",
                          **free_summary(rows)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--request-boxes", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=100000)
    parser.add_argument("--models", nargs="+", default=["best", "final"],
                        help="with --free-request: models to evaluate, NAME_model.pt or NAME.pt, e.g. "
                             "best_model_1000000 final_model_1000000 for --snapshot-steps "
                             "snapshots (default: best final)")
    parser.add_argument("--free-request", action="store_true",
                        help="do not fix the first request; episodes on seeds seed..seed+episodes-1")
    parser.add_argument("--references", nargs="*", choices=("random-mask", "rule"), default=[],
                        help="with --free-request: also these policies on the same seeds")
    args = parser.parse_args()
    for run in args.runs:
        config = json.loads((run / "config.json").read_text(encoding="utf-8"))
        env = make_env(config, observe_action_mask=False)
        try:
            if args.free_request:
                free_request(run, env, args)
                continue
            print(json.dumps({"run": run.name, **training_curve(run)}), flush=True)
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
                        "first_pickup_requested": f"{sum(picks)}/{len(picks)}",
                        "re_deliveries": sum(r["re_deliveries"] for r in flat)}), flush=True)
        finally:
            env.close()


if __name__ == "__main__":
    main()
