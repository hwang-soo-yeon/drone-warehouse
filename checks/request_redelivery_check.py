"""Does a result use the re-delivery of a held box? (no training)

Counts, per policy, the deliveries for which the environment's fallback drew the next request
(rware/warehouse.py, Warehouse.step: after a delivery the candidates are the requestable boxes
minus the queue minus every carried box; if none is left, carried boxes are let back in), how
often the new request is a box a drone holds, and re-deliveries: a box delivered again without
being put down since its previous delivery.

Episodes: each of ``--request-boxes`` (default 1 2) requested first, EPISODES each, on seeds
seed..seed+EPISODES-1, as ``evaluate --request-boxes``. Models act greedily; random policies
draw from one generator seeded with 0 (uniform over all joint actions, or over the masked ones);
``rule`` is the rule-based policy of rule_policy.py.
``--pool`` keeps the run's request pool (``keep``), removes it (``none``) or sets one (``1,2``).

usage: python checks/request_redelivery_check.py RUN [RUN ...]
       [--policy best|final|random|random-mask|rule] [--pool keep|none|B,B,...]
       [--request-boxes 1 2] [--episodes 20] [--seed 100000]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rule_policy import RulePolicy, joint_action  # noqa: E402
from train import DQN, MaskedDQN, make_env  # noqa: E402
from train_reinforce import PolicyAgent, load_policy  # noqa: E402


def load_agent(run, config, policy):
    """Environment and greedy action function for a REINFORCE (.pt) or DQN (.zip) model."""
    if (run / f"{policy}_model.pt").exists():
        env = make_env(config, observe_action_mask=False)
        agent = PolicyAgent(load_policy(run / f"{policy}_model.pt"), "greedy",
                            env.get_wrapper_attr("action_masks"))
    else:
        env = make_env(config)
        algo = MaskedDQN if config.get("action_masking") else DQN
        agent = algo.load(run / f"{policy}_model.zip")
    return env, agent


def count(run, policy, pool, episodes, seed, boxes=(1, 2)):
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    if pool != "keep":
        config["request_pool"] = None if pool == "none" else [int(b) for b in pool.split(",")]
    if policy in ("random", "random-mask", "rule"):
        env, agent = make_env(config, observe_action_mask=False), None
        masks = env.get_wrapper_attr("action_masks")
        rng = np.random.default_rng(0)
    else:
        env, agent = load_agent(run, config, policy)
    w = env.unwrapped
    rule = None
    out = dict.fromkeys(("successes", "deliveries", "fallback", "new_request_held",
                         "re_deliveries", "episodes_with_re_delivery"), 0)
    try:
        for box in boxes:
            for i in range(episodes):
                if isinstance(agent, PolicyAgent):
                    agent.reseed(seed + i)
                obs, _ = env.reset(seed=seed + i, options={"requested_box_id": box})
                if policy == "rule":
                    rule = RulePolicy(w)
                unbroken, re_delivered = set(), False
                while True:
                    queue = {s.id for s in w.request_queue}
                    delivered = w.deliveries_completed
                    if agent is not None:
                        action = agent.predict(obs, deterministic=True)[0]
                    elif rule is not None:
                        action = joint_action(rule.act(), len(w.action_type))
                    elif policy == "random-mask":
                        action = int(rng.choice(np.flatnonzero(masks())))
                    else:
                        action = int(rng.integers(env.action_space.n))
                    obs, _, terminated, truncated, info = env.step(action)
                    held = {d.carrying_shelf.id for d in w.agents if d.carrying_shelf}
                    unbroken &= held  # put down: no longer counts as never put down
                    if w.deliveries_completed > delivered:
                        out["deliveries"] += w.deliveries_completed - delivered
                        delivered_ids = queue - {s.id for s in w.request_queue}
                        out["re_deliveries"] += len(delivered_ids & unbroken)
                        re_delivered |= bool(delivered_ids & unbroken)
                        unbroken |= delivered_ids & held
                        requestable = {s.id for s in w._requestable_shelves}
                        out["fallback"] += not (requestable - queue - held)
                        out["new_request_held"] += len(({s.id for s in w.request_queue} - queue) & held)
                    if terminated or truncated:
                        break
                out["successes"] += int(info["success"])
                out["episodes_with_re_delivery"] += re_delivered
    finally:
        env.close()
    return {"run": run.name, "policy": policy, "pool": config.get("request_pool"),
            "drones": len(w.agents), "request_boxes": list(boxes),
            "episodes": len(boxes) * episodes, **out}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--policy", choices=("best", "final", "random", "random-mask", "rule"),
                        default="best")
    parser.add_argument("--request-boxes", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--pool", default="keep")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=100000)
    args = parser.parse_args()
    for run in args.runs:
        print(json.dumps(count(run, args.policy, args.pool, args.episodes, args.seed,
                               args.request_boxes)), flush=True)


if __name__ == "__main__":
    main()
