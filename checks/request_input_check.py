"""Does the request reach the policy? (no training)

For each run's best model on the 3x3 K=3 setting:
- reset with requested box 1 and 2 on the same seed: which observation entries differ, by how much;
- size of each input group (mean |x| over visited states) and first-layer weight norm per input;
- KL between the action distributions for request 1 and request 2, at the start state and along
  sampled trajectories (the other request is set on the same warehouse state, observation rebuilt).
usage: python checks/request_input_check.py RUN [RUN ...]
"""
import json, sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train import make_env
from train_reinforce import PolicyAgent, load_policy

NAMES = (["highway"] * 9 + ["goal"] * 9 + ["agent_x", "agent_y", "agent_z", "agent_dir", "agent_carry", "agent_delivered"]
         + [f"shelf{i}_{k}" for i in (1, 2) for k in ("x", "y", "requested", "carrier")]
         + ["steps", "inactive", "deliveries", "req_dx", "req_dy", "req_carrying"])


def centralized(env):
    e = env
    while not hasattr(e, "_global_observation"):
        e = e.env
    return e


def kl(p, q):
    m = p > 0
    return float((p[m] * (np.log(p[m]) - np.log(np.maximum(q[m], 1e-12)))).sum())


def probs(policy, obs, mask):
    with torch.no_grad():
        return policy.distribution(torch.as_tensor(obs), mask).probs.numpy().astype(np.float64)


def other_request_obs(env, other_box):
    w = env.unwrapped
    saved = list(w.request_queue)
    w.request_queue = [w.shelfs[other_box - 1]]
    obs = centralized(env)._global_observation()
    w.request_queue = saved
    return obs


for run in map(Path, sys.argv[1:]):
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    env = make_env(config, observe_action_mask=False)
    assert env.observation_space.shape[0] == len(NAMES), env.observation_space.shape
    policy = load_policy(run / "best_model.pt")
    masks = env.get_wrapper_attr("action_masks")
    out = {"normalize_obs": config.get("normalize_obs")}
    # 1. start states: same seed, box 1 vs box 2
    diffs, start_kl, same_start = {}, [], True
    for i in range(20):
        o1, _ = env.reset(seed=100000 + i, options={"requested_box_id": 1})
        a1 = (env.unwrapped.agents[0].x, env.unwrapped.agents[0].y)
        m1 = masks()
        o2, _ = env.reset(seed=100000 + i, options={"requested_box_id": 2})
        same_start &= a1 == (env.unwrapped.agents[0].x, env.unwrapped.agents[0].y)
        for j in np.flatnonzero(o1 != o2):
            diffs.setdefault(NAMES[j], []).append(float(abs(o1[j] - o2[j])))
        start_kl.append(kl(probs(policy, o1, m1), probs(policy, o2, masks())))
    out["same_start_positions"] = same_start
    out["differing_entries"] = {k: [len(v), round(float(np.mean(v)), 3)] for k, v in diffs.items()}
    out["start_kl_mean_max"] = [round(float(np.mean(start_kl)), 5), round(float(np.max(start_kl)), 5)]
    # 2. along sampled trajectories (requested box 1 or 2), counterfactual request
    agent = PolicyAgent(policy, "sample", masks)
    visited, kls, tv, argmax_change = [], [], [], 0
    for box in (1, 2):
        for i in range(10):
            agent.reseed(100000 + i)
            obs, _ = env.reset(seed=100000 + i, options={"requested_box_id": box})
            for t in range(500):
                w = env.unwrapped
                current = w.request_queue[0].id
                if w.agents[0].carrying_shelf is None and current in (1, 2):
                    other = other_request_obs(env, 3 - current)
                    p, q = probs(policy, obs, masks()), probs(policy, other, masks())
                    kls.append(kl(p, q)); tv.append(0.5 * float(np.abs(p - q).sum()))
                    argmax_change += int(p.argmax() != q.argmax())
                visited.append(obs)
                a, _ = agent.predict(obs)
                obs, _, term, trunc, _ = env.step(a)
                if term or trunc:
                    break
    visited = np.array(visited)
    out["unloaded_states_compared"] = len(kls)
    out["kl_mean_median_max"] = [round(float(np.mean(kls)), 5), round(float(np.median(kls)), 5), round(float(np.max(kls)), 4)]
    out["total_variation_mean"] = round(float(np.mean(tv)), 4)
    out["argmax_changes"] = argmax_change
    w1 = policy.layers[0].weight.detach().numpy()
    col = np.linalg.norm(w1, axis=0)
    mag = np.abs(visited).mean(axis=0)
    groups = {}
    for j, name in enumerate(NAMES):
        g = name.split("_")[0] if name.startswith(("highway", "goal")) else name
        groups.setdefault(g, []).append((mag[j], col[j]))
    out["input_mean_abs__weight_norm__product"] = {
        g: [round(float(np.mean([m for m, _ in v])), 3), round(float(np.mean([c for _, c in v])), 3),
            round(float(np.mean([m * c for m, c in v])), 3)] for g, v in groups.items()}
    env.close()
    print(run.name, json.dumps(out))
