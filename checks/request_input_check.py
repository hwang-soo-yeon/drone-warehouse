"""Does the request reach the policy? (no training)

For each run's best model, on its own environment setting (any layout, any number of drones):
- reset with requested box 1 and 2 on the same seed: which observation entries differ, by how much;
- size of each input (mean |x| over visited states, after the run's observation scaling), the
  largest |x| seen, and the first-layer weight norm per input;
- KL between the action distributions for request 1 and request 2, at the start state and along
  sampled trajectories (the other request is set on the same warehouse state and the observation
  rebuilt and scaled as the policy sees it), for the joint action and for each drone's marginal.
States compared along trajectories: the request is box 1 or 2 and no drone carries box 1 or 2.
usage: python checks/request_input_check.py RUN [RUN ...]
"""
import json, sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train import make_env
from train_reinforce import PolicyAgent, load_policy
from training_wrappers import NormalizeObservation


def wrappers(env):
    e, chain = env, []
    while hasattr(e, "env"):
        chain.append(e)
        e = e.env
    return chain


def centralized(env):
    return next(e for e in wrappers(env) if hasattr(e, "_global_observation"))


def scaled_observation(env):
    """The current observation as the policy sees it (raw, or divided by the bounds)."""
    obs = centralized(env)._global_observation()
    for e in reversed(wrappers(env)):
        if isinstance(e, NormalizeObservation):
            obs = e.observation(obs)
    return obs


def input_names(env):
    c, w = centralized(env), env.unwrapped
    rows, cols = w.grid_size
    names = []
    if c.include_layout:
        names += ["highway"] * (rows * cols) + ["goal"] * (rows * cols)
    for d in range(1, w.n_agents + 1):
        names += [f"d{d}_{k}" for k in ("x", "y", "z", "dir", "carry", "delivered")]
    for s in range(1, c._shelf_count + 1):
        names += [f"shelf{s}_{k}" for k in ("x", "y", "requested", "carrier")]
    names += ["steps", "inactive", "deliveries"]
    if c.include_request_features:
        for d in range(1, w.n_agents + 1):
            names += [f"d{d}_req_dx", f"d{d}_req_dy", f"d{d}_req_carrying"]
    if c.include_task_target_features:
        for d in range(1, w.n_agents + 1):
            names += [f"d{d}_task_{k}" for k in ("dx", "dy", "pickup", "deliver", "putaway")]
    return names


def kl(p, q):
    m = p > 0
    return float((p[m] * (np.log(p[m]) - np.log(np.maximum(q[m], 1e-12)))).sum())


def probs(policy, obs, mask):
    with torch.no_grad():
        return policy.distribution(torch.as_tensor(obs), mask).probs.numpy().astype(np.float64)


def marginals(p, counts):
    """Per-drone action distributions from a joint (row-major) distribution."""
    joint = p.reshape(counts)
    return [joint.sum(axis=tuple(j for j in range(len(counts)) if j != i)) for i in range(len(counts))]


def other_request_obs(env, other_box):
    w = env.unwrapped
    saved = list(w.request_queue)
    w.request_queue = [w.shelfs[other_box - 1]]
    obs = scaled_observation(env)
    w.request_queue = saved
    return obs


def rounded(values, digits=5):
    return [round(float(np.mean(values)), digits), round(float(np.median(values)), digits),
            round(float(np.max(values)), digits)]


def check(run):
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    env = make_env(config, observe_action_mask=False)
    names = input_names(env)
    assert env.observation_space.shape[0] == len(names), (env.observation_space.shape, len(names))
    policy = load_policy(run / "best_model.pt")
    masks = env.get_wrapper_attr("action_masks")
    counts = centralized(env)._action_counts
    drones = len(counts)
    out = {"normalize_obs": config.get("normalize_obs"), "drones": drones}
    # 1. start states: same seed, box 1 vs box 2
    diffs, start_kl, start_drone_kl, same_start = {}, [], [[] for _ in counts], True
    for i in range(20):
        o1, _ = env.reset(seed=100000 + i, options={"requested_box_id": 1})
        start = [(a.x, a.y, a.z) for a in env.unwrapped.agents]
        assert np.allclose(o1, scaled_observation(env)), "rebuilt observation differs"
        p1 = probs(policy, o1, masks())
        o2, _ = env.reset(seed=100000 + i, options={"requested_box_id": 2})
        same_start &= start == [(a.x, a.y, a.z) for a in env.unwrapped.agents]
        p2 = probs(policy, o2, masks())
        for j in np.flatnonzero(o1 != o2):
            diffs.setdefault(names[j], []).append(float(abs(o1[j] - o2[j])))
        start_kl.append(kl(p1, p2))
        for d, (m1, m2) in enumerate(zip(marginals(p1, counts), marginals(p2, counts))):
            start_drone_kl[d].append(kl(m1, m2))
    out["same_start_positions"] = same_start
    out["differing_entries"] = {k: [len(v), round(float(np.mean(v)), 3)] for k, v in diffs.items()}
    out["start_kl_joint_mean_median_max"] = rounded(start_kl)
    if drones > 1:
        out["start_kl_per_drone_mean_median_max"] = {f"d{d + 1}": rounded(v)
                                                     for d, v in enumerate(start_drone_kl)}
    # 2. along sampled trajectories (requested box 1 or 2), counterfactual request
    agent = PolicyAgent(policy, "sample", masks)
    visited, kls, tv, argmax_change = [], [], [], 0
    drone_kls, drone_argmax = [[] for _ in counts], [0] * drones
    for box in (1, 2):
        for i in range(10):
            agent.reseed(100000 + i)
            obs, _ = env.reset(seed=100000 + i, options={"requested_box_id": box})
            for t in range(500):
                w = env.unwrapped
                current = w.request_queue[0].id
                carried = {a.carrying_shelf.id for a in w.agents if a.carrying_shelf}
                if current in (1, 2) and not carried & {1, 2}:
                    other = other_request_obs(env, 3 - current)
                    p, q = probs(policy, obs, masks()), probs(policy, other, masks())
                    kls.append(kl(p, q)); tv.append(0.5 * float(np.abs(p - q).sum()))
                    argmax_change += int(p.argmax() != q.argmax())
                    for d, (mp, mq) in enumerate(zip(marginals(p, counts), marginals(q, counts))):
                        drone_kls[d].append(kl(mp, mq))
                        drone_argmax[d] += int(mp.argmax() != mq.argmax())
                visited.append(obs)
                a, _ = agent.predict(obs)
                obs, _, term, trunc, _ = env.step(a)
                if term or trunc:
                    break
    visited = np.array(visited)
    out["states_compared"] = len(kls)
    out["kl_joint_mean_median_max"] = rounded(kls)
    out["total_variation_mean"] = round(float(np.mean(tv)), 4)
    out["argmax_changes"] = argmax_change
    if drones > 1:
        out["kl_per_drone_mean_median_max"] = {f"d{d + 1}": rounded(v) for d, v in enumerate(drone_kls)}
        out["argmax_changes_per_drone"] = {f"d{d + 1}": n for d, n in enumerate(drone_argmax)}
    w1 = policy.layers[0].weight.detach().numpy()
    col = np.linalg.norm(w1, axis=0)
    mag, peak = np.abs(visited).mean(axis=0), np.abs(visited).max(axis=0)
    groups = {}
    for j, name in enumerate(names):
        g = name.split("_")[0] if name.startswith(("highway", "goal")) else name
        groups.setdefault(g, []).append((mag[j], col[j], peak[j]))
    out["input_mean_abs__weight_norm__product__max_abs"] = {
        g: [round(float(np.mean([m for m, _, _ in v])), 3), round(float(np.mean([c for _, c, _ in v])), 3),
            round(float(np.mean([m * c for m, c, _ in v])), 3), round(float(max(p for _, _, p in v)), 3)]
        for g, v in groups.items()}
    env.close()
    return out


if __name__ == "__main__":
    for run in map(Path, sys.argv[1:]):
        print(run.name, json.dumps(check(run)))
