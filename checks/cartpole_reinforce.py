"""Run train_reinforce.py's REINFORCE pieces on CartPole-v1.

Uses the same PolicyNetwork, sampling call, discounted_returns, baselines and
episode_loss, and the same update order as train_reinforce.train (one Adam step
per batch, baseline updated after the policy step).

usage: python checks/cartpole_reinforce.py SEED LR ENTROPY BASELINE BATCH EPISODES [no-discount]
"""
import json
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train_reinforce as tr  # noqa: E402


def main():
    seed, lr, entropy_coef = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
    baseline_kind, batch_episodes, max_episodes = sys.argv[4], int(sys.argv[5]), int(sys.argv[6])
    no_discount = len(sys.argv) > 7 and sys.argv[7] == "no-discount"
    gamma = 0.99
    torch.manual_seed(seed)
    np.random.seed(seed)
    env = gym.make("CartPole-v1")
    policy = tr.PolicyNetwork(env.observation_space.shape[0], env.action_space.n, 64)
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)
    baseline = tr.TimeStepBaseline(500, 0.05) if baseline_kind == "moving-average" else None
    if no_discount:  # drop the gamma^t factor of the loss, keep G_t discounted
        original = tr.reinforce_loss

        def loss_without_gamma_t(policy, observations, actions, returns, base, gamma_, masks=None):
            return original(policy, observations, actions, returns, base, 1.0, masks)
        tr.reinforce_loss = loss_without_gamma_t
    lengths, batch = [], []
    observation, _ = env.reset(seed=seed)
    first_450 = None
    while len(lengths) < max_episodes:
        episode = {"observations": [], "actions": [], "rewards": []}
        while True:
            with torch.no_grad():
                action = int(policy.distribution(torch.as_tensor(observation, dtype=torch.float32)).sample())
            episode["observations"].append(np.asarray(observation, dtype=np.float32))
            episode["actions"].append(action)
            observation, reward, terminated, truncated, _ = env.step(action)
            episode["rewards"].append(reward)
            if terminated or truncated:
                break
        lengths.append(len(episode["rewards"]))
        batch.append(episode)
        if len(batch) == batch_episodes:
            for e in batch:
                e["returns"] = tr.discounted_returns(e["rewards"], gamma)
                e["observations"] = torch.as_tensor(np.asarray(e["observations"]))
            if baseline_kind == "batch-mean":
                bases = tr.batch_mean_baseline([e["returns"] for e in batch])
            else:
                bases = [baseline.values(len(e["returns"])) for e in batch]
            losses = [tr.episode_loss(policy, e["observations"], torch.as_tensor(e["actions"]),
                                      e["returns"], b, gamma, None, entropy_coef)
                      for e, b in zip(batch, bases)]
            loss = losses[0] if len(losses) == 1 else torch.stack(losses).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if baseline is not None:
                for e in batch:
                    baseline.update(e["returns"])
            batch = []
        if first_450 is None and len(lengths) >= 100 and np.mean(lengths[-100:]) >= 450:
            first_450 = len(lengths)
        observation, _ = env.reset()
    chunks = [round(float(np.mean(c)), 1) for c in np.array_split(np.array(lengths), 10)]
    print(json.dumps({"seed": seed, "lr": lr, "entropy": entropy_coef, "baseline": baseline_kind,
                      "batch": batch_episodes, "no_discount": no_discount,
                      "episodes_to_avg100_450": first_450,
                      "best_avg100": round(max(np.mean(lengths[i - 100:i])
                                               for i in range(100, len(lengths) + 1)), 1),
                      "return_by_tenth": chunks}))


main()
