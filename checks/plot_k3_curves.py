"""Plot REINFORCE and DQN learning curves (K deliveries) against environment steps.

Top: share of training episodes that completed all K deliveries, per 10,000-step bin
(episodes counted in the bin where they end; REINFORCE samples its policy, DQN acts
epsilon-greedily). Bottom: greedy checkpoint evaluations (5 episodes every 5,000 steps).
Thin lines are seeds, thick lines their mean.

usage: python checks/plot_k3_curves.py OUT.png --reinforce RUN [RUN ...] --dqn RUN [RUN ...]
       [--total STEPS] [--title TEXT]
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

COLORS = {"REINFORCE": "#257de0", "DQN": "#f47230"}  # categorical slots 1 and 2
TEXT, GRID = "#191919", "#e5e5e5"
BIN = 10_000


def read(path):
    with open(path, newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def training_rate(run, total):
    rows = read(Path(run) / "episodes.csv")
    edges = np.arange(0, total + BIN, BIN)
    steps = np.array([int(r["timesteps"]) for r in rows])
    success = np.array([int(r["success"]) for r in rows])
    rate = np.full(len(edges) - 1, np.nan)
    for i in range(len(edges) - 1):
        inside = (steps > edges[i]) & (steps <= edges[i + 1])
        if inside.any():
            rate[i] = success[inside].mean()
    return edges[1:], rate


def checkpoint_rate(run):
    rows = read(Path(run) / "evaluations.csv")
    return (np.array([int(r["timesteps"]) for r in rows]),
            np.array([float(r["success"]) for r in rows]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--reinforce", nargs="+", required=True)
    parser.add_argument("--dqn", nargs="+", required=True)
    parser.add_argument("--total", type=int, default=500_000)
    parser.add_argument("--title", default="3×3 map, one drone, K = 3, N = 500")
    args = parser.parse_args()

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT,
                         "xtick.color": TEXT, "ytick.color": TEXT, "text.color": TEXT})
    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    for name, runs in (("REINFORCE", args.reinforce), ("DQN", args.dqn)):
        color = COLORS[name]
        curves = [training_rate(run, args.total) for run in runs]
        for x, y in curves:
            axes[0].plot(x, y * 100, color=color, linewidth=1, alpha=0.35)
        x = curves[0][0]
        mean = np.nanmean([y for _, y in curves], axis=0) * 100
        axes[0].plot(x, mean, color=color, linewidth=2.5, label=f"{name} (mean of {len(runs)} seeds)")
        last = np.flatnonzero(~np.isnan(mean))[-1]
        axes[0].annotate(name, (x[last], mean[last]), xytext=(6, 0), textcoords="offset points",
                         va="center", color=TEXT, fontsize=10)
        checkpoints = [checkpoint_rate(run) for run in runs]
        for x, y in checkpoints:
            axes[1].plot(x, y * 100, color=color, linewidth=1, alpha=0.35)
        n = min(len(x) for x, _ in checkpoints)
        mean = np.mean([y[:n] for _, y in checkpoints], axis=0) * 100
        axes[1].plot(checkpoints[0][0][:n], mean, color=color, linewidth=2.5,
                     label=f"{name} (mean of {len(runs)} seeds)")
    axes[0].set_title("Training episodes completing K = 3 (per 10,000 steps)", loc="left",
                      fontsize=11)
    axes[1].set_title("Greedy checkpoint evaluation, 5 episodes every 5,000 steps", loc="left",
                      fontsize=11)
    for ax in axes:
        ax.set_ylabel("Success (%)")
        ax.set_ylim(-3, 103)
        ax.set_xlim(0, args.total * 1.06)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.legend(frameon=False, loc="upper left")
    axes[1].set_xlabel("Environment steps")
    axes[1].xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda value, _: f"{value / 1000:.0f}k"))
    fig.suptitle(f"{args.title}: REINFORCE vs DQN\nThin lines: seeds 42, 43, 44; thick lines: their mean",
                 x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=150)
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
