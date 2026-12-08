"""Check the REINFORCE return, baseline and loss, and a short train/evaluate cycle."""

import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("stable_baselines3")
pytest.importorskip("tensorboard")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train_reinforce import (  # noqa: E402
    PolicyNetwork, TimeStepBaseline, ValueBaseline, discounted_returns, reinforce_loss,
)


def test_discounted_returns():
    returns = discounted_returns([1.0, 0.0, 2.0], gamma=0.5)
    assert returns == pytest.approx([1.5, 1.0, 2.0])


def test_baseline_uses_only_past_returns():
    baseline = TimeStepBaseline(max_steps=4, rate=0.5)
    assert baseline.values(3) == pytest.approx([0, 0, 0])
    baseline.update(np.array([2.0, 4.0]))
    assert baseline.values(3) == pytest.approx([2, 4, 0])
    baseline.update(np.array([4.0, 0.0, 6.0]))
    assert baseline.values(3) == pytest.approx([3, 2, 6])


def test_loss_matches_formula_and_treats_baseline_as_constant():
    torch.manual_seed(0)
    policy = PolicyNetwork(observation_size=3, action_count=4)
    observations = torch.randn(3, 3)
    actions = torch.tensor([0, 2, 3])
    returns = np.array([1.0, -2.0, 0.5])
    baseline = np.array([0.5, 0.5, 0.5])
    gamma = 0.9
    loss = reinforce_loss(policy, observations, actions, returns, baseline, gamma)
    log_probs = torch.log_softmax(policy(observations), dim=-1)[torch.arange(3), actions]
    expected = -sum(gamma ** t * (returns[t] - baseline[t]) * log_probs[t] for t in range(3))
    assert loss.item() == pytest.approx(expected.item(), rel=1e-5)
    loss.backward()
    assert all(p.grad is not None for p in policy.parameters())


def test_training_and_saved_policy_evaluation(tmp_path):
    script = Path(__file__).resolve().parents[1] / "train_reinforce.py"
    run_dir = tmp_path / "run"
    subprocess.run(
        [sys.executable, str(script), "train", "--output-dir", str(run_dir),
         "--total-timesteps", "120", "--max-steps", "4", "--eval-freq", "60",
         "--eval-episodes", "2", "--eval-policy", "sample"],
        check=True, capture_output=True, text=True,
    )
    settings = json.loads((run_dir / "config.json").read_text())
    assert settings["action_masking"] is False
    assert settings["env_id"] == "rware-tiny-1ag-v2"
    assert settings["request_queue_size"] == 2
    assert settings["target_deliveries"] == 3
    assert settings["max_steps"] == 4
    assert settings["gamma"] == 0.99
    assert settings["eval_seed"] == 10042
    assert settings["eval_policy"] == "sample"
    assert (run_dir / "best_model.pt").is_file()
    assert (run_dir / "final_model.pt").is_file()
    assert list((run_dir / "tensorboard").rglob("events.out.tfevents.*"))
    with open(run_dir / "evaluations.csv", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["timesteps"] for row in rows] == ["60", "120"]
    assert {"deliveries", "blocked_moves", "length", "seconds"} <= set(rows[0])
    with open(run_dir / "episodes.csv", newline="") as handle:
        assert len(list(csv.DictReader(handle))) == 30
    result = subprocess.run(
        [sys.executable, str(script), "evaluate", str(run_dir), "--model", "best",
         "--episodes", "2", "--seed", "100000", "--trace"],
        check=True, capture_output=True, text=True,
    )
    assert "Episode 1 (seed 100000)" in result.stdout
    assert "Episode 2 (seed 100001)" in result.stdout
    assert "step=1 actions=(" in result.stdout


def test_value_baseline_fits_returns_and_is_constant_in_the_policy_loss():
    torch.manual_seed(0)
    baseline = ValueBaseline(observation_size=3, hidden_size=64, learning_rate=1e-2)
    observations = torch.randn(8, 3)
    returns = np.linspace(-1, 1, 8)
    first = baseline.update(observations, returns)
    for _ in range(300):
        last = baseline.update(observations, returns)
    assert last < first / 10
    values = baseline.values(observations)
    assert isinstance(values, np.ndarray) and values.shape == (8,)
    baseline.optimizer.zero_grad(set_to_none=True)  # clear the gradients of the fit
    policy = PolicyNetwork(observation_size=3, action_count=4)
    loss = reinforce_loss(policy, observations, torch.zeros(8, dtype=torch.long), returns,
                          values, 0.99)
    loss.backward()
    assert all(p.grad is None for p in baseline.network.parameters())


def test_value_baseline_option(tmp_path):
    script = Path(__file__).resolve().parents[1] / "train_reinforce.py"
    run_dir = tmp_path / "run"
    subprocess.run(
        [sys.executable, str(script), "train", "--output-dir", str(run_dir),
         "--total-timesteps", "80", "--max-steps", "4", "--eval-freq", "40",
         "--eval-episodes", "1", "--baseline", "value"],
        check=True, capture_output=True, text=True,
    )
    settings = json.loads((run_dir / "config.json").read_text())
    assert settings["baseline"] == "value" and settings["baseline_rate"] is None
    assert "value_state_dict" in torch.load(run_dir / "final_model.pt")
    with open(run_dir / "episodes.csv", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert all(row["value_loss"] not in ("", "nan") for row in rows)
