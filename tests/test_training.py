"""Exercise a short train/save/load/evaluate cycle when training extras are installed."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("stable_baselines3")
pytest.importorskip("tensorboard")


def test_training_and_saved_policy_evaluation(tmp_path):
    script = Path(__file__).resolve().parents[1] / "train.py"
    run_dir = tmp_path / "run"
    subprocess.run(
        [sys.executable, str(script), "train", "--output-dir", str(run_dir),
         "--total-timesteps", "120", "--max-steps", "4", "--eval-freq", "60",
         "--eval-episodes", "2", "--exploration-fraction", "0.5",
         "--target-update-interval", "50", "--train-freq", "2"],
        check=True, capture_output=True, text=True,
    )
    settings = json.loads((run_dir / "config.json").read_text())
    assert settings["action_masking"] is False
    assert settings["env_id"] == "rware-tiny-1ag-v2"
    assert settings["request_queue_size"] == 2
    assert settings["target_deliveries"] == 3
    assert settings["max_steps"] == 4
    assert settings["exploration_fraction"] == 0.5
    assert settings["exploration_initial_eps"] == 1.0
    assert settings["exploration_final_eps"] == 0.05
    assert (run_dir / "best_model.zip").is_file()
    assert (run_dir / "final_model.zip").is_file()
    import csv
    with open(run_dir / "evaluations.csv", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["timesteps"] for row in rows] == ["60", "120"]
    assert {"reward", "shaped_reward", "requested_pickup", "seconds"} <= set(rows[0])
    with open(run_dir / "episodes.csv", newline="") as handle:
        assert len(list(csv.DictReader(handle))) == 30
    from stable_baselines3 import DQN
    model = DQN.load(run_dir / "final_model.zip")
    assert model.exploration_fraction == 0.5
    assert settings["target_update_interval"] == 50 and settings["train_freq"] == 2
    assert model.target_update_interval == 50
    assert model.train_freq.frequency == 2
    assert model.exploration_schedule(0.75) == pytest.approx(0.525)
    assert list((run_dir / "tensorboard").rglob("events.out.tfevents.*"))
    result = subprocess.run(
        [sys.executable, str(script), "evaluate", str(run_dir), "--model", "best",
         "--episodes", "2", "--seed", "100000", "--trace"],
        check=True, capture_output=True, text=True,
    )
    assert "Episode 1 (seed 100000)" in result.stdout
    assert "Episode 2 (seed 100001)" in result.stdout
    assert "step=1 actions=(" in result.stdout
    assert "positions=" in result.stdout



@pytest.mark.parametrize("scale", [0.0, 0.5, 1.0])
def test_cost_scale_rewards(scale):
    """Only action and blocked-move costs change; scale 0 leaves +10 per delivery."""
    import numpy as np
    from rware.warehouse import _ACTION_COSTS, _BLOCKED_MOVE_COST, Action
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from train import make_env

    config = {"env_id": "rware-tiny-2ag-v2", "target_deliveries": 3, "max_steps": 200}
    scaled = make_env({**config, "cost_scale": scale})
    original = make_env(config)
    scaled.reset(seed=3)
    original.reset(seed=3)
    rng = np.random.default_rng(0)
    for _ in range(200):
        action = int(rng.integers(scaled.action_space.n))
        deliveries = original.unwrapped.deliveries_completed
        _, reward, _, _, scaled_info = scaled.step(action)
        _, base_reward, terminated, truncated, info = original.step(action)
        assert scaled_info["blocked_moves"] == info["blocked_moves"]
        cost = (sum(_ACTION_COSTS[Action(a)] for a in original.env.joint_to_agent_actions(action))
                + _BLOCKED_MOVE_COST * sum(info["blocked_moves"]))
        assert reward == pytest.approx(base_reward + (1 - scale) * cost)
        if scale == 0:
            new = original.unwrapped.deliveries_completed - deliveries
            assert reward == pytest.approx(10.0 * new)
        if terminated or truncated:
            break
