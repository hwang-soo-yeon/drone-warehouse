"""Training-side support for compass actions, the demo layout, request features and uniform costs."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rware.warehouse import Action, CompassAction  # noqa: E402
from train import DEMO_LAYOUT, make_env  # noqa: E402
from training_wrappers import action_distances, base_action, drone_potential  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEMO = {"env_id": "rware-tiny-1ag-v2", "layout": DEMO_LAYOUT, "action_mode": "compass",
        "target_deliveries": 1, "max_steps": 500, "request_queue_size": 1}


def test_compass_distances_have_no_turns_and_keep_the_loaded_shelf_rule():
    open_grid = np.zeros((4, 5), dtype=bool)
    reached = action_distances(open_grid, False, (0, 0, 0, 3), compass=True)
    assert all(d == 0 for (_, _, _, d) in reached)  # direction is irrelevant
    for (x, y, z, _), distance in reached.items():
        assert distance == x + y + z  # Manhattan moves plus one layer change
    # rotation needs turns for the same trip: facing UP at (0, 0), (2, 0) is 1 turn + 2 moves
    assert action_distances(open_grid, False, (0, 0, 0, 0), {(2, 0)}) == 3
    assert action_distances(open_grid, False, (0, 0, 0, 0), {(2, 0)}, compass=True) == 2

    shelves = np.zeros((3, 3), dtype=bool)
    shelves[1, 1] = True
    # loaded at ground level, a stationary shelf must be flown over or walked around
    assert action_distances(shelves, True, (1, 0, 0, 0), {(1, 2)}, compass=True) == 4
    assert action_distances(shelves, False, (1, 0, 0, 0), {(1, 2)}, compass=True) == 2


def test_compass_shaping_potential_on_the_demo_layout():
    env = make_env({**DEMO, "shaping_scale": 1.0})
    try:
        env.reset(seed=42)
        warehouse = env.unwrapped
        (agent,) = warehouse.agents
        (box,) = warehouse.request_queue
        expected = action_distances(np.isin(np.arange(9).reshape(3, 3), []), False,
                                    (agent.x, agent.y, agent.z, 0), {(box.x, box.y)},
                                    compass=True)
        assert expected == abs(agent.x - box.x) + abs(agent.y - box.y)
        assert drone_potential(warehouse, agent) < 0
    finally:
        env.close()


def test_base_action_maps_compass_moves_to_forward():
    env = make_env(DEMO)
    try:
        warehouse = env.unwrapped
        for move in (CompassAction.NORTH, CompassAction.SOUTH, CompassAction.WEST,
                     CompassAction.EAST):
            assert base_action(warehouse, move.value) == Action.FORWARD
        assert base_action(warehouse, CompassAction.TOGGLE_LOAD.value) == Action.TOGGLE_LOAD
        assert base_action(warehouse, CompassAction.DESCEND.value) == Action.DESCEND
    finally:
        env.close()


@pytest.mark.parametrize("penalize", [True, False])
@pytest.mark.parametrize("scale", [0.0, 0.5])
def test_cost_scale_with_compass_and_uniform_costs(scale, penalize):
    """The refund covers the uniform base cost, blocked moves and rejected loads."""
    config = {**DEMO, "action_cost_mode": "uniform", "penalize_invalid_actions": penalize}
    scaled, original = make_env({**config, "cost_scale": scale}), make_env(config)
    try:
        scaled.reset(seed=42)
        original.reset(seed=42)
        rng = np.random.default_rng(1)
        penalty = 0.2 if penalize else 0.0
        rejected_seen = False
        for _ in range(300):
            action = int(rng.integers(8))
            warehouse = original.unwrapped
            (agent,) = warehouse.agents
            rejected_load = (action == CompassAction.TOGGLE_LOAD.value
                             and not warehouse._can_toggle_load(agent))
            rejected_seen |= rejected_load
            _, reward, _, _, _ = scaled.step(action)
            _, base_reward, terminated, truncated, info = original.step(action)
            charged = 0.01 + penalty * (info["blocked_moves"][0] or rejected_load)
            assert reward == pytest.approx(base_reward + (1 - scale) * charged)
            if terminated or truncated:
                scaled.reset(seed=42)
                original.reset(seed=42)
        assert rejected_seen
    finally:
        scaled.close()
        original.close()


@pytest.mark.parametrize("mask_in_observation", [False, True])
def test_normalized_observation_covers_request_features_and_mask(mask_in_observation):
    config = {**DEMO, "request_features": True, "normalize_obs": True,
              "action_masking": mask_in_observation}
    env = make_env(config)
    plain = make_env({**config, "normalize_obs": False})
    try:
        observation, _ = env.reset(seed=3)
        raw, info = plain.reset(seed=3)
        assert observation.shape == raw.shape
        assert env.observation_space.contains(observation)
        features = raw[-8 - 3:-8] if mask_in_observation else raw[-3:]
        normalized = observation[-8 - 3:-8] if mask_in_observation else observation[-3:]
        assert np.allclose(normalized, features)  # already scaled by the wrapper
        if mask_in_observation:
            assert np.array_equal(observation[-8:], info["action_mask"])
        for _ in range(50):
            action = int(np.flatnonzero(info["action_mask"])[0])
            observation, *_ = env.step(action)
            _, _, _, _, info = plain.step(action)
            assert np.all(observation <= 1) and np.all(observation >= -1)
    finally:
        env.close()
        plain.close()


def test_rule_policy_delivers_on_the_compass_demo_without_masked_actions():
    from rule_policy import run_episode
    env = make_env({**DEMO, "action_cost_mode": "uniform", "action_masking": True},
                   observe_action_mask=False)
    try:
        for seed in range(10042, 10052):
            result = run_episode(env, seed, check_mask=True)
            assert result["success"] and result["deliveries"] == 1
            assert result["blocked_moves"] == 0
            # at most 4 moves to a box on the 3x3 map, one load, 3 moves from a box to the goal
            assert result["length"] <= 8
    finally:
        env.close()


def test_rule_policy_compass_two_drones_uses_eight_actions_per_drone():
    from rule_policy import RulePolicy, joint_action
    env = make_env({"env_id": "rware-tiny-2ag-v2", "action_mode": "compass",
                    "target_deliveries": 3, "max_steps": 200})
    try:
        env.reset(seed=0)
        policy = RulePolicy(env.unwrapped)
        to_agents = env.get_wrapper_attr("joint_to_agent_actions")
        for _ in range(100):
            actions = policy.act()
            joint = joint_action(actions, 8)
            assert to_agents(joint) == actions
            _, _, terminated, truncated, _ = env.step(joint)
            if terminated or truncated:
                break
        assert env.unwrapped.deliveries_completed > 0
    finally:
        env.close()


def test_random_policy_compass_mask_draws_only_valid_actions():
    from random_policy import run
    config = {**DEMO, "action_cost_mode": "uniform", "action_masking": True,
              "penalize_invalid_actions": False}
    rows = run(config, episodes=20, seed=0, action_mask=True)
    assert all(row["invalid_actions"] == 0 for row in rows)
    unmasked = run({**config, "action_masking": False, "penalize_invalid_actions": True},
                   episodes=20, seed=0, action_mask=False)
    assert sum(row["invalid_actions"] for row in unmasked) > 0


def test_demo_layout_rejects_column_height(capsys):
    result = subprocess.run(
        [sys.executable, str(ROOT / "train_reinforce.py"), "train", "--layout", "demo",
         "--column-height", "2", "--output-dir", "unused"],
        capture_output=True, text=True,
    )
    assert result.returncode == 2 and "--column-height" in result.stderr


def test_reinforce_on_compass_demo_with_mask_and_request_features(tmp_path):
    torch = pytest.importorskip("torch")
    run_dir = tmp_path / "run"
    subprocess.run(
        [sys.executable, str(ROOT / "train_reinforce.py"), "train", "--layout", "demo",
         "--action-mode", "compass", "--action-cost-mode", "uniform", "--action-mask",
         "--request-features", "--total-timesteps", "200", "--max-steps", "20",
         "--eval-freq", "100", "--eval-episodes", "2", "--output-dir", str(run_dir)],
        check=True, capture_output=True, text=True,
    )
    config = json.loads((run_dir / "config.json").read_text())
    assert config["layout"] == DEMO_LAYOUT and config["action_mode"] == "compass"
    assert config["target_deliveries"] == 1 and config["request_queue_size"] == 1
    assert config["action_masking"] is True and config["penalize_invalid_actions"] is False
    assert config["request_features"] is True
    checkpoint = torch.load(run_dir / "final_model.pt")
    assert checkpoint["action_count"] == 8
    # the policy sees the state and request features but not the mask
    dqn_env = make_env(config)
    try:
        assert checkpoint["observation_size"] == dqn_env.observation_space.shape[0] - 8
    finally:
        dqn_env.close()
    result = subprocess.run(
        [sys.executable, str(ROOT / "train_reinforce.py"), "evaluate", str(run_dir),
         "--episodes", "2", "--seed", "10042", "--request-boxes", "1", "2", "--trace"],
        check=True, capture_output=True, text=True,
    )
    assert "Initial request box 1:" in result.stdout
    assert "Initial request box 2:" in result.stdout
    actions = [line.split("actions=(")[1].split(")")[0]
               for line in result.stdout.splitlines() if "actions=(" in line]
    assert actions and set(actions) <= {a.name for a in CompassAction}
