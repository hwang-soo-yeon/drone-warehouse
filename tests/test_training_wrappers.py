"""Check observation normalization and potential-based reward shaping."""

import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest

import rware  # noqa: F401
from rware.utils.wrappers import CentralizedWarehouse
from rware.warehouse import Action, Direction, RewardType

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training_wrappers import (  # noqa: E402
    NormalizeObservation, PotentialShaping, action_distances, drone_potential, max_distance,
    stationary_shelf_cells,
)

GAMMA = 0.99


def make_raw(agents=1, target=3, max_steps=500):
    return gym.make(f"rware-tiny-{agents}ag-v2", target_deliveries=target, max_steps=max_steps,
                    max_inactivity_steps=None, reward_type=RewardType.INDIVIDUAL,
                    disable_env_checker=True)


def place(warehouse, agent, x, y, z=0, shelf=None, direction=None):
    agent.x, agent.y, agent.z = x, y, z
    if direction is not None:
        agent.dir = direction
    agent.carrying_shelf = shelf
    if shelf is not None:
        shelf.x, shelf.y = x, y
    warehouse._recalc_grid()


def test_normalized_observation_matches_raw_and_keeps_minus_one():
    raw = CentralizedWarehouse(make_raw(agents=2))
    normalized = NormalizeObservation(CentralizedWarehouse(make_raw(agents=2)))
    raw_obs, _ = raw.reset(seed=1)
    obs, _ = normalized.reset(seed=1)
    rng = np.random.default_rng(0)
    for _ in range(300):
        off = raw_obs == -1
        assert np.all(obs[off] == -1)
        assert np.all((obs[~off] >= 0) & (obs[~off] <= 1))
        assert obs[~off] == pytest.approx(raw_obs[~off] / normalized.bounds[~off])
        action = int(rng.integers(raw.action_space.n))
        raw_obs, *_ = raw.step(action)
        obs, *_ = normalized.step(action)
    assert normalized.observation_space.contains(obs)
    # the inactivity counter is switched off in these runs and stays at -1
    assert obs[-2] == -1


def test_action_distance_counts_turns_layers_and_shelf_detours():
    env = make_raw()
    env.reset(seed=0)
    warehouse = env.unwrapped
    cells = stationary_shelf_cells(warehouse)
    up, down, left, right = (d.value for d in (Direction.UP, Direction.DOWN,
                                                Direction.LEFT, Direction.RIGHT))
    # unloaded at ground level: forward moves plus the turns needed
    assert action_distances(cells, False, (0, 0, 0, right), {(3, 0)}) == 3
    assert action_distances(cells, False, (0, 0, 0, up), {(3, 0)}) == 4
    assert action_distances(cells, False, (0, 0, 0, left), {(3, 0)}) == 5
    assert action_distances(cells, False, (0, 0, 0, down), {(3, 2)}) == 2 + 1 + 3
    # reaching ground level from the flight layer costs a descent
    assert action_distances(cells, False, (0, 0, 1, right), {(3, 0)}) == 4
    # loaded at (0, 1) facing right: the shelf block at x = 1, 2 forces a detour
    # (up, around the top highway) or a flight (ascend, 3 forward, descend)
    assert action_distances(cells, True, (0, 1, 0, right), {(3, 1)}) == 5
    assert action_distances(cells, False, (0, 1, 0, right), {(3, 1)}) == 3
    assert max_distance(warehouse) == 22


def test_turning_toward_the_target_raises_the_potential():
    env = PotentialShaping(make_raw(), 1.0, GAMMA)
    env.reset(seed=0)
    warehouse = env.unwrapped
    agent = warehouse.agents[0]
    shelf = warehouse.shelfs[0]
    warehouse.request_queue = [shelf]
    # one cell left of the requested shelf (on the highway), facing away from it:
    # two turns and one forward move, so each right turn removes one action
    assert shelf.x >= 1
    place(warehouse, agent, shelf.x - 1, shelf.y, direction=Direction.LEFT)
    before = drone_potential(warehouse, agent)
    env.potentials = env._potentials()
    _, _, _, _, info = env.step((Action.RIGHT.value,))
    after_one = drone_potential(warehouse, agent)
    _, _, _, _, info_two = env.step((Action.RIGHT.value,))
    after_two = drone_potential(warehouse, agent)
    step = 1 / max_distance(warehouse)
    assert after_one == pytest.approx(before + step)
    assert after_two == pytest.approx(before + 2 * step)
    assert info["shaping_rewards"][0] > 0 and info_two["shaping_rewards"][0] > 0
    # turning away again lowers it
    env.step((Action.LEFT.value,))
    assert drone_potential(warehouse, agent) == pytest.approx(after_one)


def test_potential_values():
    env = make_raw()
    env.reset(seed=0)
    warehouse = env.unwrapped
    agent = warehouse.agents[0]
    requested = warehouse.request_queue[0]
    place(warehouse, agent, requested.x, requested.y)
    assert drone_potential(warehouse, agent) == 0.0
    place(warehouse, agent, requested.x, requested.y, shelf=requested)
    assert 0 < drone_potential(warehouse, agent) <= 1
    goal_x, goal_y = warehouse.goals[0]
    place(warehouse, agent, goal_x, goal_y, z=1, shelf=requested)
    assert drone_potential(warehouse, agent) == pytest.approx(1 - 1 / max_distance(warehouse))
    other = next(s for s in warehouse.shelfs if s not in warehouse.request_queue)
    place(warehouse, agent, other.x, other.y, shelf=other)
    assert drone_potential(warehouse, agent) == -1.0


def test_picking_up_and_dropping_cannot_accumulate_shaping():
    """A pick-up/drop loop returns to the start state, so its discounted shaping
    equals that of waiting the same number of steps and stays below the scale."""
    scale = 1.0
    sums = {}
    for name, cycle in (("loop", [Action.TOGGLE_LOAD, Action.TOGGLE_LOAD]),
                        ("wait", [Action.NOOP, Action.NOOP])):
        env = PotentialShaping(make_raw(), scale, GAMMA)
        env.reset(seed=0)
        warehouse = env.unwrapped
        agent = warehouse.agents[0]
        shelf = next(s for s in warehouse.shelfs if s not in warehouse.request_queue)
        place(warehouse, agent, shelf.x, shelf.y)
        env.potentials = env._potentials()
        start = env.potentials[0]
        total, discount, picked = 0.0, 1.0, False
        for _ in range(200):
            for action in cycle:
                _, _, _, _, info = env.step((action.value,))
                picked |= agent.carrying_shelf is shelf
                total += discount * info["shaping_rewards"][0]
                discount *= GAMMA
            assert (agent.x, agent.y, agent.carrying_shelf) == (shelf.x, shelf.y, None)
        assert picked == (name == "loop")
        assert total == pytest.approx((discount - 1) * start)
        assert abs(total) <= scale
        sums[name] = total
    assert sums["loop"] == pytest.approx(sums["wait"])


def test_shaping_telescopes_on_truncation_and_uses_zero_potential_on_termination():
    env = PotentialShaping(make_raw(max_steps=60), 1.0, GAMMA)
    env.reset(seed=3)
    start = env.potentials[0]
    rng = np.random.default_rng(1)
    total, discount = 0.0, 1.0
    while True:
        _, _, terminated, truncated, info = env.step((int(rng.integers(7)),))
        total += discount * info["shaping_rewards"][0]
        discount *= GAMMA
        if terminated or truncated:
            break
    assert truncated and not terminated
    final = drone_potential(env.unwrapped, env.unwrapped.agents[0])
    assert total == pytest.approx(discount * final - start)

    env = PotentialShaping(make_raw(target=1), 1.0, GAMMA)
    env.reset(seed=0)
    warehouse = env.unwrapped
    agent = warehouse.agents[0]
    goal_x, goal_y = warehouse.goals[0]
    place(warehouse, agent, goal_x, goal_y, shelf=warehouse.request_queue[0])
    env.potentials = env._potentials()
    assert env.potentials[0] == pytest.approx(1.0)
    _, rewards, terminated, _, info = env.step((Action.NOOP.value,))
    assert terminated
    assert info["shaping_rewards"][0] == pytest.approx(-1.0)
    assert rewards[0] == pytest.approx(10.0 - 0.01 - 1.0)


def test_shaped_and_unshaped_rewards_are_recorded_separately():
    from train import make_env, run_episode

    config = {"env_id": "rware-tiny-1ag-v2", "target_deliveries": 3, "max_steps": 50,
              "shaping_scale": 1.0, "normalize_obs": True}

    class Random:
        rng = np.random.default_rng(0)

        def predict(self, observation, deterministic=True):
            return int(self.rng.integers(7)), None

    shaped = run_episode(Random(), make_env(config), seed=5)
    Random.rng = np.random.default_rng(0)
    plain = run_episode(Random(), make_env({**config, "shaping_scale": 0.0}), seed=5)
    assert shaped["reward"] == pytest.approx(plain["reward"])
    assert shaped["reward"] == pytest.approx(plain["shaped_reward"])
    assert shaped["shaped_reward"] != pytest.approx(shaped["reward"])
