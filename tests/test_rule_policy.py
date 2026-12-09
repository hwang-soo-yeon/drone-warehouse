"""Check that the rule-based reference policy delivers and follows its rules."""

import sys
from pathlib import Path

import pytest

from rware.warehouse import Action, Direction

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rule_policy import RulePolicy, joint_action, run_episode  # noqa: E402
from train import make_env  # noqa: E402
from training_wrappers import action_distances, stationary_shelf_cells  # noqa: E402


def config(drones=1, target=1, max_steps=100):
    return {"env_id": f"rware-tiny-{drones}ag-v2", "target_deliveries": target,
            "max_steps": max_steps}


@pytest.mark.parametrize("seed", range(10042, 10062))
def test_one_drone_delivers_on_every_evaluation_seed(seed):
    result = run_episode(make_env(config()), seed)
    assert result["success"] and result["deliveries"] == 1
    assert result["blocked_moves"] == 0
    assert result["reward"] > 8


def test_first_pickup_follows_a_fewest_actions_path():
    env = make_env(config())
    env.reset(seed=10042)
    warehouse = env.unwrapped
    agent = warehouse.agents[0]
    start = (agent.x, agent.y, agent.z, agent.dir.value)
    targets = {(s.x, s.y) for s in warehouse.request_queue}
    shortest = action_distances(stationary_shelf_cells(warehouse), False, start, targets)
    policy = RulePolicy(warehouse)
    steps = 0
    while agent.carrying_shelf is None:
        env.step(joint_action(policy.act()))
        steps += 1
    assert steps == shortest + 1  # the path, then TOGGLE_LOAD
    assert agent.carrying_shelf in warehouse.request_queue


def test_delivered_shelf_is_put_down_in_storage_before_the_next_pickup():
    env = make_env(config(target=3, max_steps=500))
    env.reset(seed=10042)
    warehouse = env.unwrapped
    agent = warehouse.agents[0]
    policy = RulePolicy(warehouse)
    drops = []
    while True:
        carried = agent.carrying_shelf
        _, _, terminated, truncated, _ = env.step(joint_action(policy.act()))
        if carried is not None and agent.carrying_shelf is None:
            assert carried not in warehouse.request_queue
            assert warehouse.highways[carried.y, carried.x] == 0
            drops.append((carried.x, carried.y))
        if terminated or truncated:
            break
    assert terminated and warehouse.deliveries_completed == 3
    assert len(drops) == 2  # after the first and second deliveries


def test_two_drones_deliver():
    result = run_episode(make_env(config(drones=2, target=3, max_steps=500)), 10042)
    assert result["success"] and result["deliveries"] == 3


def test_lower_numbered_drone_has_priority_and_the_other_waits():
    """On seed 10046 the drones meet head-on after two steps, each heading for
    the other's cell. Drone 1 moves; drone 2 waits (so drone 1 stays blocked:
    the rule as defined does not resolve a head-on meeting)."""
    env = make_env(config(drones=2, target=3, max_steps=500))
    env.reset(seed=10046)
    warehouse = env.unwrapped
    policy = RulePolicy(warehouse)
    for _ in range(2):
        env.step(joint_action(policy.act()))
    first, second = sorted(warehouse.agents, key=lambda a: a.id)
    assert (first.x + 1, first.y, first.dir) == (second.x, second.y, Direction.RIGHT)
    assert (second.dir, first.z, second.z) == (Direction.LEFT, 0, 0)
    for _ in range(3):
        assert policy.act() == (Action.FORWARD.value, Action.NOOP.value)
        _, _, _, _, info = env.step(joint_action(policy.act()))
        assert info["blocked_moves"] == (True, False)


def test_joint_action_matches_the_centralized_wrapper():
    env = make_env(config(drones=2))
    to_agents = env.get_wrapper_attr("joint_to_agent_actions")
    for actions in ((0, 0), (1, 4), (6, 6), (4, 1)):
        assert tuple(to_agents(joint_action(actions))) == actions
