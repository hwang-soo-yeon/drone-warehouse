"""Re-delivery of a held box with two drones on the barrier layout.

rware/warehouse.py, Warehouse.step, request replacement after a delivery: carried boxes are
excluded from the new request, but when that leaves no candidate the fallback re-admits them.
With --request-pool 1 2 and two drones both pool boxes can be held at once, so the fallback
requests a box a drone still holds, and that drone scores a delivery by stepping back onto the
goal without ever putting the box down. With the default request draw (all five barrier boxes
requestable) the candidate set never runs empty, so the case passes.

The request-pool case is marked xfail(strict=True): once the environment is fixed it XPASSes,
which strict mode reports as a failure, so remove the marker then.
"""
import numpy as np
import pytest

from rware.warehouse import CompassAction as A
from train import DEMO_LAYOUTS, make_env


def barrier_two_drones(request_pool):
    return {"env_id": "rware-tiny-2ag-v2", "layout": DEMO_LAYOUTS["barrier"],
            "request_queue_size": 1, "request_pool": request_pool, "target_deliveries": 3,
            "max_steps": 500, "action_mode": "compass", "action_cost_mode": "uniform",
            "action_masking": True, "request_features": True}


def place(warehouse, agent, x, y, box):
    agent.x, agent.y, agent.z = x, y, 0
    agent.carrying_shelf = box
    box.x, box.y = x, y


@pytest.mark.parametrize("request_pool", [
    None,
    pytest.param([1, 2], marks=pytest.mark.xfail(
        strict=True, reason="fallback in Warehouse.step re-requests a held box (rware/warehouse.py)")),
])
@pytest.mark.parametrize("seed", range(5))
def test_held_box_is_not_delivered_twice(request_pool, seed):
    env = make_env(barrier_two_drones(request_pool), observe_action_mask=False)
    try:
        env.reset(seed=seed, options={"requested_box_id": 1})
        warehouse = env.unwrapped
        n_actions = len(warehouse.action_type)
        box1, box2 = warehouse.shelfs[0], warehouse.shelfs[1]
        (goal,) = warehouse.goals
        assert goal == (1, 4)
        drone_a, drone_b = warehouse.agents
        # A holds box 1 on the goal, B holds box 2 next to it; nothing else is carried
        place(warehouse, drone_a, 1, 4, box1)
        place(warehouse, drone_b, 0, 4, box2)
        warehouse._recalc_grid()

        def step(action_a, action_b):
            joint = int(np.ravel_multi_index((action_a.value, action_b.value), (n_actions,) * 2))
            _, _, _, _, info = env.step(joint)
            assert not any(info["blocked_moves"])
            return info

        step(A.NOOP, A.NOOP)                       # A delivers box 1 and keeps it
        assert warehouse.deliveries_completed == 1
        requested = warehouse.request_queue[0]
        if requested is box2:                      # B can deliver the new request
            step(A.EAST, A.EAST)                   # A leaves the goal, B enters with box 2
            assert warehouse.deliveries_completed == 2
            step(A.WEST, A.WEST)                   # B leaves, A comes back with box 1
        else:                                      # A steps off and back on
            step(A.EAST, A.NOOP)
            step(A.WEST, A.NOOP)
        assert drone_a.carrying_shelf is box1      # box 1 was never put down
        delivered = warehouse.deliveries_completed
        assert delivered == (2 if requested is box2 else 1), "held box 1 delivered again"
    finally:
        env.close()
