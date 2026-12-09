"""Reward and observation wrappers shared by the DQN and REINFORCE training scripts.

The warehouse environment itself is not modified. ``CostScale`` and
``PotentialShaping`` wrap the per-drone environment (below
``CentralizedWarehouse``); ``NormalizeObservation`` wraps the centralized one.
"""

import functools
from collections import deque

import gymnasium as gym
import numpy as np

from rware.warehouse import Action, CompassAction

COMPASS_MOVES = (CompassAction.NORTH, CompassAction.SOUTH, CompassAction.WEST,
                 CompassAction.EAST)


def base_action(warehouse, action):
    """The rotation action the environment executes for ``action`` (an index).

    A compass move is executed as FORWARD in its direction, so it has the
    FORWARD cost and blocking rules; every other action keeps its name.
    """
    choice = warehouse.action_type(int(action))
    return Action.FORWARD if choice in COMPASS_MOVES else Action[choice.name]


def is_compass(warehouse):
    return warehouse.action_type is CompassAction


class CostScale(gym.Wrapper):
    """Scale the per-agent action and invalid-action costs by ``scale``.

    The environment charges each agent the cost of its action (standard or
    uniform cost mode) plus its invalid-action penalty for a blocked move or,
    with uniform costs, a rejected load/unload (the penalty is 0 when
    ``penalize_invalid_actions`` is off). This wrapper adds back
    ``(1 - scale)`` times that charge, so ``scale=0`` leaves only delivery
    rewards and ``scale=1`` keeps the environment's rewards unchanged.
    """

    def __init__(self, env, scale):
        super().__init__(env)
        if scale < 0:
            raise ValueError("cost scale must be non-negative")
        self.scale = scale

    def step(self, actions):
        if self.scale == 1:
            return self.env.step(actions)
        warehouse = self.env.unwrapped
        executed = [base_action(warehouse, action) for action in actions]
        # a rejected load/unload is judged on the state before the step
        invalid_loads = [warehouse.action_cost_mode == "uniform"
                         and action == Action.TOGGLE_LOAD
                         and not warehouse._can_toggle_load(agent)
                         for agent, action in zip(warehouse.agents, executed)]
        observation, rewards, terminated, truncated, info = self.env.step(actions)
        refund = 1.0 - self.scale
        rewards = [reward + refund * (warehouse._action_costs[action]
                                      + warehouse._invalid_action_penalty
                                      * (blocked or invalid_load))
                   for reward, action, blocked, invalid_load
                   in zip(rewards, executed, info["blocked_moves"], invalid_loads)]
        return observation, rewards, terminated, truncated, info


# Direction values in the environment: UP 0, DOWN 1, LEFT 2, RIGHT 3.
_STEP = {0: (0, -1), 1: (0, 1), 2: (-1, 0), 3: (1, 0)}
_TURN_RIGHT = {0: 3, 3: 1, 1: 2, 2: 0}
_TURN_LEFT = {0: 2, 2: 1, 1: 3, 3: 0}


def stationary_shelf_cells(warehouse):
    """(rows, cols) mask of cells holding a shelf that no drone carries."""
    carried = {agent.carrying_shelf.id for agent in warehouse.agents if agent.carrying_shelf}
    cells = np.zeros(warehouse.grid_size, dtype=bool)
    for shelf in warehouse.shelfs:
        if shelf.id not in carried:
            cells[shelf.y, shelf.x] = True
    return cells


def action_distances(shelf_cells, loaded, start, targets=None, compass=False,
                     layer_changes=True):
    """Fewest actions from ``start`` = (x, y, z, direction) over the state graph.

    With rotation actions one action is FORWARD (one cell in the facing
    direction), LEFT or RIGHT (a quarter turn) or ASCEND/DESCEND (a layer
    change). With ``compass`` a move goes one cell in any of the four
    directions and there are no turns; the direction then does not matter and
    is set to 0 in every state. The result is the minimum number of actions to
    stand on a cell. The movement rules follow the environment: at ground level
    a loaded drone cannot enter a cell holding a stationary shelf, a layer
    change is possible only in a cell without a stationary shelf, and a move
    off the grid does nothing. With ``layer_changes=False`` there are no
    ASCEND/DESCEND transitions (ground-only paths).

    With ``targets`` (a set of (x, y) cells at ground level, any direction) the
    search stops at the nearest target and returns its distance, or None if
    none is reachable. Without ``targets`` it returns a dict of distances to
    every reachable state.
    """
    rows, cols = shelf_cells.shape
    if compass:
        start = (*start[:3], 0)
    distance = {start: 0}
    queue = deque([start])
    while queue:
        state = queue.popleft()
        x, y, z, d = state
        if targets is not None and z == 0 and (x, y) in targets:
            return distance[state]
        step = distance[state] + 1
        if compass:
            following = []
            moves = _STEP.values()
        else:
            following = [(x, y, z, _TURN_LEFT[d]), (x, y, z, _TURN_RIGHT[d])]
            moves = (_STEP[d],)
        for dx, dy in moves:
            nx, ny = x + dx, y + dy
            if (0 <= nx < cols and 0 <= ny < rows
                    and not (loaded and z == 0 and shelf_cells[ny, nx])):
                following.append((nx, ny, z, d))
        if layer_changes and not shelf_cells[y, x]:
            following.append((x, y, 1 - z, d))
        for nxt in following:
            if nxt not in distance:
                distance[nxt] = step
                queue.append(nxt)
    return None if targets is not None else distance


@functools.lru_cache(maxsize=None)
def _free_diameter(rows, cols, compass=False):
    no_shelves = np.zeros((rows, cols), dtype=bool)
    largest = 0
    for x in range(cols):
        for y in range(rows):
            for z in (0, 1):
                for d in range(1 if compass else 4):
                    reached = action_distances(no_shelves, False, (x, y, z, d),
                                               compass=compass)
                    nearest = {}
                    for (tx, ty, tz, _), value in reached.items():
                        if tz == 0:
                            nearest[tx, ty] = min(value, nearest.get((tx, ty), value))
                    largest = max(largest, max(nearest.values()))
    return largest


def max_distance(warehouse):
    """Largest action distance from any state to any ground-level cell, without shelves.

    On the tiny map this is 22 with rotation actions. Loaded detours around
    stationary shelves can be longer; those distances are clipped to 1 after
    scaling.
    """
    return _free_diameter(*warehouse.grid_size, is_compass(warehouse))


def drone_potential(warehouse, agent):
    """Unscaled potential of one drone, in [-1, 1].

    - carrying a requested shelf: 1 - d / d_max, d the fewest actions to a goal
      cell;
    - otherwise: -d / d_max, d the fewest actions to a requested shelf that no
      drone carries, or d / d_max = 1 when carrying an unrequested shelf or when
      no such shelf exists or is reachable.

    Targets are at ground level (pickup and delivery both happen at z = 0).
    """
    requested = set(warehouse.request_queue)
    shelf = agent.carrying_shelf
    if shelf is not None and shelf not in requested:
        return -1.0
    loaded = shelf is not None
    if loaded:
        targets = set(warehouse.goals)
    else:
        carried = {a.carrying_shelf for a in warehouse.agents if a.carrying_shelf}
        targets = {(s.x, s.y) for s in requested if s not in carried}
    distance = None
    if targets:
        distance = action_distances(stationary_shelf_cells(warehouse), loaded,
                                    (agent.x, agent.y, agent.z, agent.dir.value), targets,
                                    is_compass(warehouse))
    scaled = 1.0 if distance is None else min(1.0, distance / max_distance(warehouse))
    return (1.0 if loaded else 0.0) - scaled


class PotentialShaping(gym.Wrapper):
    """Add F(s, s') = gamma * Phi(s') - Phi(s) to each drone's reward.

    Phi is ``scale`` times ``drone_potential``. Phi(s') is 0 when the episode
    terminates and the potential of the actual next state when it is
    truncated. The per-drone shaping terms are reported in
    ``info["shaping_rewards"]`` so the unshaped reward can be recovered.
    """

    def __init__(self, env, scale, gamma):
        super().__init__(env)
        if scale < 0:
            raise ValueError("shaping scale must be non-negative")
        self.scale = scale
        self.gamma = gamma
        self.potentials = None

    def _potentials(self):
        warehouse = self.env.unwrapped
        return [self.scale * drone_potential(warehouse, agent) for agent in warehouse.agents]

    def reset(self, **kwargs):
        result = self.env.reset(**kwargs)
        self.potentials = self._potentials()
        return result

    def step(self, actions):
        observation, rewards, terminated, truncated, info = self.env.step(actions)
        following = [0.0] * len(rewards) if terminated else self._potentials()
        shaping = [self.gamma * after - before
                   for before, after in zip(self.potentials, following)]
        self.potentials = following
        info = dict(info)
        info["shaping_rewards"] = tuple(shaping)
        return (observation, [r + f for r, f in zip(rewards, shaping)],
                terminated, truncated, info)


class NormalizeObservation(gym.ObservationWrapper):
    """Divide each entry of the centralized observation by its own upper bound.

    ``CentralizedWarehouse`` declares one shared upper bound for every entry
    (the largest of grid size, shelf count, step limit, ...), so the bounds are
    rebuilt per entry from its documented layout: layout maps 1; drone x, y, z,
    direction, carried shelf ID and delivery flag by the grid width - 1,
    height - 1, 1, 3, shelf count and 1; shelf x, y, request flag and carrier
    by width - 1, height - 1, 1 and drone count; the step, inactivity and
    delivery counters by their limits; the optional request and task-target
    features (offsets already in [-1, 1], flags) and action mask by 1. Entries equal to
    -1 mark a limit that is switched off (or an offset of -1, which is already
    scaled); they are kept at -1.
    """

    def __init__(self, env):
        super().__init__(env)
        centralized = env
        while not hasattr(centralized, "_shelf_count"):
            centralized = centralized.env
        warehouse = env.unwrapped
        rows, cols = warehouse.grid_size
        bounds = []
        if centralized.include_layout:
            bounds += [1] * (2 * rows * cols)
        bounds += [cols - 1, rows - 1, 1, 3, centralized._shelf_count, 1] * warehouse.n_agents
        bounds += [cols - 1, rows - 1, 1, warehouse.n_agents] * centralized._shelf_count
        bounds += [warehouse.max_steps or 1, warehouse.max_inactivity_steps or 1,
                   getattr(warehouse, "target_deliveries", None) or 1]
        if centralized.include_request_features:
            bounds += [1, 1, 1] * warehouse.n_agents
        if getattr(centralized, "include_task_target_features", False):
            # offset to the task target (already in [-1, 1]) and three phase flags
            bounds += [1] * 5 * warehouse.n_agents
        if centralized.include_action_mask:
            bounds += [1] * centralized.action_space.n
        self.bounds = np.asarray(bounds, dtype=np.float32)
        if self.bounds.shape != env.observation_space.shape:
            raise ValueError("observation layout does not match the warehouse")
        self.observation_space = gym.spaces.Box(low=-1, high=1, shape=self.bounds.shape,
                                                dtype=np.float32)

    def observation(self, observation):
        return np.where(observation == -1, -1, observation / self.bounds).astype(np.float32)


def step_shaping(info):
    """Total shaping reward of one centralized step (0 without shaping)."""
    return float(sum(info.get("shaping_rewards", ())))
