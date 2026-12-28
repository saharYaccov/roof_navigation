"""Four floor grids, stair clocks and episode-local hazard state."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from functools import cache, lru_cache
from typing import NamedTuple

from environment.cube_rules import PERIOD, SIZE, CubeState, Motion, swap_pairs, turn

Cell = tuple[int, int, int]
ACTIONS = ("UP", "E", "N", "S", "W", "DOWN", "WAIT")
DELTAS = ((1, 0, 0), (0, 0, 1), (0, -1, 0), (0, 1, 0), (0, 0, -1), (-1, 0, 0), (0, 0, 0))
WAIT = 6
MIN_SPAN, MAX_SPAN = 1, 20
# Optional shaping reward per floor climbed. Descending, or falling, costs the same amount.
FLOOR_BONUS = 5.0


@dataclass(frozen=True)
class Rules:
    span: int = 5
    random_clock: bool = False
    random_phase: bool = False
    floor_bonus: bool = False

    def __post_init__(self):
        if not MIN_SPAN <= self.span <= MAX_SPAN:
            raise ValueError("Stair interval must be between 1 and 20.")
        if self.random_clock and self.random_phase:
            raise ValueError("Use either random clock durations or random starting phases, not both.")

    def shaping(self, floor_before, floor_after):
        """Potential-based floor reward: +FLOOR_BONUS per floor up, -FLOOR_BONUS per floor down.

        A climb followed by a descent earns nothing, so the bonus cannot be farmed on the stairs.
        """
        return FLOOR_BONUS * (floor_after - floor_before) if self.floor_bonus else 0.0

    def phases(self):
        """All positions in a fixed closed/open cycle, from fully closed through fully open."""
        return tuple(range(-self.span, 0)) + tuple(range(self.span, 0, -1))

    def initial_phase(self, rng):
        if self.random_phase:
            return rng.choice(self.phases())
        return -self.duration(rng)

    def duration(self, rng):
        return rng.randint(4, 8) if self.random_clock else self.span

    def advance(self, clock, rng):
        if clock == -1:
            return self.duration(rng)
        if clock == 1:
            return -self.duration(rng)
        return clock + (1 if clock < 0 else -1)


class State(NamedTuple):
    """A Markov state. The stairs are closed while clock < 0. `lava` holds the entry count of each tile, 2 bits each."""

    cell: Cell
    clock: int
    lava: int = 0


class Transition(NamedTuple):
    next_state: State
    reward: float
    done: bool
    blocked: bool
    event: str
    entered: Cell


@dataclass(frozen=True)
class Frame:
    state: State
    action: int | None = None
    blocked: bool = False
    reward: float = 0.0
    event: str = "start"
    entered: Cell | None = None

    @property
    def cell(self):
        return self.state.cell

    @property
    def phase(self):
        return self.state.clock


def destination(cell, action):
    z, r, c = cell
    dz, dr, dc = DELTAS[action]
    return z + dz, r + dr, c + dc


class Building:
    """One map: its cells, stairs, traps and lava, and the transition and reward rules."""

    def __init__(self, name, stage, floors, landings):
        self.name, self.stage, self.floors = name, stage, tuple(tuple(f) for f in floors)
        self.size = len(floors[0])
        self.limit = max(96, self.size * 14)
        self.cells = frozenset(
            (z, r, c)
            for z, f in enumerate(floors)
            for r, row in enumerate(f)
            for c, ch in enumerate(row)
            if ch not in "#B"
        )
        (self.start,) = self.locations("S")
        (self.goal,) = self.locations("G")
        self.stairs = tuple(((z, r, c), (z + 1, r, c)) for z, (r, c) in enumerate(landings))
        self.edges = frozenset(self.stairs + tuple((b, a) for a, b in self.stairs))
        self.traps = frozenset(self.locations("T"))
        self.lava_index = {cell: i for i, cell in enumerate(self.locations("L"))}
        for low, high in self.stairs:
            assert low in self.cells and high in self.cells
        for z, r, c in self.traps | self.lava_index.keys():
            assert z == 0 or ((z - 1, r, c) in self.cells and self.tile((z - 1, r, c)) not in "LT")
        self.q_slots = self.budget_limit(Rules())

    def budget_limit(self, rules):
        # The UI budget uses the positional clock table; lava history is allocated sparsely.
        return (len(self.cells) - 1) * (16 if rules.random_clock else 2 * rules.span) * len(ACTIONS)

    def __deepcopy__(self, memo):
        return self

    def tile(self, cell):
        z, r, c = cell
        return self.floors[z][r][c]

    def locations(self, ch):
        return [
            (z, r, c)
            for z, f in enumerate(self.floors)
            for r, row in enumerate(f)
            for c, t in enumerate(row)
            if t == ch
        ]

    def initial(self, rules, rng, clock_phase=None):
        if rules.random_clock and self.stage < 3:
            raise ValueError("Random stairs are available on stages 3 and 4.")
        if rules.random_phase and self.stage not in (1, 2, 3, 4):
            raise ValueError("Random starting phases are available on the four stair-clock maps.")
        if clock_phase is not None:
            if clock_phase not in rules.phases():
                raise ValueError(f"Clock phase must be one of {rules.phases()}.")
            return State(self.start, clock_phase)
        return State(self.start, rules.initial_phase(rng))

    @cache
    def candidates(self, cell):
        if cell == self.goal or cell[0] < 0:
            return ()
        return tuple(
            a
            for a in range(7)
            if destination(cell, a) in self.cells
            and (a not in (0, 5) or (cell, destination(cell, a)) in self.edges)
        )

    def idle_model_state(self, state, observed):
        return State(state.cell, observed.clock, state.lava)

    def example_state(self, cell, clock, history=0):
        return State(cell, clock, history)

    def actions(self, state):
        """Legal actions in this state. Closed stairs stay legal, and trying them costs a turn."""
        return self.candidates(state.cell)

    def waypoint(self, state):
        z = state.cell[0]
        return self.goal if z == self.goal[0] else self.stairs[z][0]

    def visits(self, cell, history):
        return (history >> (2 * self.lava_index[cell])) & 3

    def step(self, s, a, rules, rng):
        """Apply one action: move, resolve lava and traps, advance the clock and compute the reward."""
        if a not in self.candidates(s.cell):
            raise ValueError(f"Unavailable action {a} at {s.cell}")
        target = destination(s.cell, a)
        blocked = a in (0, 5) and s.clock < 0
        if blocked:
            target = s.cell
        entered = target
        history = s.lava
        event = "blocked" if blocked else ("wait" if a == WAIT else "move")
        if target != s.cell:
            fall = target in self.traps
            if target in self.lava_index:
                # The third entry to a lava tile collapses it.
                visits = self.visits(target, history)
                if visits < 3:
                    history += 1 << (2 * self.lava_index[target])
                fall = visits >= 2
                event = "lava_visit" if not fall else "lava_fall"
            elif fall:
                event = "trap_fall"
            if fall:
                # A fall lands one floor below; from the ground floor it destroys the agent.
                z, r, c = target
                target = (z - 1, r, c)
                if z == 0:
                    event = "destroyed"
        if target == self.goal:
            event = "success"
        done = event in ("success", "destroyed")
        # -1 per step, -0.25 for a blocked stair, +20 on the roof, -60 when destroyed, plus the optional floor bonus.
        reward = (
            -1.0
            - 0.25 * blocked
            + 20 * (event == "success")
            - 60 * (event == "destroyed")
            + rules.shaping(s.cell[0], target[0])
        )
        return Transition(
            State(target, rules.advance(s.clock, rng), history), reward, done, blocked, event, entered
        )

    def unsafe(self, cell, history):
        return cell in self.traps or (cell in self.lava_index and self.visits(cell, history) >= 2)

    @lru_cache(maxsize=128)
    def floor_distances(self, z, unsafe_lava):
        """Reverse spatial BFS to this floor's sole exit, avoiding known holes."""
        goal = self.goal if z == 3 else self.stairs[z][0]
        distances = {goal: 0}
        queue = deque([goal])
        while queue:
            cell = queue.popleft()
            for a in (1, 2, 3, 4):
                nxt = destination(cell, a)
                if (
                    nxt in self.cells
                    and nxt not in self.traps
                    and nxt not in unsafe_lava
                    and nxt not in distances
                ):
                    distances[nxt] = distances[cell] + 1
                    queue.append(nxt)
        return distances

    def holes(self, s):
        return frozenset(c for c in self.lava_index if c[0] == s.cell[0] and self.visits(c, s.lava) >= 2)

    def teacher(self, s):
        """The optional guide: the next step of the shortest path to this floor's staircase, waiting for it to open."""
        z = s.cell[0]
        if z < 3 and s.cell == self.stairs[z][0]:
            return 0 if s.clock > 0 else WAIT
        dist = self.floor_distances(z, self.holes(s))
        return min(
            (a for a in (1, 2, 3, 4, WAIT) if a in self.candidates(s.cell)),
            key=lambda a: dist.get(destination(s.cell, a), 10**8),
        )

    def dfs_floor(self, s):
        target = self.goal if s.cell[0] == 3 else self.stairs[s.cell[0]][0]
        parents = {s.cell: None}
        stack = [s.cell]
        while stack:
            cell = stack.pop()
            if cell == target:
                path = []
                while parents[cell] is not None:
                    cell, a = parents[cell]
                    path.append(a)
                return list(reversed(path))
            for a in (4, 3, 2, 1):
                nxt = destination(cell, a)
                if nxt in self.cells and nxt not in parents and not self.unsafe(nxt, s.lava):
                    parents[nxt] = (cell, a)
                    stack.append(nxt)
        return []


def make_map(stage, n, name):
    if stage == 1:
        original = (
            ("#####", "....#", "##..#"),
            ("#...#", "..#..", "#...#"),
            ("#...#", "..#..", "#...#"),
            ("#####", "#...#", "#####"),
        )
        layers = [[[f[r * 3 // n][c * 5 // n] for c in range(n)] for r in range(n)] for f in original]
        stairs = [(4, 2), (4, 5), (4, 2)]
        start, goal = (3, 0), (4, 6)
    else:
        layers = [[list("." * n) for _ in range(n)] for _ in range(4)]
        start, goal = (1, 1), (n - 2, n - 2)
        stairs = [(1, n - 2), (n - 2, 2), (2, n - 3)]
        for z, f in enumerate(layers):
            for r in range(n):
                for c in range(n):
                    if r in (0, n - 1) or c in (0, n - 1):
                        f[r][c] = "#"
            # Changing doorway positions distinguish the four floor plans.
            for r in range(2, n - 2):
                if abs(r - (3 if z % 2 else n - 5)) > 1:
                    f[r][n // 2] = "#"
            for r in range(1, 1 + max(2, n // 12)):
                for c in range(n // 3, n // 3 + max(2, n // 12)):
                    f[r][c] = "B"
            for r in range(n // 3, n - 3, max(5, n // 7)):
                for c in range(3 + (z % 2), n - 3, max(6, n // 5)):
                    for dr, dc in ((0, 0), (0, 1), (1, 0), (1, 1)):
                        f[r + dr][c + dc] = "B"
        if stage == 4:
            # Olympus has four courtyards separated by galleries with alternating gates.
            stairs = [(n - 5, 5), (5, n - 5), (n - 6, n - 6)]
            goal = (3, 3)
            for z, f in enumerate(layers):
                for r in (n // 4, 3 * n // 4):
                    for c in range(2, n - 2):
                        if abs(c - (8 + z * 6)) > 2 and abs(c - (n - 10 - z * 3)) > 2:
                            f[r][c] = "#"
        if stage >= 3:
            for r, c in [(4, 5), (n // 2, 4), (n - 6, n // 2 + 4)]:
                layers[2][r][c] = "T"
                layers[1][r][c] = "."
        if stage == 4:
            for z, r, c in [(0, 1, 2), (0, 6, 4), (1, 5, 8), (1, n - 7, 6), (2, 7, 9), (3, 4, 10)]:
                layers[z][r][c] = "L"
                if z:
                    layers[z - 1][r][c] = "."
    for z, (r, c) in enumerate(stairs):
        layers[z][r][c] = layers[z + 1][r][c] = "."
    layers[0][start[0]][start[1]] = "S"
    layers[3][goal[0]][goal[1]] = "G"
    return Building(name, stage, [["".join(row) for row in f] for f in layers], stairs)


COURSE_BUILDINGS = {
    b.name: b
    for b in (
        make_map(1, 8, "Moss Court"),
        make_map(2, 16, "Fern Gallery"),
        make_map(3, 32, "Cedar Atrium"),
        make_map(4, 64, "Olympus Citadel"),
    )
}


class GodsCube(Building):
    """Three open layers. Fixtures turn with their layer, while swaps exchange material tiles."""

    lower_limit = 112

    def __init__(self):
        stairs = [(1, 6), (5, 2)]
        roof_row, roof_col = stairs[-1]
        corners = ((r, c) for r in (0, SIZE - 1) for c in (0, SIZE - 1))
        goal_row, goal_col = max(corners, key=lambda rc: abs(rc[0] - roof_row) + abs(rc[1] - roof_col))
        self.roof_distance = abs(goal_row - roof_row) + abs(goal_col - roof_col)
        floors = [[list("." * SIZE) for _ in range(SIZE)] for _ in range(3)]
        floors[0][0][0] = "S"
        floors[2][goal_row][goal_col] = "G"
        super().__init__("Gods' Cube", 5, [["".join(row) for row in layer] for layer in floors], stairs)
        self.limit = self.lower_limit + self.lower_limit // 2

    def initial(self, rules, rng):
        return CubeState(self.start)

    @lru_cache(maxsize=4)
    def landings(self, orientation):
        low = turn(self.stairs[0][0], orientation)
        return ((low, (1, *low[1:])), self.stairs[1])

    @lru_cache(maxsize=768)
    def _actions(self, cell, orientation):
        if cell == self.goal:
            return ()
        edges = self.landings(orientation)
        return tuple(
            a
            for a in range(7)
            if (a == 0 and any(cell == low for low, _ in edges))
            or (a == 5 and any(cell == high for _, high in edges))
            or (a not in (0, 5) and destination(cell, a) in self.cells)
        )

    def idle_model_state(self, state, observed):
        return state

    def example_state(self, cell, clock, history=0):
        return CubeState(cell, abs(clock), orientation=clock % 4)

    def exhausted(self, state):
        return (state.roof_budget >= 0 and state.roof_steps >= state.roof_budget) or (
            state.lower_steps >= self.lower_limit and state.cell[0] < 2
        )

    def actions(self, state):
        return () if self.exhausted(state) else self._actions(state.cell, state.orientation)

    def waypoint(self, state):
        z = state.cell[0]
        return self.goal if z == 2 else self.landings(state.orientation)[z][0]

    def distance(self, state):
        cell = state.cell
        total = 0
        for low, high in self.landings(state.orientation)[cell[0] :]:
            total += abs(low[1] - cell[1]) + abs(low[2] - cell[2]) + 1
            cell = high
        return total + abs(self.goal[1] - cell[1]) + abs(self.goal[2] - cell[2])

    def roof_budget_ready(self, state):
        if state.roof_budget >= 0:
            return state.roof_budget - state.roof_steps >= self.roof_distance
        # The action that takes the agent up still belongs to the lower layer.
        return (state.lower_steps + 1) // 2 >= self.roof_distance

    def teacher(self, state):
        if state.cell == self.waypoint(state):
            if state.cell[0] == 1 and not self.roof_budget_ready(state):
                return WAIT
            return 0
        _, r, c = state.cell
        _, tr, tc = self.waypoint(state)
        if r != tr:
            return 3 if r < tr else 2
        return 1 if c < tc else 4

    def step(self, state, action, rules, rng):
        if action not in self.actions(state):
            raise ValueError(f"Unavailable cube action {action} at {state.cell}")
        entered = cell = destination(state.cell, action)
        steps = state.steps + 1
        roof_steps = state.roof_steps + int(state.cell[0] == 2)
        lower_steps = steps - roof_steps
        budget = state.roof_budget
        if budget < 0 and cell[0] == 2:
            budget = lower_steps // 2
        orientation = state.orientation
        right = left = 0
        stepped = CubeState(cell, steps, roof_steps, budget, orientation)
        if cell == self.goal:
            event = "success"
        elif self.exhausted(stepped):
            event = "step_limit"
        elif steps % PERIOD == 0 and cell[0] == 0:
            right, left = rng.randint(1, 6), rng.randint(1, 6)
            cell = turn(cell, right - left)
            orientation = (orientation + right - left) % 4
            event = "cube_turn"
        elif steps % PERIOD == 0 and cell[0] == 1:
            cell = Motion(pairs=swap_pairs(steps // PERIOD)).carry(cell)
            event = "cube_swap"
        else:
            event = "wait" if action == WAIT else "move"
        nxt = CubeState(cell, steps, roof_steps, budget, orientation, right, left)
        reward = (19.0 if event == "success" else -1.0) + rules.shaping(state.cell[0], cell[0])
        return Transition(nxt, reward, event in ("success", "step_limit"), False, event, entered)


CUBE = GodsCube()
BUILDINGS = {**COURSE_BUILDINGS, CUBE.name: CUBE}
DEFAULT = BUILDINGS["Moss Court"]


@lru_cache(maxsize=32)
def roof_distances(world, unsafe_lava=frozenset()):
    """Shortest traversable spatial path. Stairs open, traps excluded, fresh lava traversable."""
    distances = {world.goal: 0}
    queue = deque([world.goal])
    while queue:
        cell = queue.popleft()
        for action in range(6):
            nxt = destination(cell, action)
            if nxt in distances or nxt not in world.cells or nxt in world.traps or nxt in unsafe_lava:
                continue
            if action in (0, 5) and (cell, nxt) not in world.edges:
                continue
            distances[nxt] = distances[cell] + 1
            queue.append(nxt)
    return distances
