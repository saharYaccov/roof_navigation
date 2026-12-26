"""Finite-horizon UCT over the building simulator, with a spatial estimate beyond the horizon."""

from functools import lru_cache
from math import log, sqrt
from random import Random
from typing import NamedTuple

from environment.building import ACTIONS, GodsCube, destination, roof_distances

SIMULATIONS = 24
HORIZON = 10
EXPLORATION = 1.4


class SearchResult(NamedTuple):
    action: int
    visits: tuple
    means: tuple


def leaf_value(world, state):
    distance = (
        world.distance(state)
        if isinstance(world, GodsCube)
        else roof_distances(world).get(state.cell, world.limit)
    )
    return 20.0 - distance


def rollout_action(world, state, rng):
    legal = world.actions(state)
    if rng.random() < 0.15:
        return rng.choice(legal)
    if isinstance(world, GodsCube):
        return world.teacher(state)
    distances = roof_distances(world)

    def rank(action):
        if action in (0, 5) and state.clock < 0:
            return world.limit + 2
        target = destination(state.cell, action)
        return world.limit + 1 if world.unsafe(target, state.lava) else distances.get(target, world.limit)

    # WAIT is useful when the spatial route's next stair is closed.
    return min(legal, key=rank)


@lru_cache(maxsize=8192)
def search(world, state, rules, seed, prior=None):
    """The real game RNG is never consumed. Fully observed successor states include clock and lava."""
    rng = Random(f"{seed}:{state.cell}:{state.clock}:{state.lava}")
    tree = {}
    for _ in range(SIMULATIONS):
        current = state
        path = []
        expanded = done = False
        for depth in range(HORIZON):
            if expanded:
                action = rollout_action(world, current, rng)
                edge = None
            else:
                legal = world.actions(current)
                node = tree.setdefault((depth, current), {})
                unseen = [a for a in legal if a not in node]
                if unseen:
                    action = prior if depth == 0 and prior in unseen else rng.choice(unseen)
                    node[action] = [0, 0.0]
                    expanded = True
                else:
                    log_count = log(sum(count for count, _ in node.values()))

                    def uct(a):
                        n, total = node[a]
                        return total / n + EXPLORATION * sqrt(log_count / n)

                    action = max(legal, key=uct)
                edge = node[action]
            hop = world.step(current, action, rules, rng)
            path.append((edge, hop.reward))
            current, done = hop.next_state, hop.done
            if done:
                break
        value = 0.0 if done else leaf_value(world, current)
        for edge, reward in reversed(path):
            value += reward
            if edge is not None:
                edge[0] += 1
                edge[1] += value
    root = tree[0, state]
    winner = max(root, key=lambda a: (root[a][0], root[a][1] / root[a][0], a == prior))
    return SearchResult(
        winner,
        tuple(root.get(a, (0, 0.0))[0] for a in range(len(ACTIONS))),
        tuple(root[a][1] / root[a][0] if a in root else None for a in range(len(ACTIONS))),
    )


def load_project_priors():
    import orjson

    from paths import POLICY_DIR

    records = orjson.loads((POLICY_DIR / "mcts_policies.json").read_bytes())
    return {name: record["policy"] for name, record in records.items()}
