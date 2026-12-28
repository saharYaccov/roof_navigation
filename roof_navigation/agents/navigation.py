"""Generate physical trajectories using a frozen model or a search baseline."""

from collections import deque
from random import Random

from agents.mcts import search
from agents.neural_policy import NeuralPolicy
from environment.building import Frame, Rules
from environment.cube_rules import CubeState
from environment.missions import advance_frame


def key(s):
    z, r, c = s.cell
    if isinstance(s, CubeState):
        return "cube:" + ",".join(map(str, (*s.cell, *s[1:])))
    return f"{z},{r},{c},{s.clock},{s.lava}"


def frozen_policy(agent):
    return {
        key(s): agent.greedy(s)[0]
        for s, row in agent.q.items()
        if agent.method != "MCTS" or any(v != agent.initial_q for v in row)
    }


def features(world, s):
    z, r, c = s.cell
    target = world.waypoint(s)
    n = world.size - 1
    row = [
        z / 3,
        r / n,
        c / n,
        (target[1] - r) / n,
        (target[2] - c) / n,
        s.clock / 20,
        *(int(a in world.actions(s)) for a in range(7)),
    ]
    if isinstance(s, CubeState):
        row.append(int(world.roof_budget_ready(s)))
    return row


def predict(model, x):
    votes = [0.0] * 7
    for tree in model["trees"]:
        i = 0
        while tree["left"][i] != -1:
            i = tree["left"][i] if x[tree["feature"][i]] <= tree["cut"][i] else tree["right"][i]
        for action, prob in enumerate(tree["p"][i]):
            votes[action] += prob
    return votes


def frozen_action(world, method, profile, state, route, *, transfer=True, rules=Rules(), seed=7):
    """Choose one action. Search is reserved for the internal safe-route reference."""
    if method == "BFS":
        a = world.teacher(state)
    elif method == "MCTS":
        prior = profile[method].get(key(state))
        return search(world, state, rules, seed, prior).action
    elif method == "Neural":
        return NeuralPolicy.from_record(profile[method]).action(world, state)
    elif method == "Forest":
        pred = predict(profile[method], features(world, state))
        a = max(world.actions(state), key=lambda a: pred[a])
    else:
        table = profile[method]
        a = table.get(key(state))
        if a is None and transfer and not isinstance(state, CubeState):
            # Transfer a learned decision at the same position and gate status.
            a = table.get(key(state._replace(clock=5 if state.clock > 0 else -5, lava=0)))
        if a is None:
            a = world.actions(state)[0]
    return a


def rollout(world, method, profile, rules, seed, start=None, *, transfer=True):
    if method == "Neural":
        profile = {method: NeuralPolicy.from_record(profile[method])}
    rng = Random(seed)
    state = start if start is not None else world.initial(rules, rng)
    frames = [Frame(state)]
    route = deque()
    for _ in range(world.limit):
        a = frozen_action(world, method, profile, state, route, transfer=transfer, rules=rules, seed=seed)
        hop = world.step(state, a, rules, rng)
        frames.append(advance_frame(a, hop))
        state = hop.next_state
        if hop.done:
            break
    return frames
