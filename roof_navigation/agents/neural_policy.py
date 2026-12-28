"""Supervised, seven-action navigation policy. The route teacher is used only during fitting."""

from dataclasses import dataclass
from random import Random

import numpy as np
import orjson

from environment.building import ACTIONS, destination
from environment.cube_rules import CubeState
from paths import POLICY_DIR

HIDDEN = (48, 40, 32, 24, 20)
BUNDLE = "neural_policies.json"
FORMAT = "next-action-mlp-v1"
INPUT_SIZE = 13 + 2 * len(ACTIONS)


def inputs(world, state):
    z, r, c = state.cell
    target = world.waypoint(state)
    dr, dc = target[1] - r, target[2] - c
    scale = world.size - 1
    legal = world.actions(state)
    # Cube stairs are always open. Use the gate-status input for roof-budget readiness.
    ready = world.roof_budget_ready(state) if isinstance(state, CubeState) else state.clock > 0
    return [
        *(int(z == floor) for floor in range(4)),
        r / scale,
        c / scale,
        dr / scale,
        dc / scale,
        np.sign(dr),
        np.sign(dc),
        state.clock / 20,
        int(ready),
        int(state.cell == target),
        *(int(a in legal) for a in range(len(ACTIONS))),
        *(
            int(a in legal and world.unsafe(destination(state.cell, a), state.lava))
            for a in range(len(ACTIONS))
        ),
    ]


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -50, 50)))


@dataclass
class NeuralPolicy:
    weights: list
    biases: list

    @classmethod
    def from_record(cls, record):
        if isinstance(record, cls):
            return record
        if record.get("format") != FORMAT or record.get("actions") != list(ACTIONS):
            raise ValueError("Incompatible next-action network")
        weights = [np.asarray(w, dtype=np.float32) for w in record["weights"]]
        biases = [np.asarray(b, dtype=np.float32) for b in record["biases"]]
        sizes = (INPUT_SIZE, *HIDDEN, len(ACTIONS))
        shapes = list(zip(sizes, sizes[1:]))
        if (
            [w.shape for w in weights] != shapes
            or [b.shape for b in biases] != [(n,) for n in sizes[1:]]
            or not all(np.isfinite(p).all() for p in weights + biases)
        ):
            raise ValueError("Invalid next-action network parameters")
        return cls(weights, biases)

    def forward(self, x):
        activations = [x]
        for i, (weights, bias) in enumerate(zip(self.weights, self.biases)):
            linear = activations[-1] @ weights + bias
            activations.append(np.maximum(linear, 0) if i < 4 else sigmoid(linear))
        return activations

    def action(self, world, state):
        scores = self.forward(np.asarray(inputs(world, state), dtype=np.float32))[-1]
        return max(world.actions(state), key=scores.__getitem__)


def examples(world, rules, seed):
    rng = Random(seed)
    cells = sorted(world.cells - {world.goal})
    cells = rng.sample(cells, min(1500, len(cells)))
    span = 8 if rules.random_clock else rules.span
    examples = []
    for cell in cells:
        for sign in (-1, 1):
            clock = sign * rng.randint(1, span)
            history = 0
            if world.lava_index and rng.random() < 0.35:
                index = rng.randrange(len(world.lava_index))
                history = rng.randint(1, 3) << (2 * index)
            state = world.example_state(cell, clock, history)
            examples.append((inputs(world, state), world.teacher(state)))
    # Give complete trajectories sufficient weight, including rare staircase and WAIT decisions.
    for case in range(8):
        environment = Random(seed + case)
        state = world.initial(rules, environment)
        for _ in range(world.limit):
            action = world.teacher(state)
            examples.append((inputs(world, state), action))
            hop = world.step(state, action, rules, environment)
            if hop.done:
                break
            state = hop.next_state
    x, y = zip(*examples)
    return np.asarray(x, dtype=np.float32), np.asarray(y, dtype=int)


def fit_neural(world, rules, seed, *, epochs=100, on_epoch=None):
    x, y = examples(world, rules, seed)
    rng = np.random.default_rng(seed % (2**64))
    sizes = (x.shape[1], *HIDDEN, len(ACTIONS))
    weights = [
        (rng.standard_normal((a, b)) * np.sqrt(2 / a)).astype(np.float32) for a, b in zip(sizes, sizes[1:])
    ]
    biases = [np.zeros(size, dtype=np.float32) for size in sizes[1:]]
    network = NeuralPolicy(weights, biases)
    params = weights + biases
    first = [np.zeros_like(p) for p in params]
    second = [np.zeros_like(p) for p in params]
    targets = np.eye(len(ACTIONS), dtype=np.float32)[y]
    history = []
    tick = 0
    for epoch in range(epochs):
        order = rng.permutation(len(x))
        loss = 0.0
        for start in range(0, len(x), 128):
            ids = order[start : start + 128]
            activations = network.forward(x[ids])
            predictions = activations[-1]
            labels = targets[ids]
            clipped = np.clip(predictions, 1e-7, 1 - 1e-7)
            loss -= float((labels * np.log(clipped) + (1 - labels) * np.log1p(-clipped)).sum())
            delta = (predictions - labels) / (len(ids) * len(ACTIONS))
            dw, db = [], []
            for layer in reversed(range(len(weights))):
                previous = activations[layer]
                dw.append(previous.T @ delta)
                db.append(delta.sum(axis=0))
                if layer:
                    derivative = previous * (1 - previous) if layer == 5 else (previous > 0)
                    delta = (delta @ weights[layer].T) * derivative
            tick += 1
            for param, m, v, grad in zip(params, first, second, dw[::-1] + db[::-1]):
                m *= 0.9
                m += 0.1 * grad
                v *= 0.999
                v += 0.001 * grad * grad
                param -= 0.003 * (m / (1 - 0.9**tick)) / (np.sqrt(v / (1 - 0.999**tick)) + 1e-8)
        history.append(loss / (len(x) * len(ACTIONS)))
        if on_epoch:
            on_epoch(len(history), epochs)
    return dict(
        format=FORMAT,
        actions=list(ACTIONS),
        hidden=list(HIDDEN),
        activations=["relu"] * 4 + ["sigmoid", "sigmoid"],
        seed=seed,
        building=world.name,
        rules=vars(rules),
        epochs=epochs,
        examples=len(x),
        loss="binary cross entropy",
        epoch_loss=history,
        weights=[w.tolist() for w in weights],
        biases=[b.tolist() for b in biases],
    )


def load_project_networks():
    data = orjson.loads((POLICY_DIR / BUNDLE).read_bytes())
    return {name: NeuralPolicy.from_record(record) for name, record in data.items()}
