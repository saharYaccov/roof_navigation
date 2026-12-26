"""Policy compatibility, independent post-training tests and scoring of the displayed outcome."""

import json
from random import Random
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from agents.model_catalog import NAMES
from agents.navigation import key, rollout
from agents.neural_policy import BUNDLE, HIDDEN, NeuralPolicy, inputs
from environment.building import ACTIONS, BUILDINGS, DEFAULT, Rules, State
from paths import POLICY_DIR
from training.training_metrics import (
    mean_rl_score,
    score_explanation,
    sequential_comparison,
    weighted_scores,
)


class NavigationResultsTests(TestCase):
    def test_network_uses_five_hidden_layers_and_a_legal_frozen_decision(self):
        record = json.loads((POLICY_DIR / BUNDLE).read_bytes())[DEFAULT.name]
        model = NeuralPolicy.from_record(record)
        state = DEFAULT.initial(Rules(), Random(7))
        layers = model.forward(np.asarray(inputs(DEFAULT, state), dtype=np.float32))
        self.assertEqual([len(a) for a in layers[1:-1]], list(HIDDEN))
        self.assertEqual(record["activations"], ["relu"] * 4 + ["sigmoid"] * 2)
        self.assertEqual(len(layers[-1]), len(ACTIONS))
        self.assertTrue(np.all((layers[-1] >= 0) & (layers[-1] <= 1)))
        with patch.object(DEFAULT, "teacher", side_effect=AssertionError("teacher consulted at inference")):
            frames = rollout(DEFAULT, "Neural", {"Neural": model}, Rules(), 7)
        self.assertEqual(frames[-1].event, "success")
        self.assertTrue(all(f.action in DEFAULT.candidates(prev.cell) for prev, f in zip(frames, frames[1:])))
        with self.assertRaises(ValueError):
            NeuralPolicy.from_record(dict(record, actions=list(ACTIONS)[::-1]))

    def test_ordered_same_seed_tests_report_pass_fail_and_missing(self):
        rules = Rules()
        oracle = rollout(DEFAULT, "BFS", {}, rules, 7)
        optimal = {key(p.state): f.action for p, f in zip(oracle, oracle[1:])}
        waiting = {key(State(DEFAULT.start, clock)): 6 for clock in [*range(-5, 0), *range(1, 6)]}
        order = []
        summary = sequential_comparison(
            DEFAULT,
            rules,
            7,
            {"Q": (optimal, "trained", False), "Dyna": (waiting, "trained", False)},
            progress=order.append,
        )
        self.assertEqual(order, list(NAMES.values()))
        good, bad, missing = summary["results"][:3]
        self.assertEqual((good["passed"], bad["passed"], missing["passed"]), (True, False, None))
        self.assertEqual(bad["steps"], DEFAULT.limit)
        self.assertIn("Wait actions: 112.", bad["explanation"])
        self.assertIn("reached the roof goal", good["explanation"])
        self.assertGreaterEqual(good["seconds"], good["steps"] * 0.55 / 1000)
        self.assertEqual([r["seed"] for r in summary["runs"].values()], [7, 7])

    def test_failure_overrides_earlier_wins_and_supervised_is_excluded_from_mean(self):
        stats = {"Q": (4, 2, 30), "MC": (2, 2, 60), "Forest": (2, 1, 20)}
        for terminal in ("step_limit", "destroyed", "abandoned"):
            scores = weighted_scores(
                stats, {"Q": terminal, "MC": "success", "Forest": terminal, "Neural": "unavailable"}
            )
            self.assertEqual(scores, {"Q": 0.0, "MC": 85.0, "Forest": 0.0, "Neural": None})
            self.assertEqual(mean_rl_score(scores), 42.5)
            self.assertIn("0/100", score_explanation("Q", terminal, 0.0, stats, "training episodes"))
        self.assertIsNone(weighted_scores(stats, {"Forest": "success"})["Forest"])
        self.assertIsNone(weighted_scores(stats, {})["Q"])

    def test_uct_samples_children_and_keeps_the_real_clock_separate(self):
        from agents.mcts import SIMULATIONS, search
        from agents.navigation import frozen_action
        from agents.rl_agent import TabularLearner

        world = BUILDINGS["Cedar Atrium"]
        rules = Rules(5, True)
        learner = TabularLearner("MCTS", 7, world, rules)
        cell = world.stairs[0][0]
        state = State(cell, -1)
        before = learner.environment.getstate()
        result = learner.root_search(state)
        self.assertEqual(learner.environment.getstate(), before)
        self.assertEqual(sum(result.visits), SIMULATIONS)
        for a in world.candidates(cell):
            self.assertGreater(result.visits[a], 0)
            self.assertIsNotNone(result.means[a])
        self.assertEqual(result.visits[result.action], max(result.visits))
        self.assertEqual(
            result.action, frozen_action(world, "MCTS", {"MCTS": {}}, state, None, rules=rules, seed=7)
        )
        self.assertEqual(learner.policy(state, 0.0)[result.action], 1.0)
        self.assertGreater(learner.policy(state, 0.2)[world.candidates(cell)[0]], 0.0)
        _, _, update = learner.interact(state, last_step=True)
        self.assertNotEqual(update.before, update.after)
        self.assertEqual(search(world, state, rules, 7), result)
