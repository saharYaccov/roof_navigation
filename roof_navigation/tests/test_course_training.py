"""Model targets, complete journals and stopping behavior at real public entry points."""

import gzip
import json
from dataclasses import replace
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from agents.rl_agent import ALPHA, GAMMA, TabularLearner, epsilon
from environment.building import DEFAULT, Rules
from training.auto_train import DEFAULT_CONFIG, Settings, read_model, train
from training.training_metrics import convergence_check, measure_run, weighted_scores
from ui.learning_view import comparison_plot


class CourseTrainingTests(TestCase):
    def test_updates_match_targets_and_sampled_actions(self):
        state = DEFAULT.initial(Rules(), Random(7))
        for method in ("Sarsa", "Expected", "Double", "MC", "ReplayQ"):
            learner = TabularLearner(method)
            with self.subTest(method=method):
                action, hop, u = learner.interact(state)
                self.assertEqual(action, u.action)
                if method == "Sarsa":
                    pick = learner.pending[0]
                    self.assertEqual(learner.interact(hop.next_state)[0], pick)
                elif method == "Expected":
                    policy = learner.policy(hop.next_state, epsilon(1))
                    self.assertAlmostEqual(
                        u.target,
                        hop.reward + GAMMA * sum(p * learner.q[hop.next_state][a] for a, p in policy.items()),
                    )
                elif method == "Double":
                    self.assertEqual(u.direct, ALPHA * hop.reward / 2)
                elif method == "MC":
                    self.assertEqual(u.direct, 0)
                    learner.finish_episode()
                    self.assertEqual(learner.q[state][action], ALPHA * hop.reward)
                else:
                    self.assertEqual(len(learner.memory), 1)
                    self.assertIsNotNone(u.planned)

    def test_expected_and_double_use_their_own_bootstrap(self):
        state = DEFAULT.initial(Rules(), Random(7))
        hop = DEFAULT.step(state, 6, Rules(), Random(7))
        nxt = hop.next_state
        legal = DEFAULT.candidates(nxt.cell)
        learner = TabularLearner("Expected")
        learner.q[nxt][legal[0]] = 4.0
        target = learner.direct_update(state, 6, hop, False)
        prob = 1 - epsilon(0) + epsilon(0) / len(legal)
        self.assertAlmostEqual(target, hop.reward + GAMMA * 4 * prob)
        learner = TabularLearner("Double")
        a, b = legal[:2]
        learner.tables[0][nxt][a] = 8.0
        learner.tables[1][nxt][a] = 2.0
        learner.tables[1][nxt][b] = 10.0
        with patch.object(learner.planner, "randrange", return_value=0):
            target = learner.direct_update(state, 6, hop, False)
        self.assertAlmostEqual(target, hop.reward + GAMMA * 2.0)
        self.assertEqual(learner.tables[1][state][6], 0.0)

    def test_journal_resume_and_stop_mid_batch(self):
        cfg = replace(Settings.read(DEFAULT_CONFIG), algorithm="Dyna-Q+", checkpoint_every=20, total_steps=35)
        with TemporaryDirectory() as root:
            result = train(cfg, root)
            file = Path(result["journal"])
            committed = file.stat().st_size
            with file.open("ab") as stream:
                stream.write(b"uncommitted tail")
            with patch("training.auto_train.convergence_check", return_value=(True, [{"seed": cfg.seed}])):
                result = train(replace(cfg, total_steps=1000), root)
            saved = read_model(cfg, root)
            self.assertTrue(saved["converged"])
            self.assertLess(saved["steps"], 1000)
            self.assertGreater(saved["steps"], 35)
            self.assertGreater(file.stat().st_size, committed)
            with gzip.open(file, "rt") as stream:
                lines = list(stream)
            decisions = [json.loads(s.split("\t", 1)[1]) for s in lines if s.startswith("DECISION\t")]
            self.assertEqual([d["tick"] for d in decisions], list(range(1, saved["steps"] + 1)))
            self.assertEqual(sum(s.startswith("PLAN\t") for s in lines), 10 * saved["steps"])
            self.assertTrue(any(s.startswith("EVALUATION\t") for s in lines))
            self.assertEqual(train(replace(cfg, total_steps=2000), root)["new_steps"], 0)

    def test_policy_validation_and_time_series(self):
        agent = TabularLearner("Q", rules=Rules())
        self.assertFalse(convergence_check(agent, 7)[0])
        from agents.navigation import key, rollout

        oracle = rollout(DEFAULT, "BFS", {}, Rules(), 7)
        for prev, nxt in zip(oracle, oracle[1:]):
            agent.q[prev.state][nxt.action] = 2
        self.assertTrue(convergence_check(agent, 7)[0])
        table = {key(s): agent.greedy(s)[0] for s in agent.q}
        run = measure_run(DEFAULT, "Q", {"Q": table}, Rules(), 7, transfer=False)
        self.assertEqual((run["seconds"][0], run["distance"][-1], run["outcome"]), (0.0, 0, "success"))
        self.assertTrue(all(a < b for a, b in zip(run["seconds"], run["seconds"][1:])))
        self.assertEqual(len(run["trajectory"]), run["steps"] + 1)
        fig = comparison_plot({"Q": run})
        self.assertEqual(tuple(fig.axes[0].get_xlim()), (0.0, run["seconds"][-1]))
        self.assertEqual(list(fig.axes[0].lines[0].get_xdata()), run["seconds"])
        self.assertEqual(
            weighted_scores({"Q": (4, 2, 30), "MC": (2, 2, 60), "Forest": (2, 2, 10)}),
            {"Q": 65.0, "MC": 85.0, "Forest": None},
        )
