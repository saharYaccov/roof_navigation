"""Configurable hyperparameters, clock observations and the multi-seed experiment runner."""

import json
import tempfile
import unittest
from pathlib import Path

from agents.rl_agent import ALPHA, DEFAULT_HYPER, GAMMA, Hyper, TabularLearner, epsilon
from environment.building import COURSE_BUILDINGS, Rules, State
from experiments import RunSpec, plan, read_config, run_experiment, train_run

MOSS = COURSE_BUILDINGS["Moss Court"]


def train(agent, steps):
    rules = agent.rules
    state, length = MOSS.initial(rules, agent.environment), 0
    for _ in range(steps):
        _, hop, _ = agent.interact(state, capture=False, last_step=length + 1 == MOSS.limit)
        state, length = hop.next_state, length + 1
        if hop.done or length == MOSS.limit:
            state, length = MOSS.initial(rules, agent.environment), 0


class HyperparameterTests(unittest.TestCase):
    def test_defaults_match_original_constants(self):
        self.assertEqual((DEFAULT_HYPER.alpha, DEFAULT_HYPER.gamma), (ALPHA, GAMMA))
        for tick in (0, 1, 15000, 30000, 90000):
            self.assertEqual(DEFAULT_HYPER.epsilon(tick), epsilon(tick))

    def test_custom_epsilon_schedule(self):
        hp = Hyper(eps_start=0.5, eps_end=0.1, eps_decay=100)
        self.assertAlmostEqual(hp.epsilon(0), 0.5)
        self.assertAlmostEqual(hp.epsilon(50), 0.3)
        self.assertAlmostEqual(hp.epsilon(1000), 0.1)

    def test_invalid_values_are_rejected(self):
        for bad in (dict(alpha=0), dict(gamma=1.5), dict(eps_end=0.6), dict(planning_steps=-1)):
            with self.assertRaises(ValueError):
                Hyper(**bad)

    def test_alpha_and_gamma_reach_the_update(self):
        agent = TabularLearner("Q", 3, MOSS, Rules(), hyper=Hyper(alpha=0.5, gamma=0.5))
        s = MOSS.initial(Rules(), agent.environment)
        a = MOSS.actions(s)[0]
        nxt = MOSS.step(s, a, Rules(), agent.environment).next_state
        agent.q[nxt] = [2.0] * 7
        agent.backup(s, a, nxt, -1.0, False)
        self.assertAlmostEqual(agent.q[s][a], 0.5 * (-1 + 0.5 * 2))

    def test_dyna_without_planning_is_q_learning(self):
        q = TabularLearner("Q", 11, MOSS, Rules())
        dyna = TabularLearner("Dyna", 11, MOSS, Rules(), hyper=Hyper(planning_steps=0))
        train(q, 3000)
        train(dyna, 3000)
        self.assertEqual(dict(q.q), dict(dyna.q))


class ObservationTests(unittest.TestCase):
    def test_clock_views_share_rows(self):
        gate = TabularLearner("Q", 1, MOSS, Rules(), observe="gate")
        cell = MOSS.start
        gate.q[State(cell, -5)][1] = 3.0
        self.assertEqual(gate.q[State(cell, -2)][1], 3.0)
        self.assertNotEqual(gate.q[State(cell, 4)][1], 3.0)
        blind = TabularLearner("Q", 1, MOSS, Rules(), observe="none")
        blind.q[State(cell, -5)][1] = 3.0
        self.assertEqual(blind.q.get(State(cell, 4))[1], 3.0)
        self.assertIn(State(cell, 2), blind.q)

    def test_unknown_observation_is_rejected(self):
        with self.assertRaises(ValueError):
            TabularLearner("Q", 1, MOSS, Rules(), observe="half")


class ExperimentTests(unittest.TestCase):
    def test_run_is_reproducible(self):
        spec = RunSpec("Moss Court", "Dyna", 5, 3000, 1000, Hyper())
        first, second = train_run(spec), train_run(spec)
        self.assertEqual(first["curve"], second["curve"])
        self.assertEqual([row["step"] for row in first["curve"]], [1000, 2000, 3000])

    def test_plan_skips_irrelevant_settings_and_shares_runs(self):
        cfg = dict(
            buildings=["Moss Court"],
            methods=["Q", "Dyna"],
            seeds=[1, 2],
            steps=10,
            eval_every=5,
            base={},
            sweeps={"planning_steps": [0, 10], "alpha": [0.1, 0.2]},
        )
        specs, groups = plan(cfg)
        self.assertEqual({g["method"] for g in groups if g["sweep"] == "planning_steps"}, {"Dyna"})
        # Distinct settings per seed: Dyna n=0, Dyna default (n=10, alpha=0.2, shared by both sweeps),
        # Dyna alpha=0.1, Q default and Q alpha=0.1.
        self.assertEqual(len(specs), 2 * 5)

    def test_end_to_end_with_tables_and_figures(self):
        with tempfile.TemporaryDirectory() as d:
            config = Path(d) / "tiny.json"
            config.write_text(
                json.dumps(
                    dict(
                        name="tiny",
                        buildings=["Moss Court"],
                        methods=["Q"],
                        seeds=[1, 2],
                        steps=400,
                        eval_every=200,
                        base={},
                        sweeps={"guide": [False, True]},
                    )
                )
            )
            read_config(config)
            out = run_experiment(config, Path(d) / "out", workers=1)
            from training.experiment_plots import plot_all

            made = plot_all(out)
            self.assertTrue(all(Path(p).exists() for p in made))
            self.assertTrue((out / "summary.csv").read_text().count("\n") == 3)

    def test_config_rejects_unknown_settings(self):
        with tempfile.TemporaryDirectory() as d:
            config = Path(d) / "bad.json"
            config.write_text(
                json.dumps(
                    dict(
                        buildings=["Moss Court"],
                        methods=["Q"],
                        seeds=[1],
                        steps=10,
                        eval_every=5,
                        sweeps={"learning_rate": [0.1]},
                    )
                )
            )
            with self.assertRaises(ValueError):
                read_config(config)


if __name__ == "__main__":
    unittest.main()
