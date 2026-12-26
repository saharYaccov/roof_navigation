"""Resume must reproduce the uninterrupted experiment, including Dyna planning."""

import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from training.auto_train import (
    DEFAULT_CONFIG,
    MODELS,
    Settings,
    exclusive_run,
    load_for_game,
    load_game_models,
    minimum_success_steps,
    read_model,
    train,
    train_all,
)
from training.training_run import MAX_BUDGET


class AutomaticTrainingTests(TestCase):
    def test_batch_gives_each_model_its_target_and_reuses_older_checkpoints(self):
        cfg = replace(
            Settings.read(DEFAULT_CONFIG), algorithm="Dyna-Q", total_steps=600, checkpoint_every=250
        )
        with TemporaryDirectory() as folder, patch("training.auto_train.ROOT", Path(folder)):
            from dataclasses import asdict

            config = Path(folder) / "settings.json"
            config.write_text(json.dumps(asdict(cfg)))
            train(replace(cfg, algorithm="Q-learning", total_steps=700))
            train(replace(cfg, algorithm="Dyna-Q+", total_steps=200))
            batch = train_all(cfg)
            report = json.loads(Path(batch["Q-learning"]["comparison_file"]).read_bytes())
            from agents.model_catalog import NAMES

            self.assertEqual([row["method"] for row in report["results"]], list(NAMES))
            for row in report["results"]:
                if row["passed"] is False:
                    self.assertEqual(row["rl_score"], 0.0)
                self.assertEqual(row["rl_score"], report["scores"][row["method"]])
                self.assertIn("explanation", row)
            self.assertEqual(
                [r["new_steps"] for label, r in batch.items() if label != "Monte Carlo Tree Search"],
                [0, 600, 400] + [600] * 5,
            )
            tree = batch["Monte Carlo Tree Search"]
            self.assertGreater(tree["steps"], 0)
            self.assertLessEqual(tree["steps"], 600)
            self.assertEqual(tree["timed_evaluation"]["outcome"], report["runs"]["MCTS"]["outcome"])
            self.assertEqual(
                [r["steps"] for label, r in batch.items() if label != "Monte Carlo Tree Search"],
                [700, 600, 600] + [600] * 5,
            )
            self.assertEqual(
                [m.method for m, _ in load_game_models(config)],
                ["Dyna", "Q", "Plus", *list(MODELS.values())[3:]],
            )
            self.assertEqual([m.method for m, _ in load_game_models(batch["Dyna-Q+"]["path"])], ["Plus"])
            with exclusive_run(replace(cfg, algorithm="Q-learning").model_path()):
                retried = train_all(cfg)
            self.assertIn("error", retried["Q-learning"])
            self.assertEqual(retried["Dyna-Q+"]["new_steps"], 0)
            self.assertIsNone(minimum_success_steps({"episodes": [{"steps": 1, "outcome": "destroyed"}]}))
            self.assertEqual(
                minimum_success_steps(
                    {
                        "episodes": [
                            {"steps": 1, "outcome": "step_limit"},
                            {"steps": 45, "outcome": "success"},
                            {"steps": 30, "outcome": "success"},
                        ]
                    }
                ),
                30,
            )

    def test_resume_matches_one_run_for_all_methods(self):
        base = Settings.read(DEFAULT_CONFIG)
        with TemporaryDirectory() as root:
            for algorithm in MODELS:
                with self.subTest(algorithm=algorithm):
                    cfg = replace(
                        base,
                        building="Olympus Citadel",
                        random_stairs=True,
                        algorithm=algorithm,
                        total_steps=2400,
                        checkpoint_every=400,
                    )
                    full, split = Path(root) / "full", Path(root) / "split"
                    train(cfg, full)
                    train(replace(cfg, total_steps=1234), split)
                    result = train(cfg, split)
                    self.assertEqual(result["new_steps"], 1166)
                    self.assertEqual(train(cfg, split)["new_steps"], 0)
                    left, right = read_model(cfg, full), read_model(cfg, split)
                    for field in ("policy", "evaluation", "learner"):
                        self.assertEqual(left[field], right[field])
                    partial = left["current_episode"]
                    self.assertEqual(
                        sum(e["steps"] for e in left["episodes"])
                        + len(bytes.fromhex(partial["actions_hex"])),
                        2400,
                    )
                    for saved in (left, right):
                        del saved["current_episode"]["seconds"]
                        for e in saved["episodes"]:
                            self.assertEqual(e["points"], 0)
                            del e["seconds"]
                            del e["training_seconds_at_finish"]
                    for field in ("episodes", "current_episode"):
                        self.assertEqual(left[field], right[field])
                    imported, portable = load_for_game(result["path"])
                    self.assertEqual(imported, cfg)
                    self.assertEqual(portable["policy"], right["policy"])

    def test_configuration_limits_and_lock(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "config.json"
            data = json.loads(DEFAULT_CONFIG.read_text())
            self.assertEqual(MAX_BUDGET, 10_000_000_000_000)
            for target in (MAX_BUDGET, MAX_BUDGET + 1):
                path.write_text(json.dumps(dict(data, total_steps=target)))
                if target == MAX_BUDGET:
                    cfg = Settings.read(path)
                    with exclusive_run(cfg.model_path(root)):
                        with self.assertRaisesRegex(ValueError, "already running"):
                            train(cfg, root)
                else:
                    with self.assertRaisesRegex(ValueError, f"{MAX_BUDGET:,}"):
                        Settings.read(path)
