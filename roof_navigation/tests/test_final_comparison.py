"""The UI must reproduce the reported run, including random clocks and immutable policies."""

import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from xml.etree import ElementTree as ET

from agents.model_catalog import NAMES
from environment.building import DEFAULT, Rules
from environment.missions import record
from training.auto_train import DEFAULT_CONFIG, Settings, train, train_all
from ui.automatic_training import finish_live_comparison, visible_settings
from ui.result_panels import result_table, rl_game_panel
from ui.session import Session


def visible_verdicts(panel):
    root = ET.fromstring(panel)
    return {m: root.find(f".//button[@popovertarget='model-details-game-{m}']/span/span").text for m in NAMES}


class FinalComparisonTests(TestCase):
    def test_visible_map_and_rules_override_the_training_defaults(self):
        with TemporaryDirectory() as folder:
            template = Path(folder) / "config.json"
            data = json.loads(DEFAULT_CONFIG.read_text())
            template.write_text(json.dumps(dict(data, building=DEFAULT.name, seed=93, total_steps=321)))
            cfg = visible_settings(template, "Cedar Atrium", 9, True)
            self.assertEqual(
                (cfg.building, cfg.rules, cfg.seed, cfg.total_steps),
                ("Cedar Atrium", Rules(9, True), 93, 321),
            )
            self.assertFalse(visible_settings(template, DEFAULT.name, 2, True).random_stairs)

    def test_every_test_row_matches_actual_game_at_a_nondefault_seed(self):
        cfg = replace(
            Settings.read(DEFAULT_CONFIG),
            building="Cedar Atrium",
            stair_interval=9,
            random_stairs=True,
            seed=93,
            total_steps=250,
            checkpoint_every=200,
        )
        with TemporaryDirectory() as folder, patch("environment.missions.DB", Path(folder) / "games.sqlite3"):
            progress = []

            def observe(done, total, message):
                if done == total:
                    self.assertTrue(any((Path(folder) / "comparisons").glob("*.json")))
                progress.append((done / total, message))

            results = train_all(cfg, root=folder, on_status=observe)
            values = [v for v, _ in progress]
            self.assertEqual(values, sorted(values))
            self.assertEqual((values[0], values[-1], values.count(1)), (0, 1, 1))
            self.assertTrue(any("מחזור" in msg for _, msg in progress))
            self.assertEqual(sum("×1000" in msg for _, msg in progress), len(NAMES))
            path = Path(next(iter(results.values()))["comparison_file"])
            report = json.loads(path.read_bytes())
            batch = {"id": path.stem, "comparison_file": str(path)}
            ui = Session.new("Q", 0, "game", cfg.world, cfg.rules, seed=1)
            with patch(
                "training.auto_train.load_for_game", side_effect=AssertionError("Mutable checkpoint used")
            ):
                ui.use_completed_batch(batch)
            self.assertTrue(ui.showing_batch(batch))
            another_seed = ui.switch("Q", "game", cfg.world, cfg.rules, seed=1)
            self.assertFalse(another_seed.showing_batch(batch))
            self.assertIsNone(another_seed.active_final_test)
            markers = {r["method"]: "✓" if r["passed"] else "✗" for r in report["results"]}
            self.assertEqual(set(markers.values()), {"✓", "✗"})
            for row in report["results"]:
                opposite = "step_limit" if row["passed"] else "success"
                record(
                    row["method"], cfg.world, row["method"], "game", 1, cfg.rules, opposite, ui.frames, 1.0
                )
            self.assertEqual(visible_verdicts(rl_game_panel(ui)), markers)
            in_progress = Session.new("MCTS", 0, "game", cfg.world, cfg.rules, seed=1)
            in_progress.advance()
            original_policy = in_progress.game_profile
            in_progress.use_completed_batch(batch)
            self.assertEqual((in_progress.seed, in_progress.cursor), (1, 1))
            self.assertIs(in_progress.game_profile, original_policy)
            self.assertFalse(in_progress.showing_batch(batch))
            next_game = in_progress.switch("MCTS", "game", cfg.world, cfg.rules)
            self.assertTrue(next_game.showing_batch(batch))
            self.assertEqual(next_game.seed, cfg.seed)
            self.assertIn(cfg.building, result_table(report, "auto"))
            for row in report["results"]:
                method = row["method"]
                with self.subTest(method=method):
                    ui = ui.switch(method, "game", cfg.world, cfg.rules)
                    self.assertEqual(ui.seed, cfg.seed)
                    while ui.next_action is not None:
                        ui.advance()
                    self.assertEqual((ui.attempt.result, ui.cursor), (row["outcome"], row["steps"]))
                    self.assertIs(row["passed"], ui.attempt.result == "success")
                    self.assertIs(row["passed"], ui.frames[-1].cell == cfg.world.goal)
                    self.assertEqual(visible_verdicts(rl_game_panel(ui)), markers)
                    trace = [[f.action, [list(f.cell), f.phase, f.state.lava], f.event] for f in ui.frames]
                    self.assertEqual(trace, report["runs"][method]["trajectory"])
                    self.assertEqual(row["seconds"], report["runs"][method]["seconds"][-1])
            replay = ui.switch("MCTS", "replay", cfg.world, cfg.rules)
            self.assertEqual(
                (replay.seed, len(replay.frames) - 1), (cfg.seed, report["runs"]["MCTS"]["steps"])
            )
            self.assertFalse(replay.switch("Q", "game", DEFAULT, Rules()).showing_batch(batch))
            self.assertFalse(replay.switch("Q", "game", cfg.world, Rules(4)).showing_batch(batch))
            self.assertEqual(len(report["results"]), len(NAMES))
            old_model = Path(results["Q-learning"]["download_path"])
            before = old_model.read_bytes()
            self.assertEqual(json.loads(before)["policy"], report["tested_policies"]["Q"])
            continued = train(replace(cfg, algorithm="Q-learning", total_steps=450), root=folder)
            self.assertGreater(continued["new_steps"], 0)
            self.assertEqual(old_model.read_bytes(), before)

    def test_finished_game_without_a_test_and_live_to_game_handoff(self):
        with (
            TemporaryDirectory() as folder,
            patch("environment.missions.DB", Path(folder) / "games.sqlite3"),
            patch("ui.session.LIVE_LOG_ROOT", Path(folder)),
        ):
            game = Session.new("Q", 0, "game")
            self.assertEqual(set(visible_verdicts(rl_game_panel(game)).values()), {"—"})
            while game.next_action is not None:
                game.advance()
            self.assertEqual(
                visible_verdicts(rl_game_panel(game))["Q"],
                "✓" if game.frames[-1].cell == DEFAULT.goal else "✗",
            )
            live = game.switch("Dyna", "learn", DEFAULT, Rules(), seed=51)
            live.train_step()
            finish_live_comparison(live)
            expected = {r["method"]: "✓" if r["passed"] else "✗" for r in live.comparison_summary["results"]}
            game = live.switch("Dyna", "game", DEFAULT, Rules())
            self.assertEqual(game.active_final_test["scope"], "live")
            self.assertEqual(visible_verdicts(rl_game_panel(game)), expected)
            other = game.switch("Dyna", "game", DEFAULT, Rules(3))
            self.assertEqual(set(visible_verdicts(rl_game_panel(other)).values()), {"—"})
            self.assertIsNone(game.switch("Dyna", "game", DEFAULT, Rules(), seed=52).active_final_test)
