"""Optional floor-climb shaping reward: environment, experiments and automatic training settings."""

import json
import unittest
from dataclasses import asdict
from random import Random

from agents.rl_agent import Hyper
from environment.building import (
    COURSE_BUILDINGS,
    CUBE,
    FLOOR_BONUS,
    Rules,
    State,
    destination,
)
from environment.cube_rules import CubeState
from experiments import RunSpec, read_config, train_run
from training import auto_train
from ui.stage_details import stage_details

MOSS = COURSE_BUILDINGS["Moss Court"]
CEDAR = COURSE_BUILDINGS["Cedar Atrium"]
BONUS = Rules(floor_bonus=True)
UP, DOWN, WAIT = 0, 5, 6


class EnvironmentTests(unittest.TestCase):
    def test_bonus_is_off_by_default(self):
        low, _ = MOSS.stairs[0]
        self.assertFalse(Rules().floor_bonus)
        self.assertEqual(MOSS.step(State(low, 3), UP, Rules(), Random(1)).reward, -1.0)

    def test_climb_earns_and_descent_returns_the_bonus(self):
        low, high = MOSS.stairs[0]
        up = MOSS.step(State(low, 3), UP, BONUS, Random(1))
        down = MOSS.step(State(high, 3), DOWN, BONUS, Random(1))
        self.assertEqual(up.next_state.cell, high)
        self.assertEqual(up.reward, -1.0 + FLOOR_BONUS)
        self.assertEqual(down.reward, -1.0 - FLOOR_BONUS)
        # A climb and a descent leave only the two step costs.
        self.assertEqual(up.reward + down.reward, -2.0)

    def test_closed_stairs_and_level_moves_earn_nothing(self):
        low, _ = MOSS.stairs[0]
        blocked = MOSS.step(State(low, -3), UP, BONUS, Random(1))
        self.assertTrue(blocked.blocked)
        self.assertEqual(blocked.reward, -1.25)
        self.assertEqual(MOSS.step(State(low, -3), WAIT, BONUS, Random(1)).reward, -1.0)

    def test_trap_fall_loses_one_floor_bonus(self):
        trap = next(iter(CEDAR.traps))
        z, r, c = trap
        for action in (1, 2, 3, 4):
            # The opposite move, from a safe neighbour back onto the trap.
            start = destination(trap, (None, 4, 3, 2, 1)[action])
            if start in CEDAR.cells and start not in CEDAR.traps:
                break
        hop = CEDAR.step(State(start, 3), action, BONUS, Random(1))
        self.assertEqual(hop.event, "trap_fall")
        self.assertEqual(hop.next_state.cell, (z - 1, r, c))
        self.assertEqual(hop.reward, -1.0 - FLOOR_BONUS)

    def test_gods_cube_climb_earns_the_bonus(self):
        low = CUBE.landings(0)[0][0]
        state = CubeState(low, 1)
        plain = CUBE.step(state, UP, Rules(), Random(1))
        shaped = CUBE.step(state, UP, BONUS, Random(1))
        self.assertEqual(plain.next_state.cell[0], 1)
        self.assertEqual(shaped.reward - plain.reward, FLOOR_BONUS)

    def test_stage_details_describe_the_bonus(self):
        self.assertNotIn("Floor bonus", stage_details(MOSS, Rules()))
        self.assertIn("Floor bonus", stage_details(MOSS, BONUS))
        self.assertIn("Floor bonus", stage_details(CUBE, BONUS))


class ExperimentTests(unittest.TestCase):
    def spec(self, **kw):
        return RunSpec("Moss Court", "Q", 1, 400, 200, Hyper(), **kw)

    def test_run_ids_without_bonus_are_unchanged(self):
        plain = self.spec()
        settings = plain.settings()
        self.assertIs(settings.pop("floor_bonus"), False)
        old = json.dumps(["Moss Court", "Q", 1, 400, 200, settings], sort_keys=True)
        from hashlib import sha1

        self.assertTrue(plain.run_id.endswith(sha1(old.encode()).hexdigest()[:10]))
        self.assertNotEqual(plain.run_id, self.spec(floor_bonus=True).run_id)

    def test_training_run_records_the_setting(self):
        result = train_run(self.spec(floor_bonus=True))
        self.assertIs(result["settings"]["floor_bonus"], True)
        self.assertEqual(len(result["curve"]), 2)

    def test_config_accepts_only_boolean_bonus(self):
        import tempfile
        from pathlib import Path

        base = dict(name="t", buildings=["Moss Court"], methods=["Q"], seeds=[1], steps=10, eval_every=5)
        with tempfile.TemporaryDirectory() as tmp:
            good, bad = Path(tmp, "good.json"), Path(tmp, "bad.json")
            good.write_text(json.dumps({**base, "sweeps": {"floor_bonus": [False, True]}}))
            bad.write_text(json.dumps({**base, "base": {"floor_bonus": 5}}))
            self.assertEqual(read_config(good)["sweeps"]["floor_bonus"], [False, True])
            with self.assertRaises(ValueError):
                read_config(bad)


class AutomaticTrainingTests(unittest.TestCase):
    def test_configurations_without_the_field_still_load(self):
        data = json.loads(auto_train.DEFAULT_CONFIG.read_text(encoding="utf-8"))
        data.pop("floor_bonus", None)
        cfg = auto_train.Settings.from_dict(data)
        self.assertFalse(cfg.floor_bonus)
        self.assertFalse(cfg.rules.floor_bonus)

    def test_bonus_runs_keep_separate_checkpoints(self):
        data = json.loads(auto_train.DEFAULT_CONFIG.read_text(encoding="utf-8"))
        plain = auto_train.Settings.from_dict({**data, "floor_bonus": False})
        shaped = auto_train.Settings.from_dict({**data, "floor_bonus": True})
        self.assertTrue(shaped.rules.floor_bonus)
        self.assertNotEqual(plain.model_path(), shaped.model_path())
        self.assertNotEqual(plain.signature(), shaped.signature())
        self.assertEqual(auto_train.Settings.from_dict(asdict(shaped)), shaped)
        with self.assertRaises(ValueError):
            auto_train.Settings.from_dict({**data, "floor_bonus": 1})


if __name__ == "__main__":
    unittest.main()
