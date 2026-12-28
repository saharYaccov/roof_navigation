"""Timed training: configuration, scheduling and the saved records."""

import gzip
import json
import tempfile
import unittest
from pathlib import Path

import timed_training as timed


def config(folder, **overrides):
    data = {
        **dict(name="t", buildings=["Moss Court"], methods=["Q"], total_minutes=0.05, eval_every_seconds=1),
        **overrides,
    }
    path = Path(folder, "t.json")
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


class ConfigTests(unittest.TestCase):
    def test_defaults_and_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = timed.read_config(config(tmp))
            self.assertEqual(
                (cfg["floor_bonus"], cfg["guide"], cfg["stop_on"]), ([False], [False], "success")
            )
            for bad in (
                dict(methods=["MCTS"]),
                dict(floor_bonus=[1]),
                dict(stop_on="never"),
                dict(total_minutes=0),
                dict(colour="red"),
            ):
                with self.assertRaises(ValueError):
                    timed.read_config(config(tmp, **bad))

    def test_time_is_shared_between_waves_and_maps_alternate(self):
        cfg = dict(
            timed.DEFAULTS,
            buildings=["Moss Court", "Fern Gallery"],
            methods=["Q", "Dyna", "Sarsa"],
            floor_bonus=[False, True],
            total_minutes=60,
            workers=4,
        )
        jobs, workers, waves = timed.plan(cfg)
        self.assertEqual((len(jobs), workers, waves), (12, 4, 3))
        self.assertEqual({job.seconds for job in jobs}, {1200.0})
        self.assertEqual([job.building for job in jobs[:2]], ["Moss Court", "Fern Gallery"])
        self.assertEqual(jobs[0].max_q_states, int(9e9 / 4 / timed.BYTES_PER_STATE))
        self.assertEqual(len({job.job_id for job in jobs}), 12)


class TrainingTests(unittest.TestCase):
    def test_job_record_policy_and_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            for folder in ("jobs", "policies", "figures"):
                (out / folder).mkdir()
            cfg = timed.read_config(config(tmp, floor_bonus=[True]))
            (job,) = timed.plan(cfg)[0]
            record = timed.train_job(job, str(out))
            self.assertIn(record["status"], ("success", "optimal", "timeout"))
            self.assertGreater(record["steps"], 0)
            self.assertGreaterEqual(record["top_floor_ever"], 0)
            self.assertTrue(record["curve"])
            self.assertEqual(record["final_greedy"]["path"][0], list(timed.BUILDINGS["Moss Court"].start))
            saved = json.loads((out / "jobs" / f"{job.job_id}.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["status"], record["status"])
            with gzip.open(out / "policies" / f"{job.job_id}.json.gz", "rt", encoding="utf-8") as f:
                self.assertTrue(json.load(f)["policy"])
            timed.report(out)
            for name in (
                "summary.csv",
                "summary_by_method.csv",
                "summary.md",
                "curves.csv.gz",
                "figures/results_matrix.png",
                "figures/curves_Moss_Court.png",
            ):
                self.assertTrue((out / name).exists(), name)


class SummaryTests(unittest.TestCase):
    def test_a_new_run_never_writes_into_an_earlier_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(timed.output_folder(tmp, "run").name, "run")
            Path(tmp, "run").mkdir()
            self.assertEqual(timed.output_folder(tmp, "run").name, "run")
            Path(tmp, "run", "timed_training.log").write_text("old", encoding="utf-8")
            second = timed.output_folder(tmp, "run")
            self.assertTrue(second.name.startswith("run_"))
            second.mkdir()
            self.assertNotIn(timed.output_folder(tmp, "run"), (Path(tmp, "run"), second))

    def test_seeds_are_grouped_per_method_and_setting(self):
        row = dict(
            building="Cedar Atrium",
            method="Q",
            label="Q-learning",
            guide=False,
            shortest_route=185,
            first_greedy_success_minutes="",
            final_greedy_steps="",
        )
        rows = [
            dict(
                row,
                seed=s,
                floor_bonus=b,
                final_greedy_success=w,
                first_greedy_success_step=step,
                final_greedy_steps=route,
                top_floor_ever=top,
            )
            for s, b, w, step, route, top in [
                (100, True, True, 30, 280, 3),
                (101, True, True, 10, 260, 3),
                (102, True, False, "", "", 2),
                (100, False, False, "", "", 3),
            ]
        ]
        plain, bonus = timed.group_rows(rows)
        self.assertEqual((plain["reached_roof"], plain["models"]), (0, 1))
        self.assertEqual((bonus["reached_roof"], bonus["models"], bonus["seeds"]), (2, 3, "100 101 102"))
        self.assertEqual((bonus["median_first_success_step"], bonus["median_final_route"]), (20, 270))
        self.assertEqual(bonus["highest_floor_median"], 3)


if __name__ == "__main__":
    unittest.main()
