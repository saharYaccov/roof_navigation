"""Timed training: configuration, scheduling and the saved records."""
import gzip
import json
import tempfile
import unittest
from pathlib import Path

import timed_training as timed


def config(folder, **overrides):
    data = {**dict(name="t", buildings=["Moss Court"], methods=["Q"], total_minutes=0.05, eval_every_seconds=1),
            **overrides}
    path = Path(folder, "t.json")
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


class ConfigTests(unittest.TestCase):
    def test_defaults_and_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = timed.read_config(config(tmp))
            self.assertEqual((cfg["floor_bonus"], cfg["guide"], cfg["stop_on"]), ([False], [False], "success"))
            for bad in (dict(methods=["MCTS"]), dict(floor_bonus=[1]), dict(stop_on="never"),
                        dict(total_minutes=0), dict(colour="red")):
                with self.assertRaises(ValueError):
                    timed.read_config(config(tmp, **bad))

    def test_time_is_shared_between_waves_and_maps_alternate(self):
        cfg = dict(timed.DEFAULTS, buildings=["Moss Court", "Fern Gallery"], methods=["Q", "Dyna", "Sarsa"],
                   floor_bonus=[False, True], total_minutes=60, workers=4)
        jobs, workers, waves = timed.plan(cfg)
        self.assertEqual((len(jobs), workers, waves), (12, 4, 3))
        self.assertEqual({job.seconds for job in jobs}, {1200.})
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
            job, = timed.plan(cfg)[0]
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
            for name in ("summary.csv", "summary.md", "curves.csv.gz", "figures/results_matrix.png",
                         "figures/curves_Moss_Court.png"):
                self.assertTrue((out / name).exists(), name)


if __name__ == "__main__":
    unittest.main()
