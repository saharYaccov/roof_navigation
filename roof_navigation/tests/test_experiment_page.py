"""The experiments page builds the same runs as the configuration files behind the report."""

import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import experiments
import timed_training
from report_figures import draw_report
from ui import experiment_form as forms
from ui import experiment_presets as presets
from ui import experiment_runs as runs


def run_ids(cfg):
    return set(experiments.plan(cfg)[0])


class ReportExperimentTests(unittest.TestCase):
    def test_every_preset_gives_exactly_the_runs_of_its_files(self):
        for key, preset in presets.PRESETS.items():
            if preset.kind == presets.POLICIES:
                continue
            with self.subTest(experiment=key):
                kind, built = forms.build_config(forms.form_values(*presets.preset_config(key)))
                paths = [presets.CONFIGS / f"{name}.json" for name in preset.configs]
                self.assertEqual(kind, preset.kind)
                if kind == presets.STEPS:
                    expected = set().union(*(run_ids(experiments.read_config(p)) for p in paths))
                    self.assertEqual(run_ids(built), expected)
                else:
                    jobs = {j for p in paths for j in timed_training.plan(timed_training.read_config(p))[0]}
                    self.assertEqual(set(timed_training.plan({**timed_training.DEFAULTS, **built})[0]), jobs)

    def test_demo_presets_are_valid_and_smaller(self):
        for key, preset in presets.PRESETS.items():
            if preset.kind != presets.POLICIES:
                with self.subTest(experiment=key):
                    full = forms.check(*forms.build_config(forms.form_values(*presets.preset_config(key))), 4)
                    demo = forms.check(
                        *forms.build_config(forms.form_values(*presets.preset_config(key, True))), 4
                    )
                    self.assertLess(demo[0] * demo[1], full[0] * full[1])

    def test_run_sizes_show_their_real_values(self):
        self.assertEqual(presets.size_choices("E1"), [])
        self.assertEqual(presets.size_choices(presets.CUSTOM), [])
        self.assertEqual(presets.size_choices("E4")[1], ("קצרה: עד 6 דקות, seed אחד", "demo"))
        for key, preset in presets.PRESETS.items():
            if preset.kind != presets.POLICIES:
                full, short = presets.size_choices(key)
                self.assertNotEqual(full[0].split(":")[1], short[0].split(":")[1])

    def test_saved_results_have_the_report_figures(self):
        expected = {
            "E2": ["report_sweep"],
            "E4": ["report_bonus_Cedar_Atrium", "report_bonus_Fern_Gallery", "report_table_size"],
            "E5": ["report_bonus_Cedar_Atrium"],
            "E8": ["report_clock"],
            "E9F": ["report_curves", "report_gap", "report_speed"],
            "E10T": ["report_sweep"],
            "E10D": ["report_sweep"],
        }
        for key, names in expected.items():
            preset = presets.PRESETS[key]
            folders = [runs.RESULTS_DIR / f for f in preset.figures or preset.saved]
            with self.subTest(experiment=key), tempfile.TemporaryDirectory() as out:
                self.assertEqual(sorted(p.stem for p in draw_report(folders, out)), names)


class CaptionTests(unittest.TestCase):
    def test_main_figures_come_first_with_their_captions(self):
        items = runs.gallery_items([Path("curves_x.png"), Path("report_clock.png")])
        self.assertEqual(
            [text for _, text in items], [runs.CAPTIONS["report_clock"], runs.CAPTIONS["curves"]]
        )


class FormTests(unittest.TestCase):
    def form(self, **changes):
        return forms.form_values(presets.STEPS, presets.CUSTOM_CONFIG) | changes

    def test_comparison_values_and_seeds(self):
        _, cfg = forms.build_config(
            self.form(
                compare=["alpha", "observe", "guide"],
                alpha_compare="0.1, 0.5",
                observe_compare=["none", "full"],
                seeds="5-7, 9",
            )
        )
        self.assertEqual(
            cfg["sweeps"], {"alpha": [0.1, 0.5], "observe": ["full", "none"], "guide": [False, True]}
        )
        self.assertEqual(cfg["seeds"], [5, 6, 7, 9])

    def test_invalid_forms_explain_the_problem(self):
        for changes in (
            dict(buildings=[]),
            dict(methods=[]),
            dict(seeds="a"),
            dict(steps=0),
            dict(alpha=2),
            dict(compare=["alpha"], alpha_compare="x"),
            dict(compare=["alpha"], alpha_compare="0.1"),
            dict(compare=["alpha"], alpha_compare=""),
            dict(compare=["planning_steps"], planning_steps_compare="1.5, 2"),
            dict(eval_every=10**9),
            dict(stair_interval=99),
            dict(methods=["Q"], compare=["kappa"]),
            dict(kind=presets.TIME, compare=["alpha"]),
            dict(kind=presets.TIME, random_phase=True),
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                forms.check(*forms.build_config(self.form(**changes)), 2)

    def test_a_setting_that_is_not_compared_keeps_its_base_value(self):
        _, cfg = forms.build_config(self.form(alpha=0.4, alpha_compare="0.1, 0.5"))
        self.assertEqual((cfg["sweeps"], cfg["base"]["alpha"]), ({}, 0.4))

    def test_timed_training_shows_only_what_it_supports(self):
        form = forms.for_kind(
            self.form(
                kind=presets.TIME, compare=["alpha", "guide"], observe="none", random_phase=True, initial_q=5
            )
        )
        self.assertEqual(form["compare"], ["guide"])
        forms.check(*forms.build_config(form), 2)
        updates = dict(zip(presets.FORM, forms.field_updates(form)))
        self.assertEqual(
            [k for k in ("steps", "minutes", "observe", "alpha_compare") if updates[k]["visible"]],
            ["minutes"],
        )
        self.assertEqual({k for _, k in updates["compare"]["choices"]}, {"guide", "floor_bonus"})

    def test_the_plan_card_tells_what_runs_or_what_to_fix(self):
        card = forms.describe("E2", "full", forms.form_values(*presets.preset_config("E2")))
        self.assertIn("335 הרצות", card)
        self.assertNotIn("שיניתם", card)
        self.assertIn(
            "שיניתם",
            forms.describe("E2", "full", forms.form_values(*presets.preset_config("E2")) | {"steps": 9_000}),
        )
        self.assertIn("בחרו לפחות מפה אחת", forms.describe(presets.CUSTOM, "full", self.form(buildings=[])))
        for key in presets.PRESETS:
            for size in ("full", "demo"):
                self.assertNotIn(
                    "invalid",
                    forms.describe(key, size, forms.form_values(*presets.preset_config(key, size == "demo"))),
                )


class RunnerTests(unittest.TestCase):
    def finish(self, runner, seconds=60):
        end = time.monotonic() + seconds
        while runner.running and time.monotonic() < end:
            time.sleep(0.2)
        self.assertFalse(runner.running)

    def test_run_draws_results_and_a_stopped_run_continues(self):
        cfg = forms.build_config(
            forms.form_values(
                presets.STEPS,
                dict(buildings=["Moss Court"], methods=["Q", "Dyna"], seeds=[1], steps=4000, eval_every=1000),
            )
        )[1]
        with tempfile.TemporaryDirectory() as root, patch.object(runs, "RUNS", Path(root)):
            runner = runs.Runner()
            runner.start("custom", "test", presets.STEPS, cfg, 2, 2)
            with self.assertRaises(ValueError):
                runner.start("custom", "second", presets.STEPS, cfg, 2, 2)
            self.finish(runner)
            self.assertFalse(runner.failed, runner.output()[-5:])
            self.assertTrue((runner.folder / "figures" / "report_gap.png").is_file())
            self.assertEqual([name for _, name in runs.run_choices()], [runner.folder.name])
            long = dict(cfg, steps=50_000_000, eval_every=10_000_000)
            runner.start("custom", "long", presets.STEPS, long, 2, 2)
            time.sleep(3)
            runner.stop()
            self.finish(runner)
            self.assertIn("ui_custom_", runner.folder.name)
            self.assertEqual(list((runner.folder / "runs").glob("*.json")), [])

    def test_timed_run_draws_results(self):
        cfg = forms.build_config(
            forms.form_values(
                presets.TIME,
                dict(
                    buildings=["Moss Court"],
                    methods=["Dyna"],
                    seeds=[1],
                    floor_bonus=[False, True],
                    total_minutes=0.2,
                    eval_every_seconds=1,
                ),
            )
        )[1]
        with tempfile.TemporaryDirectory() as root, patch.object(runs, "RUNS", Path(root)):
            runner = runs.Runner()
            runner.start("custom", "timed", presets.TIME, cfg, 2, 2)
            self.finish(runner)
            self.assertFalse(runner.failed, runner.output()[-5:])
            self.assertTrue((runner.folder / "summary.csv").is_file())
            self.assertTrue((runner.folder / "figures" / "results_matrix.png").is_file())


if __name__ == "__main__":
    unittest.main()
