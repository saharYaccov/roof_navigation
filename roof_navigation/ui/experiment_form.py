"""Translate the form of the experiments page to a configuration of experiments/ and back, and check it.

A setting has a base value; "compare" lists the settings that get several values, and each comparison varies
one setting while the others keep their base value.
"""

from __future__ import annotations

import json
import os
import re
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory

import gradio as gr

import experiments
import timed_training
from agents.model_catalog import PLANNERS, RL_LABELS
from environment.building import COURSE_BUILDINGS
from ui.experiment_presets import (
    COMPARE_LABELS,
    CUSTOM,
    DEFAULT_HYPER_VALUES,
    FLAGS,
    FORM,
    METHOD_CHOICES,
    NUMBERS,
    OBSERVE,
    OBSERVE_LABEL,
    POLICIES,
    PRESETS,
    SETTINGS,
    STEPS,
    STEPS_ONLY,
    SUGGESTED,
    TIME,
    TIME_COMPARE,
    preset_config,
)

CORES = os.cpu_count() or 2


def form_values(kind, cfg):
    """Every form field for one configuration."""
    base = {s.key: s.default for s in SETTINGS.values()} | {"observe": "full"}
    sweeps = dict(cfg.get("sweeps", {}))
    base |= cfg.get("base", {}) | cfg.get("hyper", {})
    if kind == TIME:
        base["stair_interval"] = cfg.get("stair_interval", 5)
        for flag in ("floor_bonus", "guide"):
            values = cfg.get(flag, [False])
            base[flag] = values[0]
            if len(values) > 1:
                sweeps[flag] = values
    form = dict(
        kind=TIME if kind == TIME else STEPS,
        buildings=cfg.get("buildings", ["Moss Court"]),
        methods=cfg.get("methods", ["Q"]),
        seeds=format_seeds(cfg.get("seeds", [100])),
        steps=cfg.get("steps", 100_000),
        eval_every=cfg.get("eval_every", 5_000),
        minutes=cfg.get("total_minutes", 30),
        eval_seconds=cfg.get("eval_every_seconds", 20),
        workers=max(1, CORES - 1),
        compare=[k for k in COMPARE_LABELS if k in sweeps],
        observe=base["observe"],
        observe_compare=sweeps.get("observe", [v for _, v in OBSERVE]),
    )
    for s in NUMBERS:
        form[s.key] = base[s.key]
        form[f"{s.key}_compare"] = ", ".join(f"{v:.12g}" for v in sweeps.get(s.key, SUGGESTED[s.key]))
    for s in FLAGS:
        form[s.key] = bool(base[s.key])
    return form


def for_kind(form):
    """The same form after the training length changed: timed training drops the settings it cannot vary."""
    if form["kind"] == STEPS:
        return form
    default = form_values(STEPS, {})
    return (
        form
        | {k: default[k] for k in STEPS_ONLY}
        | {"compare": [k for k in form["compare"] if k in TIME_COMPARE]}
    )


def field_updates(form):
    """What the page shows for a form: its values, and only the fields that matter for them."""
    steps = form["kind"] == STEPS
    shown = {"steps": steps, "eval_every": steps, "minutes": not steps, "eval_seconds": not steps} | {
        k: steps for k in STEPS_ONLY
    }
    shown |= {f"{k}_compare": k in form["compare"] for k in ("observe", *(s.key for s in NUMBERS))}
    updates = [gr.update(value=form[name], visible=shown.get(name, True)) for name in FORM]
    choices = [(label, k) for k, label in COMPARE_LABELS.items() if steps or k in TIME_COMPARE]
    updates[FORM.index("compare")] = gr.update(choices=choices, value=form["compare"])
    return updates


def format_seeds(seeds):
    seeds = list(seeds)
    if len(seeds) > 2 and seeds == list(range(seeds[0], seeds[-1] + 1)):
        return f"{seeds[0]}-{seeds[-1]}"
    return ", ".join(map(str, seeds))


def parse_seeds(text):
    seeds = []
    for part in re.split(r"[,\s]+", re.sub(r"\s*[-–]\s*", "-", str(text)).strip(", ")):
        match = re.fullmatch(r"(\d+)(?:-(\d+))?", part)
        if not match:
            raise ValueError("כתבו seeds כמספרים, למשל 100-104 או 100, 101")
        first, last = int(match[1]), int(match[2] or match[1])
        if last < first or last - first >= 100:
            raise ValueError("טווח ה־seeds צריך לעלות ולהכיל עד 100 ערכים")
        seeds += range(first, last + 1)
    return list(dict.fromkeys(seeds))


def number(setting, value):
    try:
        result = float(value)
        if setting.kind is int and not result.is_integer():
            raise ValueError
        return setting.kind(result)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(
            f"{setting.label}: הערך {value!r} אינו מספר {'שלם ' if setting.kind is int else ''}תקין"
        ) from None


def positive(value, label, whole=True):
    if value is None or value <= 0 or (whole and int(value) != value):
        raise ValueError(f"{label} צריך להיות מספר חיובי{' ושלם' if whole else ''}")
    return int(value) if whole else float(value)


def build_config(form):
    """(kind, configuration) from the form. Raises ValueError with a message for the user."""
    if not form["buildings"]:
        raise ValueError("בחרו לפחות מפה אחת")
    if not form["methods"]:
        raise ValueError("בחרו לפחות שיטה אחת")
    base = {s.key: number(s, form[s.key]) for s in NUMBERS} | {s.key: bool(form[s.key]) for s in FLAGS}
    base["observe"] = form["observe"]
    sweeps = {}
    for key in form["compare"]:
        if key == "observe":
            values = [v for _, v in OBSERVE if v in form["observe_compare"]]
        elif key in (s.key for s in FLAGS):
            values = [False, True]
        else:
            parts = re.split(r"[,\s]+", str(form[f"{key}_compare"] or "").strip(", "))
            values = list(dict.fromkeys(number(SETTINGS[key], part) for part in parts if part))
        if len(values) < 2:
            raise ValueError(
                f'השוואה של {COMPARE_LABELS[key]}: צריך לפחות שני ערכים, או להסיר אותה מהרשימה "מה להשוות"'
            )
        sweeps[key] = values
    cfg = dict(
        buildings=[b for b in COURSE_BUILDINGS if b in form["buildings"]],
        methods=[m for _, m in METHOD_CHOICES if m in form["methods"]],
        seeds=parse_seeds(form["seeds"]),
    )
    if form["kind"] == STEPS:
        cfg |= dict(
            steps=positive(form["steps"], "מספר הצעדים"),
            eval_every=positive(form["eval_every"], "המרווח בין בדיקות"),
            base=base,
            sweeps=sweeps,
        )
        if cfg["eval_every"] > cfg["steps"]:
            raise ValueError("המרווח בין בדיקות גדול ממספר הצעדים")
        return STEPS, cfg
    unsupported = [COMPARE_LABELS[k] for k in sweeps if k not in TIME_COMPARE]
    unsupported += [OBSERVE_LABEL] * (base["observe"] != "full") + [
        SETTINGS[k].label for k in ("random_phase", "initial_q") if base[k]
    ]
    if unsupported:
        raise ValueError(
            "באימון לפי זמן אי אפשר לשנות או להשוות: "
            + ", ".join(dict.fromkeys(unsupported))
            + ". בחרו אימון לפי צעדים."
        )
    hyper = {k: base[k] for k in experiments.HYPER_FIELDS if base[k] != getattr(DEFAULT_HYPER_VALUES, k)}
    cfg |= dict(
        total_minutes=positive(form["minutes"], "מספר הדקות", whole=False),
        eval_every_seconds=positive(form["eval_seconds"], "המרווח בין בדיקות", whole=False),
        stop_on="success",
        stair_interval=base["stair_interval"],
        hyper=hyper,
        **{flag: sweeps.get(flag, [base[flag]]) for flag in TIME_COMPARE},
    )
    return TIME, cfg


# Rough seconds per training step with all cores busy, from the saved final evaluation: direct part, per planning step.
COST = {
    "Q": 50e-6,
    "Sarsa": 50e-6,
    "Expected": 60e-6,
    "Double": 50e-6,
    "MC": 35e-6,
    "ReplayQ": 50e-6,
    "Dyna": 50e-6,
    "Plus": 50e-6,
}
PLAN_COST = {"ReplayQ": 14e-6, "Dyna": 23e-6, "Plus": 24e-6}


def check(kind, cfg, workers):
    """Validate with the experiment code itself. Returns (number of runs, rough seconds)."""
    with TemporaryDirectory() as folder:
        path = Path(folder) / "config.json"
        path.write_text(json.dumps(cfg), encoding="utf-8")
        if kind == TIME:
            full = timed_training.read_config(path)
            full["workers"] = workers
            return len(timed_training.plan(full)[0]), cfg["total_minutes"] * 60
        specs, _ = experiments.plan(experiments.read_config(path))
    if not specs:
        raise ValueError(
            "אין מה להריץ: ההשוואה שנבחרה לא משפיעה על השיטות שנבחרו (n רק בשיטות תכנון, κ רק ב־Dyna-Q+‎)"
        )
    seconds = []
    for spec in specs.values():
        experiments.Rules(spec.stair_interval, spec.random_stairs, spec.random_phase, spec.floor_bonus)
        world = COURSE_BUILDINGS[spec.building]
        step = COST[spec.method] + PLAN_COST.get(spec.method, 0) * spec.hyper.planning_steps * (
            spec.method in PLANNERS
        )
        tests = (
            spec.steps
            / spec.eval_every
            * (2 * spec.stair_interval if spec.random_phase else 1)
            * world.limit
            * 35e-6
        )
        seconds.append(spec.steps * step + tests)
    return len(seconds), max(max(seconds), sum(seconds) / min(workers, len(seconds)))


def duration(seconds):
    if seconds < 90:
        return "כדקה"
    if seconds < 5400:
        return f"כ־{seconds / 60:.0f} דקות"
    return f"כ־{seconds / 3600:.1f} שעות"


def describe(key, size, form):
    """The card before the run button: what is about to run, or what has to be fixed first."""
    if key != CUSTOM and PRESETS[key].kind == POLICIES:
        return (
            '<div class="run-plan"><p class="total">36 משימות · פחות מדקה</p><p>תשעה מודלים מוכנים, ארבע'
            " מפות. אין אימון.</p></div>"
        )
    try:
        kind, cfg = build_config(form)
        count, seconds = check(kind, cfg, int(form["workers"]))
    except (ValueError, TypeError) as exc:
        return (
            '<div class="run-plan invalid" role="alert"><strong>צריך לתקן לפני ההרצה:</strong>'
            f" {escape(str(exc))}</div>"
        )

    def items(values):
        return ", ".join(f"<bdi>{escape(str(v))}</bdi>" for v in values)

    words = {True: "עם", False: "בלי"} | {v: label for label, v in OBSERVE}
    sweeps = cfg.get("sweeps") or {k: cfg[k] for k in TIME_COMPARE if len(cfg.get(k, [])) > 1}
    compared = "<br>".join(
        f'<bdi dir="rtl">{escape(COMPARE_LABELS[k])}</bdi>: '
        + items(words[v] if isinstance(v, (bool, str)) else f"{v:.12g}" for v in values)
        for k, values in sweeps.items()
    )
    length = (
        f"עד {cfg['total_minutes']:g} דקות לכל הניסוי. כל הרצה נעצרת כשהיא מגיעה לגג"
        if kind == TIME
        else f"{cfg['steps']:,} צעדים לכל הרצה"
    )
    rows = [
        ("מפות", items(cfg["buildings"])),
        ("שיטות", items(RL_LABELS[m] for m in cfg["methods"])),
        ("אורך", length),
        ("חזרות", f"{len(cfg['seeds'])} (<bdi>seeds {format_seeds(cfg['seeds'])}</bdi>)"),
        ("השוואות", compared or "אין"),
    ]
    total = f"{'הרצה אחת' if count == 1 else f'{count} הרצות'} · " + (
        f"עד {seconds / 60:g} דקות" if kind == TIME else f"הערכה גסה: {duration(seconds)}"
    )
    notes = []
    if key != CUSTOM:
        preset = PRESETS[key]
        original = form_values(*preset_config(key, size == "demo")) | {"workers": form["workers"]}
        if (kind, cfg) != build_config(original):
            notes.append(f'שיניתם הגדרות, אז זה כבר לא בדיוק {key[:2]}. הכפתור "איפוס ההגדרות" מחזיר אותן.')
        elif size == "full" and preset.measured:
            notes.append(f"אצלנו, על 16 ליבות: {preset.measured}.")
        if size == "full" and seconds > 1800:
            notes.append('לבדיקה מהירה אפשר לבחור בשלב 1 בגודל "קצרה".')
    return (
        '<div class="run-plan"><dl>'
        + "".join(f"<dt>{name}</dt><dd>{value}</dd>" for name, value in rows)
        + f'</dl><p class="total">{total}</p>'
        + "".join(f"<p>{note}</p>" for note in notes)
        + "</div>"
    )
