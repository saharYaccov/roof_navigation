"""The experiments page of the app: choose a report experiment or build one, train it and see its figures.

The page has four steps: choose an experiment, set it up, check and run it, see the results. The form is
a view of the configuration files in experiments/. A setting has a base value; "compare" lists the settings
that get several values, and each comparison varies one setting while the others keep their base value.
Training runs in a separate process (experiment_runner.py), one experiment at a time.
"""
from __future__ import annotations

import atexit
import json
import os
import re
import shutil
import signal
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime
from hashlib import sha1
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import RLock
from time import monotonic

import gradio as gr

import experiments
import timed_training
from ui.activity_log import append_activity
from environment.building import COURSE_BUILDINGS, FLOOR_BONUS, MAX_SPAN, MIN_SPAN
from training.experiment_runner import RUN_FILE
from agents.model_catalog import PLANNERS, RL_LABELS
from report_figures import draw_report
from agents.rl_agent import Hyper
from paths import RESULTS_DIR, ROOT

CONFIGS, RESULTS = ROOT / "experiments", RESULTS_DIR
RUNS = Path(os.environ.get("SONEXA_EXPERIMENT_RUNS", CONFIGS / "runs"))
CORES = os.cpu_count() or 2
STEPS, TIME, POLICIES = "steps", "time", "policies"
TIMED = "timed_training/"


# ---------------------------------------------------------------- the settings shown in the form
@dataclass(frozen=True)
class Setting:
    key: str
    label: str
    kind: type
    default: object
    info: str


_H = Hyper()
NUMBERS = (
    Setting("alpha", "α · קצב הלמידה", float, _H.alpha, "כמה כל עדכון משנה את הטבלה"),
    Setting("gamma", "γ · מקדם ההיוון", float, _H.gamma, "כמה חשוב תגמול עתידי"),
    Setting("eps_start", "ε התחלתי", float, _H.eps_start, "סיכוי לפעולה אקראית בתחילת האימון"),
    Setting("eps_end", "ε סופי", float, _H.eps_end, "סיכוי לפעולה אקראית אחרי הדעיכה"),
    Setting("eps_decay", "צעדי הדעיכה של ε", int, _H.eps_decay, "תוך כמה צעדים ε יורד לערך הסופי"),
    Setting("planning_steps", "n · צעדי תכנון", int, _H.planning_steps, "רק ב־Dyna-Q, Dyna-Q+‎ ו־Replay Q"),
    Setting("kappa", "κ · בונוס חקירה", float, _H.kappa, "רק ב־Dyna-Q+‎"),
    Setting("stair_interval", "צעדים בין פתיחת המדרגות לסגירתן", int, 5, f"מ־{MIN_SPAN} עד {MAX_SPAN}"),
    Setting("initial_q", "ערך Q התחלתי", float, 0., "הערך של מצב שעוד לא ביקרו בו"),
)
FLAGS = (
    Setting("random_phase", "נקודת התחלה אקראית של השעון", bool, False, "כל אפיזודה מתחילה ברגע אחר של השעון"),
    Setting("guide", "אימון עם מורה", bool, False, "המורה מדגים את הדרך בחלק מהאפיזודות"),
    Setting("floor_bonus", f"פרס על עלייה בקומה · {FLOOR_BONUS:+g}", bool, False, "ירידה או נפילה מורידות אותו סכום"),
)
OBSERVE = [("שעון מלא", "full"), ("רק פתוח או סגור", "gate"), ("בלי שעון", "none")]
OBSERVE_LABEL = "מה הסוכן יודע על השעון"
SETTINGS = {s.key: s for s in NUMBERS + FLAGS}
METHOD_CHOICES = [(RL_LABELS[m], m) for m in ("Q", "Sarsa", "Expected", "Double", "MC", "ReplayQ", "Dyna", "Plus")]
COMPARE_LABELS = {"observe": OBSERVE_LABEL} | {k: s.label for k, s in SETTINGS.items()}
STEPS_ONLY = ("observe", "random_phase", "initial_q")      # timed training keeps these at their default
TIME_COMPARE = ("floor_bonus", "guide")
# Values offered when a setting is added to the comparison; the first ones are those of the hyperparameter sweep (E2).
SUGGESTED = {"alpha": (.05, .1, .2, .5), "gamma": (.9, .97, .99), "eps_start": (.1, .3, .5), "planning_steps": (0, 5, 10, 20, 50),
             "kappa": (0, .002, .01, .05), "stair_interval": (2, 5, 10), "initial_q": (-33.333, 0),
             "eps_end": (.01, .05, .1), "eps_decay": (10_000, 30_000, 100_000)}
FORM = ("kind", "buildings", "methods", "seeds", "steps", "minutes", "eval_every", "eval_seconds", "workers", "compare",
        "observe", "observe_compare", *(f"{s.key}{part}" for s in NUMBERS for part in ("", "_compare")), *(s.key for s in FLAGS))


# ---------------------------------------------------------------- the experiments of the report
@dataclass(frozen=True)
class Preset:
    title: str
    about: str
    kind: str = STEPS
    configs: tuple = ()
    saved: tuple = ()          # result folders with the tables of this experiment
    figures: tuple = ()        # folders the report figure uses, when it joins several experiments
    demo: dict = field(default_factory=dict)
    measured: str = ""


_CEDAR = (TIMED + "timed_cedar_seeds", TIMED + "timed_cedar_rest")
_FINAL = tuple(f"final_{m}{part}" for m in ("moss", "fern", "cedar") for part in ("", "_rest"))
PRESETS = {
    "E1": Preset("E1 · המודלים המוכנים (עם מורה)", "משימה אחת לכל מודל מוכן בכל אחת מארבע המפות. אין כאן אימון.",
                 POLICIES, measured="פחות מדקה"),
    "E2": Preset("E2 · כיוון היפר־פרמטרים", "איזה ערך של כל הגדרה מביא להצלחה מהר יותר? תשע השוואות על Moss Court, בכל אחת משתנה הגדרה אחת.",
                 configs=("moss_sweep",), saved=("moss_sweep",), demo=dict(seeds=[100], steps=150_000)),
    "E3": Preset("E3 · תקציב קטן, עם ובלי פרס על קומה", "האם פרס על עלייה בקומה עוזר כשיש מעט צעדים? אימון של 1.5 מיליון צעדים על Fern Gallery ו־Cedar Atrium.",
                 configs=("floor_bonus",), demo=dict(seeds=[100], steps=500_000, eval_every=50_000, buildings=["Fern Gallery"])),
    "E4": Preset("E4 · אימון לפי זמן, שלוש מפות", "אילו שיטות מגיעות לגג בזמן מוגבל? עד 30 דקות לכל מודל, seed אחד.", TIME,
                 ("timed_2h",), (TIMED + "timed_2h",), demo=dict(total_minutes=6, buildings=["Fern Gallery"]),
                 measured="עד שעתיים"),
    "E5": Preset("E5 · אימון לפי זמן, Cedar Atrium, חמישה seeds", "כמה צעדים צריך עד הגג, עם ובלי פרס על קומה? השיטות: Q-learning, SARSA, Replay Q ו־Dyna-Q.", TIME,
                 ("timed_cedar_seeds",), _CEDAR[:1], _CEDAR,
                 dict(seeds=[100], methods=["ReplayQ", "Dyna"], total_minutes=20), "עד שעתיים ורבע"),
    "E6": Preset("E6 · אימון לפי זמן, Cedar Atrium, שאר השיטות", "אותה שאלה כמו E5, לשיטות Expected SARSA, Double Q, Monte Carlo ו־Dyna-Q+‎.", TIME,
                 ("timed_cedar_rest",), _CEDAR[1:], _CEDAR,
                 dict(seeds=[100], methods=["Expected"], total_minutes=35), "עד שלוש שעות"),
    "E7": Preset("E7 · השיטה Dyna-Q+‎ בלי בונוס החקירה (κ = 0)", "האם בונוס החקירה הוא הסיבה לכישלון של Dyna-Q+‎ על Cedar Atrium?", TIME,
                 ("timed_cedar_plus_k0",), (TIMED + "timed_cedar_plus_k0",), demo=dict(seeds=[100], total_minutes=20),
                 measured="עד שעה וחצי"),
    "E8": Preset("E8 · מה הסוכן יודע על השעון, ומורה", "האם הסוכן צריך לדעת מתי המדרגות ייפתחו, והאם מורה עוזר? משווים שעון מלא, רק פתוח או סגור, ובלי שעון.",
                 configs=("clock_teacher",), saved=("clock_teacher",), demo=dict(seeds=[100])),
    "E9M": Preset("E9 · הערכה סופית · Moss Court", "איזו שיטה מוצאת את המסלול הקצר ביותר? כל שמונה השיטות, שעון אקראי, 10 seeds חדשים.",
                  configs=("final_moss", "final_moss_rest"), saved=_FINAL[:2], figures=_FINAL,
                  demo=dict(seeds=[200], steps=800_000), measured="כ־11 דקות"),
    "E9F": Preset("E9 · הערכה סופית · Fern Gallery", "איזו שיטה מוצאת את המסלול הקצר ביותר? כל שמונה השיטות, שעון אקראי, 10 seeds חדשים.",
                  configs=("final_fern", "final_fern_rest"), saved=_FINAL[2:4], figures=_FINAL,
                  demo=dict(seeds=[200], steps=2_000_000), measured="כשעתיים"),
    "E9C": Preset("E9 · הערכה סופית · Cedar Atrium", "איזו שיטה מוצאת את המסלול הקצר ביותר? כל שמונה השיטות, שעון אקראי, 5 seeds חדשים.",
                  configs=("final_cedar", "final_cedar_rest"), saved=_FINAL[4:], figures=_FINAL,
                  demo=dict(seeds=[200], steps=15_000_000, methods=["Q", "Dyna", "ReplayQ"]), measured="כ־15 שעות"),
}
CUSTOM = "custom"
CUSTOM_ABOUT = "ניסוי קטן שמוכן להרצה, כדקה. שנו בשלב 2 את המפות, השיטות וההגדרות לפי מה שתרצו לבדוק."
PRESET_CHOICES = [("ניסוי חופשי · הגדרות לבחירתכם", CUSTOM)] + [(p.title, key) for key, p in PRESETS.items()]
CUSTOM_CONFIG = dict(buildings=["Moss Court"], methods=["Q", "Dyna"], seeds=[100, 101], steps=100_000, eval_every=5_000)


def preset_config(key, demo=False):
    """The configuration of a report experiment. Files that split one experiment by method are joined."""
    if key == CUSTOM:
        return STEPS, dict(CUSTOM_CONFIG)
    preset = PRESETS[key]
    if preset.kind == POLICIES:
        return POLICIES, {}
    files = [json.loads((CONFIGS / f"{name}.json").read_text(encoding="utf-8")) for name in preset.configs]
    cfg = dict(files[0], methods=[m for f in files for m in f["methods"]])
    if demo:
        cfg.update(preset.demo)
    return preset.kind, cfg


def size_choices(key):
    """The two run sizes of an experiment, named by their real values. Empty when there is only one size."""
    if key == CUSTOM or PRESETS[key].kind == POLICIES:
        return []
    choices = []
    for name, value in (("מלאה", "full"), ("קצרה", "demo")):
        kind, cfg = preset_config(key, value == "demo")
        length = f"עד {cfg['total_minutes']:g} דקות" if kind == TIME else f"{cfg['steps']:,} צעדים"
        seeds = len(cfg["seeds"])
        choices.append((f"{name}: {length}, {'seed אחד' if seeds == 1 else f'{seeds} seeds'}", value))
    return choices


# ---------------------------------------------------------------- form <-> configuration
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
    form = dict(kind=TIME if kind == TIME else STEPS, buildings=cfg.get("buildings", ["Moss Court"]),
                methods=cfg.get("methods", ["Q"]), seeds=format_seeds(cfg.get("seeds", [100])),
                steps=cfg.get("steps", 100_000), eval_every=cfg.get("eval_every", 5_000),
                minutes=cfg.get("total_minutes", 30), eval_seconds=cfg.get("eval_every_seconds", 20),
                workers=max(1, CORES - 1), compare=[k for k in COMPARE_LABELS if k in sweeps],
                observe=base["observe"], observe_compare=sweeps.get("observe", [v for _, v in OBSERVE]))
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
    return form | {k: default[k] for k in STEPS_ONLY} | {"compare": [k for k in form["compare"] if k in TIME_COMPARE]}


def field_updates(form):
    """What the page shows for a form: its values, and only the fields that matter for them."""
    steps = form["kind"] == STEPS
    shown = {"steps": steps, "eval_every": steps, "minutes": not steps, "eval_seconds": not steps} | {k: steps for k in STEPS_ONLY}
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
        raise ValueError(f"{setting.label}: הערך {value!r} אינו מספר {'שלם ' if setting.kind is int else ''}תקין") from None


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
            raise ValueError(f"השוואה של {COMPARE_LABELS[key]}: צריך לפחות שני ערכים, או להסיר אותה מהרשימה \"מה להשוות\"")
        sweeps[key] = values
    cfg = dict(buildings=[b for b in COURSE_BUILDINGS if b in form["buildings"]],
               methods=[m for _, m in METHOD_CHOICES if m in form["methods"]], seeds=parse_seeds(form["seeds"]))
    if form["kind"] == STEPS:
        cfg |= dict(steps=positive(form["steps"], "מספר הצעדים"), eval_every=positive(form["eval_every"], "המרווח בין בדיקות"),
                    base=base, sweeps=sweeps)
        if cfg["eval_every"] > cfg["steps"]:
            raise ValueError("המרווח בין בדיקות גדול ממספר הצעדים")
        return STEPS, cfg
    unsupported = [COMPARE_LABELS[k] for k in sweeps if k not in TIME_COMPARE]
    unsupported += [OBSERVE_LABEL] * (base["observe"] != "full") + [SETTINGS[k].label for k in ("random_phase", "initial_q") if base[k]]
    if unsupported:
        raise ValueError("באימון לפי זמן אי אפשר לשנות או להשוות: " + ", ".join(dict.fromkeys(unsupported)) + ". בחרו אימון לפי צעדים.")
    hyper = {k: base[k] for k in experiments.HYPER_FIELDS if base[k] != getattr(_H, k)}
    cfg |= dict(total_minutes=positive(form["minutes"], "מספר הדקות", whole=False),
                eval_every_seconds=positive(form["eval_seconds"], "המרווח בין בדיקות", whole=False),
                stop_on="success", stair_interval=base["stair_interval"], hyper=hyper,
                **{flag: sweeps.get(flag, [base[flag]]) for flag in TIME_COMPARE})
    return TIME, cfg


# Rough seconds per training step with all cores busy, from the saved final evaluation: direct part, per planning step.
COST = {"Q": 50e-6, "Sarsa": 50e-6, "Expected": 60e-6, "Double": 50e-6, "MC": 35e-6, "ReplayQ": 50e-6, "Dyna": 50e-6, "Plus": 50e-6}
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
        raise ValueError("אין מה להריץ: ההשוואה שנבחרה לא משפיעה על השיטות שנבחרו (n רק בשיטות תכנון, κ רק ב־Dyna-Q+‎)")
    seconds = []
    for spec in specs.values():
        experiments.Rules(spec.stair_interval, spec.random_stairs, spec.random_phase, spec.floor_bonus)
        world = COURSE_BUILDINGS[spec.building]
        step = COST[spec.method] + PLAN_COST.get(spec.method, 0) * spec.hyper.planning_steps * (spec.method in PLANNERS)
        tests = spec.steps / spec.eval_every * (2 * spec.stair_interval if spec.random_phase else 1) * world.limit * 35e-6
        seconds.append(spec.steps * step + tests)
    return len(seconds), max(max(seconds), sum(seconds) / min(workers, len(seconds)))


def duration(seconds):
    if seconds < 90:
        return "כדקה"
    if seconds < 5400:
        return f"כ־{seconds / 60:.0f} דקות"
    return f"כ־{seconds / 3600:.1f} שעות"


# ---------------------------------------------------------------- running
class Runner:
    """One experiment at a time for the whole app, in a child process with its own workers."""

    def __init__(self):
        self.lock = RLock()
        self.process = self.folder = self.record = self.log = None
        self.started = self.elapsed = 0.
        self.total = 0
        self.stopped = self.failed = False
        self.finished_id = None
        atexit.register(self.shutdown)

    @property
    def running(self):
        with self.lock:
            if self.process is None:
                return False
            if self.process.poll() is None:
                return True
            self.elapsed = monotonic() - self.started
            self.failed = self.process.returncode != 0
            self.process = None
            self.log.close()
            self.finished_id = f"{self.folder.name}-{self.started}"
            return False

    def _launch(self, *extra):
        self.log = (self.folder / "ui_output.log").open("a" if extra else "w", encoding="utf-8")
        options = dict(start_new_session=True) if os.name != "nt" else dict(creationflags=subprocess.CREATE_NO_WINDOW)
        self.process = subprocess.Popen([sys.executable, "-u", "-m", "training.experiment_runner", str(self.folder), *extra],
                                        cwd=ROOT, stdout=self.log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                        env=dict(os.environ, PYTHONUTF8="1", MPLBACKEND="Agg"), **options)

    def start(self, name, label, kind, cfg, workers, total):
        with self.lock:
            if self.running:
                raise ValueError("ניסוי אחר עדיין רץ. עצרו אותו או חכו שיסתיים.")
            # The same step-budget experiment returns to its folder and continues; other runs get a new one.
            mark = sha1(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:8] if kind == STEPS else f"{datetime.now():%Y%m%d_%H%M%S}"
            self.folder = RUNS / f"ui_{name}_{mark}"
            self.folder.mkdir(parents=True, exist_ok=True)
            self.record = dict(kind=kind, label=label, preset=name, config=dict(cfg, name=self.folder.name), workers=workers,
                               started=datetime.now().isoformat(timespec="seconds"))
            (self.folder / RUN_FILE).write_text(json.dumps(self.record, ensure_ascii=False, indent=1), encoding="utf-8")
            self.total, self.stopped, self.started = total, False, monotonic()
            self._launch()

    def _kill(self):
        if self.process is None or self.process.poll() is not None:
            return
        if os.name == "nt":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(self.process.pid)], capture_output=True,
                           creationflags=subprocess.CREATE_NO_WINDOW)
        else:
            os.killpg(self.process.pid, signal.SIGKILL)
        self.process.wait(timeout=20)

    def stop(self):
        """Stop training, then draw the runs that did finish."""
        with self.lock:
            if not self.running or self.stopped:
                return
            self._kill()
            self.log.close()
            self.stopped = True
            self._launch("--draw")

    def shutdown(self):
        with self.lock:
            self._kill()

    def output(self):
        path = self.folder / "ui_output.log" if self.folder else None
        return path.read_text(encoding="utf-8", errors="replace").splitlines() if path and path.is_file() else []

    def status(self):
        with self.lock:
            running = self.running
            if self.folder is None:
                return progress_html(0, "עוד לא הופעל ניסוי")
            lines = self.output()
            elapsed = monotonic() - self.started if running else self.elapsed
            if self.record["kind"] == STEPS:
                done = len(list((self.folder / "runs").glob("*.json")))
            else:
                done = max([int(m[1]) for line in lines if (m := re.search(r"\[(\d+)/\d+\]", line))], default=0)
            percent = 100 * done / max(1, self.total)
            if self.record["kind"] == TIME and running:
                percent = max(percent, min(97, 100 * elapsed / (60 * self.record["config"]["total_minutes"])))
            counted = f"{done} מתוך {self.total} הרצות הסתיימו · {clock(elapsed)}"
            title = self.record["label"]
            if running:
                step = "נעצר, מצייר את מה שנאסף" if self.stopped else "מצייר גרפים" if done >= self.total else "מתאמן"
                return progress_html(min(99, percent), f"{title} · {step} · {counted}", lines[-1:] if done and not self.stopped else [])
            if self.failed:
                return progress_html(percent, f"{title} · " + ("נעצר לפני שהסתיימה הרצה אחת" if self.stopped and not done
                                                               else f"נעצר בשגיאה · {counted}"), [] if self.stopped else lines[-6:])
            return progress_html(percent if self.stopped else 100, f"{title} · {'נעצר' if self.stopped else 'הסתיים'} · {counted}")


def clock(seconds):
    seconds = int(seconds)
    return f"{seconds // 3600}:{seconds // 60 % 60:02d}:{seconds % 60:02d}"


def progress_html(percent, message, details=()):
    percent = int(percent)
    extra = "".join(f'<code dir="ltr">{escape(line[:400])}</code>' for line in details)
    return (f'<div dir="rtl" class="batch-progress"><div><strong>התקדמות הניסוי</strong><bdi>{percent}%</bdi></div>'
            f'<progress aria-label="התקדמות הניסוי" max="100" value="{percent}"></progress>'
            f'<span role="status">{escape(message)}</span>{extra}</div>')


RUNNER = Runner()


# ---------------------------------------------------------------- results
CAPTIONS = {
    "report_policies": "E1 · מי הגיע לגג, משימה אחת לכל מפה",
    "report_sweep": "צעדים עד הצלחה ראשונה לכל ערך של ההגדרה",
    "report_bonus": "צעדים עד הגג עם ובלי פרס על קומה",
    "report_clock": "ניסיונות במדרגות סגורות והמתנות",
    "report_gap": "כמה המסלול ארוך מהקצר ביותר",
    "report_curves": "אחוז ההצלחה לאורך האימון",
    "report_speed": "צעדים ועדכוני טבלה עד הצלחה ראשונה",
    "report_table_size": "מספר המצבים בטבלת Q",
    "results_matrix": "מי הגיע לגג, והקומה הגבוהה ביותר",
    "methods": "עקומות למידה לפי שיטה, ממוצע וסטיית תקן",
    "per_seed": "עקומות למידה, קו לכל seed",
    "clock_phases": "הצלחה לפי נקודת ההתחלה של השעון",
    "curves": "הקומה הגבוהה ביותר ואורך המסלול לאורך האימון",
}


def caption(path):
    if path.stem.startswith("sweep_"):
        key = next((k for k in [*SETTINGS, "observe"] if path.stem.startswith(f"sweep_{k}_")), "")
        name = SETTINGS[key].label if key in SETTINGS else OBSERVE_LABEL
        return f"{name} · " + ("צעדים עד הצלחה ראשונה" if path.stem.endswith("_summary") else "עקומות למידה")
    return next((text for key, text in CAPTIONS.items() if path.stem.startswith(key)), path.stem)


def gallery_items(paths):
    paths = sorted(dict.fromkeys(paths), key=lambda p: not p.stem.startswith("report_"))
    return [(str(p), caption(p)) for p in paths]


def data_files(folders):
    names = ("summary.csv", "summary_by_method.csv", "runs.csv", "curves.csv.gz", "config.json")
    return [str(f / n) for f in folders for n in names if (f / n).is_file()]


def summary_text(folders):
    parts = [(f / "summary.md").read_text(encoding="utf-8") for f in folders if (f / "summary.md").is_file()]
    return "\n\n".join(parts).replace("# תוצאות אימון לפי זמן", "").strip()


def results(title, folders, extra=()):
    folders = [Path(f) for f in folders]
    figures = [*extra, *(p for f in folders for p in sorted((f / "figures").glob("*.png")))]
    if not figures and not summary_text(folders):
        return f"### {title}\nאין עדיין תוצאות להצגה.", gr.update(value=[], visible=False), "", gr.update(value=None, visible=False)
    return (f"### {title}", gr.update(value=gallery_items(figures), visible=True), summary_text(folders),
            gr.update(value=data_files(folders) or None, visible=bool(data_files(folders))))


def message(text):
    """A popup for the user. It is not a failure of the program, so no traceback goes to the console."""
    return gr.Error(text, print_exception=False)


def saved_results(key):
    """The results of the report, with the report figures drawn again from the saved data."""
    if key == CUSTOM:
        raise message("לניסוי חופשי אין תוצאות שמורות. בחרו אחד מהניסויים E1 עד E9.")
    preset = PRESETS[key]
    append_activity("EXPERIMENT_REPORT_RESULTS", experiment=key)
    if not preset.saved:
        reason = ("התוצאות של E1 נמצאות בקובץ results/post_training_results.tsv. לחצו על \"הרצת הניסוי\" כדי לחשב אותן שוב, זה לוקח פחות מדקה."
                  if key == "E1" else "קובצי התוצאות של הניסוי הזה לא נשמרו בפרויקט. לחצו על \"הרצת הניסוי\" כדי ליצור אותם.")
        return f"### {preset.title}\n{reason}", gr.update(value=[], visible=False), "", gr.update(value=None, visible=False)
    folders = [RESULTS / name for name in preset.saved]
    out = RUNS / "ui_saved" / key
    shutil.rmtree(out, ignore_errors=True)
    drawn = draw_report([RESULTS / name for name in preset.figures or preset.saved], out)
    return results(f"תוצאות שמורות · {preset.title}", folders, drawn)


def run_choices():
    found = []
    for path in RUNS.glob(f"ui_*/{RUN_FILE}"):
        record = json.loads(path.read_text(encoding="utf-8"))
        found.append((record["started"], f"{record['label']} · {record['started'].replace('T', ' ')[:16]}", path.parent.name))
    return [(label, name) for _, label, name in sorted(found, reverse=True)]


def run_results(name):
    if not name or name not in {value for _, value in run_choices()}:
        raise message("בחרו הרצה מהרשימה")
    folder = RUNS / name
    record = json.loads((folder / RUN_FILE).read_text(encoding="utf-8"))
    return results(f"ההרצה שלי · {record['label']}", [folder])


# ---------------------------------------------------------------- the page
PAGE_CSS = """
#experiments-page{direction:rtl}
#experiments-page .slider_input_container,#experiment-summary table{direction:ltr}
#experiments-page [data-testid=block-info],#experiments-page .info-text,#experiments-page [data-testid=block-info]+div:not(.wrap),#experiments-page .prose,#experiments-page [role=combobox],#experiment-preset input{direction:rtl;unicode-bidi:isolate;text-align:right}
#experiments-page label span{unicode-bidi:plaintext}
#experiments-page .block,#experiments-page fieldset,#experiments-page [role=option]{direction:rtl;text-align:right}
#experiments-page input:not([role=combobox]),#experiment-summary .prose{direction:ltr}
#experiment-summary .prose{text-align:left}
#experiment-summary{overflow-x:auto}#experiment-summary table{font-size:.85rem}
#experiments-page label:has(>input[type=checkbox]),#experiments-page label:has(>input[type=radio]){column-gap:.5rem}
#experiments-page label>input[type=checkbox],#experiments-page label>input[type=radio]{margin-inline:0}
#experiments-page label>input+span{margin-inline:0}
#experiments-page .icon-wrap{right:auto;left:.9rem}
#experiment-summary th{white-space:nowrap}
#experiment-gallery .grid-wrap{max-height:none;overflow:visible}
#experiment-gallery .thumbnail-lg{aspect-ratio:auto;height:auto;display:flex;flex-direction:column}
#experiment-gallery .thumbnail-lg img{height:auto;width:100%}
#experiment-gallery .caption-label{position:static;order:-1;max-width:none;width:100%;text-align:right;direction:rtl;font-weight:600;border:0;border-radius:0}
#experiments-page h2{font-size:1.3rem;margin:1.1rem 0 .1rem;padding-top:.9rem;border-top:2px solid var(--border-color-primary)}
#experiments-page [data-testid=block-info]{color:#0b4f48;background:#d5f5ee;font-size:.95rem}
#experiments-page .info-text,#experiments-page [data-testid=block-info]+div:not(.wrap){color:var(--body-text-color);font-size:.88rem;line-height:1.45}
.dark #experiments-page [data-testid=block-info]{color:#bdf3e6;background:#12453f}
.run-plan{direction:rtl;text-align:right;padding:.9rem 1.1rem;border:1px solid var(--border-color-primary);border-radius:8px;background:var(--block-background-fill);color:var(--body-text-color);line-height:1.6}
.run-plan dl{display:grid;grid-template-columns:max-content 1fr;gap:.15rem 1.1rem;margin:0 0 .6rem}
.run-plan dt{font-weight:700}.run-plan dd{margin:0}.run-plan p{margin:.2rem 0 0}.run-plan .total{font-size:1.08rem;font-weight:700}
.run-plan.invalid{border:2px solid #b42318}.run-plan.invalid strong{color:#b42318}.dark .run-plan.invalid strong{color:#fda4a4}
.toast-message-text{direction:rtl;text-align:right;unicode-bidi:isolate}
.batch-progress code{display:block;text-align:left;white-space:pre-wrap;overflow-wrap:anywhere;font-size:.78rem}
"""


def describe(key, size, form):
    """The card before the run button: what is about to run, or what has to be fixed first."""
    if key != CUSTOM and PRESETS[key].kind == POLICIES:
        return '<div class="run-plan"><p class="total">36 משימות · פחות מדקה</p><p>תשעה מודלים מוכנים, ארבע מפות. אין אימון.</p></div>'
    try:
        kind, cfg = build_config(form)
        count, seconds = check(kind, cfg, int(form["workers"]))
    except (ValueError, TypeError) as exc:
        return f'<div class="run-plan invalid" role="alert"><strong>צריך לתקן לפני ההרצה:</strong> {escape(str(exc))}</div>'

    def items(values):
        return ", ".join(f"<bdi>{escape(str(v))}</bdi>" for v in values)

    words = {True: "עם", False: "בלי"} | {v: label for label, v in OBSERVE}
    sweeps = cfg.get("sweeps") or {k: cfg[k] for k in TIME_COMPARE if len(cfg.get(k, [])) > 1}
    compared = "<br>".join(f"<bdi dir=\"rtl\">{escape(COMPARE_LABELS[k])}</bdi>: "
                           + items(words[v] if isinstance(v, (bool, str)) else f"{v:.12g}" for v in values) for k, values in sweeps.items())
    length = (f"עד {cfg['total_minutes']:g} דקות לכל הניסוי. כל הרצה נעצרת כשהיא מגיעה לגג" if kind == TIME
              else f"{cfg['steps']:,} צעדים לכל הרצה")
    rows = [("מפות", items(cfg["buildings"])), ("שיטות", items(RL_LABELS[m] for m in cfg["methods"])), ("אורך", length),
            ("חזרות", f"{len(cfg['seeds'])} (<bdi>seeds {format_seeds(cfg['seeds'])}</bdi>)"), ("השוואות", compared or "אין")]
    total = f"{'הרצה אחת' if count == 1 else f'{count} הרצות'} · " + (f"עד {seconds / 60:g} דקות" if kind == TIME else f"הערכה גסה: {duration(seconds)}")
    notes = []
    if key != CUSTOM:
        preset = PRESETS[key]
        original = form_values(*preset_config(key, size == "demo")) | {"workers": form["workers"]}
        if (kind, cfg) != build_config(original):
            notes.append(f"שיניתם הגדרות, אז זה כבר לא בדיוק {key[:2]}. הכפתור \"איפוס ההגדרות\" מחזיר אותן.")
        elif size == "full" and preset.measured:
            notes.append(f"אצלנו, על 16 ליבות: {preset.measured}.")
        if size == "full" and seconds > 1800:
            notes.append("לבדיקה מהירה אפשר לבחור בשלב 1 בגודל \"קצרה\".")
    return ('<div class="run-plan"><dl>' + "".join(f"<dt>{name}</dt><dd>{value}</dd>" for name, value in rows)
            + f'</dl><p class="total">{total}</p>' + "".join(f"<p>{note}</p>" for note in notes) + "</div>")


def build_page(page):
    """Fill the route `page` (a gr.Blocks) with the experiments form, its controls and its results."""
    start = form_values(*preset_config(CUSTOM))
    updates = dict(zip(FORM, field_updates(start)))
    c = {}
    with gr.Column(elem_id="experiments-page"):
        gr.Markdown("# ניסויים\nארבעה שלבים: בוחרים ניסוי, מגדירים אותו, מריצים, ורואים גרפים וטבלאות.", rtl=True)

        gr.Markdown("## 1 · בחירת ניסוי", rtl=True)
        with gr.Row():
            preset = gr.Dropdown(PRESET_CHOICES, value=CUSTOM, label="ניסוי", filterable=False, scale=3, elem_id="experiment-preset",
                                 info="E1 עד E9 הם ניסויים מוכנים: בוחרים אחד וכל ההגדרות שלו מתמלאות לבד.")
            size = gr.Radio(size_choices("E2"), value="full", label="גודל ההרצה", scale=2, visible=False,
                            info="הרצה קצרה מתאימה לבדיקה מהירה. התוצאות שלה פחות מדויקות.")
        about = gr.Markdown(CUSTOM_ABOUT, rtl=True)

        gr.Markdown("## 2 · הגדרת הניסוי", rtl=True)
        no_settings = gr.Markdown("בניסוי הזה אין מה להגדיר. עברו לשלב 3.", visible=False, rtl=True)
        with gr.Column() as form_box:
            with gr.Row():
                c["buildings"] = gr.CheckboxGroup(list(COURSE_BUILDINGS), label="על אילו מפות לאמן?", info="מהקטנה לגדולה. מפה גדולה צריכה הרבה יותר צעדים.")
                c["methods"] = gr.CheckboxGroup(METHOD_CHOICES, label="אילו שיטות לאמן?", info="כל שיטה מתאמנת בנפרד על כל מפה.")
            with gr.Row():
                c["kind"] = gr.Radio([("לפי מספר צעדים", STEPS), ("לפי זמן, עד ההגעה לגג", TIME)], label="מתי האימון נעצר?")
                c["steps"] = gr.Number(label="כמה צעדים לכל הרצה?", precision=0, minimum=1, info="אפשר כל מספר, גם מיליונים.")
                c["minutes"] = gr.Number(label="כמה דקות לכל הניסוי?", minimum=0, info="הזמן מתחלק בין ההרצות אם אין מספיק ליבות.")
                c["seeds"] = gr.Textbox(label="אילו חזרות? (seeds)", info="כל seed הוא אימון חוזר עם אקראיות אחרת. 100-104 הן חמש חזרות.")
            c["compare"] = gr.Dropdown([], multiselect=True, label="מה להשוות? (לא חובה)", filterable=False, elem_id="experiment-compare",
                                       info="בחרו הגדרה כדי לבדוק כמה ערכים שלה. בכל השוואה משתנה רק הגדרה אחת, והשאר נשארות בערך הרגיל.")
            with gr.Row():
                c["observe_compare"] = gr.CheckboxGroup(OBSERVE, label=f"להשוות: {OBSERVE_LABEL}", min_width=260)
                for s in NUMBERS:
                    c[f"{s.key}_compare"] = gr.Textbox(label=f"להשוות: {s.label}", info="ערכים מופרדים בפסיק", min_width=260)
            with gr.Accordion("הגדרות מתקדמות · אפשר להשאיר כמו שהן", open=False):
                with gr.Row():
                    c["observe"] = gr.Radio(OBSERVE, label=OBSERVE_LABEL)
                    for s in FLAGS:
                        c[s.key] = gr.Checkbox(label=s.label, info=s.info)
                for i in range(0, len(NUMBERS), 3):
                    with gr.Row():
                        for s in NUMBERS[i:i + 3]:
                            c[s.key] = gr.Number(label=s.label, info=s.info, precision=0 if s.kind is int else None)
                with gr.Row():
                    c["eval_every"] = gr.Number(label="בדיקה כל כמה צעדים", precision=0, minimum=1, info="כל בדיקה היא נקודה בגרף")
                    c["eval_seconds"] = gr.Number(label="בדיקה כל כמה שניות", minimum=0, info="כל בדיקה היא נקודה בגרף")
                    c["workers"] = gr.Slider(1, CORES, step=1, label="הרצות במקביל",
                                             info=f"כמה אימונים ירוצו בו־זמנית. זוהו במחשב הזה {CORES} ליבות לוגיות. מומלץ {max(1, CORES - 1)}, ופחות אם עובדים עליו במקביל.")
            reset = gr.Button("איפוס ההגדרות", size="sm")
        for name, update in updates.items():
            for prop in ("choices", "value", "visible"):
                if prop in update:
                    setattr(c[name], prop, update[prop])
        fields = [c[name] for name in FORM]

        gr.Markdown("## 3 · בדיקה והרצה\nזה מה שירוץ. אם זה נכון, לחצו על \"הרצת הניסוי\".", rtl=True)
        plan = gr.HTML(describe(CUSTOM, "full", start), elem_id="experiment-plan")
        with gr.Row():
            run = gr.Button("הרצת הניסוי", variant="primary", scale=2)
            stop = gr.Button("עצירה וציור מה שנאסף", interactive=False, scale=1)
        status = gr.HTML(progress_html(0, "עוד לא הופעל ניסוי"), elem_id="experiment-status")

        gr.Markdown("## 4 · תוצאות\nבסוף ההרצה הגרפים והטבלה מופיעים כאן לבד. אפשר גם לפתוח הרצה קודמת, או את התוצאות השמורות של ניסוי E2 עד E9 שנבחר בשלב 1.", rtl=True)
        with gr.Row():
            history = gr.Dropdown([], label="הרצות קודמות מהממשק", scale=3, interactive=True)
            show_run = gr.Button("הצגת ההרצה", scale=1, interactive=False)
            show_saved = gr.Button("הצגת תוצאות שמורות", scale=1, interactive=False)
        title = gr.Markdown(rtl=True)
        gallery = gr.Gallery(visible=False, label="גרפים", columns=2, height="auto", object_fit="contain", format="png",
                             elem_id="experiment-gallery", buttons=["download", "fullscreen"])
        summary = gr.Markdown(elem_id="experiment-summary")
        files = gr.File(visible=False, label="קובצי הנתונים", file_count="multiple", interactive=False)
    seen = gr.State(None)
    timer = gr.Timer(2, active=True)
    shown = [title, gallery, summary, files]

    def refresh(key, chosen_size, *values):
        return describe(key, chosen_size, dict(zip(FORM, values)))

    def choose(key, chosen_size):
        kind, cfg = preset_config(key, chosen_size == "demo")
        form = form_values(kind, cfg)
        sizes = size_choices(key)
        has_form = kind != POLICIES
        return (PRESETS[key].about if key != CUSTOM else CUSTOM_ABOUT,
                gr.update(choices=sizes, visible=True) if sizes else gr.update(visible=False),
                gr.update(visible=has_form), gr.update(visible=not has_form),
                gr.update(interactive=key != CUSTOM and bool(PRESETS[key].saved)),
                describe(key, chosen_size, form), *field_updates(form))

    def reshape(key, chosen_size, *values):
        form = for_kind(dict(zip(FORM, values)))
        return describe(key, chosen_size, form), *field_updates(form)

    def buttons():
        running = RUNNER.running
        return RUNNER.status(), gr.update(interactive=not running), gr.update(interactive=running and not RUNNER.stopped)

    def begin(key, chosen_size, *values):
        form = dict(zip(FORM, values))
        try:
            if key != CUSTOM and PRESETS[key].kind == POLICIES:
                kind, cfg, count = POLICIES, {}, 36
            else:
                kind, cfg = build_config(form)
                count, _ = check(kind, cfg, int(form["workers"]))
            label = PRESETS[key].title if key != CUSTOM else "ניסוי חופשי"
            if kind != POLICIES and key != CUSTOM:
                original = build_config(form_values(*preset_config(key)))
                if (kind, cfg) != original:
                    demo = build_config(form_values(*preset_config(key, True)))
                    label += " · הרצה קצרה" if (kind, cfg) == demo else " · הגדרות ששונו"
            RUNNER.start(key, label, kind, cfg, int(form["workers"]), count)
        except (ValueError, TypeError) as exc:
            raise message(str(exc)) from exc
        append_activity("EXPERIMENT_STARTED", experiment=key, size=chosen_size, runs=count, folder=RUNNER.folder.name)
        return (*buttons(), describe(key, chosen_size, form))

    def halt():
        append_activity("EXPERIMENT_STOPPED", folder=RUNNER.folder.name if RUNNER.folder else None)
        RUNNER.stop()
        return buttons()

    def tick(last_seen):
        state = buttons()
        if RUNNER.running or RUNNER.finished_id == last_seen:
            return (*state, last_seen, gr.skip(), *(gr.skip() for _ in shown))
        choices = run_choices()
        name = RUNNER.folder.name
        return (*state, RUNNER.finished_id, gr.update(choices=choices, value=name), *run_results(name))

    def opened():
        choices = run_choices()
        return (*buttons(), RUNNER.finished_id, gr.update(choices=choices, value=choices[0][1] if choices else None))

    quiet = dict(api_name=False, show_progress="hidden")
    chosen = [about, size, form_box, no_settings, show_saved, plan, *fields]
    shape = (c["kind"], c["compare"])
    gr.on([preset.input, size.input, reset.click], choose, [preset, size], chosen, **quiet)
    gr.on([field.input for field in shape], reshape, [preset, size, *fields], [plan, *fields], **quiet)
    # Text pasted with the mouse gives no input event, so the plan is also refreshed when the field is left.
    typed = [field.blur for field in fields if isinstance(field, (gr.Textbox, gr.Number))]
    gr.on([field.input for field in fields if field not in shape] + typed, refresh, [preset, size, *fields], plan, trigger_mode="multiple", **quiet)
    run.click(begin, [preset, size, *fields], [status, run, stop, plan], **quiet)
    stop.click(halt, None, [status, run, stop], **quiet)
    timer.tick(tick, seen, [status, run, stop, seen, history, *shown], **quiet)
    show_saved.click(saved_results, preset, shown, api_name=False, concurrency_id="render", concurrency_limit=1)
    history.change(lambda name: gr.update(interactive=bool(name)), history, show_run, **quiet)
    show_run.click(run_results, history, shown, api_name=False)
    page.load(opened, None, [status, run, stop, seen, history], **quiet)
