"""The settings an experiment can have, and the ready-made experiments E1 to E10."""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from agents.model_catalog import RL_LABELS
from agents.rl_agent import Hyper
from environment.building import FLOOR_BONUS, MAX_SPAN, MIN_SPAN
from paths import ROOT

CONFIGS = ROOT / "experiments"
STEPS, TIME, POLICIES = "steps", "time", "policies"
TIMED = "timed_training/"


@dataclass(frozen=True)
class Setting:
    key: str
    label: str
    kind: type
    default: object
    info: str


DEFAULT_HYPER_VALUES = Hyper()
NUMBERS = (
    Setting("alpha", "α · קצב הלמידה", float, DEFAULT_HYPER_VALUES.alpha, "כמה כל עדכון משנה את הטבלה"),
    Setting("gamma", "γ · מקדם ההיוון", float, DEFAULT_HYPER_VALUES.gamma, "כמה חשוב תגמול עתידי"),
    Setting(
        "eps_start", "ε התחלתי", float, DEFAULT_HYPER_VALUES.eps_start, "סיכוי לפעולה אקראית בתחילת האימון"
    ),
    Setting("eps_end", "ε סופי", float, DEFAULT_HYPER_VALUES.eps_end, "סיכוי לפעולה אקראית אחרי הדעיכה"),
    Setting(
        "eps_decay",
        "צעדי הדעיכה של ε",
        int,
        DEFAULT_HYPER_VALUES.eps_decay,
        "תוך כמה צעדים ε יורד לערך הסופי",
    ),
    Setting(
        "planning_steps",
        "n · צעדי תכנון",
        int,
        DEFAULT_HYPER_VALUES.planning_steps,
        "רק ב־Dyna-Q, Dyna-Q+‎ ו־Replay Q",
    ),
    Setting("kappa", "κ · בונוס חקירה", float, DEFAULT_HYPER_VALUES.kappa, "רק ב־Dyna-Q+‎"),
    Setting("stair_interval", "צעדים בין פתיחת המדרגות לסגירתן", int, 5, f"מ־{MIN_SPAN} עד {MAX_SPAN}"),
    Setting("initial_q", "ערך Q התחלתי", float, 0.0, "הערך של מצב שעוד לא ביקרו בו"),
)
FLAGS = (
    Setting(
        "random_phase", "נקודת התחלה אקראית של השעון", bool, False, "כל אפיזודה מתחילה ברגע אחר של השעון"
    ),
    Setting("guide", "אימון עם מורה", bool, False, "המורה מדגים את הדרך בחלק מהאפיזודות"),
    Setting(
        "floor_bonus",
        f"פרס על עלייה בקומה · {FLOOR_BONUS:+g}",
        bool,
        False,
        "ירידה או נפילה מורידות אותו סכום",
    ),
)
OBSERVE = [("שעון מלא", "full"), ("רק פתוח או סגור", "gate"), ("בלי שעון", "none")]
OBSERVE_LABEL = "מה הסוכן יודע על השעון"
SETTINGS = {s.key: s for s in NUMBERS + FLAGS}
METHOD_CHOICES = [
    (RL_LABELS[m], m) for m in ("Q", "Sarsa", "Expected", "Double", "MC", "ReplayQ", "Dyna", "Plus")
]
COMPARE_LABELS = {"observe": OBSERVE_LABEL} | {k: s.label for k, s in SETTINGS.items()}
STEPS_ONLY = ("observe", "random_phase", "initial_q")  # timed training keeps these at their default
TIME_COMPARE = ("floor_bonus", "guide")
# Values offered when a setting is added to the comparison; the first ones are those of the hyperparameter sweep (E2).
SUGGESTED = {
    "alpha": (0.05, 0.1, 0.2, 0.5),
    "gamma": (0.9, 0.97, 0.99),
    "eps_start": (0.1, 0.3, 0.5),
    "planning_steps": (0, 5, 10, 20, 50),
    "kappa": (0, 0.002, 0.01, 0.05),
    "stair_interval": (2, 5, 10),
    "initial_q": (-33.333, 0),
    "eps_end": (0.01, 0.05, 0.1),
    "eps_decay": (10_000, 30_000, 100_000),
}
FORM = (
    "kind",
    "buildings",
    "methods",
    "seeds",
    "steps",
    "minutes",
    "eval_every",
    "eval_seconds",
    "workers",
    "compare",
    "observe",
    "observe_compare",
    *(f"{s.key}{part}" for s in NUMBERS for part in ("", "_compare")),
    *(s.key for s in FLAGS),
)


# The ready-made experiments
@dataclass(frozen=True)
class Preset:
    title: str
    about: str
    kind: str = STEPS
    configs: tuple = ()
    saved: tuple = ()  # result folders with the tables of this experiment
    figures: tuple = ()  # folders the report figure uses, when it joins several experiments
    demo: dict = field(default_factory=dict)
    measured: str = ""


_CEDAR = (TIMED + "timed_cedar_seeds", TIMED + "timed_cedar_rest")
_FINAL = tuple(f"final_{m}{part}" for m in ("moss", "fern", "cedar") for part in ("", "_rest"))
PRESETS = {
    "E1": Preset(
        "E1 · המודלים המוכנים (עם מורה)",
        "משימה אחת לכל מודל מוכן בכל אחת מארבע המפות. אין כאן אימון.",
        POLICIES,
        measured="פחות מדקה",
    ),
    "E2": Preset(
        "E2 · כיוון היפר־פרמטרים",
        "איזה ערך של כל הגדרה מביא להצלחה מהר יותר? תשע השוואות על Moss Court, בכל אחת משתנה הגדרה אחת.",
        configs=("moss_sweep",),
        saved=("moss_sweep",),
        demo=dict(seeds=[100], steps=150_000),
    ),
    "E3": Preset(
        "E3 · תקציב קטן, עם ובלי פרס על קומה",
        "האם פרס על עלייה בקומה עוזר כשיש מעט צעדים? אימון של 1.5 מיליון צעדים על Fern Gallery ו־Cedar"
        " Atrium.",
        configs=("floor_bonus",),
        demo=dict(seeds=[100], steps=500_000, eval_every=50_000, buildings=["Fern Gallery"]),
    ),
    "E4": Preset(
        "E4 · אימון לפי זמן, שלוש מפות",
        "אילו שיטות מגיעות לגג בזמן מוגבל? עד 30 דקות לכל מודל, seed אחד.",
        TIME,
        ("timed_2h",),
        (TIMED + "timed_2h",),
        demo=dict(total_minutes=6, buildings=["Fern Gallery"]),
        measured="עד שעתיים",
    ),
    "E4O": Preset(
        "E4 · אימון לפי זמן, Olympus Citadel, עוד ארבעה seeds",
        "האם גם seeds אחרים נכשלים במפה הגדולה ביותר? אותן הגדרות כמו E4, שמונה השיטות.",
        TIME,
        ("timed_olympus_seeds",),
        (TIMED + "timed_olympus_seeds",),
        demo=dict(seeds=[101], methods=["Q", "Dyna"], total_minutes=10),
        measured="כשעתיים",
    ),
    "E5": Preset(
        "E5 · אימון לפי זמן, Cedar Atrium, חמישה seeds",
        "כמה צעדים צריך עד הגג, עם ובלי פרס על קומה? השיטות: Q-learning, SARSA, Replay Q ו־Dyna-Q.",
        TIME,
        ("timed_cedar_seeds",),
        _CEDAR[:1],
        _CEDAR,
        dict(seeds=[100], methods=["ReplayQ", "Dyna"], total_minutes=20),
        "עד שעתיים ורבע",
    ),
    "E6": Preset(
        "E6 · אימון לפי זמן, Cedar Atrium, שאר השיטות",
        "אותה שאלה כמו E5, לשיטות Expected SARSA, Double Q, Monte Carlo ו־Dyna-Q+‎.",
        TIME,
        ("timed_cedar_rest",),
        _CEDAR[1:],
        _CEDAR,
        dict(seeds=[100], methods=["Expected"], total_minutes=35),
        "עד שלוש שעות",
    ),
    "E7": Preset(
        "E7 · השיטה Dyna-Q+‎ בלי בונוס החקירה (κ = 0)",
        "האם בונוס החקירה הוא הסיבה לכישלון של Dyna-Q+‎ על Cedar Atrium?",
        TIME,
        ("timed_cedar_plus_k0",),
        (TIMED + "timed_cedar_plus_k0",),
        demo=dict(seeds=[100], total_minutes=20),
        measured="עד שעה וחצי",
    ),
    "E8": Preset(
        "E8 · מה הסוכן יודע על השעון, ומורה",
        "האם הסוכן צריך לדעת מתי המדרגות ייפתחו, והאם מורה עוזר? משווים שעון מלא, רק פתוח או סגור, ובלי"
        " שעון.",
        configs=("clock_teacher",),
        saved=("clock_teacher",),
        demo=dict(seeds=[100]),
    ),
    "E9M": Preset(
        "E9 · הערכה סופית · Moss Court",
        "איזו שיטה מוצאת את המסלול הקצר ביותר? כל שמונה השיטות, שעון אקראי, 10 seeds חדשים.",
        configs=("final_moss", "final_moss_rest"),
        saved=_FINAL[:2],
        figures=_FINAL,
        demo=dict(seeds=[200], steps=800_000),
        measured="כ־11 דקות",
    ),
    "E9F": Preset(
        "E9 · הערכה סופית · Fern Gallery",
        "איזו שיטה מוצאת את המסלול הקצר ביותר? כל שמונה השיטות, שעון אקראי, 10 seeds חדשים.",
        configs=("final_fern", "final_fern_rest"),
        saved=_FINAL[2:4],
        figures=_FINAL,
        demo=dict(seeds=[200], steps=2_000_000),
        measured="כשעתיים",
    ),
    "E9C": Preset(
        "E9 · הערכה סופית · Cedar Atrium",
        "איזו שיטה מוצאת את המסלול הקצר ביותר? כל שמונה השיטות, שעון אקראי, 5 seeds חדשים.",
        configs=("final_cedar", "final_cedar_rest"),
        saved=_FINAL[4:],
        figures=_FINAL,
        demo=dict(seeds=[200], steps=15_000_000, methods=["Q", "Dyna", "ReplayQ"]),
        measured="כ־15 שעות",
    ),
    "E10T": Preset(
        "E10 · כיוון על Fern Gallery · Q-learning ו־SARSA",
        "האם ערכים אחרים של α ושל ε ההתחלתי מאיצים את הלמידה גם במפה גדולה יותר? שעון אקראי.",
        configs=("tune_fern_td",),
        saved=("tune_fern_td",),
        demo=dict(seeds=[100], steps=3_000_000),
        measured="כ־22 דקות",
    ),
    "E10D": Preset(
        "E10 · כיוון על Fern Gallery · Dyna-Q",
        "איך α, ‏ε ההתחלתי ומספר צעדי התכנון משפיעים על Dyna-Q במפה גדולה יותר? שעון אקראי.",
        configs=("tune_fern_dyna",),
        saved=("tune_fern_dyna",),
        demo=dict(seeds=[100], steps=1_000_000),
        measured="כ־28 דקות",
    ),
}
CUSTOM = "custom"
CUSTOM_ABOUT = "ניסוי קטן שמוכן להרצה, כדקה. שנו בשלב 2 את המפות, השיטות וההגדרות לפי מה שתרצו לבדוק."
PRESET_CHOICES = [("ניסוי חופשי · הגדרות לבחירתכם", CUSTOM)] + [(p.title, key) for key, p in PRESETS.items()]
CUSTOM_CONFIG = dict(
    buildings=["Moss Court"], methods=["Q", "Dyna"], seeds=[100, 101], steps=100_000, eval_every=5_000
)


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
