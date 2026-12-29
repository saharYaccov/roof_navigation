"""Run one experiment in a separate process (training/experiment_runner.py), and show the results of finished runs."""

from __future__ import annotations

import atexit
import json
import os
import re
import shutil
import signal
import subprocess
import sys
from datetime import datetime
from hashlib import sha1
from html import escape
from pathlib import Path
from threading import RLock
from time import monotonic

import gradio as gr

from paths import RESULTS_DIR, ROOT
from report_figures import draw_report
from training.experiment_runner import RUN_FILE
from ui.activity_log import append_activity
from ui.experiment_presets import (
    CONFIGS,
    CUSTOM,
    OBSERVE_LABEL,
    PRESETS,
    SETTINGS,
    STEPS,
    TIME,
)

RUNS = Path(os.environ.get("SONEXA_EXPERIMENT_RUNS", CONFIGS / "runs"))


class Runner:
    """One experiment at a time for the whole app, in a child process with its own workers."""

    def __init__(self):
        self.lock = RLock()
        self.process = self.folder = self.record = self.log = None
        self.started = self.elapsed = 0.0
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
        options = (
            dict(start_new_session=True)
            if os.name != "nt"
            else dict(creationflags=subprocess.CREATE_NO_WINDOW)
        )
        self.process = subprocess.Popen(
            [sys.executable, "-u", "-m", "training.experiment_runner", str(self.folder), *extra],
            cwd=ROOT,
            stdout=self.log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            env=dict(os.environ, PYTHONUTF8="1", MPLBACKEND="Agg"),
            **options,
        )

    def start(self, name, label, kind, cfg, workers, total):
        with self.lock:
            if self.running:
                raise ValueError("ניסוי אחר עדיין רץ. עצרו אותו או חכו שיסתיים.")
            # The same step-budget experiment returns to its folder and continues; other runs get a new one.
            mark = (
                sha1(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:8]
                if kind == STEPS
                else f"{datetime.now():%Y%m%d_%H%M%S}"
            )
            self.folder = RUNS / f"ui_{name}_{mark}"
            self.folder.mkdir(parents=True, exist_ok=True)
            self.record = dict(
                kind=kind,
                label=label,
                preset=name,
                config=dict(cfg, name=self.folder.name),
                workers=workers,
                started=datetime.now().isoformat(timespec="seconds"),
            )
            (self.folder / RUN_FILE).write_text(
                json.dumps(self.record, ensure_ascii=False, indent=1), encoding="utf-8"
            )
            self.total, self.stopped, self.started = total, False, monotonic()
            self._launch()

    def _kill(self):
        if self.process is None or self.process.poll() is not None:
            return
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/T", "/F", "/PID", str(self.process.pid)],
                capture_output=True,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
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
        return (
            path.read_text(encoding="utf-8", errors="replace").splitlines() if path and path.is_file() else []
        )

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
                done = max(
                    [int(m[1]) for line in lines if (m := re.search(r"\[(\d+)/\d+\]", line))], default=0
                )
            percent = 100 * done / max(1, self.total)
            if self.record["kind"] == TIME and running:
                percent = max(percent, min(97, 100 * elapsed / (60 * self.record["config"]["total_minutes"])))
            counted = f"{done} מתוך {self.total} הרצות הסתיימו · {clock(elapsed)}"
            title = self.record["label"]
            if running:
                step = (
                    "נעצר, מצייר את מה שנאסף"
                    if self.stopped
                    else "מצייר גרפים" if done >= self.total else "מתאמן"
                )
                return progress_html(
                    min(99, percent),
                    f"{title} · {step} · {counted}",
                    lines[-1:] if done and not self.stopped else [],
                )
            if self.failed:
                return progress_html(
                    percent,
                    f"{title} · "
                    + (
                        "נעצר לפני שהסתיימה הרצה אחת"
                        if self.stopped and not done
                        else f"נעצר בשגיאה · {counted}"
                    ),
                    [] if self.stopped else lines[-6:],
                )
            return progress_html(
                percent if self.stopped else 100,
                f"{title} · {'נעצר' if self.stopped else 'הסתיים'} · {counted}",
            )


def clock(seconds):
    seconds = int(seconds)
    return f"{seconds // 3600}:{seconds // 60 % 60:02d}:{seconds % 60:02d}"


def progress_html(percent, message, details=()):
    percent = int(percent)
    extra = "".join(f'<code dir="ltr">{escape(line[:400])}</code>' for line in details)
    return (
        '<div dir="rtl" class="batch-progress"><div><strong>התקדמות'
        f' הניסוי</strong><bdi>{percent}%</bdi></div><progress aria-label="התקדמות הניסוי" max="100"'
        f' value="{percent}"></progress><span role="status">{escape(message)}</span>{extra}</div>'
    )


RUNNER = Runner()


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
        return (
            f"### {title}\nאין עדיין תוצאות להצגה.",
            gr.update(value=[], visible=False),
            "",
            gr.update(value=None, visible=False),
        )
    return (
        f"### {title}",
        gr.update(value=gallery_items(figures), visible=True),
        summary_text(folders),
        gr.update(value=data_files(folders) or None, visible=bool(data_files(folders))),
    )


def message(text):
    """A popup for the user. It is not a failure of the program, so no traceback goes to the console."""
    return gr.Error(text, print_exception=False)


def saved_results(key):
    """The results of the report, with the report figures drawn again from the saved data."""
    if key == CUSTOM:
        raise message("לניסוי חופשי אין תוצאות שמורות. בחרו אחד מהניסויים E1 עד E10.")
    preset = PRESETS[key]
    append_activity("EXPERIMENT_REPORT_RESULTS", experiment=key)
    if not preset.saved:
        reason = (
            'התוצאות של E1 נמצאות בקובץ results/post_training_results.tsv. לחצו על "הרצת הניסוי" כדי לחשב'
            " אותן שוב, זה לוקח פחות מדקה."
            if key == "E1"
            else 'קובצי התוצאות של הניסוי הזה לא נשמרו בפרויקט. לחצו על "הרצת הניסוי" כדי ליצור אותם.'
        )
        return (
            f"### {preset.title}\n{reason}",
            gr.update(value=[], visible=False),
            "",
            gr.update(value=None, visible=False),
        )
    folders = [RESULTS_DIR / name for name in preset.saved]
    out = RUNS / "ui_saved" / key
    shutil.rmtree(out, ignore_errors=True)
    drawn = draw_report([RESULTS_DIR / name for name in preset.figures or preset.saved], out)
    return results(f"תוצאות שמורות · {preset.title}", folders, drawn)


def run_choices():
    found = []
    for path in RUNS.glob(f"ui_*/{RUN_FILE}"):
        record = json.loads(path.read_text(encoding="utf-8"))
        found.append(
            (
                record["started"],
                f"{record['label']} · {record['started'].replace('T', ' ')[:16]}",
                path.parent.name,
            )
        )
    return [(label, name) for _, label, name in sorted(found, reverse=True)]


def run_results(name):
    if not name or name not in {value for _, value in run_choices()}:
        raise message("בחרו הרצה מהרשימה")
    folder = RUNS / name
    record = json.loads((folder / RUN_FILE).read_text(encoding="utf-8"))
    return results(f"ההרצה שלי · {record['label']}", [folder])
