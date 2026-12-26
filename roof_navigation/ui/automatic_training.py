"""Comparing all models after training, and the automatic training of the whole family from a JSON file."""

from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import replace
from html import escape
from pathlib import Path

import gradio as gr
import orjson

from agents.model_catalog import NAMES, SUPERVISED_LABELS
from environment.building import BUILDINGS, CUBE
from environment.missions import LABELS
from training import auto_train
from training.training_metrics import sequential_comparison
from ui.activity_log import append_activity
from ui.learning_view import comparison_plot
from ui.result_panels import (
    TEST_VERDICTS,
    batch_progress_bar,
    model_details,
    result_table,
)
from ui.session import SAVED


def compare_playable_policies(session):
    policies = {}
    project = SAVED["buildings"][session.building.name]
    for method in NAMES:
        personal = session.checkpoints.get((session.building.name, method, session.rules))
        policies[method] = (
            (project[method], "project", True) if personal is None else (personal, "session", False)
        )
    if session.mode == "learn":
        policies[session.method] = (
            session.checkpoints[session.checkpoint_id],
            "current live training",
            False,
        )
    return sequential_comparison(session.building, session.rules, session.seed, policies)


def finish_live_comparison(session):
    session.save_live_policy()
    summary = compare_playable_policies(session)
    session.learner.trace.event("COMPARISON", **summary)
    session.journal.flush()
    context = (session.building.name, session.rules)
    session.tested_batches.pop(context, None)
    session.comparison_seeds[context] = session.seed
    session.remember_final_test(summary, "live")
    session.comparison_summary = summary


def visible_settings(config_file, building_name, span, random_stairs, floor_bonus=False):
    if isinstance(config_file, auto_train.Settings):
        cfg = config_file
    else:
        data = orjson.loads(Path(config_file or auto_train.DEFAULT_CONFIG).read_bytes())
        cfg = auto_train.Settings.from_dict(data.get("config", data) if isinstance(data, dict) else data)
    return replace(
        cfg,
        building=building_name,
        stair_interval=5 if BUILDINGS[building_name] is CUBE else int(span),
        random_stairs=bool(random_stairs and BUILDINGS[building_name].stage in (3, 4)),
        floor_bonus=bool(floor_bonus),
    )


def automatic_training(cfg):
    snapshot = (0, "מכין את המודלים לאימון")

    def on_status(done, total, message):
        nonlocal snapshot
        snapshot = (int(100 * done / total), message)

    try:
        if isinstance(cfg, str):
            raise ValueError(cfg)
        with ThreadPoolExecutor(max_workers=1) as worker:
            job = worker.submit(auto_train.train_all, cfg, on_status=on_status)
            last = None
            while not job.done():
                current = snapshot
                if current != last:
                    yield batch_progress_bar(*current), gr.skip()
                    last = current
                wait([job], timeout=0.2)
            results = job.result()
        comparison_file = next(iter(results.values()))["comparison_file"]
        append_activity(
            "AUTOMATIC_TRAINING_COMPLETED",
            building=getattr(cfg.building, "name", cfg.building),
            seed=cfg.seed,
            result_count=len(results),
        )
    except Exception as exc:
        append_activity("AUTOMATIC_TRAINING_FAILED", error_type=type(exc).__name__)
        yield batch_progress_bar(min(snapshot[0], 99), f"האימון נעצר · {exc}"), gr.skip()
        raise gr.Error(str(exc)) from exc
    yield batch_progress_bar(*snapshot), {
        "id": Path(comparison_file).stem,
        "comparison_file": comparison_file,
        "seed": cfg.seed,
        "method": cfg.method,
    }


def automatic_outputs(batch):
    comparison_file = batch["comparison_file"]
    summary = orjson.loads(Path(comparison_file).read_bytes())
    cfg = auto_train.Settings.from_dict(summary["config"])
    results = summary["training"]
    runs = summary["runs"]
    paths = [r.get("download_path", r.get("path")) for r in results.values()]
    logs = [r["journal"] for r in results.values() if r.get("journal")]
    headers = (
        "מודל",
        "צעדי אימון",
        "צעדים חדשים",
        "שניות אימון בהרצה",
        "צעדים/שנייה",
        "מינימום צעדים להצלחה",
        "שניות באפיזודה המוצלחת הראשונה",
        "מדד חיזוקים / 100",
        "סיבת סיום האימון",
        "בדיקת משחק",
    )
    table = []
    for row in summary["results"]:
        method = row["method"]
        color, _, _ = TEST_VERDICTS[row["passed"]]
        button = model_details(method, "training", row["explanation"], row["score_explanation"], color)
        r = results.get(row["label"])
        if r and "error" not in r:
            first = r["first_success_seconds"]
            values = [
                f"{r['steps']:,}",
                f"{r['new_steps']:,}",
                f"{r['elapsed']:.3f}",
                f"{r['steps_per_second']:,.0f}",
                r["minimum_success_steps"] or "—",
                "—" if first is None else f"{first:.4f}",
            ]
            stop = "יעד המסלול הושג" if r["stop_reason"] == "converged" else "מכסת צעדים"
        else:
            values = ["—"] * 6
            stop = "למידה מונחית" if method in SUPERVISED_LABELS else "שגיאה"
        test = LABELS.get(row["outcome"], "לא הורץ")
        if row["steps"] is not None:
            test += f" · {row['steps']} צעדים"
        weighted = "—" if row["rl_score"] is None else f"{row['rl_score']:.1f}"
        cells = "".join(f"<td>{escape(str(v))}</td>" for v in [*values, weighted, stop, test])
        table.append(f'<tr><th scope="row">{button}</th>{cells}</tr>')
    average = summary["mean_rl_score"]
    mean_text = "—" if average is None else f"{average:.1f}"
    header_cells = "".join(f"<th>{h}</th>" for h in headers)
    message = (
        f'<section dir="rtl" class="readout"><h3>{escape(cfg.building)} · תוצאות האימון</h3>'
        f"<p>עד {cfg.total_steps:,} צעדים לכל מודל חיזוקים. לחצו על שם המודל להסבר באנגלית על תוצאת מבחן הסיום.</p>"
        f'<div style="overflow-x:auto"><table><thead><tr>{header_cells}</tr></thead>'
        f'<tbody>{"".join(table)}</tbody><tfoot><tr><th colspan="7">ממוצע מודלי החיזוקים שנבחנו</th>'
        f'<td>{mean_text}</td><td colspan="2"></td></tr></tfoot></table></div>'
        "<small>מבחן שנכשל מקבל 0. לאחר הצלחה המדד משקלל 70% שיעור הצלחות באימון ו־30% יעילות צעדים. הגרף"
        " מציג מרחק לגג לאורך מבחן הסיום.</small></section>"
    )
    return (
        message,
        *paths,
        logs,
        comparison_file,
        gr.update(value=comparison_plot(runs), visible=True),
        result_table(summary, "auto"),
    )
