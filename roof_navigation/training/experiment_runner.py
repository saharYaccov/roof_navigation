"""One experiment in its own process, so the app stays responsive and a run can be stopped.

    python -m training.experiment_runner <folder>            # train what is missing, then draw
    python -m training.experiment_runner <folder> --draw     # tables and figures from what was saved so far

The folder holds ui_run.json with {"kind": "steps" | "time" | "policies", "config": {...}, "workers": n}.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

RUN_FILE = "ui_run.json"


def test_policies(out):
    """E1: one mission per bundled policy and map, without the two supervised models."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from agents.mcts import load_project_priors
    from agents.model_catalog import RL_LABELS
    from environment.building import COURSE_BUILDINGS, Rules
    from training.reports import bundled_policies
    from training.training_metrics import sequential_comparison

    saved = bundled_policies()["buildings"]
    rows = []
    for name, world in COURSE_BUILDINGS.items():
        policies = {"MCTS": load_project_priors()[name], **saved[name]}
        summary = sequential_comparison(
            world, Rules(), 7, {m: (policies[m], "project", True) for m in RL_LABELS}
        )
        rows += [
            dict(building=name, model=r["label"], passed=r["passed"], outcome=r["outcome"], steps=r["steps"])
            for r in summary["results"]
            if r["method"] in RL_LABELS
        ]
        print(f"[{len(rows)}/{len(COURSE_BUILDINGS) * len(RL_LABELS)}] {name}", flush=True)
    with (out / "runs.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    maps, labels = list(COURSE_BUILDINGS), list(RL_LABELS.values())
    cell = {(r["building"], r["model"]): r for r in rows}
    lines = [
        (
            f"**{sum(r['passed'] for r in rows)} מתוך {len(rows)} משימות הצליחו.** "
            "המודלים המוכנים אומנו עם המורה. בכל תא: מספר הצעדים עד הגג."
        ),
        "",
        "| שיטה | " + " | ".join(maps) + " |",
        "|---|" + "---|" * len(maps),
    ]
    lines += [
        f"| {label} | "
        + " | ".join(str(cell[m, label]["steps"]) if cell[m, label]["passed"] else "✗" for m in maps)
        + " |"
        for label in labels
    ]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, label in enumerate(labels):
        for j, name in enumerate(maps):
            r = cell[name, label]
            ax.add_patch(
                plt.Rectangle(
                    (j, i), 1, 1, facecolor="#2e8b57" if r["passed"] else "#c0504d", edgecolor="white", lw=2
                )
            )
            ax.text(
                j + 0.5,
                i + 0.5,
                f"roof, {r['steps']} steps" if r["passed"] else "no roof",
                ha="center",
                va="center",
                color="white",
                fontsize=9,
            )
    ax.set(xlim=(0, len(maps)), ylim=(len(labels), 0))
    ax.set_xticks([j + 0.5 for j in range(len(maps))], maps)
    ax.set_yticks([i + 0.5 for i in range(len(labels))], labels)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title("Shipped policies, one mission per map", loc="left", fontsize=10)
    fig.tight_layout()
    (out / "figures").mkdir(exist_ok=True)
    fig.savefig(out / "figures" / "report_policies.png", dpi=200)
    plt.close(fig)


def execute(folder, draw_only=False):
    out = Path(folder)
    record = json.loads((out / RUN_FILE).read_text(encoding="utf-8"))
    kind, workers = record["kind"], record.get("workers")
    if kind == "policies":
        test_policies(out)
        return
    from report_figures import draw_report

    config = out / "ui_config.json"
    if not draw_only:
        config.write_text(json.dumps(record["config"], indent=2, ensure_ascii=False), encoding="utf-8")
    if kind == "steps":
        import experiments
        from training.experiment_plots import plot_all

        if draw_only:
            experiments.write_tables(out)
        else:
            experiments.run_experiment(config, out, workers)
        if any((out / "runs").glob("*.json")):
            print("DRAWING", flush=True)
            plot_all(out)
    else:
        import timed_training

        if draw_only:
            timed_training.report(out)
        else:
            timed_training.run(config, workers=workers, out=out)
    for path in draw_report([out], out / "figures"):
        print(path, flush=True)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("folder", type=Path)
    parser.add_argument("--draw", action="store_true", help="Do not train, only rebuild tables and figures")
    args = parser.parse_args()
    execute(args.folder, args.draw)


if __name__ == "__main__":
    main()
