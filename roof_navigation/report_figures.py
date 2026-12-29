"""The figures of the report and the presentation, drawn from saved experiment folders.

    python report_figures.py                       # every report figure, from results/
    python report_figures.py <folder> [<folder>]   # the figures that fit these output folders

A folder is the output of experiments.py (runs.csv, groups.json, curves.csv.gz) or of
timed_training.py (summary.csv). The experiments page of the app uses the same functions, so a new
run gives the same kind of figure as the report. A figure is skipped when the data does not fit it.
"""

from __future__ import annotations

import csv
import gzip
import json
import statistics as st
import sys
from collections import defaultdict
from functools import wraps
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from agents.model_catalog import PLANNERS  # noqa: E402
from environment.building import BUILDINGS  # noqa: E402
from paths import RESULTS_DIR  # noqa: E402

RESULTS = RESULTS_DIR
INK, SUB, GRID, GRAY, BLUE, ORANGE = "#191919", "#555555", "#e6e6e6", "#b9b9b9", "#257de0", "#f47230"
NAMES = {
    "Q": "Q-learning",
    "Sarsa": "SARSA",
    "Dyna": "Dyna-Q",
    "Plus": "Dyna-Q+",
    "ReplayQ": "Replay Q",
    "Expected": "Expected SARSA",
    "Double": "Double Q-learning",
    "MC": "Monte Carlo",
}
COLORS = {
    "Q": BLUE,
    "Sarsa": "#008a17",
    "Dyna": ORANGE,
    "Plus": "#6a4ce2",
    "ReplayQ": "#00b894",
    "Expected": "#f2a600",
    "Double": "#ee7fac",
    "MC": "#7f7f7f",
}
MARKERS = {
    "Q": "o",
    "Sarsa": "s",
    "Dyna": "^",
    "Plus": "D",
    "ReplayQ": "v",
    "Expected": "P",
    "Double": "X",
    "MC": "*",
}
STYLE = {
    "font.family": ["Arial", "DejaVu Sans"],
    "font.size": 9,
    "axes.edgecolor": "#9a9a9a",
    "axes.labelcolor": SUB,
    "xtick.color": SUB,
    "ytick.color": SUB,
    "text.color": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "savefig.dpi": 220,
    "axes.linewidth": 0.8,
}
SWEEP_LABELS = {
    "alpha": "Learning rate α",
    "planning_steps": "Planning steps n",
    "kappa": "Exploration bonus κ",
    "gamma": "Discount γ",
    "eps_start": "Initial ε",
    "eps_end": "Final ε",
    "eps_decay": "ε decay steps",
    "stair_interval": "Stair interval",
    "initial_q": "Initial Q",
}


def styled(draw):
    """Draw with the report style and leave the global matplotlib settings as they were."""

    @wraps(draw)
    def wrapper(*args, **kwargs):
        with plt.rc_context(STYLE):
            return draw(*args, **kwargs)

    return wrapper


def table(folder, name):
    path = Path(folder) / name
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def curves(folder):
    path = Path(folder) / "curves.csv.gz"
    if path.is_file():
        with gzip.open(path, "rt", newline="", encoding="utf-8") as stream:
            yield from csv.DictReader(stream)


def config(folder):
    return json.loads((Path(folder) / "config.json").read_text(encoding="utf-8"))


def grid(ax, axis="y"):
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color=GRID, lw=0.7)
    ax.tick_params(length=0)


def save(fig, out, name):
    path = Path(out) / f"{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def scale(steps):
    return (1e6, "millions") if steps >= 2e6 else (1e3, "thousands")


def map_title(name):
    size = BUILDINGS[name].size
    return f"{name} ({size}×{size})"


def grouped(rows):
    """Baseline comparisons only: {map: {method: rows}}, maps from small to large."""
    data = defaultdict(lambda: defaultdict(list))
    for row in rows:
        data[row["building"]][row["method"]].append(row)
    return {name: data[name] for name in BUILDINGS if name in data}


def is_sweep(folder):
    return bool(config(folder).get("sweeps"))


@styled
def sweep_figure(folder, out):
    """Report figure 2: steps to first success for each value of the numeric settings."""
    if not (Path(folder) / "groups.json").is_file():
        return None
    cfg = config(folder)
    groups = json.loads((Path(folder) / "groups.json").read_text(encoding="utf-8"))
    runs = {row["run_id"]: row for row in table(folder, "runs.csv")}
    building = cfg["buildings"][0]
    params = [p for p in SWEEP_LABELS if len(cfg.get("sweeps", {}).get(p, [])) > 1][:3]
    if not params or not runs:
        return None
    budget = cfg["steps"]
    unit, unit_name = scale(budget)
    fig, axes = plt.subplots(
        1, len(params), figsize=(max(3.4, 6.4 * len(params) / 3), 2.55), sharey=True, squeeze=False
    )
    shown = []
    for ax, param in zip(axes[0], params):
        values = sorted(cfg["sweeps"][param])
        methods = [m for m in cfg["methods"] if any(g["sweep"] == param and g["method"] == m for g in groups)]
        for j, method in enumerate(methods):
            points = []
            for i, value in enumerate(values):
                ids = next(
                    (
                        g["runs"]
                        for g in groups
                        if (g["building"], g["sweep"], g["value"], g["method"])
                        == (building, param, value, method)
                    ),
                    [],
                )
                rows = [runs[r] for r in ids if r in runs]
                if not rows:
                    continue
                ok = sum(float(r["final_success"]) == 1 for r in rows)
                first = [float(r["first_success_step"]) for r in rows if r["first_success_step"]]
                points.append(
                    (
                        i + (j - (len(methods) - 1) / 2) * 0.09,
                        st.mean(first) / unit if ok and first else budget / unit,
                        ok,
                        len(rows),
                    )
                )
            if not points:
                continue
            shown.append(method)
            ax.plot([p[0] for p in points], [p[1] for p in points], color=COLORS[method], lw=1.6, zorder=2)
            for x, y, ok, n in points:
                ax.plot(
                    x,
                    y,
                    MARKERS[method],
                    ms=5.5,
                    mfc=COLORS[method] if ok == n else "white",
                    mec=COLORS[method],
                    mew=1.4,
                    zorder=3,
                )
                if ok < n and method != "Q":
                    top = y == budget / unit
                    offset, align = (
                        ((8, 5), "left")
                        if top and x < 1
                        else (
                            ((-7, -3), "right")
                            if top
                            else ((7, 2), "left") if method == "Sarsa" else ((-7, 6), "center")
                        )
                    )
                    ax.annotate(
                        f"{ok}/{n}",
                        (x, y),
                        xytext=offset,
                        textcoords="offset points",
                        fontsize=8,
                        ha=align,
                        color=INK,
                    )
        ax.set_xticks(range(len(values)), [f"{v:g}" for v in values])
        ax.set_title(SWEEP_LABELS[param])
        ax.axhline(budget / unit, color=SUB, lw=0.8, ls=":")
        grid(ax)
        ax.set_ylim(0, budget / unit * 1.125)
        ax.set_xlim(-0.35, len(values) - 0.65)
    axes[0][0].set_ylabel(f"steps to first success ({unit_name})")
    methods = [m for m in cfg["methods"] if m in shown]
    fig.legend(
        handles=[
            Line2D([], [], color=COLORS[m], marker=MARKERS[m], ms=5.5, lw=1.6, label=NAMES[m])
            for m in methods
        ],
        loc="upper center",
        ncol=min(4, max(1, len(methods))),
        frameon=False,
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92 if len(methods) <= 4 else 0.85))
    return save(fig, out, "report_sweep")


@styled
def bonus_figure(folders, out):
    """Report figure 3 and slide 12: steps to the roof with and without the floor bonus."""
    made = []
    rows = [r for folder in folders for r in table(folder, "summary.csv") if "first_greedy_success_step" in r]
    if not rows:  # Step-budget runs that compare the floor bonus use the same figure.
        rows = [
            dict(r, first_greedy_success_step=r["first_success_step"])
            for folder in folders
            if "floor_bonus" in config(folder).get("sweeps", {})
            for r in table(folder, "runs.csv")
        ]
    if len({r["floor_bonus"] for r in rows}) < 2:
        return made
    for building, methods in grouped(rows).items():
        steps = defaultdict(list)
        for method, runs in methods.items():
            for r in runs:
                if r["first_greedy_success_step"]:
                    steps[method, r["floor_bonus"]].append(float(r["first_greedy_success_step"]))
        order = [
            m
            for m in ("Dyna", "ReplayQ", "Expected", "Sarsa", "Q", "Double", "Plus", "MC")
            if steps[m, "False"] or steps[m, "True"]
        ]
        if not order:
            continue
        seeds = {m: len({r["seed"] for r in methods[m]}) for m in order}
        top = max(max(v) for v in steps.values() if v)
        unit, unit_name = (1e6, "million") if top >= 2e6 else (1e3, "thousand")
        height = top / unit
        fig, ax = plt.subplots(figsize=(max(4.8, 6.3 * len(order) / 6), 2.6))
        for i, method in enumerate(order):
            for k, (bonus, color) in enumerate((("False", BLUE), ("True", ORANGE))):
                values = [v / unit for v in steps[method, bonus]]
                x = i + (k - 0.5) * 0.4
                if not values:
                    ax.text(x, height * 0.02, "–", ha="center", va="bottom", fontsize=9)
                    continue
                middle = st.median(values)
                ax.bar(x, middle, 0.36, color=color, zorder=2)
                ax.scatter([x] * len(values), values, s=9, color=INK, zorder=3, lw=0.6, edgecolor="white")
                ax.text(
                    x,
                    max(values) + height * 0.019,
                    f"{middle:.1f}" if unit == 1e6 else f"{middle:.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                )
        ax.set_xticks(
            range(len(order)), [f"{NAMES[m]}\n({seeds[m]} seed{'s' if seeds[m] > 1 else ''})" for m in order]
        )
        ax.set_xlim(-0.55, len(order) - 0.45)
        ax.set_ylim(0, height * 1.32)
        ax.set_ylabel(f"{unit_name} steps")
        ax.set_title(map_title(building))
        grid(ax)
        ax.legend(
            handles=[
                plt.Rectangle((0, 0), 1, 1, color=BLUE, label="without floor bonus"),
                plt.Rectangle((0, 0), 1, 1, color=ORANGE, label="with floor bonus"),
                Line2D([], [], marker="o", ls="", color=INK, ms=3.5, label="one seed"),
            ],
            loc="upper left",
            frameon=False,
            ncol=1 if len(order) >= 5 else 3,
            fontsize=8,
            columnspacing=1.2,
        )
        fig.tight_layout()
        made.append(save(fig, out, f"report_bonus_{building.replace(' ', '_')}"))
    return made


@styled
def clock_figure(folder, out):
    """Report figure 4 and slide 8: blocked stair attempts and waits per level of clock information."""
    levels = (("none", "no clock"), ("gate", "open/closed only"), ("full", "full clock"))
    if "observe" not in config(folder).get("sweeps", {}):
        return None
    last = {row["run_id"]: row for row in curves(folder)}
    data = defaultdict(lambda: defaultdict(list))
    for r in table(folder, "runs.csv"):
        if r["guide"] == "False" and float(r["final_success"]) == 1 and r["run_id"] in last:
            row = last[r["run_id"]]
            data[r["observe"]][r["method"]].append((float(row["greedy_blocked"]), float(row["greedy_waits"])))
    levels = [level for level in levels if data[level[0]]]
    if len(levels) < 2:
        return None
    fig, ax = plt.subplots(figsize=(5.6, 1.75))
    widest = 0
    for i, (level, _) in enumerate(levels):
        blocked, waits = (st.mean(st.mean(x[k] for x in v) for v in data[level].values()) for k in (0, 1))
        widest = max(widest, blocked, waits)
        y = len(levels) - 1 - i
        for value, shift, color in ((blocked, 0.19, ORANGE), (waits, -0.19, BLUE)):
            ax.barh(y + shift, value, 0.34, color=color, zorder=2)
            ax.text(value + 0.07, y + shift, f"{value:.2f}", va="center", fontsize=9)
    ax.set_yticks(range(len(levels))[::-1], [name for _, name in levels])
    ax.set_xlim(0, widest * 1.16 or 1)
    ax.set_xlabel("actions per greedy trip (mean)")
    grid(ax, "x")
    ax.legend(
        handles=[
            plt.Rectangle((0, 0), 1, 1, color=ORANGE, label="blocked stair attempts"),
            plt.Rectangle((0, 0), 1, 1, color=BLUE, label="waits"),
        ],
        loc="lower right",
        frameon=False,
    )
    fig.tight_layout()
    return save(fig, out, "report_clock")


def never_reached(rows):
    def phases(r):
        return json.loads(r["final_phase_success"] or "{}").values()

    return all(
        float(r["final_success"]) == 0 and not any(phases(r)) and not r["first_success_step"] for r in rows
    )


@styled
def gap_figure(folders, out):
    """Report figure 5 and slide 9: how far the final route is from the shortest one."""
    data = grouped(r for folder in folders if not is_sweep(folder) for r in table(folder, "runs.csv"))
    if not data:
        return None
    order = [
        m
        for m in ("Dyna", "ReplayQ", "Q", "Expected", "Sarsa", "Double", "Plus", "MC")
        if any(m in methods for methods in data.values())
    ]
    limit = 14
    fig, axes = plt.subplots(
        1,
        len(data),
        figsize=(max(3.8, 6.4 * len(data) / 3), 0.55 + 0.275 * len(order)),
        sharey=True,
        squeeze=False,
    )
    for ax, (building, methods) in zip(axes[0], data.items()):
        for i, method in enumerate(order):
            rows = methods.get(method)
            if not rows:
                continue
            y = len(order) - 1 - i
            gap = 100 * (st.mean(float(r["final_steps"]) for r in rows) / float(rows[0]["reference"]) - 1)
            optimal = sum(r["final_optimal"] == "True" for r in rows)
            never = never_reached(rows)
            ax.barh(y, min(gap, limit), 0.62, color=GRAY if never else BLUE, zorder=2)
            if never:
                ax.text(0.4, y, "never reached roof", va="center", fontsize=8, color=INK, zorder=4)
            elif gap > limit:
                ax.text(
                    limit - 0.3,
                    y,
                    f"{gap:.0f}%  ({optimal}/{len(rows)})  ►",
                    va="center",
                    ha="right",
                    fontsize=8,
                    color="white",
                    zorder=4,
                    fontweight="bold",
                )
            else:
                ax.text(
                    max(gap, 0) + 0.3,
                    y,
                    f"{gap:.1f}%  ({optimal}/{len(rows)})",
                    va="center",
                    fontsize=8,
                    zorder=4,
                )
        ax.set_yticks(range(len(order)), [NAMES[m] for m in order][::-1])
        ax.set_title(map_title(building))
        ax.set_xlim(0, 17.5)
        ax.set_ylim(-0.6, len(order) - 0.4)
        ax.set_xticks([0, 5, 10])
        ax.set_xlabel("mean gap (%)")
        grid(ax, "x")
    fig.tight_layout(w_pad=0.6)
    return save(fig, out, "report_gap")


@styled
def curves_figure(folders, out):
    """Report figure 6: share of successful greedy trips during training."""
    data = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    seeds = defaultdict(set)
    for folder in folders:
        if is_sweep(folder):
            continue
        for row in curves(folder):
            if "greedy_success" in row and "greedy_phase_success" in row:
                data[row["building"]][row["method"]][int(row["step"])].append(float(row["greedy_success"]))
                seeds[row["building"]].add(row["seed"])
    maps = [name for name in BUILDINGS if name in data]
    if not maps:
        return None
    fig, axes = plt.subplots(
        1, len(maps), figsize=(max(4.2, 3.2 * len(maps)), 2.6), sharey=True, squeeze=False
    )
    shown = {}
    for ax, name in zip(axes[0], maps):
        chosen = [m for m in ("Q", "ReplayQ", "Dyna", "Plus") if m in data[name]]
        if len(data[name]) <= 4:
            chosen = [m for m in NAMES if m in data[name]]
        for method in chosen:
            points = sorted(data[name][method].items())
            unit, unit_name = scale(points[-1][0])
            (shown[method],) = ax.plot(
                [0] + [x / unit for x, _ in points],
                [0] + [100 * st.mean(v) for _, v in points],
                color=COLORS[method],
                lw=1.6,
                label=NAMES[method],
                zorder=2 if method == "Plus" else 3,
            )
        n = len(seeds[name])
        ax.set_title(f"{name}, {n} seed{'s' if n > 1 else ''}")
        ax.set_xlabel(f"training steps ({unit_name})")
        grid(ax)
        ax.set_ylim(-3, 104)
        ax.set_xlim(0, None)
    axes[0][0].set_ylabel("successful trips (%)")
    fig.legend(
        list(shown.values()),
        [NAMES[m] for m in shown],
        loc="upper center",
        ncol=4,
        frameon=False,
        fontsize=9 if len(maps) > 1 else 8,
        columnspacing=1.2,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return save(fig, out, "report_curves")


@styled
def speed_figure(folders, out):
    """Report table 7: experience and computation until the first success, one dot per seed."""
    data = grouped(r for folder in folders if not is_sweep(folder) for r in table(folder, "runs.csv"))
    data = {
        name: methods
        for name, methods in data.items()
        if any(r["first_success_step"] for rows in methods.values() for r in rows)
    }
    if not data:
        return None
    order = [m for m in NAMES if any(m in methods for methods in data.values())]
    fig, axes = plt.subplots(
        2,
        len(data),
        figsize=(max(4.6, 3.3 * len(data)), 1.1 + 0.52 * len(order)),
        sharey=True,
        sharex="col",
        squeeze=False,
    )
    for col, (name, methods) in enumerate(data.items()):
        for row, title in enumerate(("steps in the environment", "Q-table updates")):
            ax = axes[row][col]
            for i, method in enumerate(order):
                y = len(order) - 1 - i
                rows = methods.get(method, [])
                values = [
                    float(r["first_success_step"])
                    * (1 + int(r["planning_steps"]) * (row and method in PLANNERS))
                    for r in rows
                    if r["first_success_step"]
                ]
                if values:
                    middle = st.median(values)
                    ax.scatter(
                        values, [y] * len(values), s=16, color="#84b9f3", edgecolor="white", lw=0.6, zorder=3
                    )
                    ax.plot([middle] * 2, [y - 0.3, y + 0.3], color="#0e3d7e", lw=2.2, zorder=4)
                    text = f"{middle / 1e6:.3g}M" if middle >= 1e6 else f"{middle / 1e3:.3g}K"
                    ax.annotate(
                        text,
                        (max(values), y),
                        xytext=(5, 0),
                        textcoords="offset points",
                        va="center",
                        fontsize=7.5,
                    )
                elif rows:
                    ax.text(
                        0.02,
                        y,
                        "never reached roof",
                        transform=ax.get_yaxis_transform(),
                        va="center",
                        fontsize=7.5,
                        color=SUB,
                    )
            ax.set_xscale("log")
            ax.set_yticks(range(len(order)), [NAMES[m] for m in order][::-1])
            ax.set_ylim(-0.6, len(order) - 0.4)
            ax.set_xlabel(f"{title} until first success", fontsize=8)
            grid(ax, "x")
        axes[0][col].set_title(map_title(name))
        low, high = axes[0][col].get_xlim()
        axes[0][col].set_xlim(low, high * 2.2)
    fig.tight_layout()
    return save(fig, out, "report_speed")


@styled
def table_size_figure(folders, out):
    """Slide 13: how many states the Q-table holds on each map (median over the timed models)."""
    data = grouped(r for folder in folders for r in table(folder, "summary.csv") if r.get("q_states"))
    if len(data) < 2:
        return None
    names = list(data)
    sizes = [st.median(float(r["q_states"]) for rows in data[name].values() for r in rows) for name in names]
    fig, ax = plt.subplots(figsize=(4.6, 2.4))
    ax.bar(range(len(names)), sizes, 0.5, color=BLUE, zorder=2)
    for i, size in enumerate(sizes):
        ax.text(i, size, f"{size:,.0f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(range(len(names)), names)
    ax.set_ylim(0, max(sizes) * 1.12)
    ax.set_ylabel("states in the Q-table")
    ax.yaxis.set_major_formatter(lambda value, _: f"{value:,.0f}")
    grid(ax)
    fig.tight_layout()
    return save(fig, out, "report_table_size")


def draw_report(folders, out):
    """Every report figure that fits the data of these folders."""
    folders = [Path(f) for f in folders if (Path(f) / "config.json").is_file()]
    if not folders:
        return []
    timed = [f for f in folders if (table(f, "summary.csv") or [{}])[0].get("status")]
    stepped = [f for f in folders if f not in timed]
    made = []
    for folder in stepped:
        # The hyperparameter sweep uses a fixed clock, so its stair behaviour is not the one in the report.
        made.append(sweep_figure(folder, out) or clock_figure(folder, out))
    if stepped:
        made += [
            gap_figure(stepped, out),
            curves_figure(stepped, out),
            speed_figure(stepped, out),
            *bonus_figure(stepped, out),
        ]
    if timed:
        made += [*bonus_figure(timed, out), table_size_figure(timed, out)]
    return [path for path in made if path]


def main():
    if len(sys.argv) > 1:
        made = draw_report(sys.argv[1:], Path(sys.argv[1]) / "figures")
    else:
        timed = RESULTS / "timed_training"
        sets = {
            "E2": ["moss_sweep"],
            "E4": [timed / "timed_2h"],
            "E5_E6": [timed / "timed_cedar_seeds", timed / "timed_cedar_rest"],
            "E7": [timed / "timed_cedar_plus_k0"],
            "E8": ["clock_teacher"],
            "E9": [f"final_{m}{part}" for m in ("moss", "fern", "cedar") for part in ("", "_rest")],
            "E10_TD": ["tune_fern_td"],
            "E10_Dyna": ["tune_fern_dyna"],
        }
        made = [
            path
            for name, folders in sets.items()
            for path in draw_report([RESULTS / f for f in folders], RESULTS / "report_figures" / name)
        ]
    for path in made:
        print(path)


if __name__ == "__main__":
    main()
