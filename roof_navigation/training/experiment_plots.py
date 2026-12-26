"""Report figures for experiments.py output: learning curves, sweeps and convergence summaries.

Every figure plots the greedy (frozen) policy measured during training, as the mean across seeds
with a band of one standard deviation. A failed evaluation trip counts as the full step allowance.
"""

from __future__ import annotations

import csv
import gzip
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

from agents.model_catalog import RL_LABELS  # noqa: E402
from agents.rl_agent import Hyper  # noqa: E402
from environment.building import COURSE_BUILDINGS  # noqa: E402

# Categorical slots in fixed order, one per method, so a method keeps its color in every figure.
CATEGORICAL = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
METHOD_COLOR = dict(zip(("Q", "Sarsa", "Expected", "Double", "MC", "ReplayQ", "Dyna", "Plus"), CATEGORICAL))
# Ordinal blue ramps (validated light->dark) for ordered numeric settings.
ORDINAL = {
    1: ("#2370cd",),
    2: ("#6aabf1", "#0e3d7e"),
    3: ("#84b9f3", "#2370cd", "#0e3d7e"),
    4: ("#84b9f3", "#338ced", "#1757ac", "#0e3d7e"),
    5: ("#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"),
}
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
LABELS = {
    "alpha": "learning rate α",
    "gamma": "discount γ",
    "eps_start": "initial ε",
    "eps_end": "final ε",
    "eps_decay": "ε decay steps",
    "planning_steps": "planning steps n",
    "kappa": "Dyna-Q+ bonus κ",
    "guide": "teacher guidance",
    "observe": "clock in the Q-table key",
    "stair_interval": "stair interval",
    "random_stairs": "random stair clock",
    "initial_q": "initial Q",
    "baseline": "baseline",
}
VALUE_NAMES = {
    "observe": {"full": "full clock", "gate": "open/closed only", "none": "no clock"},
    "guide": {False: "pure RL", True: "with teacher"},
}


def style(ax):
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(1)
    ax.tick_params(colors=INK_2, labelsize=9, length=0)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)


def thousands(x, _pos=None):
    return f"{x/1e6:.3g}M" if x >= 1e6 else f"{x/1e3:.3g}K" if x >= 1e3 else f"{x:.3g}"


def value_name(param, value):
    return VALUE_NAMES.get(param, {}).get(value, f"{value:g}" if isinstance(value, float) else str(value))


def value_colors(param, values):
    numeric = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values)
    if numeric and len(values) in ORDINAL:
        order = sorted(values)
        return {v: ORDINAL[len(values)][order.index(v)] for v in values}
    return {v: CATEGORICAL[i % len(CATEGORICAL)] for i, v in enumerate(values)}


def load(out):
    out = Path(out)
    cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
    groups = json.loads((out / "groups.json").read_text(encoding="utf-8"))
    runs = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in (out / "runs").glob("*.json")}
    if not runs and (out / "curves.csv.gz").exists() and (out / "runs.csv").exists():
        from experiments import HYPER_FIELDS, RUN_FIELDS

        def parse(value):
            if value == "":
                return None
            try:
                return json.loads(value)
            except (json.JSONDecodeError, TypeError):
                if value in ("True", "False"):
                    return value == "True"
                try:
                    number = float(value)
                    return int(number) if number.is_integer() else number
                except (ValueError, AttributeError):
                    return value

        metadata = {}
        with (out / "runs.csv").open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                settings = {
                    key: parse(value)
                    for key, value in row.items()
                    if key in HYPER_FIELDS or key in RUN_FIELDS
                }
                summary = {
                    key: parse(value)
                    for key, value in row.items()
                    if key not in {"run_id", "building", "method", "seed", *HYPER_FIELDS, *RUN_FIELDS}
                }
                metadata[row["run_id"]] = dict(
                    run_id=row["run_id"],
                    building=row["building"],
                    method=row["method"],
                    seed=int(row["seed"]),
                    settings=settings,
                    summary=summary,
                    curve=[],
                )
        with gzip.open(out / "curves.csv.gz", "rt", newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                run = metadata.get(row["run_id"])
                if run is None:
                    continue
                point = {
                    key: parse(value)
                    for key, value in row.items()
                    if key not in ("run_id", "building", "method", "seed")
                }
                run["curve"].append(point)
        runs = {run_id: run for run_id, run in metadata.items() if run["curve"]}
    return cfg, groups, runs


def base_settings(cfg):
    from experiments import RunSpec

    defaults = RunSpec("", "", 0, 0, 0, Hyper()).settings()
    return {**defaults, **cfg.get("base", {})}


def aggregate(runs, ids):
    """Mean and SD of the greedy trip length at each evaluation step across seeds."""
    rs = [runs[i] for i in ids if i in runs]
    if not rs:
        return None
    steps = [row["step"] for row in rs[0]["curve"]]
    series = [[row["greedy_steps"] for row in r["curve"]] for r in rs]
    mean = [statistics.fmean(col) for col in zip(*series)]
    sd = [statistics.stdev(col) if len(col) > 1 else 0.0 for col in zip(*series)]
    return dict(
        steps=steps,
        mean=mean,
        sd=sd,
        n=len(rs),
        reference=rs[0]["summary"]["reference"],
        limit=COURSE_BUILDINGS[rs[0]["building"]].limit,
        runs=rs,
    )


def draw_curve(ax, agg, color, label=None, band=True):
    x, m, s = agg["steps"], agg["mean"], agg["sd"]
    if band:
        ax.fill_between(
            x,
            [a - b for a, b in zip(m, s)],
            [a + b for a, b in zip(m, s)],
            color=color,
            alpha=0.10,
            linewidth=0,
        )
    ax.plot(x, m, color=color, linewidth=2, solid_capstyle="round", solid_joinstyle="round", label=label)


def reference_line(ax, agg):
    # Curves start at the failure ceiling, so the label sits at the left where the line is clear.
    ax.axhline(agg["reference"], color=INK_2, linewidth=1)
    ax.text(
        agg["steps"][0],
        agg["reference"] - agg["limit"] * 0.015,
        f"shortest route {agg['reference']}",
        color=INK_2,
        fontsize=8,
        ha="left",
        va="top",
    )


def finish_axes(ax, agg, title):
    ax.set_title(title, color=INK, fontsize=10.5, loc="left")
    ax.set_ylim(0, agg["limit"] * 1.05)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(thousands))
    ax.margins(x=0)


def baseline_figure(cfg, groups, runs, building, folder):
    """One panel per method under the base settings: the main method comparison."""
    base = base_settings(cfg)
    by_method = {}
    for g in groups:
        if g["building"] != building or g["method"] in by_method:
            continue
        rs = [runs[i] for i in g["runs"] if i in runs]
        if rs and rs[0]["settings"] == base:
            by_method[g["method"]] = g["runs"]
    if not by_method:
        return None
    methods = [m for m in cfg["methods"] if m in by_method]
    cols = min(4, len(methods))
    rows = -(-len(methods) // cols)
    fig, axes = plt.subplots(
        rows, cols, figsize=(3.2 * cols, 2.6 * rows + 0.6), sharex=True, sharey=True, squeeze=False
    )
    for ax in axes.flat[len(methods) :]:
        ax.set_visible(False)
    for ax, method in zip(axes.flat, methods):
        style(ax)
        agg = aggregate(runs, by_method[method])
        draw_curve(ax, agg, METHOD_COLOR[method])
        reference_line(ax, agg)
        reached = sum(r["summary"]["first_success_step"] is not None for r in agg["runs"])
        finish_axes(ax, agg, f"{RL_LABELS[method]}  ({reached}/{agg['n']} seeds reached the roof)")
    for ax in axes[-1]:
        ax.set_xlabel("real environment steps", color=INK_2, fontsize=9)
    for ax in axes[:, 0]:
        ax.set_ylabel("greedy trip length", color=INK_2, fontsize=9)
    fig.suptitle(
        f"{building}: greedy trip length during training (mean ± SD over seeds; {agg['limit']} = failed)",
        color=INK,
        fontsize=11.5,
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    path = folder / f"methods_{building.replace(' ', '_')}.png"
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
    return path


def sweep_figures(cfg, groups, runs, building, param, folder):
    entries = [g for g in groups if g["building"] == building and g["sweep"] == param]
    methods = [m for m in cfg["methods"] if any(g["method"] == m for g in entries)]
    values = list(dict.fromkeys(json.dumps(g["value"]) for g in entries))
    values = [json.loads(v) for v in values]
    colors = value_colors(param, values)
    paths = []

    # Learning curves: one panel per method, one line per value.
    fig, axes = plt.subplots(
        1, len(methods), figsize=(max(6.5, 3.4 * len(methods)), 3.5), sharey=True, squeeze=False
    )
    handles = None
    for ax, method in zip(axes[0], methods):
        style(ax)
        agg = None
        for value in values:
            g = next((g for g in entries if g["method"] == method and g["value"] == value), None)
            if g is None or (a := aggregate(runs, g["runs"])) is None:
                continue
            agg = a
            draw_curve(ax, a, colors[value], value_name(param, value), band=len(values) <= 3)
        if agg:
            reference_line(ax, agg)
            finish_axes(ax, agg, RL_LABELS[method])
        ax.set_xlabel("real environment steps", color=INK_2, fontsize=9)
        handles = ax.get_legend_handles_labels()
    axes[0][0].set_ylabel("greedy trip length", color=INK_2, fontsize=9)
    fig.legend(
        *handles,
        loc="upper right",
        ncol=len(values),
        frameon=False,
        fontsize=9,
        labelcolor=INK_2,
        title=LABELS.get(param, param),
        title_fontsize=9,
    )
    fig.suptitle(
        f"{building}: effect of {LABELS.get(param, param)}", color=INK, fontsize=11.5, x=0.01, ha="left"
    )
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    path = folder / f"sweep_{param}_{building.replace(' ', '_')}.png"
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
    paths.append(path)

    # Summary: steps until the greedy policy first reaches the roof, per value.
    fig, axes = plt.subplots(
        1, len(methods), figsize=(max(6.5, 3.0 * len(methods)), 3.3), sharey=True, squeeze=False
    )
    budget = cfg["steps"]
    for ax, method in zip(axes[0], methods):
        style(ax)
        for x, value in enumerate(values):
            g = next((g for g in entries if g["method"] == method and g["value"] == value), None)
            if g is None:
                continue
            rs = [runs[i]["summary"] for i in g["runs"] if i in runs]
            hits = [r["first_success_step"] for r in rs if r["first_success_step"] is not None]
            if hits:
                m = statistics.fmean(hits)
                sd = statistics.stdev(hits) if len(hits) > 1 else 0.0
                ax.errorbar(
                    x,
                    m,
                    yerr=sd,
                    fmt="o",
                    color=METHOD_COLOR[method],
                    markersize=7,
                    markeredgecolor="white",
                    markeredgewidth=2,
                    elinewidth=1.5,
                    capsize=0,
                )
            if len(hits) < len(rs):
                ax.text(
                    x, budget, f"{len(hits)}/{len(rs)}", color=INK_2, fontsize=8, ha="center", va="bottom"
                )
        ax.axhline(budget, color=INK_2, linewidth=1)
        ax.set_xticks(range(len(values)), [value_name(param, v) for v in values], fontsize=8.5)
        ax.set_xlim(-0.5, len(values) - 0.5)
        ax.set_ylim(0, budget * 1.12)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(thousands))
        ax.set_title(RL_LABELS[method], color=INK, fontsize=10.5, loc="left")
        ax.set_xlabel(LABELS.get(param, param), color=INK_2, fontsize=9)
    axes[0][0].set_ylabel("steps until first success", color=INK_2, fontsize=9)
    fig.suptitle(
        f"{building}: training steps until the greedy policy first reaches the roof\n"
        "mean ± SD of the seeds that did; k/n marks values where only k of n seeds did "
        f"within {thousands(budget)} steps",
        color=INK,
        fontsize=10,
        x=0.01,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    path = folder / f"sweep_{param}_{building.replace(' ', '_')}_summary.png"
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
    paths.append(path)
    return paths


def per_seed_figures(cfg, groups, runs, building, folder):
    """Show individual seed trajectories and exhaustive clock-phase outcomes."""
    base = base_settings(cfg)
    by_method = {}
    for group in groups:
        if group["building"] != building or group["method"] in by_method:
            continue
        members = [runs[i] for i in group["runs"] if i in runs]
        if members and members[0]["settings"] == base:
            by_method[group["method"]] = members
    methods = [method for method in cfg["methods"] if method in by_method]
    if not methods:
        return []
    cols = min(4, len(methods))
    rows = -(-len(methods) // cols)
    fig, axes = plt.subplots(
        rows, cols, figsize=(3.2 * cols, 2.6 * rows + 0.6), sharex=True, sharey=True, squeeze=False
    )
    for ax in axes.flat[len(methods) :]:
        ax.set_visible(False)
    for ax, method in zip(axes.flat, methods):
        style(ax)
        for run in by_method[method]:
            ax.plot(
                [point["step"] for point in run["curve"]],
                [point["greedy_steps"] for point in run["curve"]],
                linewidth=1.25,
                alpha=0.78,
                label=f"seed {run['seed']}",
            )
        ax.set_title(RL_LABELS[method], color=INK, fontsize=10.5, loc="left")
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(thousands))
    for ax in axes[-1]:
        ax.set_xlabel("real environment steps", color=INK_2, fontsize=9)
    for ax in axes[:, 0]:
        ax.set_ylabel("greedy trip length", color=INK_2, fontsize=9)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels,
            loc="upper right",
            ncol=min(5, len(labels)),
            frameon=False,
            fontsize=8,
            labelcolor=INK_2,
        )
    fig.suptitle(f"{building}: learning curves by seed", color=INK, fontsize=11.5, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    path = folder / f"per_seed_{building.replace(' ', '_')}.png"
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
    made = [path]

    all_for_method = {}
    for method in methods:
        ids = dict.fromkeys(
            run_id
            for group in groups
            if group["building"] == building and group["method"] == method
            for run_id in group["runs"]
            if run_id in runs
        )
        all_for_method[method] = [runs[run_id] for run_id in ids]
    phase_methods = [
        method
        for method in methods
        if any(run["settings"].get("random_phase") for run in all_for_method[method])
    ]
    if phase_methods:
        cols = min(4, len(phase_methods))
        rows = -(-len(phase_methods) // cols)
        fig, axes = plt.subplots(
            rows, cols, figsize=(3.2 * cols, 2.6 * rows + 0.6), sharex=True, sharey=True, squeeze=False
        )
        for ax in axes.flat[len(phase_methods) :]:
            ax.set_visible(False)
        for ax, method in zip(axes.flat, phase_methods):
            style(ax)
            for run in [r for r in all_for_method[method] if r["settings"].get("random_phase")]:
                phase = run["summary"].get("final_phase_success", {})
                points = sorted((int(key), value) for key, value in phase.items())
                ax.plot(
                    [p[0] for p in points],
                    [p[1] for p in points],
                    marker="o",
                    linewidth=1.2,
                    alpha=0.78,
                    label=f"seed {run['seed']}",
                )
            ax.set_title(RL_LABELS[method], color=INK, fontsize=10.5, loc="left")
            ax.set_ylim(-0.05, 1.05)
        for ax in axes[-1]:
            ax.set_xlabel("initial clock phase", color=INK_2, fontsize=9)
        for ax in axes[:, 0]:
            ax.set_ylabel("success rate", color=INK_2, fontsize=9)
        fig.suptitle(
            f"{building}: success by initial clock phase", color=INK, fontsize=11.5, x=0.01, ha="left"
        )
        fig.tight_layout()
        path = folder / f"clock_phases_{building.replace(' ', '_')}.png"
        fig.savefig(path, dpi=200, facecolor="white")
        plt.close(fig)
        made.append(path)
    return made


def markdown_summary(cfg, groups, runs, folder):
    lines = [
        (
            "| map | setting | value | method | seeds | reached roof | final trip (mean ± SD) | shortest | "
            "steps to first success (mean ± SD) | steps to optimal (mean ± SD) |"
        ),
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]

    def fmt(values):
        values = [v for v in values if v is not None]
        if not values:
            return "—"
        sd = statistics.stdev(values) if len(values) > 1 else 0.0
        return f"{thousands(statistics.fmean(values))} ± {thousands(sd)} ({len(values)})"

    for g in groups:
        rs = [runs[i]["summary"] for i in g["runs"] if i in runs]
        if not rs:
            continue
        trip = [r["final_steps"] for r in rs]
        sd = statistics.stdev(trip) if len(trip) > 1 else 0.0
        lines.append(
            f"| {g['building']} | {LABELS.get(g['sweep'], g['sweep'])} |"
            f" {'' if g['value'] is None else value_name(g['sweep'], g['value'])} | {RL_LABELS[g['method']]}"
            f" | {len(rs)} | {sum(r['final_success'] == 1 for r in rs)}/{len(rs)} |"
            f" {statistics.fmean(trip):.1f} ± {sd:.1f} | {rs[0]['reference']} |"
            f" {fmt(r['first_success_step'] for r in rs)} | {fmt(r['first_optimal_step'] for r in rs)} |"
        )
    note = (
        "Counts in parentheses are the seeds that reached that point within the budget. "
        f"Budget: {cfg['steps']:,} real steps per run. A failed trip counts as the step allowance."
    )
    path = folder / "summary.md"
    path.write_text("\n".join(lines) + "\n\n" + note + "\n", encoding="utf-8")
    return path


def plot_all(out):
    out = Path(out)
    cfg, groups, runs = load(out)
    folder = out / "figures"
    folder.mkdir(exist_ok=True)
    made = []
    for building in cfg["buildings"]:
        made += per_seed_figures(cfg, groups, runs, building, folder)
        if path := baseline_figure(cfg, groups, runs, building, folder):
            made.append(path)
        for param in cfg.get("sweeps", {}):
            made += sweep_figures(cfg, groups, runs, building, param, folder)
    made.append(markdown_summary(cfg, groups, runs, out))
    for path in made:
        print(path)
    return made
