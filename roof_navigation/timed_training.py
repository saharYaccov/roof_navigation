"""Timed training: each model trains until its greedy policy reaches the roof, or until its time runs out.

All jobs run in parallel processes, one per CPU core. The time budget is shared fairly: with more jobs
than cores, jobs run in waves and each job gets total_minutes / waves. Every real environment step is
counted. Progress is saved after every evaluation, so an interrupted run still leaves its data.

    python timed_training.py run experiments/timed_2h.json          # train (Ctrl+C stops and keeps the data)
    python timed_training.py run experiments/timed_2h.json --dry-run  # print the plan only
    python timed_training.py report experiments/timed_runs/timed_2h # rebuild tables and charts

Outputs in experiments/timed_runs/<name>/. If that folder already holds a run, the new run goes to
<name>_<date>_<time>/ and the old one is left untouched. summary_by_method.csv has one row per method
and setting over all seeds; summary.md and summary.csv (one row per model),
curves.csv.gz (every evaluation), jobs/*.json (full record, including the final greedy route),
policies/*.json.gz (the learned greedy policy), figures/*.png and timed_training.log.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from random import Random
from time import perf_counter

from agents.model_catalog import RL_LABELS
from agents.navigation import frozen_policy
from agents.rl_agent import Hyper, TabularLearner
from environment.building import ACTIONS, BUILDINGS, Rules
from experiments import METHODS, greedy_action
from paths import ROOT
from training.training_metrics import reference_steps

STOP_RULES = ("success", "optimal", "time")
CONFIG_FIELDS = {
    "name",
    "buildings",
    "methods",
    "seeds",
    "floor_bonus",
    "guide",
    "total_minutes",
    "workers",
    "eval_every_seconds",
    "stop_on",
    "stair_interval",
    "max_q_states",
    "memory_gb",
    "hyper",
}
DEFAULTS = dict(
    seeds=[100],
    floor_bonus=[False],
    guide=[False],
    workers=None,
    eval_every_seconds=20,
    stop_on="success",
    stair_interval=5,
    max_q_states=None,
    memory_gb=9,
    hyper={},
)
# Measured on Olympus Citadel: about 1 KB per Q-table state, 1.7 KB with a Dyna model.
BYTES_PER_STATE = 1700
OUTCOME_HE = {
    "success": "✅ הגיע לגג",
    "optimal": "✅ הגיע לגג במסלול הקצר ביותר",
    "timeout": "❌ נגמר הזמן",
    "memory_limit": "⚠️ נעצר: זיכרון",
    "running": "⏳ לא הסתיים",
}


@dataclass(frozen=True)
class Job:
    building: str
    method: str
    seed: int
    floor_bonus: bool
    guide: bool
    seconds: float
    eval_every_seconds: float
    stop_on: str
    stair_interval: int
    max_q_states: int
    hyper: tuple

    @property
    def job_id(self):
        return (
            f"{self.building.replace(' ', '_').replace(chr(39), '')}-{self.method}-seed{self.seed}"
            f"{'-bonus' if self.floor_bonus else ''}{'-guide' if self.guide else ''}"
        )


def read_config(path):
    cfg = {**DEFAULTS, **json.loads(Path(path).read_text(encoding="utf-8"))}
    if unknown := set(cfg) - CONFIG_FIELDS:
        raise ValueError(f"Unknown configuration fields: {', '.join(sorted(unknown))}")
    for name in cfg["buildings"]:
        if name not in BUILDINGS:
            raise ValueError(f"building must be one of: {', '.join(BUILDINGS)}")
    for method in cfg["methods"]:
        if method not in METHODS:
            raise ValueError(f"method must be one of: {', '.join(METHODS)}")
    for flag in ("floor_bonus", "guide"):
        if not cfg[flag] or any(type(v) is not bool for v in cfg[flag]):
            raise ValueError(f"{flag} must be a non-empty list of booleans")
    if cfg["stop_on"] not in STOP_RULES:
        raise ValueError(f"stop_on must be one of {STOP_RULES}")
    if not 0 < float(cfg["total_minutes"]) <= 24 * 60:
        raise ValueError("total_minutes must be between 0 and 1440")
    Hyper(**cfg["hyper"])
    Rules(cfg["stair_interval"])
    return cfg


def plan(cfg):
    """Jobs, workers and the minutes each job may train.

    Maps alternate in the job order, so the large maps do not all run in the same wave.
    Each job may grow its tables to an equal share of memory_gb; past that it stops and keeps its data.
    """
    combos = [
        (b, m, s, fb, g)
        for m in cfg["methods"]
        for s in cfg["seeds"]
        for fb in cfg["floor_bonus"]
        for g in cfg["guide"]
        for b in cfg["buildings"]
    ]
    workers = min(len(combos), cfg["workers"] or max(1, (os.cpu_count() or 2) - 1))
    waves = math.ceil(len(combos) / workers)
    seconds = float(cfg["total_minutes"]) * 60 / waves
    cap = cfg["max_q_states"] or int(float(cfg["memory_gb"]) * 1e9 / workers / BYTES_PER_STATE)
    jobs = [
        Job(
            b,
            m,
            s,
            fb,
            g,
            seconds,
            float(cfg["eval_every_seconds"]),
            cfg["stop_on"],
            cfg["stair_interval"],
            int(cap),
            tuple(sorted(cfg["hyper"].items())),
        )
        for b, m, s, fb, g in combos
    ]
    return jobs, workers, waves


def roof_floor(world):
    return world.goal[0]


def greedy_trip(agent, rules, case):
    """One greedy rollout from the fixed evaluation start. The learner and its generators are untouched."""
    world = agent.building
    rng = Random(case)
    state = world.initial(rules, rng)
    path, top, outcome = [list(state.cell)], state.cell[0], "step_limit"
    for _ in range(world.limit):
        if not world.actions(state):
            break
        action = greedy_action(agent, state)
        hop = world.step(state, action, rules, rng)
        state = hop.next_state
        path.append(list(state.cell))
        top = max(top, state.cell[0])
        if hop.done:
            outcome = hop.event
            break
    success = outcome == "success"
    return dict(
        success=success,
        steps=len(path) - 1 if success else world.limit,
        top_floor=top,
        outcome=outcome,
        path=path,
    )


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def train_job(job: Job, out: str):
    """Train one learner against the clock. Returns the full record, which is also saved after each evaluation."""
    out = Path(out)
    world = BUILDINGS[job.building]
    rules = Rules(5 if world.stage == 5 else job.stair_interval, floor_bonus=job.floor_bonus)
    agent = TabularLearner(job.method, job.seed, world, rules, hyper=Hyper(**dict(job.hyper)))
    case = job.seed + 50_000
    reference = reference_steps(world, rules, case)
    roof = roof_floor(world)
    started = perf_counter()
    record = dict(
        job=asdict(job),
        job_id=job.job_id,
        building=job.building,
        method=job.method,
        label=RL_LABELS[job.method],
        seed=job.seed,
        floor_bonus=job.floor_bonus,
        guide=job.guide,
        roof_floor=roof,
        shortest_route=reference,
        step_limit=world.limit,
        started=datetime.now().isoformat(timespec="seconds"),
        status="running",
        curve=[],
    )
    first_train = first_greedy = first_optimal = None
    top_ever = episodes = length = 0
    episode_return = 0.0
    top = world.initial(rules, Random(0)).cell[0]
    window = dict(episodes=0, successes=0, returns=0.0, floors=[0] * (roof + 1))
    state = world.initial(rules, agent.environment)
    guide = job.guide and episodes % 2 == 1
    next_eval = job.eval_every_seconds
    status = None
    trip = None

    def evaluate(elapsed):
        nonlocal trip
        trip = greedy_trip(agent, rules, case)
        n = window["episodes"]
        row = dict(
            step=agent.ticks,
            episodes=episodes,
            seconds=round(elapsed, 2),
            steps_per_second=round(agent.ticks / elapsed) if elapsed else 0,
            epsilon=round(agent.hp.epsilon(agent.ticks), 4),
            q_states=len(agent.q),
            window_episodes=n,
            train_success=window["successes"] / n if n else None,
            mean_return=window["returns"] / n if n else None,
            **{f"reached_floor_{f}": sum(window["floors"][f:]) / n if n else None for f in range(roof + 1)},
            top_floor_ever=top_ever,
            greedy_success=trip["success"],
            greedy_steps=trip["steps"],
            greedy_top_floor=trip["top_floor"],
        )
        record["curve"].append(row)
        window.update(episodes=0, successes=0, returns=0.0, floors=[0] * (roof + 1))
        return row

    while True:
        action, hop, _ = agent.interact(
            state, capture=False, guide=guide, last_step=length + 1 == world.limit
        )
        state = hop.next_state
        length += 1
        episode_return += hop.reward
        top = max(top, state.cell[0])
        if hop.done or length == world.limit or not world.actions(state):
            success = hop.event == "success"
            episodes += 1
            top_ever = max(top_ever, top)
            window["episodes"] += 1
            window["successes"] += success
            window["returns"] += episode_return
            window["floors"][min(max(top, 0), roof)] += 1
            if success and first_train is None:
                first_train = dict(
                    step=agent.ticks,
                    episode=episodes,
                    seconds=round(perf_counter() - started, 2),
                    guided=guide,
                )
            state = world.initial(rules, agent.environment)
            top, length, episode_return = state.cell[0], 0, 0.0
            guide = job.guide and episodes % 2 == 1
        if agent.ticks % 512:
            continue
        elapsed = perf_counter() - started
        out_of_time = elapsed >= job.seconds
        if elapsed >= next_eval or out_of_time:
            next_eval = elapsed + job.eval_every_seconds
            row = evaluate(elapsed)
            if row["greedy_success"] and first_greedy is None:
                first_greedy = dict(step=agent.ticks, episodes=episodes, seconds=round(elapsed, 2))
            if row["greedy_success"] and row["greedy_steps"] <= reference and first_optimal is None:
                first_optimal = dict(step=agent.ticks, episodes=episodes, seconds=round(elapsed, 2))
            if first_optimal and job.stop_on in ("success", "optimal"):
                status = "optimal"
            elif first_greedy and job.stop_on == "success":
                status = "success"
            elif len(agent.q) > job.max_q_states:
                status = "memory_limit"
            elif out_of_time:
                status = "optimal" if first_optimal else "success" if first_greedy else "timeout"
            record.update(
                status=status or "running",
                steps=agent.ticks,
                episodes=episodes,
                seconds=round(elapsed, 2),
                top_floor_ever=top_ever,
                first_train_success=first_train,
                first_greedy_success=first_greedy,
                first_optimal=first_optimal,
                final_greedy=trip,
                q_states=len(agent.q),
            )
            if status:
                break
            write_json(out / "jobs" / f"{job.job_id}.json", record)
    record.update(
        finished=datetime.now().isoformat(timespec="seconds"),
        steps_per_second=round(agent.ticks / record["seconds"]) if record["seconds"] else 0,
    )
    write_json(out / "jobs" / f"{job.job_id}.json", record)
    policy = frozen_policy(agent)
    with gzip.open(out / "policies" / f"{job.job_id}.json.gz", "wt", encoding="utf-8") as f:
        json.dump(
            dict(
                job_id=job.job_id,
                method=job.method,
                building=job.building,
                actions=list(ACTIONS),
                policy=policy,
            ),
            f,
        )
    return record


def log(out, text):
    line = f"[{datetime.now().isoformat(timespec='seconds')}] {text}"
    print(line, flush=True)
    with (out / "timed_training.log").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def describe(record):
    floor = record.get("top_floor_ever", 0)
    roof = record["roof_floor"]
    minutes = record.get("seconds", 0) / 60
    text = (
        f"{record['building']} |"
        f" {record['label']}{' | floor bonus' if record['floor_bonus'] else ''}"
        f"{' | teacher' if record['guide'] else ''}:"
        f" {record['status']} after {record.get('steps', 0):,} steps, {record.get('episodes', 0):,} episodes,"
        f" {minutes:.1f} min. Highest floor in training {floor}/{roof}"
    )
    greedy = record.get("final_greedy") or {}
    if greedy.get("success"):
        text += f". Greedy route {greedy['steps']} steps (shortest {record['shortest_route']})"
    return text


def output_folder(parent, name):
    """A folder for this run. An earlier run with the same name keeps its folder; this one gets a dated name."""
    out = Path(parent) / name
    if not out.exists() or not any(out.iterdir()):
        return out
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M")
    out = Path(parent) / f"{name}_{stamp}"
    n = 2
    while out.exists():
        out, n = Path(parent) / f"{name}_{stamp}_{n}", n + 1
    return out


def run(config_path, dry_run=False, workers=None, out=None):
    cfg = read_config(config_path)
    if workers:
        cfg["workers"] = workers
    jobs, workers, waves = plan(cfg)
    name = cfg.get("name") or Path(config_path).stem
    out = Path(out) if out else output_folder(ROOT / "experiments" / "timed_runs", name)
    print(
        f"{len(jobs)} models, {workers} in parallel, {waves} wave(s). Each model trains up to "
        f"{jobs[0].seconds / 60:.1f} minutes. Total about {cfg['total_minutes']} minutes. "
        f"Table limit {jobs[0].max_q_states:,} states per model (memory_gb={cfg['memory_gb']}). Output: {out}"
    )
    if dry_run:
        for job in jobs:
            print("  ", job.job_id)
        return out
    for folder in ("jobs", "policies", "figures"):
        (out / folder).mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    log(out, f"START {len(jobs)} models, {workers} workers, {jobs[0].seconds / 60:.1f} min each")
    pool = ProcessPoolExecutor(max_workers=workers)
    try:
        futures = {pool.submit(train_job, job, str(out)): job for job in jobs}
        for done, future in enumerate(as_completed(futures), 1):
            job = futures[future]
            try:
                log(out, f"[{done}/{len(jobs)}] {describe(future.result())}")
            except Exception as exc:
                log(out, f"[{done}/{len(jobs)}] {job.job_id}: ERROR {type(exc).__name__}: {exc}")
        pool.shutdown()
    except KeyboardInterrupt:
        log(out, "STOPPED by the user. Saving the data collected so far.")
        pool.shutdown(wait=False, cancel_futures=True)
        for process in list(getattr(pool, "_processes", {}).values()):
            process.terminate()
    report(out)
    log(out, f"END. Summary: {out / 'summary.md'}")
    return out


def load_records(out):
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted((Path(out) / "jobs").glob("*.json"))]


def first(value, key="step"):
    return "" if not value else value[key]


def report(out):
    """summary.csv, summary.md, curves.csv.gz and charts from the saved job records."""
    out = Path(out)
    records = load_records(out)
    if not records:
        print("No job records yet.")
        return
    columns = [
        "building",
        "method",
        "label",
        "seed",
        "floor_bonus",
        "guide",
        "status",
        "steps",
        "episodes",
        "minutes",
        "steps_per_second",
        "top_floor_ever",
        "roof_floor",
        "first_train_success_step",
        "first_greedy_success_step",
        "first_greedy_success_minutes",
        "first_optimal_step",
        "final_greedy_success",
        "final_greedy_steps",
        "final_greedy_top_floor",
        "shortest_route",
        "q_states",
    ]
    rows = []
    for r in records:
        greedy = r.get("final_greedy") or {}
        rows.append(
            dict(
                building=r["building"],
                method=r["method"],
                label=r["label"],
                seed=r["seed"],
                floor_bonus=r["floor_bonus"],
                guide=r["guide"],
                status=r["status"],
                steps=r.get("steps", 0),
                episodes=r.get("episodes", 0),
                minutes=round(r.get("seconds", 0) / 60, 2),
                steps_per_second=r.get("steps_per_second")
                or (round(r["steps"] / r["seconds"]) if r.get("seconds") else 0),
                top_floor_ever=r.get("top_floor_ever", 0),
                roof_floor=r["roof_floor"],
                first_train_success_step=first(r.get("first_train_success")),
                first_greedy_success_step=first(r.get("first_greedy_success")),
                first_greedy_success_minutes=(
                    round(r["first_greedy_success"]["seconds"] / 60, 2)
                    if r.get("first_greedy_success")
                    else ""
                ),
                first_optimal_step=first(r.get("first_optimal")),
                final_greedy_success=greedy.get("success", False),
                final_greedy_steps=greedy.get("steps", ""),
                final_greedy_top_floor=greedy.get("top_floor", ""),
                shortest_route=r["shortest_route"],
                q_states=r.get("q_states", ""),
            )
        )
    with (out / "summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, columns)
        writer.writeheader()
        writer.writerows(rows)
    curve_keys = sorted({k for r in records for row in r["curve"] for k in row})
    with gzip.open(out / "curves.csv.gz", "wt", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["job_id", "building", "method", "seed", "floor_bonus", "guide", *curve_keys])
        for r in records:
            for row in r["curve"]:
                writer.writerow(
                    [
                        r["job_id"],
                        r["building"],
                        r["method"],
                        r["seed"],
                        r["floor_bonus"],
                        r["guide"],
                        *(row.get(k, "") for k in curve_keys),
                    ]
                )
    groups = group_rows(rows)
    group_columns = [
        "building",
        "method",
        "label",
        "floor_bonus",
        "guide",
        "models",
        "reached_roof",
        "median_first_success_step",
        "median_first_success_minutes",
        "median_final_route",
        "shortest_route",
        "highest_floor_median",
        "seeds",
    ]
    with (out / "summary_by_method.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, group_columns)
        writer.writeheader()
        writer.writerows(groups)
    write_markdown(out, rows, groups)
    draw(out, records)


def median(values):
    values = sorted(values)
    if not values:
        return ""
    middle = len(values) // 2
    return values[middle] if len(values) % 2 else (values[middle - 1] + values[middle]) / 2


def group_rows(rows):
    """One row per map, method, floor bonus and teacher: how many seeds reached the roof and how fast."""
    groups = {}
    for r in rows:
        groups.setdefault((r["building"], r["method"], r["floor_bonus"], r["guide"]), []).append(r)
    result = []
    for (building, method, bonus, guide), group in sorted(groups.items()):
        won = [r for r in group if r["final_greedy_success"]]
        result.append(
            dict(
                building=building,
                method=method,
                label=group[0]["label"],
                floor_bonus=bonus,
                guide=guide,
                models=len(group),
                reached_roof=len(won),
                median_first_success_step=median(
                    [r["first_greedy_success_step"] for r in won if r["first_greedy_success_step"] != ""]
                ),
                median_first_success_minutes=median(
                    [
                        r["first_greedy_success_minutes"]
                        for r in won
                        if r["first_greedy_success_minutes"] != ""
                    ]
                ),
                median_final_route=median([r["final_greedy_steps"] for r in won]),
                shortest_route=group[0]["shortest_route"],
                highest_floor_median=median([r["top_floor_ever"] for r in group]),
                seeds=" ".join(str(r["seed"]) for r in sorted(group, key=lambda r: r["seed"])),
            )
        )
    return result


def number(value):
    return (
        "—"
        if value == ""
        else f"{value:,.0f}" if isinstance(value, (int, float)) and value >= 1000 else str(value)
    )


def write_markdown(out, rows, groups):
    lines = [
        "# תוצאות אימון לפי זמן",
        "",
        "## לפי שיטה",
        "",
        (
            "| מפה | שיטה | פרס קומה | מורה | הגיעו לגג | חציון צעדים עד הגג | חציון דקות עד הגג | "
            "חציון אורך מסלול (קצר ביותר) | חציון הקומה הכי גבוהה | seeds |"
        ),
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for g in groups:
        lines.append(
            f"| {g['building']} | {g['label']} | {'כן' if g['floor_bonus'] else 'לא'} | "
            f"{'כן' if g['guide'] else 'לא'} | {g['reached_roof']} מתוך {g['models']} | "
            f"{number(g['median_first_success_step'])} | {number(g['median_first_success_minutes'])} | "
            f"{number(g['median_final_route'])} ({g['shortest_route']}) | {g['highest_floor_median']} | "
            f"{g['seeds']} |"
        )
    lines += [
        "",
        "החציונים של צעדים, דקות ומסלול הם רק של המודלים שהגיעו לגג.",
        "",
        "## כל מודל",
        "",
        (
            "| מפה | שיטה | פרס קומה | מורה | seed | תוצאה | קומה הכי גבוהה באימון | המדיניות בסוף | "
            "צעדי אימון | אפיזודות | דקות | צעדים לשנייה | הצלחה ראשונה של המדיניות (צעד) |"
        ),
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in sorted(
        rows, key=lambda r: (r["building"], r["method"], r["floor_bonus"], r["guide"], r["seed"])
    ):
        final = (
            f"גג ב־{r['final_greedy_steps']} צעדים (קצר ביותר {r['shortest_route']})"
            if r["final_greedy_success"]
            else f"נעצר בקומה {r['final_greedy_top_floor']}"
        )
        lines.append(
            f"| {r['building']} | {r['label']} | {'כן' if r['floor_bonus'] else 'לא'} | "
            f"{'כן' if r['guide'] else 'לא'} | {r['seed']} | {OUTCOME_HE.get(r['status'], r['status'])} | "
            f"{r['top_floor_ever']} מתוך {r['roof_floor']} | {final} | {r['steps']:,} | {r['episodes']:,} | "
            f"{r['minutes']} | {r['steps_per_second']:,} | {r['first_greedy_success_step'] or '—'} |"
        )
    reached = sum(r["final_greedy_success"] for r in rows)
    lines += [
        "",
        (
            f"**{reached} מתוך {len(rows)} מודלים הגיעו לגג.** "
            'קומה 0 היא הקרקע. "המדיניות בסוף" היא נסיעה אחת לפי הפעולה הטובה ביותר בטבלה, בלי חקירה.'
        ),
    ]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# One fixed colour per method in every chart. A dashed line is the same method with the floor bonus.
METHOD_COLORS = {
    "Q": "#1f77b4",
    "Sarsa": "#ff7f0e",
    "Expected": "#9467bd",
    "Double": "#8c564b",
    "MC": "#7f7f7f",
    "ReplayQ": "#2ca02c",
    "Dyna": "#d62728",
    "Plus": "#17becf",
}


def draw(out, records):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures = out / "figures"
    figures.mkdir(exist_ok=True)
    buildings = list(dict.fromkeys(r["building"] for r in records))
    variants = list(dict.fromkeys((r["floor_bonus"], r["guide"]) for r in records))
    methods = list(dict.fromkeys(r["method"] for r in records))

    def variant_name(fb, g):
        return " + ".join([*(["floor bonus"] if fb else []), *(["teacher"] if g else [])]) or "plain RL"

    # Result matrix: methods by map and variant. Green reached the roof, red did not; the text is the highest floor.
    columns = [(b, v) for b in buildings for v in variants]
    fig, ax = plt.subplots(figsize=(1.6 + 1.5 * len(columns), 0.9 + 0.5 * len(methods)))
    seeds_by_cell = {}
    for r in records:
        seeds_by_cell.setdefault((r["method"], r["building"], (r["floor_bonus"], r["guide"])), []).append(r)
    for i, method in enumerate(methods):
        for j, (building, variant) in enumerate(columns):
            cell = seeds_by_cell.get((method, building, variant), [])
            if not cell:
                continue
            wins = sum(bool((r.get("final_greedy") or {}).get("success")) for r in cell)
            top = max(r.get("top_floor_ever", 0) for r in cell)
            roof = cell[0]["roof_floor"]
            color = "#2e8b57" if wins == len(cell) else "#e0a030" if wins else "#c0504d"
            ax.add_patch(plt.Rectangle((j, i), 1, 1, color=color, alpha=0.85))
            label = f"{wins}/{len(cell)} roof" if len(cell) > 1 else ("roof" if wins else "no roof")
            ax.text(
                j + 0.5,
                i + 0.5,
                f"{label}\nfloor {top}/{roof}",
                ha="center",
                va="center",
                fontsize=8,
                color="white",
            )
    ax.set_xlim(0, len(columns))
    ax.set_ylim(0, len(methods))
    ax.invert_yaxis()
    ax.set_xticks([j + 0.5 for j in range(len(columns))])
    ax.set_xticklabels([f"{b}\n{variant_name(*v)}" for b, v in columns], fontsize=8)
    ax.set_yticks([i + 0.5 for i in range(len(methods))])
    ax.set_yticklabels([RL_LABELS[m] for m in methods], fontsize=9)
    ax.set_title("Who reached the roof (greedy policy at the end) and the highest floor reached in training")
    fig.tight_layout()
    fig.savefig(figures / "results_matrix.png", dpi=200)
    plt.close(fig)

    for building in buildings:
        group = [r for r in records if r["building"] == building and r["curve"]]
        if not group:
            continue
        roof = group[0]["roof_floor"]
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
        labelled = set()
        many_seeds = len({r["seed"] for r in group}) > 1
        for r in sorted(
            group, key=lambda r: (list(METHOD_COLORS).index(r["method"]), r["floor_bonus"], r["seed"])
        ):
            name = (
                RL_LABELS[r["method"]]
                + (" + bonus" if r["floor_bonus"] else "")
                + (" + teacher" if r["guide"] else "")
            )
            style = dict(
                color=METHOD_COLORS[r["method"]],
                ls="--" if r["floor_bonus"] else "-",
                lw=1 if many_seeds else 1.5,
                alpha=0.6 if many_seeds else 1,
                label=None if name in labelled else name,
            )
            labelled.add(name)
            steps = [row["step"] / 1e6 for row in r["curve"]]
            axes[0].plot(
                steps, [row["top_floor_ever"] for row in r["curve"]], drawstyle="steps-post", **style
            )
            axes[1].plot(steps, [row["greedy_steps"] for row in r["curve"]], **style)
        axes[0].set(
            title=f"{building}: highest floor reached in training",
            xlabel="training steps (millions)",
            ylabel="floor",
            ylim=(-0.2, roof + 0.2),
            yticks=range(roof + 1),
        )
        axes[1].axhline(group[0]["shortest_route"], color="black", lw=0.8, ls=":", label="shortest route")
        axes[1].set(
            title=f"{building}: greedy trip length (limit {group[0]['step_limit']} = failed)",
            xlabel="training steps (millions)",
            ylabel="steps to the roof",
        )
        axes[1].legend(fontsize=7, ncol=2, loc="upper right")
        for ax in axes:
            ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(figures / f"curves_{building.replace(' ', '_').replace(chr(39), '')}.png", dpi=200)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    start = sub.add_parser("run", help="Train every model in the configuration against the clock")
    start.add_argument("config", type=Path)
    start.add_argument("--dry-run", action="store_true", help="Print the plan without training")
    start.add_argument("--workers", type=int, help="Parallel processes (default: CPU count - 1)")
    rebuild = sub.add_parser("report", help="Rebuild the tables and charts from saved job records")
    rebuild.add_argument("folder", type=Path)
    args = parser.parse_args()
    if args.command == "run":
        run(args.config, args.dry_run, args.workers)
    else:
        report(args.folder)


if __name__ == "__main__":
    main()
