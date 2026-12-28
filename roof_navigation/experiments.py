"""Multi-seed RL experiments: learning curves, hyperparameter sweeps, teacher and clock ablations.

Each run trains one tabular learner for a fixed budget of real environment steps and freezes a
greedy copy every `eval_every` steps to measure it. Nothing here writes to models/ or results/.

    python experiments.py run experiments/quick.json          # train (resumable)
    python experiments.py plot experiments/runs/quick         # figures and summary tables
    python experiments.py run experiments/quick.json --plot   # both

A configuration names the maps, methods, seeds and budget, a `base` setting and the `sweeps`.
Each sweep varies one setting from `base` while the others stay fixed. Runs whose settings
coincide (for example the default value of every sweep) are trained once and shared.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import statistics
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from hashlib import sha1
from pathlib import Path
from random import Random
from time import perf_counter

from agents.model_catalog import PLANNERS, RL_LABELS
from agents.navigation import rollout
from agents.rl_agent import OBSERVATIONS, Hyper, TabularLearner
from environment.building import ACTIONS, COURSE_BUILDINGS, Rules
from paths import ROOT
from training.training_metrics import reference_steps

METHODS = tuple(m for m in RL_LABELS if m != "MCTS")
HYPER_FIELDS = tuple(f.name for f in fields(Hyper))
RUN_FIELDS = (
    "guide",
    "observe",
    "stair_interval",
    "random_stairs",
    "random_phase",
    "initial_q",
    "floor_bonus",
)
# A setting only changes the learner if the method uses it. Others are skipped in that sweep.
RELEVANT = {"planning_steps": set(PLANNERS), "kappa": {"Plus"}}


@dataclass(frozen=True)
class RunSpec:
    building: str
    method: str
    seed: int
    steps: int
    eval_every: int
    hyper: Hyper
    guide: bool = False
    observe: str = "full"
    stair_interval: int = 5
    random_stairs: bool = False
    random_phase: bool = False
    initial_q: float = 0.0
    floor_bonus: bool = False

    def settings(self):
        return dict(
            asdict(self.hyper),
            guide=self.guide,
            observe=self.observe,
            stair_interval=self.stair_interval,
            random_stairs=self.random_stairs,
            random_phase=self.random_phase,
            initial_q=self.initial_q,
            floor_bonus=self.floor_bonus,
        )

    @property
    def run_id(self):
        settings = self.settings()
        if not self.floor_bonus:
            # Runs without the bonus keep the identifiers they had before the setting existed.
            del settings["floor_bonus"]
        text = json.dumps(
            [self.building, self.method, self.seed, self.steps, self.eval_every, settings], sort_keys=True
        )
        name = f"{self.building.replace(' ', '_')}-{self.method}-seed{self.seed}"
        return f"{name}-{sha1(text.encode()).hexdigest()[:10]}"


def greedy_action(agent, state):
    """The frozen policy: highest Q, ties broken by the fixed action order, unseen states take the first."""
    options = agent.building.actions(state)
    row = agent.q.get(state)
    return options[0] if row is None else max(options, key=row.__getitem__)


def evaluate(agent, rules, cases, phases=None):
    """Greedy rollouts from fresh episodes. The learner and its random generators are untouched."""
    world = agent.building
    results = []
    phases = tuple(phases) if phases is not None else (None,)
    for case in cases:
        for phase in phases:
            rng = Random(case)
            state = world.initial(rules, rng, clock_phase=phase)
            steps, outcome, blocked, waits = world.limit, "step_limit", 0, 0
            for t in range(1, world.limit + 1):
                action = greedy_action(agent, state)
                hop = world.step(state, action, rules, rng)
                blocked += hop.blocked
                waits += action == ACTIONS.index("WAIT")
                state = hop.next_state
                if hop.done:
                    steps, outcome = t, hop.event
                    break
            if phase is None:
                reference = reference_steps(world, rules, case)
            else:
                start = world.initial(rules, Random(case), clock_phase=phase)
                reference = len(rollout(world, "BFS", {}, rules, case, start=start)) - 1
            success = outcome == "success"
            # A failed trip counts as the full step allowance so that means stay comparable.
            results.append(
                dict(
                    case=case,
                    phase=phase,
                    success=success,
                    steps=steps if success else world.limit,
                    reference=reference,
                    blocked=blocked,
                    waits=waits,
                    outcome=outcome,
                )
            )
    n = len(results)
    phase_success = {}
    if rules.random_phase:
        for phase in rules.phases():
            phase_rows = [r for r in results if r["phase"] == phase]
            phase_success[str(phase)] = sum(r["success"] for r in phase_rows) / len(phase_rows)
    return dict(
        success=sum(r["success"] for r in results) / n,
        steps=sum(r["steps"] for r in results) / n,
        excess=sum(r["steps"] - r["reference"] for r in results) / n,
        optimal=all(r["success"] and r["steps"] <= r["reference"] for r in results),
        blocked=sum(r["blocked"] for r in results) / n,
        waits=sum(r["waits"] for r in results) / n,
        phase_success=phase_success,
        phase_results=results,
    )


def train_run(spec: RunSpec):
    """Train for a fixed budget of real steps. Planning backups are not counted as steps."""
    world = COURSE_BUILDINGS[spec.building]
    rules = Rules(spec.stair_interval, spec.random_stairs, spec.random_phase, spec.floor_bonus)
    agent = TabularLearner(
        spec.method, spec.seed, world, rules, initial_q=spec.initial_q, hyper=spec.hyper, observe=spec.observe
    )
    # A random starting phase is tested exhaustively; random-duration clocks use five independent cases.
    eval_cases = [spec.seed + 50_000 + i for i in range(5 if spec.random_stairs else 1)]
    eval_phases = rules.phases() if spec.random_phase else (None,)
    started = perf_counter()
    curve = []
    episode = length = episode_return = 0
    window = []  # (success, return, steps) of training episodes since the last evaluation
    demonstration = []
    first_success = first_optimal = None
    guide = warm = False
    state = None
    for tick in range(spec.steps):
        if length == 0:
            # Same teacher schedule as train_policies.train_rl: warm-up, then every second episode.
            warm = spec.guide and tick < spec.steps // 8
            guide = spec.guide and (warm or episode % 2 == 1)
            state = world.initial(rules, agent.environment)
        action, hop, _ = agent.interact(
            state, capture=False, guide=guide, last_step=length + 1 == world.limit
        )
        if warm:
            demonstration.append((state, action, hop.reward))
        state = hop.next_state
        length += 1
        episode_return += hop.reward
        if hop.done or length == world.limit:
            success = hop.event == "success"
            if warm and success and spec.method in ("Q", "Dyna", "Plus"):
                g = 0.0
                for s, a, reward in reversed(demonstration):
                    g = reward + spec.hyper.gamma * g
                    agent.q[s][a] = g
            demonstration.clear()
            window.append((success, episode_return, length))
            episode += 1
            length = episode_return = 0
        if agent.ticks % spec.eval_every == 0 or agent.ticks == spec.steps:
            result = evaluate(agent, rules, eval_cases, eval_phases)
            if result["success"] == 1 and first_success is None:
                first_success = agent.ticks
            if result["optimal"] and first_optimal is None:
                first_optimal = agent.ticks
            curve.append(
                dict(
                    step=agent.ticks,
                    episodes=episode,
                    train_success=(sum(w[0] for w in window) / len(window)) if window else None,
                    train_return=(sum(w[1] for w in window) / len(window)) if window else None,
                    epsilon=agent.hp.epsilon(agent.ticks),
                    phase_success=result["phase_success"],
                    **{f"greedy_{k}": v for k, v in result.items()},
                )
            )
            window.clear()
    final = curve[-1]
    references = [row["reference"] for row in final["greedy_phase_results"]]
    return dict(
        run_id=spec.run_id,
        building=spec.building,
        method=spec.method,
        seed=spec.seed,
        steps=spec.steps,
        eval_every=spec.eval_every,
        settings=spec.settings(),
        summary=dict(
            final_success=final["greedy_success"],
            final_steps=final["greedy_steps"],
            final_excess=final["greedy_excess"],
            final_optimal=final["greedy_optimal"],
            reference=statistics.fmean(references),
            phase_reference={
                str(row["phase"]): row["reference"]
                for row in final["greedy_phase_results"]
                if row["phase"] is not None
            },
            first_success_step=first_success,
            first_optimal_step=first_optimal,
            final_phase_success=final["greedy_phase_success"],
            final_phase_results=final["greedy_phase_results"],
            episodes=episode,
            q_states=len(agent.q),
            seconds=perf_counter() - started,
        ),
        curve=curve,
    )


def read_config(path):
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    known = {"name", "buildings", "methods", "seeds", "steps", "eval_every", "base", "sweeps"}
    if unknown := set(cfg) - known:
        raise ValueError(f"Unknown configuration fields: {', '.join(sorted(unknown))}")
    for name in cfg["buildings"]:
        if name not in COURSE_BUILDINGS:
            raise ValueError(f"building must be one of: {', '.join(COURSE_BUILDINGS)}")
    for method in cfg["methods"]:
        if method not in METHODS:
            raise ValueError(
                f"method must be one of: {', '.join(METHODS)} (MCTS is evaluated by search, not swept here)"
            )
    settings = set(HYPER_FIELDS) | set(RUN_FIELDS)
    for name in [*cfg.get("base", {}), *cfg.get("sweeps", {})]:
        if name not in settings:
            raise ValueError(f"Unknown setting {name}. Use: {', '.join(sorted(settings))}")
    if "observe" in cfg.get("sweeps", {}) and set(cfg["sweeps"]["observe"]) - set(OBSERVATIONS):
        raise ValueError(f"observe values must be in {OBSERVATIONS}")
    for section in (cfg.get("base", {}), cfg.get("sweeps", {})):
        for flag in ("random_phase", "floor_bonus"):
            if flag in section:
                values = section[flag] if isinstance(section[flag], list) else [section[flag]]
                if any(type(value) is not bool for value in values):
                    raise ValueError(f"{flag} values must be booleans")
    return cfg


def make_spec(cfg, building, method, seed, settings):
    hyper = Hyper(**{k: v for k, v in settings.items() if k in HYPER_FIELDS})
    run = {k: v for k, v in settings.items() if k in RUN_FIELDS}
    return RunSpec(building, method, seed, cfg["steps"], cfg["eval_every"], hyper, **run)


def plan(cfg):
    """All runs, and for each sweep the (value, method) groups that use them."""
    base = cfg.get("base", {})
    sweeps = cfg.get("sweeps") or {"baseline": [None]}
    specs, groups = {}, []
    for building in cfg["buildings"]:
        for param, values in sweeps.items():
            for value in values:
                for method in cfg["methods"]:
                    if param in RELEVANT and method not in RELEVANT[param]:
                        continue
                    settings = dict(base) if value is None else {**base, param: value}
                    ids = []
                    for seed in cfg["seeds"]:
                        spec = make_spec(cfg, building, method, seed, settings)
                        specs[spec.run_id] = spec
                        ids.append(spec.run_id)
                    groups.append(dict(building=building, sweep=param, value=value, method=method, runs=ids))
    return specs, groups


def run_experiment(config_path, out=None, workers=None):
    cfg = read_config(config_path)
    out = Path(out) if out else ROOT / "experiments" / "runs" / cfg.get("name", Path(config_path).stem)
    (out / "runs").mkdir(parents=True, exist_ok=True)
    specs, groups = plan(cfg)
    (out / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "groups.json").write_text(json.dumps(groups, indent=1), encoding="utf-8")
    log_path = out / "experiment.log"
    log_event(
        log_path,
        "EXPERIMENT_START",
        name=cfg.get("name"),
        config=str(config_path),
        buildings=cfg["buildings"],
        methods=cfg["methods"],
        seeds=cfg["seeds"],
        steps=cfg["steps"],
        eval_every=cfg["eval_every"],
        workers=workers,
    )
    todo = [s for i, s in specs.items() if not (out / "runs" / f"{i}.json").exists()]
    print(
        f"{len(specs)} runs in {len(groups)} groups; {len(specs) - len(todo)} already done, {len(todo)} to"
        " train.",
        flush=True,
    )
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(train_run, spec): spec for spec in todo}
        for done, job in enumerate(as_completed(jobs), 1):
            spec = jobs[job]
            try:
                result = job.result()
            except Exception as exc:
                log_event(
                    log_path,
                    "RUN_ERROR",
                    run_id=spec.run_id,
                    building=spec.building,
                    method=spec.method,
                    seed=spec.seed,
                    error=f"{type(exc).__name__}: {exc}",
                )
                print(f"[{done}/{len(todo)}] {spec.run_id}: ERROR {type(exc).__name__}: {exc}", flush=True)
                continue
            path = out / "runs" / f"{result['run_id']}.json"
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(result), encoding="utf-8")
            tmp.replace(path)
            s = result["summary"]
            log_event(
                log_path,
                "RUN_COMPLETE",
                run_id=result["run_id"],
                building=result["building"],
                method=result["method"],
                seed=result["seed"],
                steps=result["steps"],
                success=s["final_success"],
                first_success_step=s["first_success_step"],
                first_optimal_step=s["first_optimal_step"],
                elapsed_seconds=round(s["seconds"], 3),
            )
            print(
                f"[{done}/{len(todo)}] {result['run_id']}: success={s['final_success']:.0%} "
                f"steps={s['final_steps']:.0f} (optimal {s['reference']}) "
                f"first_optimal={s['first_optimal_step']} {s['seconds']:.1f}s "
                f"| elapsed {perf_counter() - started:.0f}s",
                flush=True,
            )
    write_tables(out)
    failed = len(todo) - sum(1 for s in todo if (out / "runs" / f"{s.run_id}.json").exists())
    log_event(
        log_path,
        "EXPERIMENT_END",
        total_runs=len(specs),
        completed=len(specs) - failed,
        failed=failed,
        output=str(out),
    )
    return out


def log_event(path, event, **fields):
    """Append one complete experiment-level log line; workers never write this file."""
    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
    details = " ".join(
        f"{key}={json.dumps(value, ensure_ascii=False, sort_keys=True)}" for key, value in fields.items()
    )
    with Path(path).open("a", encoding="utf-8") as stream:
        stream.write(f"[{timestamp}] {event}" + (f" {details}" if details else "") + "\n")
        stream.flush()


def load_runs(out):
    out = Path(out)
    groups = json.loads((out / "groups.json").read_text(encoding="utf-8"))
    runs = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in (out / "runs").glob("*.json")}
    return groups, runs


def mean_sd(values):
    values = [v for v in values if v is not None]
    if not values:
        return None, None, 0
    return statistics.fmean(values), (statistics.stdev(values) if len(values) > 1 else 0.0), len(values)


def write_tables(out):
    """Write per-run rows, compressed raw curves, and mean/SD tables."""
    out = Path(out)
    groups, runs = load_runs(out)
    keys = ["run_id", "building", "method", "seed", *HYPER_FIELDS, *RUN_FIELDS]
    summary_keys = [
        "final_success",
        "final_steps",
        "final_excess",
        "final_optimal",
        "reference",
        "first_success_step",
        "first_optimal_step",
        "final_phase_success",
        "episodes",
        "q_states",
        "seconds",
    ]
    with (out / "runs.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(keys + summary_keys)
        for r in runs.values():
            summary_values = [
                (
                    json.dumps(r["summary"][key], ensure_ascii=False, sort_keys=True)
                    if isinstance(r["summary"][key], (dict, list))
                    else r["summary"][key]
                )
                for key in summary_keys
            ]
            w.writerow(
                [r[k] for k in keys[:4]] + [r["settings"].get(k, False) for k in keys[4:]] + summary_values
            )
    curve_keys = None
    curve_path = out / "curves.csv.gz"
    curve_tmp = curve_path.with_suffix(".csv.gz.tmp")
    with gzip.open(curve_tmp, "wt", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        for r in runs.values():
            for row in r["curve"]:
                if curve_keys is None:
                    curve_keys = list(row)
                    w.writerow(["run_id", "building", "method", "seed"] + curve_keys)
                values = [
                    (
                        json.dumps(row[k], ensure_ascii=False, sort_keys=True)
                        if isinstance(row[k], (dict, list))
                        else row[k]
                    )
                    for k in curve_keys
                ]
                w.writerow([r["run_id"], r["building"], r["method"], r["seed"]] + values)
    curve_tmp.replace(curve_path)
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "building",
                "sweep",
                "value",
                "method",
                "seeds",
                "success_rate",
                "final_steps_mean",
                "final_steps_sd",
                "optimal_rate",
                "first_optimal_mean",
                "first_optimal_sd",
                "runs_reaching_optimal",
                "reference",
            ]
        )
        for g in groups:
            rs = [runs[i]["summary"] for i in g["runs"] if i in runs]
            if not rs:
                continue
            steps_m, steps_sd, _ = mean_sd([r["final_steps"] for r in rs])
            opt_m, opt_sd, opt_n = mean_sd([r["first_optimal_step"] for r in rs])
            w.writerow(
                [
                    g["building"],
                    g["sweep"],
                    json.dumps(g["value"]),
                    g["method"],
                    len(rs),
                    f"{statistics.fmean(r['final_success'] for r in rs):.3f}",
                    f"{steps_m:.2f}",
                    f"{steps_sd:.2f}",
                    f"{statistics.fmean(r['final_optimal'] for r in rs):.3f}",
                    "" if opt_m is None else f"{opt_m:.0f}",
                    "" if opt_sd is None else f"{opt_sd:.0f}",
                    opt_n,
                    rs[0]["reference"],
                ]
            )
    print(f"Tables written to {out}", flush=True)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="Train every run in a configuration (skips finished runs)")
    run.add_argument("config", type=Path)
    run.add_argument("--out", type=Path, help="Output folder (default experiments/runs/<name>)")
    run.add_argument("--workers", type=int, help="Parallel processes (default: CPU count - 1)")
    run.add_argument("--plot", action="store_true", help="Draw the figures when training finishes")
    draw = sub.add_parser("plot", help="Draw figures and tables from a finished output folder")
    draw.add_argument("folder", type=Path)
    args = parser.parse_args()
    if args.command == "run":
        out = run_experiment(args.config, args.out, args.workers)
        if args.plot:
            from training.experiment_plots import plot_all

            plot_all(out)
    else:
        write_tables(args.folder)
        from training.experiment_plots import plot_all

        plot_all(args.folder)


if __name__ == "__main__":
    main()
