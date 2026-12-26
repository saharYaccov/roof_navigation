"""Train nine RL policies and two supervised policies per building and regenerate the experiment artifacts."""

import argparse
import json
import os
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from agents.model_catalog import RL_NAMES, SUPERVISED_LABELS
from agents.navigation import features, frozen_policy, key
from agents.neural_policy import fit_neural
from agents.rl_agent import GAMMA, TabularLearner
from environment.building import ACTIONS, CUBE, Rules
from environment.building import COURSE_BUILDINGS as BUILDINGS
from environment.cube_rules import LAYOUT_VERSION, PERIOD, CubeState
from paths import DOCS_DIR, POLICY_DIR, RESULTS_DIR, ROOT
from training.reports import (
    ARCHIVE,
    POLICIES,
    REPORT,
    TRACE_GUIDE,
    TrainingTrace,
    archive_trace,
    fitted_rl,
    write_report,
)
from training.training_metrics import convergence_check, sequential_comparison
from ui.map_legend import legend_items
from ui.stage_details import stage_details


def train_rl(method, b, seed, budget, trace):
    agent = TabularLearner(method, seed, b, initial_q=-1 / (1 - GAMMA))
    agent.trace = trace
    trace.event(
        "CONFIG",
        building=b.name,
        method=method,
        seed=seed,
        budget=budget,
        initial_q=agent.initial_q,
        alpha=0.2,
        gamma=GAMMA,
        epsilon="0.30 to 0.05 over 30000 steps",
        guide="warmup or alternate episodes",
    )
    met = False
    length = 0
    demonstration = []
    for tick in range(budget):
        if not length:
            warm = method != "MCTS" and tick < budget // 8
            guide = method != "MCTS" and (warm or trace.episode % 2 == 1)
            agent.rules = Rules(5, b.stage in (3, 4) and trace.episode % 4 in (0, 1))
            state = b.initial(agent.rules, agent.environment)
            started = perf_counter()
            fall_count = 0
        action, hop, _ = agent.interact(state, capture=False, guide=guide, last_step=length + 1 == b.limit)
        if warm:
            demonstration.append((state, action, hop.reward))
        state = hop.next_state
        length += 1
        fall_count += hop.event in ("destroyed", "trap_fall", "lava_fall")
        if hop.done or length == b.limit:
            result = hop.event if hop.done else "step_limit"
            if warm and result == "success" and method in ("Q", "Dyna", "Plus"):
                g = 0.0
                for ss, aa, reward in reversed(demonstration):
                    g = reward + GAMMA * g
                    agent.q[ss][aa] = g
                    trace.stream.write(f"MC_INIT\t{trace.episode}\t{key(ss)}\t{ACTIONS[aa]}\t{g:.12g}\n")
            demonstration.clear()
            trace.stream.write(
                f"EPISODE\t{trace.episode}\t{result}\tsteps={length}\t"
                f"seconds={perf_counter()-started:.8f}\tpoints=0\tfalls={fall_count}\t"
                f"random_clock={int(agent.rules.random_clock)}\tguided={int(guide)}\n"
            )
            trace.episode += 1
            length = 0
            schedules = [Rules()] + ([Rules(random_clock=True)] if b.stage in (3, 4) else [])
            met = True
            for schedule in schedules:
                agent.rules = schedule
                ok, cases = convergence_check(agent, seed)
                trace.event("VALIDATION", tick=agent.ticks, rules=vars(schedule), converged=ok, cases=cases)
                if not ok:
                    met = False
                    break
            if met:
                break
    trace.event("RUN_END", tick=agent.ticks, reason="converged" if length == 0 and met else "budget")
    if length:
        trace.stream.write(
            f"EPISODE\t{trace.episode}\tin_progress\tsteps={length}\t"
            f"seconds={perf_counter()-started:.8f}\tpoints=0\tfalls={fall_count}\n"
        )
    return agent


def supervised(b, seed):
    rng = Random(seed)
    cells = sorted(b.cells - {b.goal})
    chosen = rng.sample(cells, min(2200, len(cells)))
    clocks = (-5, -3, -1, 1, 3, 5)
    samples = [b.example_state(c, k) for c in chosen for k in clocks]
    # Include decision states on real safe routes across the entire building.
    from agents.navigation import rollout

    for f in rollout(b, "BFS", {}, Rules(), seed)[:-1]:
        samples.append(f.state)
    if b is CUBE:
        top_stair = b.stairs[-1][0]
        for count in range(2 * b.roof_distance - PERIOD, 2 * b.roof_distance + PERIOD):
            for orientation in range(4):
                samples.append(CubeState(top_stair, steps=count, orientation=orientation))
    samples = list(dict.fromkeys(samples))
    x = np.array([features(b, s) for s in samples])
    y = np.array([b.teacher(s) for s in samples])
    forest = RandomForestClassifier(n_estimators=24, max_depth=15, random_state=seed, n_jobs=1).fit(x, y)
    trees = []
    for estimator in forest.estimators_:
        core = estimator.tree_
        counts = core.value[:, 0, :]
        probs = np.zeros((core.node_count, 7))
        probs[:, forest.classes_] = counts / counts.sum(axis=1, keepdims=True)
        trees.append(
            dict(
                seed=estimator.random_state,
                left=core.children_left.tolist(),
                right=core.children_right.tolist(),
                feature=core.feature.tolist(),
                cut=core.threshold.tolist(),
                p=probs.tolist(),
            )
        )
    labels = "state\tfeatures\tbfs_action\n" + "\n".join(
        f"{key(s)}\t{','.join(f'{n:.6g}' for n in row)}\t{ACTIONS[a]}" for s, row, a in zip(samples, x, y)
    )
    return {
        "Neural": fit_neural(b, Rules(), seed),
        "Forest": {
            "trees": trees,
            "seed": seed,
            "n_estimators": 24,
            "max_depth": 15,
            "bootstrap": True,
            "classes": forest.classes_.tolist(),
        },
    }, labels


def main(seed, steps):
    with TemporaryDirectory(dir=ROOT) as d:
        stage = Path(d)
        profiles = {}
        with ZipFile(stage / ARCHIVE, "w", ZIP_DEFLATED, compresslevel=1) as z:
            z.writestr("README.txt", TRACE_GUIDE)
            for name, b in BUILDINGS.items():
                print("Training", name, flush=True)
                profile, labels = supervised(b, seed)
                profiles[name] = profile
                z.writestr(name + "/fit_examples.txt", labels)
                for m in SUPERVISED_LABELS:
                    z.writestr(name + "/fit_" + m + ".txt", json.dumps(profile[m], separators=(",", ":")))
                for m in RL_NAMES:
                    with archive_trace(z, b, m) as trace:
                        agent = train_rl(m, b, seed, steps, trace)
                    z.writestr(name + "/fit_" + m + ".txt", fitted_rl(agent))
                    profile[m] = frozen_policy(agent)
        (stage / POLICIES).write_text(
            json.dumps({"seed": seed, "steps": steps, "buildings": profiles}, separators=(",", ":"))
        )
        with ZipFile(stage / ARCHIVE) as z:
            records = write_report(stage / REPORT, profiles, seed, steps, z)
        with (stage / REPORT).open("a", encoding="utf-8") as out:
            out.write("\n[Post-training tests at 1000x]\nbuilding\tmethod\tresult\toutcome\tsteps\tseconds\n")
            for name, profile in profiles.items():
                policies = {method: (model, "project", True) for method, model in profile.items()}
                summary = sequential_comparison(BUILDINGS[name], Rules(), seed, policies)
                for row in summary["results"]:
                    result = {True: "PASS", False: "FAIL", None: "NOT RUN"}[row["passed"]]
                    seconds = "NA" if row["seconds"] is None else f"{row['seconds']:.6f}"
                    out.write(
                        f"{name}\t{row['label']}\t{result}\t{row['outcome']}\t{row['steps']}\t{seconds}\n"
                    )
        html = (DOCS_DIR / "building_heatmap.html").read_text()
        tag = '<script type="application/json" id="dataset">'
        i = html.index(tag) + len(tag)
        j = html.index("</script>", i)
        data = {}
        for name, b in BUILDINGS.items():
            paths = {
                m: [
                    [[f.action, f.cell, int(f.blocked), f.phase, f.event, f.state.lava] for f in frames[1:]]
                    for rules, _, _, frames, _ in runs
                    if not rules.random_clock
                ]
                for (world, m), runs in records.items()
                if world == name
            }
            data[name] = dict(
                maps=b.floors,
                start=b.start,
                goal=b.goal,
                stairs=b.stairs,
                lava=list(b.lava_index),
                paths=paths,
                stage=b.stage,
                details=stage_details(b, Rules()),
                legend=legend_items(b, replay=True),
            )
        (stage / "building_heatmap.html").write_text(
            html[:i]
            + json.dumps(dict(seed=seed, period=10, buildings=data), separators=(",", ":"))
            + html[j:]
        )
        targets = {
            ARCHIVE: RESULTS_DIR,
            REPORT: RESULTS_DIR,
            POLICIES: POLICY_DIR,
            "building_heatmap.html": DOCS_DIR,
        }
        for name, folder in targets.items():
            (stage / name).replace(folder / name)


def train_cube(seed, steps):
    profile, _ = supervised(CUBE, seed)
    observed = {}
    with open(os.devnull, "w") as stream:
        for method in RL_NAMES:
            agent = train_rl(method, CUBE, seed, steps, TrainingTrace(stream))
            profile[method] = frozen_policy(agent)
            observed[method] = agent.ticks
    summary = sequential_comparison(
        CUBE, Rules(), seed, {m: (p, "cube training", True) for m, p in profile.items()}
    )
    from training.auto_train import publish

    publish(
        POLICY_DIR / "cube_policies.json",
        dict(
            layout=LAYOUT_VERSION,
            goal=CUBE.goal,
            seed=seed,
            steps=steps,
            trained_steps=observed,
            policy=profile,
            results=summary["results"],
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--steps", type=int, default=80000)
    parser.add_argument(
        "--cube", action="store_true", help="Train and save the 11 policies for the Gods' Cube"
    )
    args = parser.parse_args()
    if args.steps <= 0:
        parser.error("steps must be positive")
    (train_cube if args.cube else main)(args.seed, args.steps)
