"""Run or resume sonexII training from JSON and publish a playable checkpoint."""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import sqlite3
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from queue import Empty
from shutil import copy2
from tempfile import NamedTemporaryFile
from time import perf_counter, sleep
from uuid import uuid4

import orjson

from agents.mcts import EXPLORATION, HORIZON, SIMULATIONS, load_project_priors
from agents.model_catalog import NAMES, PLANNERS, RL_LABELS
from agents.navigation import frozen_policy, key, rollout
from agents.neural_policy import fit_neural, load_project_networks
from agents.rl_agent import ALPHA, GAMMA, KAPPA, PLANNING_STEPS, TabularLearner, epsilon
from environment.building import BUILDINGS, CUBE, FLOOR_BONUS, Rules, State, Transition
from environment.cube_rules import LAYOUT_VERSION, CubeState
from paths import ROOT
from training.reports import TrainingTrace, bundled_policies
from training.training_journal import Journal
from training.training_metrics import (
    convergence_check,
    mean_rl_score,
    measure_run,
    score_explanation,
    sequential_comparison,
    weighted_scores,
)
from training.training_run import MAX_BUDGET

DEFAULT_CONFIG = ROOT / "auto_train.json"
MODELS = {label: method for method, label in RL_LABELS.items()}
MAX_SPEED = 2_000_000
FORMAT = 1


@dataclass(frozen=True)
class Settings:
    building: str
    algorithm: str
    seed: int
    stair_interval: int
    random_stairs: bool
    total_steps: int
    checkpoint_every: int
    speed_multiplier: int
    floor_bonus: bool = False

    @classmethod
    def read(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    @classmethod
    def from_dict(cls, data):
        fields = cls.__dataclass_fields__.keys()
        # floor_bonus is optional, so configurations written before it existed still load.
        if not isinstance(data, dict) or not fields - {"floor_bonus"} <= data.keys() <= fields:
            raise ValueError("Expected JSON fields: " + ", ".join(fields))
        cfg = cls(**data)
        if not isinstance(cfg.building, str) or cfg.building not in BUILDINGS:
            raise ValueError("building must be one of: " + ", ".join(BUILDINGS))
        if not isinstance(cfg.algorithm, str) or cfg.algorithm not in MODELS:
            raise ValueError("algorithm must be one of: " + ", ".join(MODELS))
        for field in ("seed", "stair_interval", "total_steps", "checkpoint_every", "speed_multiplier"):
            if type(getattr(cfg, field)) is not int:
                raise ValueError(f"{field} must be an integer")
        if type(cfg.random_stairs) is not bool or (cfg.random_stairs and cfg.world.stage not in (3, 4)):
            raise ValueError("random_stairs must be boolean; true is supported on maps 3 and 4")
        if type(cfg.floor_bonus) is not bool:
            raise ValueError("floor_bonus must be boolean")
        if min(cfg.total_steps, cfg.checkpoint_every) < 1 or not 1 <= cfg.speed_multiplier <= MAX_SPEED:
            raise ValueError("Use positive step counts and speed_multiplier between 1 and 2000000")
        if cfg.total_steps > MAX_BUDGET:
            raise ValueError(f"total_steps must be at most {MAX_BUDGET:,} per map")
        if cfg.world is CUBE and cfg.stair_interval != 5:
            raise ValueError("The Gods' Cube changes every five actions.")
        cfg.rules  # Rules validates the stair settings.
        return cfg

    @property
    def world(self):
        return BUILDINGS[self.building]

    @property
    def method(self):
        return MODELS[self.algorithm]

    @property
    def rules(self):
        return Rules(self.stair_interval, self.random_stairs, floor_bonus=self.floor_bonus)

    def model_path(self, root=None):
        clock = "random" if self.random_stairs else "fixed"
        name = f"{self.building.replace(' ', '_')}-{self.method}-{clock}{self.stair_interval}-seed{self.seed}"
        if self.world is CUBE:
            name += "-" + LAYOUT_VERSION
        if self.floor_bonus:
            name += "-floor_bonus"
        return (Path(root) if root is not None else ROOT / "auto_runs") / name / "model.json"

    def signature(self):
        return (
            [
                self.building,
                self.method,
                self.seed,
                self.stair_interval,
                self.random_stairs,
                ALPHA,
                GAMMA,
                KAPPA,
                PLANNING_STEPS,
            ]
            + ([LAYOUT_VERSION] if self.world is CUBE else [])
            + (["UCT-v1", SIMULATIONS, HORIZON, EXPLORATION] if self.method == "MCTS" else [])
            + (["floor_bonus", FLOOR_BONUS] if self.floor_bonus else [])
        )


def validate_model(cfg, data):
    if not isinstance(data, dict) or data.get("format") != FORMAT or data.get("signature") != cfg.signature():
        raise ValueError("Incompatible automatic-training model")
    if type(data.get("steps")) is not int or data["steps"] <= 0 or not isinstance(data.get("policy"), dict):
        raise ValueError("Incomplete automatic-training model")


def read_model(cfg, root=None):
    path = cfg.model_path(root)
    if not path.exists():
        raise FileNotFoundError(f"No saved automatic training for this configuration: {path}")
    data = orjson.loads(path.read_bytes())
    validate_model(cfg, data)
    return data


def decode_state(code):
    if code.startswith("cube:"):
        z, r, c, *params = map(int, code[5:].split(","))
        return CubeState((z, r, c), *params)
    z, r, c, clock, lava = map(int, code.split(","))
    return State((z, r, c), clock, lava)


def load_game_models(path=None):
    """An exported model stands alone. A settings file opens its saved RL family."""
    if isinstance(path, Settings):
        data = asdict(path)
    elif isinstance(path, dict):
        data = path
    else:
        data = orjson.loads(Path(path or DEFAULT_CONFIG).read_bytes())
    if isinstance(data, dict) and "format" in data:
        cfg = Settings.from_dict(data.get("config"))
        validate_model(cfg, data)
        for code, action in data["policy"].items():
            state = decode_state(code)
            if (
                state.cell not in cfg.world.cells
                or type(action) is not int
                or action not in cfg.world.actions(state)
            ):
                raise ValueError(f"Invalid policy action at {code}")
        yield cfg, data
        return
    cfg = Settings.from_dict(data)
    yield cfg, read_model(cfg)
    for algorithm in MODELS:
        other = replace(cfg, algorithm=algorithm)
        if algorithm != cfg.algorithm and other.model_path().is_file():
            yield other, read_model(other)


def load_for_game(path=None):
    return next(load_game_models(path))


def minimum_success_steps(saved):
    episodes = saved.get("episodes", [])
    if not isinstance(episodes, list):
        raise ValueError("Invalid episode history in saved model")
    return min(
        (
            ep["steps"]
            for ep in episodes
            if isinstance(ep, dict)
            and ep.get("outcome") == "success"
            and type(ep.get("steps")) is int
            and ep["steps"] > 0
        ),
        default=None,
    )


class Training:
    def __init__(self, cfg, saved=None):
        self.cfg = cfg
        a = self.agent = TabularLearner(cfg.method, cfg.seed, cfg.world, cfg.rules)
        self.state = cfg.world.initial(cfg.rules, a.environment)
        self.converged = False
        self.episodes = []
        self.actions = bytearray()
        self.reward = self.falls = self.episode_seconds = 0
        self.trained_seconds = 0.0
        if saved is not None:
            learned = saved["learner"]
            a.ticks = saved["steps"]
            a.q.update((decode_state(s), q) for s, q in learned["q"].items())
            a.visits.update({(decode_state(s), action): n for s, action, n in learned["visits"]})
            for code, actions in learned["model"].items():
                s = decode_state(code)
                a.modeled_states.append(s)
                a.modeled_actions[s], a.model[s] = [], {}
                for action, nxt, reward, done, last in actions:
                    a.modeled_actions[s].append(action)
                    a.model[s][action] = (decode_state(nxt), reward, done)
                    a.last_real[s, action] = last
            for rng, (version, values, cache) in zip((a.actor, a.planner, a.environment), learned["rng"]):
                rng.setstate((version, tuple(values), cache))
            a.pending = tuple(learned["pending"]) if learned.get("pending") else None
            for table, rows in zip(a.tables, learned.get("double_tables", [])):
                table.update((decode_state(code), row) for code, row in rows.items())
            for code, action, nxt, reward, done, blocked, event, entered in learned.get("mc_episode", []):
                a.mc_episode.append(
                    (
                        decode_state(code),
                        action,
                        Transition(decode_state(nxt), reward, done, blocked, event, tuple(entered)),
                    )
                )
            a.memory = [
                (decode_state(code), action, decode_state(nxt), reward, done)
                for code, action, nxt, reward, done in learned.get("memory", [])
            ]
            a.memory_pos = learned.get("memory_pos", 0)
            self.converged = saved.get("converged", False)
            episode = saved["current_episode"]
            self.state = decode_state(episode["state"])
            self.actions = bytearray.fromhex(episode["actions_hex"])
            self.reward, self.falls, self.episode_seconds = (
                episode["reward"],
                episode["falls"],
                episode["seconds"],
            )
            self.episodes = saved["episodes"]
            self.trained_seconds = saved["training_seconds"]

    def advance(self, count):
        start = episode_start = perf_counter()
        agent, world = self.agent, self.cfg.world
        for _ in range(count):
            if agent.trace:
                agent.trace.episode = len(self.episodes) + 1
            action, hop, _ = agent.interact(
                self.state, capture=False, last_step=len(self.actions) + 1 == world.limit
            )
            self.state = hop.next_state
            self.actions.append(action)
            self.reward += hop.reward
            self.falls += hop.event in ("trap_fall", "lava_fall", "destroyed")
            if hop.done or len(self.actions) == world.limit:
                now = perf_counter()
                self.episodes.append(
                    dict(
                        end_step=agent.ticks,
                        steps=len(self.actions),
                        outcome=hop.event if hop.done else "step_limit",
                        points=0,
                        reward=self.reward,
                        falls=self.falls,
                        seconds=self.episode_seconds + now - episode_start,
                        training_seconds_at_finish=self.trained_seconds + now - start,
                        actions_hex=self.actions.hex(),
                    )
                )
                if agent.trace:
                    agent.trace.event("EPISODE", **self.episodes[-1])
                self.converged, checks = convergence_check(agent, self.cfg.seed)
                if agent.trace:
                    agent.trace.event("VALIDATION", tick=agent.ticks, converged=self.converged, cases=checks)
                self.actions.clear()
                self.state = world.initial(agent.rules, agent.environment)
                self.reward = self.falls = self.episode_seconds = 0
                episode_start = perf_counter()
                if self.converged:
                    break
        end = perf_counter()
        self.episode_seconds += end - episode_start
        self.trained_seconds += end - start

    def snapshot(self):
        a, cfg = self.agent, self.cfg
        policy = frozen_policy(a)
        frames = rollout(cfg.world, cfg.method, {cfg.method: policy}, cfg.rules, cfg.seed, transfer=False)
        return dict(
            format=FORMAT,
            signature=cfg.signature(),
            config=asdict(cfg),
            steps=a.ticks,
            converged=self.converged,
            training_seconds=self.trained_seconds,
            compute_steps_per_second=a.ticks / self.trained_seconds,
            policy=policy,
            evaluation=dict(
                seed=cfg.seed,
                steps=len(frames) - 1,
                outcome=frames[-1].event if frames[-1].event in ("success", "destroyed") else "step_limit",
            ),
            episodes=self.episodes,
            current_episode=dict(
                state=key(self.state),
                actions_hex=self.actions.hex(),
                reward=self.reward,
                falls=self.falls,
                seconds=self.episode_seconds,
            ),
            learner=dict(
                alpha=ALPHA,
                gamma=GAMMA,
                epsilon=epsilon(a.ticks),
                **(
                    {
                        "tree_search": dict(
                            simulations=SIMULATIONS,
                            horizon=HORIZON,
                            exploration=EXPLORATION,
                            search_discount=1.0,
                        )
                    }
                    if a.method == "MCTS"
                    else {}
                ),
                planning_steps=PLANNING_STEPS if a.method in PLANNERS else 0,
                kappa=KAPPA if a.method == "Plus" else 0,
                pending=a.pending,
                memory_pos=a.memory_pos,
                memory=[[key(s), act, key(nxt), r, d] for s, act, nxt, r, d in a.memory],
                mc_episode=[
                    [key(s), act, key(h.next_state), h.reward, h.done, h.blocked, h.event, h.entered]
                    for s, act, h in a.mc_episode
                ],
                double_tables=[{key(s): row for s, row in t.items()} for t in a.tables],
                q={key(s): row for s, row in a.q.items()},
                visits=[[key(s), action, n] for (s, action), n in a.visits.items()],
                model={
                    key(s): [
                        [act, key(nxt), r, done, a.last_real[s, act]]
                        for act, (nxt, r, done) in a.model[s].items()
                    ]
                    for s in a.modeled_states
                },
                rng=[r.getstate() for r in (a.actor, a.planner, a.environment)],
            ),
        )


@contextmanager
def exclusive_run(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = sqlite3.connect(path.with_suffix(".lock"), timeout=0)
    try:
        try:
            lock.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError as exc:
            if "locked" in str(exc):
                raise ValueError("Training for this configuration is already running.") from exc
            raise
        yield
    finally:
        lock.close()


def publish(path, data):
    temp = NamedTemporaryFile(dir=path.parent, prefix=".checkpoint-", delete=False)
    tmp_path = Path(temp.name)
    try:
        with temp:
            temp.write(orjson.dumps(data, default=tuple, option=orjson.OPT_NON_STR_KEYS))
            temp.flush()
            os.fsync(temp.fileno())
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


def train(cfg, root=None, progress=None, *, accept_larger=False, snapshot_dir=None):
    """Resume to a cumulative real-step target. Only complete snapshots become visible."""
    path = cfg.model_path(root)
    started = perf_counter()
    with exclusive_run(path):
        saved = read_model(cfg, root) if path.exists() else None
        initial = saved["steps"] if saved else 0
        if initial > cfg.total_steps and not accept_larger:
            raise ValueError(
                f"Saved model already has {initial:,} steps. Set total_steps at least that high."
            )
        journal_path = path.with_name(path.parent.name + ".training.tsv.gz")
        if initial < cfg.total_steps and not (saved and saved.get("converged")):
            run = Training(cfg, saved)
            committed = (saved or {}).get("journal_bytes", 0)
            first_logged = (saved or {}).get("first_logged_step", initial + 1)
            with Journal(journal_path, committed) as journal:
                trace = run.agent.trace = TrainingTrace(journal)
                trace.event(
                    "CONFIG",
                    config=asdict(cfg),
                    signature=cfg.signature(),
                    resumed_at=initial,
                    first_logged_step=first_logged,
                    alpha=ALPHA,
                    gamma=GAMMA,
                    kappa=KAPPA,
                )
                if initial and "converged" not in saved:
                    run.converged, checks = convergence_check(run.agent, cfg.seed)
                    trace.event("VALIDATION", tick=initial, converged=run.converged, cases=checks)
                while True:
                    checkpoint = min(
                        cfg.total_steps, (run.agent.ticks // cfg.checkpoint_every + 1) * cfg.checkpoint_every
                    )
                    while run.agent.ticks < checkpoint and not run.converged:
                        run.advance(min(4096, checkpoint - run.agent.ticks))
                        if cfg.speed_multiplier < MAX_SPEED:
                            due = started + (run.agent.ticks - initial) / cfg.speed_multiplier
                            sleep(max(0.0, due - perf_counter()))
                        if progress:
                            progress(run.agent.ticks, cfg.total_steps)
                    saved = run.snapshot()
                    reason = (
                        "converged"
                        if run.converged
                        else "budget" if run.agent.ticks == cfg.total_steps else "checkpoint"
                    )
                    if reason != "checkpoint":
                        saved["timed_evaluation"] = measure_run(
                            cfg.world,
                            cfg.method,
                            {cfg.method: saved["policy"]},
                            cfg.rules,
                            cfg.seed,
                            transfer=False,
                        )
                        trace.event("EVALUATION", **saved["timed_evaluation"])
                    trace.event(
                        "CHECKPOINT",
                        tick=run.agent.ticks,
                        reason=reason,
                        evaluation=saved["evaluation"],
                        training_seconds=run.trained_seconds,
                        current_episode=saved["current_episode"],
                    )
                    saved.update(
                        journal_bytes=journal.commit(),
                        first_logged_step=first_logged,
                        journal_file=journal_path.name,
                        stop_reason=reason,
                    )
                    publish(path, saved)
                    if reason != "checkpoint":
                        break
        wall = perf_counter() - started
        snapshot = {}
        if snapshot_dir is not None:
            # Model checkpoints are replaced atomically. A hard link retains exactly the version tested.
            download = snapshot_dir / f"{cfg.method}.json"
            try:
                os.link(path, download)
            except OSError:
                copy2(path, download)
            snapshot = {"tested_policy": saved["policy"], "download_path": str(download)}
        return dict(
            **snapshot,
            path=str(path),
            steps=saved["steps"],
            new_steps=saved["steps"] - initial,
            elapsed=wall,
            steps_per_second=(saved["steps"] - initial) / wall,
            episodes=len(saved["episodes"]),
            evaluation=saved["evaluation"],
            minimum_success_steps=minimum_success_steps(saved),
            first_success_seconds=next(
                (e["seconds"] for e in saved["episodes"] if e["outcome"] == "success"), None
            ),
            first_success_after=next(
                (e.get("training_seconds_at_finish") for e in saved["episodes"] if e["outcome"] == "success"),
                None,
            ),
            wins=sum(e["outcome"] == "success" for e in saved["episodes"]),
            stop_reason=saved.get("stop_reason", "budget"),
            timed_evaluation=saved.get("timed_evaluation")
            or measure_run(
                cfg.world, cfg.method, {cfg.method: saved["policy"]}, cfg.rules, cfg.seed, transfer=False
            ),
            journal=str(journal_path) if journal_path.is_file() else None,
        )


def _init_worker(queue):
    global _progress_queue
    _progress_queue = queue


def _train_family_member(settings, root, snapshot_dir):
    def report(done, total):
        _progress_queue.put((settings.algorithm, done, total))

    report(0, settings.total_steps)
    try:
        return train(settings, root, report, accept_larger=True, snapshot_dir=snapshot_dir)
    except (ValueError, OSError, sqlite3.Error) as exc:
        return {"error": str(exc)}


def neural_checkpoint(cfg, root=None):
    folder = Path(root) if root is not None else ROOT / "auto_runs"
    return (
        folder
        / "neural"
        / (cfg.model_path(folder).parent.name.replace(f"-{cfg.method}-", "-Neural-") + ".json")
    )


def train_all(cfg, root=None, progress=None, evaluation_progress=None, *, on_status=None):
    """Independent learners train in separate processes. Each owns its file and seed."""
    root = Path(root) if root is not None else ROOT / "auto_runs"
    folder = root / "comparisons"
    batch_id = f"{cfg.building.replace(' ','_')}-{uuid4().hex}"
    snapshot_dir = folder / "checkpoints" / batch_id
    snapshot_dir.mkdir(parents=True)
    ctx = multiprocessing.get_context("spawn")
    updates = ctx.Queue()
    results = {}
    # Each RL job, neural fit, final game and publication contributes one unit.
    work_units = len(MODELS) + 1 + len(NAMES) + 1
    fractions = dict.fromkeys(MODELS, 0.0)

    def update(done, message):
        if on_status:
            on_status(done, work_units, message)

    update(0, "התחלת אימון מודלי החיזוקים")
    try:
        with ProcessPoolExecutor(
            max_workers=min(4, os.cpu_count() or 1),
            mp_context=ctx,
            initializer=_init_worker,
            initargs=(updates,),
        ) as pool:
            pending = {
                pool.submit(_train_family_member, replace(cfg, algorithm=name), root, snapshot_dir): name
                for name in MODELS
            }
            while pending:
                finished, _ = wait(pending, timeout=0.1, return_when=FIRST_COMPLETED)
                while True:
                    try:
                        status = updates.get_nowait()
                    except Empty:
                        break
                    name, steps, budget = status
                    if name not in results:
                        fractions[name] = max(fractions[name], min(1, steps / budget))
                        update(
                            sum(fractions.values()),
                            f"אימון חיזוקים · הסתיימו {len(results)} מתוך {len(MODELS)} · {name} · {steps:,}"
                            " צעדים",
                        )
                    if progress:
                        progress(*status)
                for job in finished:
                    name = pending.pop(job)
                    results[name] = job.result()
                    fractions[name] = 1
                    update(
                        sum(fractions.values()),
                        f"אימון חיזוקים · הסתיימו {len(results)} מתוך {len(MODELS)} · {name}",
                    )
                    if progress:
                        progress(name, cfg.total_steps, cfg.total_steps)
    finally:
        updates.close()
        updates.join_thread()
    results = {name: results[name] for name in MODELS}
    stats, policies, errors = {}, {}, {}
    for name, result in results.items():
        method = MODELS[name]
        if "error" in result:
            errors[method] = result["error"]
            continue
        policies[method] = (result.pop("tested_policy"), "automatic RL checkpoint", False)
        stats[method] = (result["episodes"], result["wins"], result["minimum_success_steps"])
    project = bundled_policies()
    policies["Forest"] = (project["buildings"][cfg.building]["Forest"], "project", True)
    if evaluation_progress:
        evaluation_progress("אימון רשת הצעד הבא")
    update(len(MODELS), "אימון הרשת לחיזוי הצעד הבא")

    def epoch_progress(epoch, epochs):
        update(len(MODELS) + epoch / epochs, f"אימון הרשת לחיזוי הצעד הבא · מחזור {epoch} מתוך {epochs}")

    network = fit_neural(cfg.world, cfg.rules, cfg.seed, on_epoch=epoch_progress if on_status else None)
    policies["Neural"] = (network, "supervised fit for this batch", False)
    test_order = {label: i for i, label in enumerate(NAMES.values())}

    def test_progress(label):
        i = test_order[label]
        update(len(MODELS) + 1 + i, f"מבחן סיום ×1000 · מודל {i + 1} מתוך {len(NAMES)} · {label}")
        if evaluation_progress:
            evaluation_progress(label)

    summary = sequential_comparison(
        cfg.world, cfg.rules, cfg.seed, policies, errors=errors, progress=test_progress
    )
    update(work_units - 1, "שמירת תוצאות המבחן והמדיניות שנבדקה")
    for name, result in results.items():
        if MODELS[name] in summary["runs"]:
            result["timed_evaluation"] = summary["runs"][MODELS[name]]
    report = folder / f"{batch_id}.json"
    scores = weighted_scores(stats, {r["method"]: r["outcome"] for r in summary["results"]})
    for row in summary["results"]:
        row["rl_score"] = scores[row["method"]]
        row["score_explanation"] = score_explanation(
            row["method"], row["outcome"], row["rl_score"], stats, "training episodes"
        )
    publish(
        report,
        dict(
            **summary,
            config=asdict(cfg),
            neural_policy=network,
            scores=scores,
            tested_policies={m: model for m, (model, _, _) in policies.items() if m != "Neural"},
            mean_rl_score=mean_rl_score(scores),
            score_weights=dict(
                success_rate=0.7,
                step_efficiency=0.3,
                failed_test_score=0,
                population="completed training episodes",
                benchmark="shortest successful RL training episode",
            ),
            training={k: {f: v for f, v in r.items() if f != "timed_evaluation"} for k, r in results.items()},
        ),
    )
    path = neural_checkpoint(cfg, root)
    path.parent.mkdir(parents=True, exist_ok=True)
    publish(path, network)
    for result in results.values():
        result["comparison_file"] = str(report)
    verdicts = [row["passed"] for row in summary["results"]]
    update(
        work_units,
        f"הסתיים · {verdicts.count(True)} עברו · {verdicts.count(False)} נכשלו · {verdicts.count(None)} לא"
        " נבחנו",
    )
    return results


def print_tests(rows):
    print("Model                     Result   Steps   Outcome")
    for row in rows:
        status = {True: "PASS", False: "FAIL", None: "NOT RUN"}[row["passed"]]
        print(f"{row['label']:25s} {status:8s} {str(row['steps']):7s} {row['outcome']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", nargs="?", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--all-models",
        action="store_true",
        help="Train the RL family and next-action network, then test all eleven policies in sequence",
    )
    args = parser.parse_args()
    try:
        cfg = Settings.read(args.config)

        def show(done, total):
            if done % cfg.checkpoint_every == 0 or done == total:
                print(f"Training steps: {done:,}/{total:,}", flush=True)

        if args.all_models:

            def show_model(algorithm, done, total):
                if not done:
                    print(algorithm, flush=True)
                elif done % cfg.checkpoint_every == 0 or done == total:
                    show(done, total)

            results = train_all(cfg, progress=show_model)
            print(
                json.dumps(
                    {m: {k: v for k, v in r.items() if k != "timed_evaluation"} for m, r in results.items()},
                    ensure_ascii=False,
                    indent=2,
                )
            )
            report = Path(next(iter(results.values()))["comparison_file"])
            print_tests(orjson.loads(report.read_bytes())["results"])
            if any("error" in result for result in results.values()):
                parser.exit(1, "Some models could not complete. See the results above.\n")
        else:
            result = train(cfg, progress=show)
            project = bundled_policies()["buildings"][cfg.building]
            if "MCTS" not in project:
                project["MCTS"] = load_project_priors()[cfg.building]
            if "Neural" not in project:
                project["Neural"] = load_project_networks()[cfg.building]
            policies = {method: (model, "project", True) for method, model in project.items()}
            policies[cfg.method] = (read_model(cfg)["policy"], "automatic RL checkpoint", False)
            summary = sequential_comparison(cfg.world, cfg.rules, cfg.seed, policies)
            folder = ROOT / "auto_runs" / "comparisons"
            folder.mkdir(parents=True, exist_ok=True)
            report = folder / f"{cfg.building.replace(' ', '_')}-{uuid4().hex}.json"
            publish(report, dict(**summary, config=asdict(cfg)))
            print(json.dumps(dict(result, comparison_file=str(report)), ensure_ascii=False, indent=2))
            print_tests(summary["results"])
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Training: {exc}\n")
    except KeyboardInterrupt:
        parser.exit(130, "Interrupted. Rerun to resume from the last saved checkpoint.\n")


if __name__ == "__main__":
    main()
