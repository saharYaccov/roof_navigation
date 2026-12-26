"""One user session: the chosen map and method, live training, scored games and replays."""

from __future__ import annotations

import os
import secrets
from collections import deque
from contextlib import nullcontext
from copy import copy
from dataclasses import dataclass, field, replace
from html import escape
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from time import monotonic_ns

import orjson

from agents.mcts import load_project_priors
from agents.model_catalog import NAMES, RL_NAMES
from agents.navigation import frozen_action, frozen_policy, rollout
from agents.neural_policy import NeuralPolicy, load_project_networks
from agents.rl_agent import TabularLearner
from environment.building import CUBE, DEFAULT, Building, Frame, Rules
from environment.cube_rules import frame_motion
from environment.missions import Attempt, advance_frame, outcome
from paths import ROOT
from training import auto_train
from training.reports import TrainingTrace, bundled_policies
from training.training_journal import Journal
from training.training_metrics import MAX_WALK_SPEED, WALK_INTERVAL, convergence_check
from training.training_run import STEPS_PER_SECOND, TrainingRun

SAVED = bundled_policies()
# Older course exports predate the neural model. Preserve their fitted policies.
if any("Neural" not in profile for profile in SAVED["buildings"].values()):
    for name, network in load_project_networks().items():
        SAVED["buildings"][name].setdefault("Neural", network)
if any("MCTS" not in profile for profile in SAVED["buildings"].values()):
    for name, prior in load_project_priors().items():
        SAVED["buildings"][name].setdefault("MCTS", prior)
for profile in SAVED["buildings"].values():
    profile["Neural"] = NeuralPolicy.from_record(profile["Neural"])
LIVE_LOG_ROOT = Path(os.environ.get("SONEXA_LIVE_LOGS", ROOT / "experiment_history" / "training"))
REPLAY_INTERVAL = WALK_INTERVAL
WALK_STEP_NS = round(REPLAY_INTERVAL * 1_000_000_000)
WALK_SPEEDS = (2, 5, 10, 100, MAX_WALK_SPEED)


@dataclass
class Session:
    method: str
    entry: int
    mode: str
    building: Building = DEFAULT
    visual_seed: int = field(default_factory=lambda: secrets.randbits(48))
    learner: TabularLearner | None = None
    playing: bool = False
    cube_motion_token: str | None = None
    walk_speed: int = 1
    walk_last_ns: int = 0
    walk_credit_ns: int = 0
    cursor: int = 0
    episode: int = 1
    episode_reward: float = 0.0
    rules: Rules = field(default_factory=Rules)
    seed: int = 7
    attempt: Attempt = field(default_factory=Attempt)
    played_through: int = 0
    checkpoints: dict = field(default_factory=dict, repr=False)
    automatic_steps: dict = field(default_factory=dict, repr=False)
    training_bests: dict = field(default_factory=dict, repr=False)
    comparison_seeds: dict = field(default_factory=dict, repr=False)
    tested_batches: dict = field(default_factory=dict, repr=False)
    final_tests: dict = field(default_factory=dict, repr=False)
    completed_games: dict = field(default_factory=dict, repr=False)
    active_final_test: dict | None = field(default=None, repr=False)
    active_batch: dict | None = None
    displayed_batch_id: str | None = None
    stored_live_ticks: int = 0
    game_profile: dict = field(default_factory=dict, repr=False)
    project_policy: bool = True
    active_auto_steps: int | None = None
    game_rng: Random | None = None
    route: deque = field(default_factory=deque)
    next_action: int | None = None
    frames: list = field(default_factory=list)
    updates: deque = field(default_factory=lambda: deque(maxlen=48))

    report_folder: TemporaryDirectory | None = field(default=None, repr=False)
    journal: Journal | None = field(default=None, repr=False)
    converged: bool = False
    comparison_ready: bool = False
    comparison_summary: dict = field(default_factory=dict, repr=False)

    run: TrainingRun | None = field(default=None, repr=False)

    def observed_frames(self):
        return self.frames[: self.played_through + 1] if self.mode == "replay" else self.frames

    @property
    def checkpoint_id(self):
        return (self.building.name, self.method, self.rules)

    def save_live_policy(self):
        if self.learner and self.learner.ticks != self.stored_live_ticks:
            self.checkpoints[self.checkpoint_id] = frozen_policy(self.learner)
            self.stored_live_ticks = self.learner.ticks
            self.automatic_steps.pop(self.checkpoint_id, None)
            context = (self.building.name, self.rules)
            self.comparison_seeds[context] = self.seed
            self.tested_batches.pop(context, None)
            self.final_tests.pop(context, None)

    def switch(self, method, mode, building, rules, seed=None):
        self.close()
        self.save_live_policy()
        if seed is None and mode != "learn":
            seed = self.comparison_seeds.get((building.name, rules))
        session = Session.new(method, 0, mode, building, rules, seed, checkpoints=self.checkpoints)
        session.automatic_steps = self.automatic_steps
        session.training_bests = self.training_bests
        session.comparison_seeds = self.comparison_seeds
        session.tested_batches = self.tested_batches
        session.completed_games = self.completed_games
        session.final_tests = self.final_tests
        session.displayed_batch_id = self.displayed_batch_id
        session.walk_speed = self.walk_speed
        session.active_auto_steps = self.automatic_steps.get(session.checkpoint_id)
        session.pin_final_test()
        return session

    def start_walking(self):
        if self.mode == "game":
            self.attempt.start_clock()
        self.walk_last_ns = monotonic_ns()
        self.playing = True

    def advance_walking(self):
        if not self.playing or self.mode == "learn" or self.cube_motion_token:
            return
        now = monotonic_ns()
        elapsed = now - self.walk_last_ns
        self.walk_last_ns = now
        steps, self.walk_credit_ns = divmod(self.walk_credit_ns + elapsed * self.walk_speed, WALK_STEP_NS)
        # Execute every due action, even when the map can only display the latest frame.
        for _ in range(steps):
            self.advance()
            if self.building is CUBE and frame_motion(self.frames[self.cursor]):
                self.walk_credit_ns = 0
                break
            if not self.playing:
                break

    def finish_cube_motion(self):
        self.cube_motion_token = None
        self.walk_last_ns = monotonic_ns()
        self.walk_credit_ns = 0

    def toggle_walk_speed(self, multiplier):
        if self.mode != "learn":
            self.advance_walking()
            self.walk_speed = 1 if self.walk_speed == multiplier else multiplier

    def select_game_action(self):
        return frozen_action(
            self.building,
            self.method,
            self.game_profile,
            self.frames[-1].state,
            self.route,
            transfer=self.project_policy,
            rules=self.rules,
            seed=self.seed,
        )

    def start_frozen_policy(self):
        personal = self.checkpoints.get(self.checkpoint_id)
        self.project_policy = personal is None
        self.active_auto_steps = self.automatic_steps.get(self.checkpoint_id)
        self.game_profile = (
            SAVED["buildings"][self.building.name] if personal is None else {self.method: personal}
        )
        self.seed = self.comparison_seeds.get((self.building.name, self.rules), self.seed)
        self.pin_final_test()
        if self.mode == "replay":
            self.frames = rollout(
                self.building,
                self.method,
                self.game_profile,
                self.rules,
                self.seed,
                transfer=self.project_policy,
            )
        else:
            self.game_rng = Random(self.seed)
            self.frames = [Frame(self.building.initial(self.rules, self.game_rng))]
            self.next_action = self.select_game_action()

    def remember_final_test(self, summary, scope):
        # Retain the verdicts and display metadata, not the weights or full trajectories.
        context = (summary["building"], Rules(**summary["rules"]))
        self.final_tests[context] = {
            "scope": scope,
            "building": summary["building"],
            "rules": summary["rules"],
            "seed": summary["seed"],
            "results": summary["results"],
            "runs": {m: {"policy_source": run.get("policy_source")} for m, run in summary["runs"].items()},
        }

    def pin_final_test(self):
        context = (self.building.name, self.rules)
        test = self.final_tests.get(context)
        self.active_final_test = test if test and test["seed"] == self.seed else None
        self.active_batch = (
            self.tested_batches.get(context) if self.active_final_test and test["scope"] == "auto" else None
        )

    def register_policy(self, cfg, policy, steps, best):
        checkpoint_id = (cfg.building, cfg.method, cfg.rules)
        self.checkpoints[checkpoint_id] = policy
        self.automatic_steps[checkpoint_id] = steps
        self.training_bests[checkpoint_id] = best
        self.comparison_seeds[cfg.building, cfg.rules] = cfg.seed
        self.final_tests.pop((cfg.building, cfg.rules), None)

    def use_completed_batch(self, batch):
        summary = orjson.loads(Path(batch["comparison_file"]).read_bytes())
        cfg = auto_train.Settings.from_dict(summary["config"])
        context = (cfg.building, cfg.rules)
        self.save_live_policy()
        for method in NAMES:
            k = (cfg.building, method, cfg.rules)
            self.checkpoints.pop(k, None)
            self.automatic_steps.pop(k, None)
            self.training_bests.pop(k, None)
        for method, policy in summary["tested_policies"].items():
            if method in RL_NAMES:
                record = summary["training"][NAMES[method]]
                self.register_policy(
                    replace(cfg, algorithm=NAMES[method]),
                    policy,
                    record["steps"],
                    record["minimum_success_steps"],
                )
            else:
                self.checkpoints[cfg.building, method, cfg.rules] = policy
        self.checkpoints[cfg.building, "Neural", cfg.rules] = NeuralPolicy.from_record(
            summary["neural_policy"]
        )
        self.comparison_seeds[context] = cfg.seed
        self.tested_batches[context] = batch
        self.remember_final_test(summary, "auto")
        if (
            context == (self.building.name, self.rules)
            and self.mode != "learn"
            and not self.playing
            and self.cursor == 0
            and self.attempt.started is None
        ):
            self.start_frozen_policy()

    def current_batch(self):
        if self.mode == "learn":
            return self.tested_batches.get((self.building.name, self.rules))
        return self.active_batch

    def showing_batch(self, batch):
        current = self.current_batch()
        return bool(batch and current and current["id"] == batch["id"])

    def stop(self):
        active = self.playing
        if active and self.mode == "game":
            self.advance_walking()
        if self.run:
            self.run.stop()
        self.playing = False
        if self.mode == "game":
            self.attempt.pause()
        if self.journal and active and self.mode == "learn":
            self.learner.trace.event("PAUSE", tick=self.learner.ticks)
            self.journal.flush()
        if active:
            self.attempt.save(self, self.observed_frames())

    def close(self):
        self.stop()
        frames = self.observed_frames()
        if len(frames) > 1:
            self.attempt.finish(self, "abandoned", frames)
        if self.journal and not self.journal.file.closed:
            self.learner.trace.event(
                "CLOSE",
                tick=self.learner.ticks,
                episode=self.episode,
                state=frames[-1].state,
                converged=self.converged,
            )
            self.journal.close()

    def snapshot(self):
        # Copy only what a plot reads. The worker can continue during PNG rendering.
        with self.run.lock if self.run else nullcontext():
            view = copy(self)
            view.frames = list(self.frames)
            view.attempt = copy(self.attempt)
            view.updates = self.updates.copy()
            view.run = None
            if self.run and self.learner:
                view.learner = copy(self.learner)
                view.learner.q = self.learner.q.__class__(self.learner.q.default_factory)
                # Rendering only reads the current decision and the last update.
                for f in view.frames[-2:]:
                    if f.state in view.learner.q:
                        view.learner.q[f.state] = view.learner.q[f.state].copy()
            progress = ""
            if self.run:
                r = self.run
                progress = f"אימון מהיר · {r.completed:,} מתוך {r.budget:,} צעדים · {r.elapsed:.1f} שניות"
                if self.converged:
                    progress += " · המדיניות עמדה ביעד המסלול. האימון הסתיים."
                if r.error:
                    progress += " · שגיאה באימון: " + escape(r.error)
            return view, progress

    @classmethod
    def new(cls, method, phase, mode, building=DEFAULT, rules=Rules(), seed=None, *, checkpoints=None):
        if mode == "learn" and method not in RL_NAMES:
            mode = "game"
        seed = (
            (secrets.randbits(31) if rules.random_clock or building is CUBE else 7) if seed is None else seed
        )
        session = cls(method, phase, mode, building=building, rules=rules, seed=seed)
        if checkpoints is not None:
            session.checkpoints = checkpoints
        if mode == "learn":
            session.learner = TabularLearner(method, seed=seed, building=building, rules=rules)
            session.frames = [Frame(building.initial(rules, session.learner.environment))]
        else:
            session.start_frozen_policy()
        return session

    def train_step(self, capture=True):
        if self.converged:
            return True
        prev = self.frames[-1]
        if self.attempt.finished is not None:
            self.episode += 1
            self.attempt = Attempt()
            self.episode_reward = 0.0
            prev = Frame(self.building.initial(self.rules, self.learner.environment))
            self.frames = [prev]
        if self.learner.trace is None:
            path = LIVE_LOG_ROOT / f"{self.building.name}-{self.method}-{secrets.token_hex(8)}.tsv.gz"
            self.journal = Journal(path)
            self.learner.trace = TrainingTrace(self.journal)
            self.learner.trace.event(
                "CONFIG",
                method=self.method,
                building=self.building.name,
                seed=self.seed,
                rules=vars(self.rules),
                speed_target=STEPS_PER_SECOND,
                budget=self.run.budget if self.run else None,
            )
        self.learner.trace.episode = self.episode
        self.attempt.start(self)
        action, hop, update = self.learner.interact(
            prev.state, last_step=len(self.frames) == self.building.limit
        )
        self.frames.append(advance_frame(action, hop))
        self.episode_reward += hop.reward
        self.cursor = len(self.frames) - 1
        result = outcome(self.building, self.frames)
        if result != "running":
            self.attempt.finish(self, result, self.frames)
            if result == "success":
                best = self.training_bests.get(self.checkpoint_id)
                self.training_bests[self.checkpoint_id] = min(best, self.cursor) if best else self.cursor
            self.converged, checks = convergence_check(self.learner, self.seed)
            self.learner.trace.event(
                "EPISODE",
                episode=self.episode,
                tick=self.learner.ticks,
                steps=self.cursor,
                outcome=result,
                reward=self.episode_reward,
                seconds=self.attempt.elapsed(),
            )
            self.learner.trace.event(
                "VALIDATION", tick=self.learner.ticks, converged=self.converged, cases=checks
            )
            self.journal.flush()
        if capture:
            self.updates.append(update)
        return self.converged

    def advance(self):
        if self.mode == "learn":
            self.train_step()
            if self.journal:
                self.journal.flush()
        elif self.mode == "game":
            if self.next_action is None:
                return
            self.attempt.start(self)
            action = self.next_action
            hop = self.building.step(self.frames[-1].state, action, self.rules, self.game_rng)
            self.frames.append(advance_frame(action, hop))
            self.cursor += 1
            self.episode_reward += hop.reward
            result = outcome(self.building, self.frames)
            if result == "running":
                self.next_action = self.select_game_action()
                if self.cursor % 32 == 0:
                    self.attempt.save(self, self.frames)
            else:
                self.next_action = None
                self.playing = False
                self.attempt.finish(self, result, self.frames)
                self.completed_games[self.checkpoint_id] = (
                    self.seed,
                    self.game_profile.get(self.method),
                    dict(outcome=result, steps=self.cursor, seconds=self.attempt.elapsed()),
                )
        else:
            if self.cursor == self.played_through and self.cursor < len(self.frames) - 1:
                self.attempt.start(self)
                self.played_through += 1
                if self.played_through % 32 == 0:
                    self.attempt.save(self, self.frames[: self.played_through + 1])
            self.cursor = min(self.cursor + 1, len(self.frames) - 1)
            if self.cursor == len(self.frames) - 1:
                self.playing = False
                if self.played_through == self.cursor:
                    self.attempt.finish(self, outcome(self.building, self.frames), self.frames)
