"""sonexaII building lab. Start with python app.py and open the local Gradio URL."""
from __future__ import annotations

import argparse
import json
import gzip
import os
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import nullcontext
from copy import copy
from html import escape
import secrets
import shutil
from tempfile import TemporaryDirectory, SpooledTemporaryFile
from collections import deque
from dataclasses import dataclass, field, replace
from random import Random
from pathlib import Path
from time import monotonic_ns

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED","False")
try:
    import orjson
    import gradio as gr
except ModuleNotFoundError:
    if __name__ != "__main__" or "SONEXA_STARTED" in os.environ:
        raise
    # A computer without the packages: start.py installs them into .venv and opens the app from there.
    import start
    raise SystemExit(start.main(package_missing=True)) from None
from training import auto_train

from environment.cube_rules import frame_motion
from ui.cube_view import cube_board
from environment.building import CUBE, BUILDINGS, DEFAULT, FLOOR_BONUS, Building, Frame, Rules, MIN_SPAN, MAX_SPAN
from environment.missions import Attempt, LABELS, OUTCOMES, advance_frame, best_game_runs, outcome, score, last_result, export_history, game_statistics
from agents.navigation import frozen_policy, frozen_action, rollout
from agents.mcts import load_project_priors
from agents.model_catalog import NAMES, SUPERVISED_LABELS
from agents.neural_policy import NeuralPolicy, load_project_networks
from training.training_metrics import convergence_check, sequential_comparison, weighted_scores, explain_run, score_explanation, MAX_WALK_SPEED, WALK_INTERVAL
from training.training_journal import Journal
from ui.notation import course_readout
from ui.learning_view import ACTION_HE, DIRECTIONS, diagnostics, direction_table, equations, history_plot, comparison_plot
from ui.game_behavior import LINE_STYLES, behavior_plot
from training.reports import bundled_policies, ARCHIVE, REPORT, POLICIES, TRACE_GUIDE, TrainingTrace, fitted_rl, state_code
from ui.render_3d import draw_scene
from ui.map_legend import game_legend
from ui.stage_details import stage_details
from agents.rl_agent import RL_NAMES, TabularLearner
from training.training_run import MIN_BUDGET, MAX_BUDGET, STEPS_PER_SECOND, TrainingRun
from ui.activity_log import append_activity, read_activity, clear_activity
from ui import experiment_page
from paths import RESULTS_DIR, ROOT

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
MODELS = [(label, method) for method, label in NAMES.items()]
MODEL_LABELS = NAMES
LIVE_LOG_ROOT = Path(os.environ.get("SONEXA_LIVE_LOGS", ROOT / "experiment_history" / "training"))
PLAY_MODES = [("אימון בזמן אמת","learn"),("משחק אמיתי","game"),("שחזור מסלול","replay")]
INITIAL_METHOD = "Plus"
LIVE_REFRESH = .24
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
    episode_reward: float = 0.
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
        return self.frames[:self.played_through+1] if self.mode=="replay" else self.frames

    @property
    def checkpoint_id(self):
        return (self.building.name,self.method,self.rules)

    def save_live_policy(self):
        if self.learner and self.learner.ticks != self.stored_live_ticks:
            self.checkpoints[self.checkpoint_id] = frozen_policy(self.learner)
            self.stored_live_ticks = self.learner.ticks
            self.automatic_steps.pop(self.checkpoint_id, None)
            context = (self.building.name, self.rules)
            self.comparison_seeds[context] = self.seed
            self.tested_batches.pop(context, None)
            self.final_tests.pop(context, None)

    def switch(self,method,mode,building,rules,seed=None):
        self.close()
        self.save_live_policy()
        if seed is None and mode != "learn":
            seed = self.comparison_seeds.get((building.name,rules))
        session = Session.new(method,0,mode,building,rules,seed,checkpoints=self.checkpoints)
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

    def toggle_walk_speed(self, multiplier):
        if self.mode != "learn":
            self.advance_walking()
            self.walk_speed = 1 if self.walk_speed == multiplier else multiplier

    def select_game_action(self):
        return frozen_action(self.building,self.method,self.game_profile,self.frames[-1].state,self.route,
                             transfer=self.project_policy, rules=self.rules, seed=self.seed)

    def start_frozen_policy(self):
        personal = self.checkpoints.get(self.checkpoint_id)
        self.project_policy = personal is None
        self.active_auto_steps = self.automatic_steps.get(self.checkpoint_id)
        self.game_profile = SAVED["buildings"][self.building.name] if personal is None else {self.method:personal}
        self.seed = self.comparison_seeds.get((self.building.name,self.rules), self.seed)
        self.pin_final_test()
        if self.mode == "replay":
            self.frames = rollout(self.building,self.method,self.game_profile,self.rules,self.seed,
                                  transfer=self.project_policy)
        else:
            self.game_rng = Random(self.seed)
            self.frames = [Frame(self.building.initial(self.rules,self.game_rng))]
            self.next_action = self.select_game_action()

    def remember_final_test(self, summary, scope):
        # Retain the verdicts and display metadata, not the weights or full trajectories.
        context = (summary["building"], Rules(**summary["rules"]))
        self.final_tests[context] = {
            "scope":scope, "building":summary["building"], "rules":summary["rules"],
            "seed":summary["seed"], "results":summary["results"],
            "runs":{m:{"policy_source":run.get("policy_source")} for m,run in summary["runs"].items()},
        }

    def pin_final_test(self):
        context = (self.building.name,self.rules)
        test = self.final_tests.get(context)
        self.active_final_test = test if test and test["seed"] == self.seed else None
        self.active_batch = (self.tested_batches.get(context)
                             if self.active_final_test and test["scope"] == "auto" else None)

    def register_policy(self, cfg, policy, steps, best):
        checkpoint_id = (cfg.building, cfg.method, cfg.rules)
        self.checkpoints[checkpoint_id] = policy
        self.automatic_steps[checkpoint_id] = steps
        self.training_bests[checkpoint_id] = best
        self.comparison_seeds[(cfg.building,cfg.rules)] = cfg.seed
        self.final_tests.pop((cfg.building,cfg.rules), None)

    def use_completed_batch(self, batch):
        summary = orjson.loads(Path(batch["comparison_file"]).read_bytes())
        cfg = auto_train.Settings.from_dict(summary["config"])
        context = (cfg.building,cfg.rules)
        self.save_live_policy()
        for method in NAMES:
            k = (cfg.building,method,cfg.rules)
            self.checkpoints.pop(k, None)
            self.automatic_steps.pop(k, None)
            self.training_bests.pop(k, None)
        for method, policy in summary["tested_policies"].items():
            if method in RL_NAMES:
                record = summary["training"][NAMES[method]]
                self.register_policy(replace(cfg, algorithm=NAMES[method]), policy, record["steps"], record["minimum_success_steps"])
            else:
                self.checkpoints[(cfg.building,method,cfg.rules)] = policy
        self.checkpoints[(cfg.building,"Neural",cfg.rules)] = NeuralPolicy.from_record(summary["neural_policy"])
        self.comparison_seeds[context] = cfg.seed
        self.tested_batches[context] = batch
        self.remember_final_test(summary,"auto")
        if context == (self.building.name,self.rules) and self.mode != "learn" and not self.playing and self.cursor == 0 and self.attempt.started is None:
            self.start_frozen_policy()

    def current_batch(self):
        if self.mode == "learn":
            return self.tested_batches.get((self.building.name,self.rules))
        return self.active_batch

    def showing_batch(self, batch):
        current = self.current_batch()
        return bool(batch and current and current["id"] == batch["id"])

    def stop(self):
        active=self.playing
        if active and self.mode=="game":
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
            self.attempt.save(self,self.observed_frames())

    def close(self):
        self.stop()
        frames=self.observed_frames()
        if len(frames)>1: self.attempt.finish(self,"abandoned",frames)
        if self.journal and not self.journal.file.closed:
            self.learner.trace.event("CLOSE", tick=self.learner.ticks, episode=self.episode,
                                     state=frames[-1].state, converged=self.converged)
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
                    if f.state in view.learner.q: view.learner.q[f.state]=view.learner.q[f.state].copy()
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
        if mode=="learn" and method not in RL_NAMES:
            mode="game"
        seed=(secrets.randbits(31) if rules.random_clock or building is CUBE else 7) if seed is None else seed
        session = cls(method,phase,mode,building=building,rules=rules,seed=seed)
        if checkpoints is not None:
            session.checkpoints=checkpoints
        if mode=="learn":
            session.learner = TabularLearner(method,seed=seed,building=building,rules=rules)
            session.frames = [Frame(building.initial(rules,session.learner.environment))]
        else:
            session.start_frozen_policy()
        return session

    def train_step(self, capture=True):
        if self.converged:
            return True
        prev=self.frames[-1]
        if self.attempt.finished is not None:
            self.episode += 1
            self.attempt = Attempt()
            self.episode_reward = 0.
            prev = Frame(self.building.initial(self.rules,self.learner.environment))
            self.frames = [prev]
        if self.learner.trace is None:
            path = LIVE_LOG_ROOT / f"{self.building.name}-{self.method}-{secrets.token_hex(8)}.tsv.gz"
            self.journal = Journal(path)
            self.learner.trace = TrainingTrace(self.journal)
            self.learner.trace.event("CONFIG", method=self.method, building=self.building.name, seed=self.seed,
                                     rules=vars(self.rules), speed_target=STEPS_PER_SECOND,
                                     budget=self.run.budget if self.run else None)
        self.learner.trace.episode = self.episode
        self.attempt.start(self)
        action,hop,update = self.learner.interact(prev.state,last_step=len(self.frames)==self.building.limit)
        self.frames.append(advance_frame(action,hop))
        self.episode_reward += hop.reward
        self.cursor = len(self.frames)-1
        result=outcome(self.building,self.frames)
        if result != "running":
            self.attempt.finish(self,result,self.frames)
            if result == "success":
                best = self.training_bests.get(self.checkpoint_id)
                self.training_bests[self.checkpoint_id] = min(best, self.cursor) if best else self.cursor
            self.converged, checks = convergence_check(self.learner,self.seed)
            self.learner.trace.event("EPISODE", episode=self.episode,tick=self.learner.ticks,steps=self.cursor,
                                     outcome=result,reward=self.episode_reward,seconds=self.attempt.elapsed())
            self.learner.trace.event("VALIDATION",tick=self.learner.ticks,converged=self.converged,cases=checks)
            self.journal.flush()
        if capture:
            self.updates.append(update)
        return self.converged

    def advance(self):
        if self.mode == "learn":
            self.train_step()
            if self.journal:
                self.journal.flush()
        elif self.mode=="game":
            if self.next_action is None:
                return
            self.attempt.start(self)
            action=self.next_action
            hop=self.building.step(self.frames[-1].state,action,self.rules,self.game_rng)
            self.frames.append(advance_frame(action,hop))
            self.cursor+=1
            self.episode_reward+=hop.reward
            result=outcome(self.building,self.frames)
            if result=="running":
                self.next_action=self.select_game_action()
                if self.cursor%32==0:
                    self.attempt.save(self,self.frames)
            else:
                self.next_action=None
                self.playing=False
                self.attempt.finish(self,result,self.frames)
                self.completed_games[self.checkpoint_id] = (self.seed, self.game_profile.get(self.method),
                    dict(outcome=result, steps=self.cursor, seconds=self.attempt.elapsed()))
        else:
            if self.cursor==self.played_through and self.cursor<len(self.frames)-1:
                self.attempt.start(self)
                self.played_through+=1
                if self.played_through%32==0: self.attempt.save(self,self.frames[:self.played_through+1])
            self.cursor=min(self.cursor+1,len(self.frames)-1)
            if self.cursor==len(self.frames)-1:
                self.playing=False
                if self.played_through==self.cursor:
                    self.attempt.finish(self,outcome(self.building,self.frames),self.frames)


def export_session(session):
    append_activity("REPORT_EXPORTED", building=session.building.name, method=session.method,
                    mode=session.mode, seed=session.seed)
    with session.run.lock if session.run else nullcontext():
        return _write_session(session)


def _write_session(session):
    if session.report_folder is None:
        session.report_folder = TemporaryDirectory(prefix="sonexaII-report-")
    world = session.building
    session.attempt.save(session,session.observed_frames())
    path = Path(session.report_folder.name)/f"sonexaII_{world.name.replace(' ','_')}_{session.method}.txt"
    with path.open("w",encoding="utf-8",newline="\n") as out:
        out.write(f"sonexaII | {world.name} | {NAMES[session.method]}\n")
        out.write(f"mode={session.mode}, seed={session.seed}, entry_phase={session.entry}, episode={session.episode}, cursor={session.cursor}\n")
        out.write(f"span={session.rules.span}, random_clock={session.rules.random_clock}, result={session.attempt.result}, elapsed_seconds={session.attempt.elapsed():.6f}, game_points_total={score(world.name) if session.mode=='game' else 0}\n")
        if world is CUBE:
            state = session.frames[session.cursor].state
            out.write(f"cube_lower_steps={state.lower_steps}, roof_budget={state.roof_budget}, roof_steps={state.roof_steps}, lower_limit={world.lower_limit}\n")
        out.write("Action IDs: 0=UP, 1=E, 2=N, 3=S, 4=W, 5=DOWN, 6=WAIT.\n")
        if session.mode == "learn":
            out.write(f"Real interactions since last reset: {session.learner.ticks}\n")
            out.write(TRACE_GUIDE+"\n")
            if session.learner.trace:
                session.journal.flush()
                with gzip.open(session.journal.path,"rt",encoding="utf-8") as stream:
                    shutil.copyfileobj(stream,out)
            if session.comparison_summary:
                out.write("\n[Post-training tests at 1000x]\nmodel\tresult\tsteps\tseconds\n")
                for row in session.comparison_summary["results"]:
                    status = {True:"PASS",False:"FAIL",None:"NOT RUN"}[row["passed"]]
                    out.write(f"{row['label']}\t{status}\t{row['steps']}\t{row['seconds']}\n")
            out.write("\n[Current fitted parameters]\n"+fitted_rl(session.learner)+"\n")
        elif session.mode=="game":
            source="saved session policy" if not session.project_policy else "project policy"
            if session.active_auto_steps is not None:
                source=f"automatic JSON training ({session.active_auto_steps:,} steps)"
            out.write(f"Scored game using {source}. Agent steps executed: {session.cursor}\n")
            stats,first,latest = game_statistics(world.name,session.rules,NAMES,include_latest=True)
            scores = weighted_scores(stats, {m:r["outcome"] for m,r in latest.items()})
            out.write("\n[Shortest successful runs on this map and stair schedule]\n"
                      "algorithm\tloaded_RL_training_min_steps\tgame_min_steps\tseconds_of_best_game\tfirst_success_seconds\tweighted_RL_score\n")
            for method, best in best_game_runs(world.name, session.rules, NAMES).items():
                training = session.training_bests.get((world.name, method, session.rules))
                steps, seconds = (best[0], f"{best[1]:.6f}") if best else ("NA", "NA")
                out.write(f"{NAMES[method]}\t{training if training is not None else 'NA'}\t{steps}\t{seconds}\t{first.get(method,'NA')}\t{scores[method] if scores[method] is not None else 'NA'}\n")
        else:
            out.write(f"Frozen-policy replay up to the displayed frame. State code = floor,row,col,signed_clock,lava_history.\n")
        out.write("\n[Current episode through displayed frame]\nt\ts\ta\ts_next\tr\tblocked\tevent\tentered\n")
        for t,(prev,f) in enumerate(zip(session.frames[:session.cursor],session.frames[1:session.cursor+1])):
            out.write(f"{t}\t{state_code(prev.state)}\t{f.action}\t{state_code(f.state)}\t{f.reward:g}\t{int(f.blocked)}\t{f.event}\t{f.entered}\n")
        export_history(out,world.name)
    return str(path)


def status(session, progress=""):
    frame=session.frames[session.cursor]
    z,r,c=frame.cell
    last_action=ACTION_HE[frame.action] if frame.action is not None else "כניסה לבניין"
    if frame.blocked:
        last_action+=" · ניסיון חסום"
    if frame.cell==session.building.goal:
        last_action+=" · הגעה לגג"
    elif frame.event in ("trap_fall","lava_fall","destroyed"):
        last_action+=" · "+{"trap_fall":"נפילה ממלכודת","lava_fall":"נפילה מאריח לבה","destroyed":"הושמד"}[frame.event]
    elif session.cursor==session.building.limit: last_action+=" · מגבלת צעדים"
    if session.mode=="learn":
        source=f"אימון · אפיזודה {session.episode}"
    elif session.mode=="game":
        source=f"משחק אמיתי · צעד {session.cursor}"
    else:
        source=f"שחזור · צעד {session.cursor} מתוך {len(session.frames)-1}"
    scoring=session.mode=="game"
    points=score(session.building.name) if scoring else 0
    label=LABELS[session.attempt.result]
    if session.mode=="replay" and session.cursor>session.played_through: label="תצוגה מקדימה"
    elif session.attempt.started is None: label="מוכן להתחלה"
    points_text=f"{points:+d}" if points else "0"
    metrics=(f'<div class="scoreline"><strong dir="ltr">Points {points_text}</strong>'
             f'<span>זמן משימה {session.attempt.elapsed():.2f} ש׳</span><span>{label}</span></div>')
    if session.mode=="learn":
        metrics+=(f'<div class="training-counter"><span>צעדי הסוכן באימון</span>'
                  f'<output dir="ltr" aria-label="צעדי הסוכן באימון">{session.learner.ticks:,}</output></div>')
    if scoring:
        metrics+='<small>הגעה לגג ‎+2 · השמדה, מיצוי צעדים או נטישה ‎−2</small>'
    previous=last_result(session.building.name) if scoring else None
    if previous:
        result,delta,seconds=previous
        metrics+=f'<div>משימה אחרונה במפה · {LABELS[result]} · <bdi>{delta:+d} Points</bdi> · {seconds:.2f} ש׳</div>'
    if session.building is CUBE:
        st = frame.state
        allowance = (f"{st.roof_budget-st.roof_steps} / {st.roof_budget}" if st.roof_budget >= 0
                     else "ייקבע בכניסה לשכבה 3")
        event = {"cube_turn":f"סיבוב · {st.right} ימינה ואז {st.left} שמאלה",
                 "cube_swap":"החלפה בין שכבות 1 ו־2", "step_limit":"מכסת הצעדים הסתיימה"}.get(frame.event,last_action)
        return (f'<section class="clockbox" id="cube-readout" dir="rtl"><div>{source}</div>{metrics}<div>{progress}</div>'
                f'<h3>קוביית האלים · שכבה {z+1} · שורה {r+1} · עמודה {c+1}</h3>'
                f'<p>צעדים בשכבות 1 ו־2: <b>{st.lower_steps}</b> · צעדים שנותרו בשכבה 3: <b>{allowance}</b></p>'
                f'<p>צעד במשימה: <b>{st.steps}</b> · {event}</p></section>')
    return (f'<section class="clockbox" dir="rtl"><div>{source}</div>{metrics}<div>{progress}</div>'
            f'<h3>כל המדרגות {"פתוחות" if frame.phase>0 else "סגורות"}</h3>'
            f'<p>צעדים עד החלפה <b>{abs(frame.phase)}</b> · קומה <b>{z}</b> · שורה {r} · עמודה {c}<br>'
            f'פעולה אחרונה　<b>{last_action}</b></p></section>')


def model_details(method, scope, explanation, score_text="", css="", mark=""):
    identifier = f"model-details-{scope}-{method}"
    name = f"<bdi>{escape(NAMES[method])}</bdi>"
    if mark:
        name += f' <span aria-hidden="true">{mark}</span>'
    return (f'<button type="button" class="result-link" popovertarget="{identifier}" aria-haspopup="dialog">'
            f'<span class="{css}">{name}</span></button>'
            f'<div id="{identifier}" class="outcome-popup" popover="auto" role="dialog" dir="ltr" lang="en" '
            f'aria-labelledby="{identifier}-title"><h3 id="{identifier}-title">{escape(NAMES[method])} · Run details</h3>'
            f'<p>{escape(explanation)}</p>' + (f'<p>{escape(score_text)}</p>' if score_text else "")
            + f'<button type="button" popovertarget="{identifier}" popovertargetaction="hide">Close</button></div>')


# Both tables use the recorded, three-valued result of the same final test.
TEST_VERDICTS = {
    True: ("model-success", "✓", "עבר"),
    False: ("model-failure", "✗", "לא עבר"),
    None: ("", "—", "לא הורץ"),
}


def result_table(summary, scope="live"):
    rows = summary.get("results", [])
    if not rows:
        return ""
    body = []
    source_labels = {"project":"מודל הפרויקט", "session":"מדיניות שנשמרה בהפעלה זו",
                     "current live training":"האימון החי הנוכחי", "automatic RL checkpoint":"האימון האוטומטי",
                     "supervised fit for this batch":"הרשת שאומנה בהרצה זו"}
    for row in rows:
        measured = summary["runs"].get(row["method"], {})
        source = source_labels.get(measured.get("policy_source"), "—")
        record = summary.get("training", {}).get(row["label"], {})
        if "steps" in record:
            source += f' · {record["steps"]:,} צעדים'
        css, _, label = TEST_VERDICTS[row["passed"]]
        reason = escape(row.get("error") or LABELS.get(row["outcome"], row["outcome"]))
        seconds = "—" if row["seconds"] is None else f'{row["seconds"]:.3f}'
        steps = "—" if row["steps"] is None else str(row["steps"])
        button = model_details(row["method"], scope, row["explanation"], row.get("score_explanation", ""), css)
        body.append(f'<tr><th>{button}</th><td class="{css}">{label}</td><td>{reason}</td><td>{steps}</td><td>{seconds}</td><td>{source}</td></tr>')
    schedule = summary["rules"]
    clock = "מחזור אקראי של 4–8 צעדים" if schedule["random_clock"] else f'מחזור של {schedule["span"]} צעדים'
    if summary["building"] == CUBE.name:
        clock = "שינוי בשכבה הפעילה בכל 5 צעדים"
    source = {"auto":"אימון אוטומטי","live":"אימון חי","loaded":"מבחן לאחר טעינת המודלים"}[scope]
    context = f'{source} · <bdi>{escape(summary["building"])}</bdi> · {clock} · זרע {summary["seed"]}'
    return ('<section class="readout" dir="rtl"><h3>מבחן סיום לכל המודלים · ×1000</h3>'
            f'<p>{context}</p><table><thead><tr><th>מודל</th><th>תוצאה</th><th>סיבת סיום</th><th>צעדים</th><th>שניות במבחן</th><th>המדיניות שנבחנה</th></tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table></section>')


CSS = """
.batch-progress{display:grid;gap:.45rem;padding:.8rem 1rem;border:1px solid var(--border-color-primary);border-radius:8px;background:var(--block-background-fill);color:var(--body-text-color)}
.batch-progress>div{display:flex;justify-content:space-between;align-items:baseline}
.batch-progress bdi{font-variant-numeric:tabular-nums;font-weight:700}
.batch-progress progress{width:100%;height:12px;accent-color:#198779}
.gradio-container{max-width:1230px!important;margin:auto!important;font-family:Arial,sans-serif!important}
#map-picker .wrap{display:flex;flex-wrap:wrap;gap:8px}#map-picker label{min-height:36px}
.building-head{border-bottom:2px solid #203832;padding:10px 0 13px;margin-bottom:4px}
.building-head h1{text-align:left;font:700 clamp(26px,3.2vw,43px)/1.2 Arial,sans-serif;letter-spacing:-.02em;color:#19342e;margin:0}
.building-head p,.readout p,.clockbox p{margin:.4rem 0;color:var(--body-text-color);font-size:15px}
.dark .building-head h1{color:#a9dbbb}
.stage-definition{margin:.75rem 0;padding:1rem 1.2rem;border:1px solid var(--border-color-primary);border-inline-start:4px solid #3c956e;border-radius:8px;background:var(--block-background-fill);color:var(--body-text-color);text-align:left}
.stage-definition h2{font-size:1.05rem;margin:0 0 .6rem}
.stage-definition dl{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,13rem),1fr));gap:.75rem 1.4rem;margin:0}
.stage-definition dt{font-weight:700}.stage-definition dd{margin:.15rem 0 0;font-size:.92rem;line-height:1.45}
#scene{background:#f3f6f4;border:1px solid #cbdad2;border-radius:10px;overflow:hidden}
#scene img{width:100%;max-height:590px;object-fit:contain}
.result-link{font:inherit;color:inherit;text-decoration:underline;text-underline-offset:.2em;cursor:pointer;text-align:inherit}
.result-link:focus-visible,.outcome-popup button:focus-visible{outline:2px solid #328569;outline-offset:2px}
.outcome-popup:popover-open{position:fixed;inset:0;margin:auto;width:min(29rem,90vw);height:fit-content;max-height:80vh;overflow:auto;box-sizing:border-box;padding:1.3rem 1.5rem;border:1px solid #81958d;border-radius:12px;background:var(--block-background-fill,#fff);color:var(--body-text-color,#172921);text-align:left;box-shadow:0 12px 45px #0005;line-height:1.55;font-weight:400}
.outcome-popup::backdrop{background:#10262077}.outcome-popup p{margin:.65rem 0}.outcome-popup button{border:1px solid #81958d;padding:.24rem .85rem;border-radius:.35rem;cursor:pointer}
.model-success{color:#166534}.model-failure{color:#b42318}.dark .model-success{color:#86efac}.dark .model-failure{color:#fda4a4}
#scene img,#history img{display:block;margin:auto}
#controlbar,#learning-data,#clockread,#equations{direction:rtl}
#controlbar input[type=range],.katex-display,.katex{direction:ltr}
.training-counter{display:flex;align-items:baseline;gap:12px;margin:.5rem 0}.training-counter output{font-size:1.6rem;font-weight:700;font-variant-numeric:tabular-nums}
.game-timer{display:inline-flex;gap:.5em;align-items:center;padding:.4em .85em;border:2px solid #c52834;border-radius:.6em;color:#a41521;background:#fff1f1;font-weight:bold;font-variant-numeric:tabular-nums}.dark .game-timer{color:#ffaaaa;background:#321419;border-color:#ff646e}
.scoreline{display:flex;align-items:center;gap:18px;flex-wrap:wrap}.scoreline strong{font-size:22px;color:#187046}.clockbox{padding:12px 15px;border:1px solid #cbdad2;border-radius:9px}
.clockbox h3,.readout h3{font-size:20px;margin:.25rem 0 .55rem}
.ticks{display:grid;grid-template-columns:repeat(10,1fr);gap:3px;max-width:450px}
.ticks i{text-align:center;padding:3px 0;font:600 11px/1.6 monospace;color:#213d35;background:#d6dcda;border-radius:3px}
.ticks .open{background:#9cd6bf}.ticks .now{outline:2px solid #234ed2;outline-offset:1px}
.map-legend{padding:10px 14px;text-align:left;color:var(--body-text-color)}
.map-legend h3{font-size:1rem;margin:0 0 .5rem}
.map-legend ul{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(13rem,100%),1fr));gap:5px 14px;list-style:none;margin:0;padding:0}
.map-legend li{display:flex;align-items:baseline;gap:7px;font-size:.82rem;margin:0;line-height:1.4}
.map-legend i{flex:0 0 15px;height:12px;border-radius:2px;box-shadow:inset 0 0 0 1px #0004;align-self:center}
.readout table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
.readout th,.readout td{padding:5px 7px;text-align:right;border-bottom:1px solid #cbdad2}
.direction-table{overflow-x:auto}.direction-table th,.direction-table td{text-align:center;white-space:nowrap}.direction-table caption{font-weight:700;text-align:right;padding:7px 0}
.readout .chosen{background:#d8eee2;color:#17392d}.measurements{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:6px}
.measurements>div{border-inline-start:2px solid #78ad99;padding:4px 9px}.measurements strong,.measurements small{display:block}
#equations .katex-display{overflow:auto;padding:.25em 0;text-align:center}
#rl-game-results caption{text-align:start;font-weight:650;padding:.6em 0}
#rl-game-results .game-table-scroll{width:100%;overflow-x:auto}
#rl-game-results td{font-variant-numeric:tabular-nums}
#rl-game-results .model-success{color:#166534}
#rl-game-results .model-failure{color:#b42318}
.dark #rl-game-results .model-success{color:#86efac}
.dark #rl-game-results .model-failure{color:#fda4a4}
#game-behavior{border:1px solid var(--border-color-primary);border-radius:10px;overflow:hidden}
.behavior-intro{background:var(--block-background-fill);padding:14px 16px 10px;color:var(--body-text-color)}
.behavior-intro h3{font-size:1.08rem;margin:0 0 4px}
.behavior-intro p{font-size:.91rem;line-height:1.5;margin:0}
.behavior-events{display:flex;flex-wrap:wrap;gap:4px 15px;list-style:none;margin:8px 0 0;padding:0}
.behavior-events li{font-size:.85rem;white-space:nowrap}
.behavior-events b{display:inline-block;width:1em;text-align:center}
#behavior-lines{background:white;min-width:0}
#behavior-filter label:has(input)::after{display:block;width:19px;content:"";margin-inline-start:4px;border-top:3px var(--line-style,solid) var(--line-color,transparent)}
@media(max-width:650px){.measurements{grid-template-columns:repeat(2,1fr)}.readout th,.readout td{font-size:12px}}
"""
for _index, (_action, _) in enumerate(DIRECTIONS, start=2):
    _color, _pattern = LINE_STYLES[_action]
    _style = {"solid":"solid", "dot":"dotted"}.get(_pattern, "dashed")
    CSS += f"#behavior-filter label:nth-of-type({_index}):has(input){{--line-style:{_style};--line-color:{_color}}}\n"


def stage_header(world, rules):
    sections = "".join(
        f"<div><dt>{escape(label)}</dt><dd>{escape(description)}</dd></div>"
        for label, description in stage_details(world, rules).items()
    )
    return (f'<header class="building-head" dir="rtl"><h1 lang="en" dir="ltr">{world.name}</h1>'
            f'<p><bdi>sonexaII</bdi> · שלב {world.stage} · {world.size}×{world.size} בכל קומה</p></header>'
            '<div class="stage-definition" lang="en" dir="ltr" role="region" aria-labelledby="stage-rule-title">'
            f'<h2 id="stage-rule-title">Stage {world.stage} rules</h2><dl>{sections}</dl></div>')


def rl_game_panel(session):
    stats, first, latest = game_statistics(session.building.name,session.rules,NAMES,include_latest=True)
    scores = weighted_scores(stats, {m:r["outcome"] for m,r in latest.items()})
    test = session.active_final_test
    verdicts = {r["method"]:r for r in test["results"]} if test else {}
    test_caption = (f'סימוני מבחן הסיום · זרע {test["seed"]}' if test
                    else f'סימוני המשחקים שהסתיימו בהפעלה זו · זרע {session.seed}')
    rows = []
    for method,record in best_game_runs(session.building.name, session.rules, NAMES).items():
        training = session.training_bests.get((session.building.name, method, session.rules))
        training_text = str(training) if training is not None else ("—" if method in RL_NAMES else "לא חל")
        steps = str(record[0]) if record else "—"
        seconds = f"{record[1]:.3f}" if record else "—"
        first_time = f"{first[method]:.3f}" if method in first else "—"
        weighted = f"{scores[method]:.1f}" if scores[method] is not None else "—"
        tested = verdicts.get(method)
        if tested is not None:
            color, mark, label = TEST_VERDICTS[tested["passed"]]
            description = f"מבחן הסיום · {label}"
            explanation = "Final test at ×1000. " + tested["explanation"]
            scoring = tested.get("score_explanation","")
        else:
            color, mark, _ = TEST_VERDICTS[None]
            description = "טרם נרשמה תוצאה"
            explanation = "No completed run is available for this policy and game seed."
            scoring = ""
            key = (session.building.name,method,session.rules)
            game = session.completed_games.get(key)
            policy = (session.game_profile.get(method) if method == session.method else
                      session.checkpoints.get(key, SAVED["buildings"][session.building.name].get(method)))
            if game and game[0] == session.seed and game[1] is policy:
                run = game[2]
                color, mark, label = TEST_VERDICTS[run["outcome"] == "success"]
                description = f"משחק אמיתי · {label}"
                explanation = explain_run(session.building,run)
                scoring = score_explanation(method,run["outcome"],scores[method],stats,"games")
            elif method in latest:
                recent = latest[method]
                explanation += " Latest scored game: " + explain_run(session.building,recent)
                scoring = score_explanation(method,recent["outcome"],scores[method],stats,"games")
        button = model_details(method, "game", explanation, scoring, color, mark)
        label = MODEL_LABELS[method]
        rows.append(f'<tr><th scope="row" title="{description}" aria-label="{label}, {description}">{button}</th>'
                    f'<td>{training_text}</td><td>{steps}</td><td>{seconds}</td><td>{first_time}</td><td>{weighted}</td></tr>')
    available = [scores[m] for m in RL_NAMES if scores[m] is not None]
    overall = f"{sum(available)/len(available):.1f}" if available else "—"
    simulated = session.cursor*REPLAY_INTERVAL + (session.walk_credit_ns/1e9 if session.next_action is not None else 0.)
    result = LABELS[session.attempt.result] if session.attempt.started is not None else "מוכן להתחלה"
    newer = session.tested_batches.get((session.building.name,session.rules))
    next_game_note = ('<p>אימון חדש הסתיים. תוצאותיו יופיעו כשתתחילו משחק חדש.</p>'
                      if newer and newer != session.active_batch else "")
    return (f'<section class="clockbox readout" dir="rtl"><h3>המשחק הנוכחי · <bdi>{MODEL_LABELS[session.method]}</bdi></h3>'
            f'<div class="game-timer" role="timer" aria-label="שעון משחק">זמן משחק '
            f'<strong dir="ltr">{session.attempt.elapsed():.3f} s</strong> · זמן הליכה ' 
            f'<bdi>{simulated:.2f} s</bdi> · ×{session.walk_speed}</div>'
            '<div class="scoreline">'
            f'<span>צעדים <strong>{session.cursor:,}</strong></span></div><p>{result}</p>'
            f'{next_game_note}<div class="game-table-scroll"><table><caption>{test_caption} · שיאי המשחקים מכל הזרעים</caption>'
            '<thead><tr><th>שיטה</th><th>באימון החיזוקים שנטען</th><th>במשחק אמיתי</th><th>שניות במשחק השיא</th><th>שניות בהצלחה הראשונה</th><th>מדד חיזוקים במשחקים / 100</th></tr></thead>'
            f'<tbody>{"".join(rows)}</tbody><tfoot><tr><th colspan="5">ממוצע מודלי החיזוקים עם משחקים שהסתיימו ({len(available)}/{len(RL_NAMES)})</th><td>{overall}</td></tr></tfoot></table></div><small>משחק אחרון שנכשל מקבל 0. לאחר הצלחה, מדד החיזוקים משקלל 70% שיעור הצלחות ו־30% יעילות צעדים באותה מפה ובאותם כללים. לחצו על שם מודל להסבר באנגלית. מקף מציין שאין מדד.</small></section>')


def compare_playable_policies(session):
    policies = {}
    project = SAVED["buildings"][session.building.name]
    for method in NAMES:
        personal = session.checkpoints.get((session.building.name,method,session.rules))
        policies[method] = (project[method], "project", True) if personal is None else (personal, "session", False)
    if session.mode == "learn":
        policies[session.method] = (session.checkpoints[session.checkpoint_id], "current live training", False)
    return sequential_comparison(session.building, session.rules, session.seed, policies)


def finish_live_comparison(session):
    session.save_live_policy()
    summary = compare_playable_policies(session)
    session.learner.trace.event("COMPARISON", **summary)
    session.journal.flush()
    context = (session.building.name,session.rules)
    session.tested_batches.pop(context,None)
    session.comparison_seeds[context] = session.seed
    session.remember_final_test(summary,"live")
    session.comparison_summary = summary


def visible_settings(config_file, building_name, span, random_stairs, floor_bonus=False):
    if isinstance(config_file,auto_train.Settings):
        cfg = config_file
    else:
        data = orjson.loads(Path(config_file or auto_train.DEFAULT_CONFIG).read_bytes())
        cfg = auto_train.Settings.from_dict(data.get("config",data) if isinstance(data,dict) else data)
    return replace(cfg, building=building_name, stair_interval=5 if BUILDINGS[building_name] is CUBE else int(span),
                   random_stairs=bool(random_stairs and BUILDINGS[building_name].stage in (3,4)),
                   floor_bonus=bool(floor_bonus))


def batch_progress_bar(percent, message):
    return (f'<div dir="rtl" class="batch-progress"><div><strong>התקדמות האימון והמבחן</strong>'
            f'<bdi>{percent}%</bdi></div><progress aria-label="התקדמות האימון והמבחן" max="100" '
            f'value="{percent}"></progress><span role="status">{escape(message)}</span></div>')


def automatic_training(cfg):
    snapshot = (0, "מכין את המודלים לאימון")

    def on_status(done, total, message):
        nonlocal snapshot
        snapshot = (int(100 * done / total), message)

    try:
        if isinstance(cfg,str):
            raise ValueError(cfg)
        with ThreadPoolExecutor(max_workers=1) as worker:
            job = worker.submit(auto_train.train_all, cfg, on_status=on_status)
            last = None
            while not job.done():
                current = snapshot
                if current != last:
                    yield batch_progress_bar(*current), gr.skip()
                    last = current
                wait([job], timeout=.2)
            results = job.result()
        comparison_file = next(iter(results.values()))["comparison_file"]
        append_activity("AUTOMATIC_TRAINING_COMPLETED", building=getattr(cfg.building, "name", cfg.building),
                        seed=cfg.seed, result_count=len(results))
    except Exception as exc:
        append_activity("AUTOMATIC_TRAINING_FAILED", error_type=type(exc).__name__)
        yield batch_progress_bar(min(snapshot[0], 99), f"האימון נעצר · {exc}"), gr.skip()
        raise gr.Error(str(exc)) from exc
    yield batch_progress_bar(*snapshot), {"id":Path(comparison_file).stem, "comparison_file":comparison_file,
                                          "seed":cfg.seed, "method":cfg.method}


def automatic_outputs(batch):
    comparison_file=batch["comparison_file"]
    summary=orjson.loads(Path(comparison_file).read_bytes())
    cfg=auto_train.Settings.from_dict(summary["config"])
    results=summary["training"]
    runs=summary["runs"]
    paths=[r.get("download_path",r.get("path")) for r in results.values()]
    logs=[r["journal"] for r in results.values() if r.get("journal")]
    headers = ("מודל", "צעדי אימון", "צעדים חדשים", "שניות אימון בהרצה", "צעדים/שנייה",
               "מינימום צעדים להצלחה", "שניות באפיזודה המוצלחת הראשונה", "מדד חיזוקים / 100",
               "סיבת סיום האימון", "בדיקת משחק")
    table = []
    for row in summary["results"]:
        method = row["method"]
        color, _, _ = TEST_VERDICTS[row["passed"]]
        button = model_details(method, "training", row["explanation"], row["score_explanation"], color)
        r = results.get(row["label"])
        if r and "error" not in r:
            first = r["first_success_seconds"]
            values = [f"{r['steps']:,}", f"{r['new_steps']:,}", f"{r['elapsed']:.3f}", f"{r['steps_per_second']:,.0f}",
                      r["minimum_success_steps"] or "—", "—" if first is None else f"{first:.4f}"]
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
    message = (f'<section dir="rtl" class="readout"><h3>{escape(cfg.building)} · תוצאות האימון</h3>'
               f'<p>עד {cfg.total_steps:,} צעדים לכל מודל חיזוקים. לחצו על שם המודל להסבר באנגלית על תוצאת מבחן הסיום.</p>'
               '<div style="overflow-x:auto"><table><thead><tr>' + "".join(f"<th>{h}</th>" for h in headers)
               + "</tr></thead><tbody>" + "".join(table) + "</tbody><tfoot><tr>"
               + f'<th colspan="7">ממוצע מודלי החיזוקים שנבחנו</th><td>{mean_text}</td><td colspan="2"></td></tr></tfoot></table></div>'
               + '<small>מבחן שנכשל מקבל 0. לאחר הצלחה המדד משקלל 70% שיעור הצלחות באימון ו־30% יעילות צעדים. הגרף מציג מרחק לגג לאורך מבחן הסיום.</small></section>')
    return (message, *paths, logs, comparison_file, gr.update(value=comparison_plot(runs),visible=True), result_table(summary, "auto"))


def create_app():
    init=Session.new(INITIAL_METHOD,0,"learn")
    append_activity("APPLICATION_STARTED")
    with gr.Blocks(title="sonexaII · הבניין המשתנה",analytics_enabled=False) as app:
        gr.Navbar(main_page_name="סימולטור")
        session=gr.State(init,delete_callback=lambda s: s.close())
        completed_batch=gr.State(None)
        requested_config=gr.State(None)
        timer=gr.Timer(LIVE_REFRESH,active=False)
        picker=gr.Radio([(f"{w.stage} · {w.name}" + (" · קוביית האלים" if w is CUBE else ""),w.name) for w in BUILDINGS.values()],
                        value=DEFAULT.name,label="בחירת מפה",elem_id="map-picker",interactive=True)
        header=gr.HTML(stage_header(init.building, init.rules))
        with gr.Row():
            with gr.Column(scale=7,min_width=305):
                with gr.Group(elem_classes=["game-board"]):
                    scene=gr.Plot(draw_scene(init.frames,0,building=init.building,visual_seed=init.visual_seed),format="png",show_label=False,elem_id="scene")
                    cube_scene=gr.HTML(visible="hidden",elem_id="cube-scene",js_on_load=(ROOT/"ui"/"cube_view.js").read_text())
                    legend=gr.HTML(game_legend(init.building))
                directions=gr.HTML(direction_table(init))
                readout=gr.HTML(status(init),elem_id="clockread")
                with gr.Group(visible=False, elem_id="game-behavior") as behavior_panel:
                    gr.HTML('<section class="behavior-intro" dir="rtl"><h3>בחירות הסוכן לאורך המשחק</h3>'
                            '<p>כל קו מציג את אחוז הבחירות בפעולה ב־20 הצעדים האחרונים. '
                            'בתחילת המשחק נספרים הצעדים שבוצעו עד כה. בחרו פעולה במקרא כדי לבודד אותה.</p>'
                            '<ul class="behavior-events" aria-label="סימוני אירועים">'
                            '<li><b style="color:#3769a2">▲</b> עלייה בקומה</li><li><b style="color:#3769a2">▼</b> ירידה בקומה</li>'
                            '<li><b style="color:#a73556">×</b> נפילה</li><li><b style="color:#14764c">◆</b> הגעה לגג</li>'
                            '<li><b style="color:#5c6675">■</b> מכסת צעדים</li></ul></section>')
                    behavior=gr.Plot(show_label=False, container=False, elem_id="behavior-lines", buttons=[])
                    focus=gr.Radio([("כל הפעולות","all"), *((label,str(a)) for a,label in DIRECTIONS)],
                                   value="all", label="מקרא הפעולות", elem_id="behavior-filter", rtl=True)
                    download_chart=gr.Button("הורדת הגרף המלא · PNG",visible=False)
            with gr.Column(scale=4,min_width=270,elem_id="controlbar"):
                method=gr.Dropdown(MODELS, value=INITIAL_METHOD, label="שיטת ניווט", filterable=False,
                                   interactive=True, elem_id="model-picker")
                mode=gr.Radio(PLAY_MODES,value="learn",label="מצב הסוכן",rtl=True)
                interval=gr.Slider(MIN_SPAN,MAX_SPAN,value=5,step=1,label="צעדים בין פתיחת המדרגות לסגירתן")
                random_clock=gr.Checkbox(value=False,visible=False,label="משך אקראי בכל החלפה · 4 עד 8 צעדים")
                floor_bonus=gr.Checkbox(value=False,label=f"פרס קטן על עלייה בקומה · {FLOOR_BONUS:+g} לכל קומה",
                                        info=f"ירידה או נפילה מורידות {FLOOR_BONUS:g}, כך שאין רווח מעלייה וירידה חוזרות. משפיע על התגמול באימון.",
                                        elem_id="floor-bonus")
                with gr.Group() as training_controls:
                    budget=gr.Slider(MIN_BUDGET,MAX_BUDGET,value=20_000,step=1,precision=0,
                                     label="מספר צעדים לאימון",
                                     info=f"קצב יעד של {STEPS_PER_SECOND:,} צעדים בשנייה. אפשר לבחור עד {MAX_BUDGET:,} צעדים בכל מפה.")
                    budget_text=gr.Markdown("נבחרו **20,000** צעדים",rtl=True)
                with gr.Group(visible=False) as walking_controls:
                    speed_label=gr.Markdown("**מהירות הליכה** · ×1",rtl=True)
                    with gr.Row(elem_id="walking-speeds"):
                        speed_buttons=[gr.Button(f"×{speed}",min_width=50,size="sm") for speed in WALK_SPEEDS]
                    gr.Markdown("לחיצה נוספת על המהירות שנבחרה מחזירה למהירות רגילה.",rtl=True)
                with gr.Row():
                    play=gr.Button("התחלת אימון מהיר",variant="primary",min_width=85)
                    forward=gr.Button("צעד קדימה",min_width=85)
                reset=gr.Button("התחלה מחדש",min_width=95)
                game_stats=gr.HTML(visible=False,elem_id="rl-game-results")
                previous=gr.Button("צעד אחורה",visible=False)
                position=gr.Slider(0,1,value=0,step=1,label="צעד בשחזור",visible=False)
                with gr.Accordion("זווית תצוגה ומפת ביקורים",open=False):
                    azimuth=gr.Slider(-180,180,-58,step=2,label="סיבוב אופקי")
                    elevation=gr.Slider(5,80,20,step=1,label="גובה המצלמה")
                    heat=gr.Checkbox(value=True,label="צביעת התאים לפי מספר הביקורים במסלול")
        with gr.Accordion("אימון אוטומטי מקובץ JSON",open=False):
            gr.Markdown("האימון משתמש במפה ובמדרגות שמוצגות למעלה. העלאת קובץ הגדרות בוחרת את המפה ואת המדרגות מתוכו. כל אחד מתשעת מודלי החיזוקים מקבל את יעד הצעדים שבקובץ. הרשת לומדת את הצעד הבא מדוגמאות. בסיום, כל 11 המודלים נבחנים בזה אחר זה באותה מפה ובאותו זרע במהירות ×1000.",rtl=True)
            auto_config=gr.File(label="הגדרות לאימון או מודל למשחק · ריק לשימוש ב־auto_train.json",file_types=[".json"],type="filepath")
            with gr.Row():
                auto_start=gr.Button("התחלת אימון אוטומטי")
                auto_play=gr.Button("טעינת האימון השמור למשחק")
            auto_toolbar=gr.HTML(batch_progress_bar(0,"ממתין להתחלת אימון"),elem_id="all-models-progress")
            with gr.Group(visible=False) as auto_group:
                auto_results=gr.HTML(elem_id="final-auto-results")
                auto_message=gr.HTML(elem_id="auto-training-summary")
                with gr.Row():
                    auto_files=[gr.File(label=f"{algorithm} · JSON",interactive=False) for algorithm in auto_train.MODELS]
                auto_logs=gr.File(label="יומני אימון מצטברים לפי מודל · TSV.GZ",file_count="multiple",interactive=False)
                batch_report=gr.File(label="נתוני ההשוואה · JSON",interactive=False)
                auto_chart=gr.Plot(visible=False,format="png",label="השוואה אחרי אימון אוטומטי · מרחק וצעדים לפי זמן בדיקת המשחק")
        live_results=gr.HTML(visible=False)
        live_chart=gr.Plot(visible=False,format="png",label="אחרי האימון · השוואת המדיניות הנוכחית למדינויות השמורות, באותו זרע")
        live_log=gr.File(visible=False,interactive=False,label="יומן האימון החי · TSV.GZ")
        learning=gr.HTML(diagnostics(INITIAL_METHOD,None,0),elem_id="learning-data")
        chart=gr.Plot(visible=False,format="png",label="48 הצעדים האמיתיים האחרונים · ערך והסתברות הפעולה שנבחרה בכל מצב",elem_id="history")
        with gr.Accordion("סימוני הקורס במעבר הנוכחי",open=True):
            symbols=gr.HTML(course_readout(init,SAVED["buildings"][init.building.name]))
        math_text=gr.Markdown(equations(INITIAL_METHOD),rtl=True,elem_id="equations",
                              latex_delimiters=[{"left":"$$","right":"$$","display":True}])
        with gr.Accordion("קבצים ונתונים להורדה",open=True):
            with gr.Row():
                for label, filename in (
                    ("הורדת סיכום הניסוי המקורי · TXT", REPORT),
                    ("תוצאות 11 המודלים בארבע המפות · TSV", "post_training_results.tsv"),
                    ("רשומות האימון המלאות · ZIP של קובצי TXT", ARCHIVE),
                ):
                    report_path = RESULTS_DIR / filename
                    if report_path.is_file():
                        gr.DownloadButton(label, value=str(report_path))
            export = gr.Button("הפקת סיכום להרצה הנוכחית")
            run_file = gr.File(label="הסיכום שהופק בלחיצה האחרונה · TXT",interactive=False)
        with gr.Accordion("יומן פעילות האפליקציה",open=False):
            gr.Markdown("הפעולות נשמרות מקומית עם תאריך ושעה, מצטברות בין הפעלות, ומוצגות כאן. ניקוי היומן מתחיל קובץ חדש.",rtl=True)
            activity_view=gr.Textbox(value=read_activity,lines=12,interactive=False,
                                     label="פעולות אחרונות · שעון מקומי")
            with gr.Row():
                activity_refresh=gr.Button("רענון היומן")
                activity_clear=gr.Button("ניקוי יסודי של היומן")
        activity_timer=gr.Timer(2,active=True)
        budget.input(fn=None,inputs=budget,outputs=budget_text,
                     js="n => 'נבחרו **' + Number(n).toLocaleString('en-US') + '** צעדים'",queue=False)
        budget.release(lambda s, n: append_activity("TRAINING_BUDGET_SELECTED", steps=int(n),
                                                     building=s.building.name, method=s.method),
                       [session,budget],outputs=[],api_name=False,show_progress="hidden")
        # floor_bonus is the last regular input: controls that append their own value still pass it as event_value.
        inputs=[session,budget,azimuth,elevation,heat,interval,random_clock,picker,completed_batch,focus,floor_bonus]
        batch_outputs=[auto_message,*auto_files,auto_logs,batch_report,auto_chart,auto_results]
        outputs=[session,scene,cube_scene,readout,play,timer,position,previous,training_controls,mode,
                 learning,chart,math_text,symbols,directions,budget,budget_text,interval,random_clock,floor_bonus,header,
                 walking_controls,speed_label,*speed_buttons,picker,method,game_stats,live_chart,live_log,legend,
                 behavior_panel,behavior,download_chart,live_results,auto_group,*batch_outputs]

        def handler(event, multiplier=None):
            def update(s,selected_budget,az,el,show_heat,span,randomize,building_name,batch=None,focus_action="all",bonus=None,event_value=None):
                bonus = s.rules.floor_bonus if bonus is None else bool(bonus)
                if s.cube_motion_token and event in ("timer","next","seek","back","speed","view","focus"):
                    return tuple(gr.skip() for _ in outputs)
                if event=="timer" and not s.playing:
                    return tuple(gr.skip() for _ in outputs)
                if event not in ("timer", "batch_ready"):
                    append_activity(event.upper(), building=building_name,
                                    method=event_value if event == "method" else s.method,
                                    mode=event_value if event == "mode" else s.mode, seed=s.seed,
                                    steps=int(selected_budget), stair_interval=int(span),
                                    random_stairs=bool(randomize), floor_bonus=bonus,
                                    walk_speed=multiplier if event == "speed" else None)
                name=event_value if event=="method" and event_value in NAMES else s.method
                selected_mode=event_value if event=="mode" else s.mode
                effective="game" if selected_mode=="learn" and name not in RL_NAMES else selected_mode
                world=BUILDINGS[building_name] if event=="building" else s.building
                rules=Rules(5 if world is CUBE else int(span),bool(randomize and world.stage in (3,4)),
                            floor_bonus=bonus) if event in ("rules","building") else s.rules
                from_report = False
                if event=="config" and event_value:
                    try:
                        data = orjson.loads(Path(event_value).read_bytes())
                        cfg = auto_train.Settings.from_dict(data.get("config",data))
                    except (ValueError,OSError,AttributeError) as exc:
                        raise gr.Error(str(exc)) from exc
                    world,rules = cfg.world,cfg.rules
                if event=="load_auto":
                    try:
                        data = orjson.loads(Path(event_value).read_bytes()) if event_value else None
                        model_file = isinstance(data,dict) and "format" in data
                        template = auto_train.Settings.from_dict(data.get("config",data)) if isinstance(data,dict) else None
                        cfg = visible_settings(template,world.name,rules.span,rules.random_clock,rules.floor_bonus)
                        candidate = s.tested_batches.get((cfg.building,cfg.rules))
                        from_report = bool(not model_file and candidate and (not event_value or candidate["seed"]==cfg.seed))
                        if from_report:
                            name = candidate["method"]
                        else:
                            source = data if model_file else cfg
                            family = {cfg.method:(cfg, saved["policy"], saved["steps"], auto_train.minimum_success_steps(saved))
                                      for cfg,saved in auto_train.load_game_models(source)}
                            cfg = next(iter(family.values()))[0]
                            name,world,rules = cfg.method,cfg.world,cfg.rules
                    except (ValueError,OSError) as exc:
                        raise gr.Error(str(exc)) from exc
                    effective = "game"
                if event=="batch_ready" and batch:
                    with s.run.lock if s.run else nullcontext():
                        s.use_completed_batch(batch)
                        if s.showing_batch(batch) and s.comparison_summary:
                            s.comparison_summary={}
                            s.comparison_ready=True
                new_run=rules!=s.rules or event in ("reset","load_auto") or world is not s.building or (name,effective)!=(s.method,s.mode)
                count=max(MIN_BUDGET,min(int(selected_budget),MAX_BUDGET))
                was_playing=s.playing
                was_finished=s.mode=="game" and s.attempt.finished is not None
                old_cursor=s.cursor
                if new_run:
                    s=s.switch(name,effective,world,rules)
                    if event=="load_auto":
                        if from_report:
                            s.use_completed_batch(candidate)
                        else:
                            s.tested_batches.pop((world.name,rules),None)
                            for cfg, policy, steps, best in family.values():
                                s.register_policy(cfg, policy, steps, best)
                            network_path = auto_train.neural_checkpoint(cfg)
                            if network_path.is_file():
                                network = NeuralPolicy.from_record(orjson.loads(network_path.read_bytes()))
                                s.checkpoints[(cfg.building, "Neural", cfg.rules)] = network
                            s.start_frozen_policy()
                            s.remember_final_test(compare_playable_policies(s),"loaded")
                            s.pin_final_test()
                elif event=="play" and not (s.mode=="learn" and s.converged):
                    if s.playing:
                        s.stop()
                    elif s.mode=="learn":
                        s.comparison_ready=False
                        s.comparison_summary={}
                        s.run=TrainingRun(count)
                        def finish(run):
                            if s.journal:
                                reason = "error" if run.error else "converged" if s.converged else "budget" if run.completed==run.budget else "paused"
                                s.learner.trace.event("RUN_END",reason=reason,completed=run.completed,
                                    elapsed=run.elapsed,budget=run.budget,error=run.error)
                                if reason in ("converged", "budget"):
                                    finish_live_comparison(s)
                                s.journal.commit()
                        s.run.start(s.train_step,finish)
                        s.playing=True
                    elif s.mode=="game":
                        if s.attempt.finished is not None:
                            s=s.switch(name,"game",world,rules)
                        s.start_walking()
                    else:
                        if s.cursor==len(s.frames)-1:
                            if s.active_batch != s.tested_batches.get((world.name,rules)):
                                s=s.switch(name,"replay",world,rules)
                            else:
                                s.cursor=0
                        s.start_walking()
                elif event=="speed":
                    s.toggle_walk_speed(multiplier)
                elif event=="next":
                    s.stop()
                    # Pausing a fast walk can land on a transformation that must be shown first.
                    if not (world is CUBE and s.cursor != old_cursor and frame_motion(s.frames[s.cursor])):
                        s.advance()
                elif event=="timer" and s.mode!="learn":
                    s.advance_walking()
                elif event in ("back","seek") and s.mode=="replay":
                    s.stop()
                    target=s.cursor-1 if event=="back" else int(event_value)
                    s.cursor=max(0,min(target,len(s.frames)-1))
                fitting=s.mode=="learn"
                if fitting and s.run and not s.run.active:
                    s.playing=False
                view,progress=s.snapshot()
                game_finished=view.mode=="game" and view.attempt.finished is not None
                toggle=new_run or was_playing!=s.playing
                speed_changed=event=="speed" or new_run
                refresh=LIVE_REFRESH if fitting else .10
                scene_update = cube_update = gr.skip()
                if world is CUBE:
                    if new_run:
                        scene_update = gr.update(visible=False)
                    changed = view.cursor != old_cursor
                    motion = frame_motion(view.frames[view.cursor])
                    if changed and not fitting and event in ("next","timer","play","speed") and motion:
                        s.cube_motion_token = secrets.token_hex(12)
                    if new_run or changed or fitting or event=="view":
                        cube_update = gr.update(value=cube_board(view,s.cube_motion_token,az,el,show_heat),visible=True)
                else:
                    if new_run:
                        cube_update = gr.update(visible="hidden",value="")
                    if event!="timer" or fitting or view.cursor!=old_cursor:
                        drawing = draw_scene(view.frames,view.cursor,az,el,show_heat,building=world,
                                             visual_seed=view.visual_seed,frame_id=view.learner.ticks if fitting else view.cursor)
                        scene_update = gr.update(value=drawing,visible=True) if new_run else drawing
                if fitting:
                    last=view.updates[-1] if view.updates else None
                    info=diagnostics(name,last,view.episode_reward)
                elif s.mode=="game":
                    if s.active_auto_steps is not None:
                        label=f"הסוכן משחק לפי האימון האוטומטי השמור · {s.active_auto_steps:,} צעדים."
                    elif not s.project_policy:
                        label="הסוכן משחק לפי המדיניות שלמד באימון הנוכחי."
                    else:
                        label="הסוכן משחק לפי המודל המאומן השמור בפרויקט."
                    info=f'<p dir="rtl">{label}</p>'
                else:
                    label=("הסוכן עוקב אחר מדיניות קפואה. הפעילו אימון בזמן אמת כדי לראות עדכוני Q ומדיניות."
                           if name in RL_NAMES else "המסלול מחושב באמצעות השיטה הנבחרת וכללי השעון שנבחרו.")
                    info=f'<p dir="rtl">{label}</p>'
                show_chart=fitting and bool(view.updates)
                chart_update=(gr.Plot(value=history_plot(view.updates),visible=True) if show_chart
                              else gr.update(visible=False))
                play_label="התחלת אימון מהיר" if fitting else "הפעלה"
                if s.mode=="game":
                    play_label="משחק נוסף" if s.attempt.finished is not None else ("המשך משחק" if s.cursor else "התחלת משחק")
                replaced_live = event=="batch_ready" and s.showing_batch(batch) and not s.comparison_summary
                comparison = gr.update(visible=False) if new_run or replaced_live or (fitting and s.playing and toggle) else gr.skip()
                log_update = gr.update(visible=False) if new_run else gr.skip()
                if fitting and not s.comparison_ready and not s.playing and s.journal and not (s.run and s.run.error) and (s.converged or (s.run and s.run.completed>=s.run.budget)):
                    if not s.comparison_summary:
                        finish_live_comparison(s)
                    comparison=gr.update(value=comparison_plot(s.comparison_summary["runs"]),visible=True)
                    log_update=gr.update(value=str(s.journal.path),visible=True)
                    s.comparison_ready=True
                elif fitting and not s.playing and (was_playing or event=="next") and s.journal:
                    log_update=gr.update(value=str(s.journal.path),visible=True)
                current = s.current_batch()
                current_id = current["id"] if current else None
                panel = gr.skip()
                batch_values = [gr.skip()] * len(batch_outputs)
                if current_id != s.displayed_batch_id:
                    if current:
                        batch_values = automatic_outputs(current)
                    panel = gr.update(visible=bool(current))
                    s.displayed_batch_id = current_id
                final_table = gr.skip()
                if fitting and s.comparison_ready and s.comparison_summary:
                    final_table = gr.update(value=result_table(s.comparison_summary),visible=True)
                elif s.mode=="game" and s.active_final_test and s.active_final_test["scope"] in ("live","loaded"):
                    if new_run or event in ("play","batch_ready"):
                        final_table = gr.update(value=result_table(s.active_final_test,s.active_final_test["scope"]),visible=True)
                elif new_run or replaced_live or (fitting and toggle) or event in ("play","batch_ready"):
                    final_table = gr.update(visible=False)
                return (s,scene_update,cube_update,status(view,progress),"עצירה" if s.playing else play_label,
                        gr.Timer(refresh,active=s.playing) if toggle or (speed_changed and s.playing) else gr.skip(),
                        (gr.update(maximum=max(1,len(view.frames)-1),value=view.cursor,visible=True)
                         if s.mode=="replay" else gr.update(value=0,visible=False) if new_run else gr.skip()),
                        gr.update(visible=s.mode=="replay",interactive=view.cursor>0),
                        gr.update(visible=fitting) if new_run else gr.skip(),
                        gr.update(value=s.mode,choices=PLAY_MODES if name in RL_NAMES else PLAY_MODES[1:]) if new_run else gr.skip(),
                        info,chart_update,
                        gr.update(value=equations(name) if name in RL_NAMES else "",visible=name in RL_NAMES) if new_run else gr.skip(),
                        course_readout(view,SAVED["buildings"][world.name]),direction_table(view),
                        gr.update(value=count,interactive=not s.playing) if toggle else gr.skip(),
                        gr.update(value=f"נבחרו **{count:,}** צעדים") if toggle else gr.skip(),
                        gr.update(value=rules.span,visible=world is not CUBE,interactive=not rules.random_clock) if new_run else gr.skip(),
                        gr.update(value=rules.random_clock,visible=world.stage in (3,4)) if new_run else gr.skip(),
                        gr.update(value=rules.floor_bonus) if new_run else gr.skip(),
                        stage_header(world, rules) if new_run else gr.skip(),
                        gr.update(visible=not fitting) if new_run else gr.skip(),
                        f"**מהירות הליכה** · ×{s.walk_speed}" if speed_changed else gr.skip(),
                        *(gr.update(variant="primary" if speed==s.walk_speed else "secondary") if speed_changed
                          else gr.skip() for speed in WALK_SPEEDS),
                        gr.update(value=world.name) if event in ("load_auto","config") else gr.skip(),
                        gr.update(value=name) if new_run or event=="method" else gr.skip(),
                        gr.update(value=rl_game_panel(view),visible=True) if s.mode=="game"
                        else gr.update(visible=False) if new_run else gr.skip(),comparison,log_update,
                        game_legend(world) if new_run else gr.skip(),
                        gr.update(visible=s.mode=="game") if new_run else gr.skip(),
                        behavior_plot(view,focus_action) if s.mode=="game" and (new_run or view.cursor!=old_cursor) else gr.skip(),
                        gr.update(visible=game_finished) if game_finished!=was_finished else gr.skip(),
                        final_table,panel,*batch_values)
            return update

        def cube_animation_done(s,event: gr.EventData):
            if s.cube_motion_token and getattr(event,"token",None) == s.cube_motion_token:
                s.cube_motion_token = None
                s.walk_last_ns = monotonic_ns()
                s.walk_credit_ns = 0

        cube_scene.click(cube_animation_done,session,outputs=[],api_name=False,show_progress="hidden",
                         concurrency_id="render",concurrency_limit=1)
        events=[(play.click,"play"),(forward.click,"next"),
                (timer.tick,"timer"),(previous.click,"back"),(reset.click,"reset"),
                (azimuth.release,"view"),(elevation.release,"view"),(heat.input,"view"),(interval.input,"rules"),(random_clock.input,"rules"),(floor_bonus.input,"rules"),(picker.input,"building")]
        for trigger,name in events:
            trigger(handler(name),inputs,outputs,api_name=False,show_progress="hidden",
                    concurrency_id="render",concurrency_limit=1)
        # Other controls follow the session even while the browser is replacing the available modes.
        for control,event in ((method,"method"),(mode,"mode")):
            control.input(handler(event),inputs+[control],outputs,api_name=False,show_progress="hidden",
                          concurrency_id="render",concurrency_limit=1)
        def set_behavior_focus(s, action):
            append_activity("BEHAVIOR_FILTER_SELECTED", building=s.building.name,
                            method=s.method, mode=s.mode, action=action)
            return behavior_plot(s, action) if s.mode=="game" else gr.skip()

        focus.input(set_behavior_focus,
                    [session,focus],behavior,api_name=False,show_progress="hidden",concurrency_id="render",concurrency_limit=1)
        download_chart.click(fn=None,inputs=behavior,outputs=[],queue=False,
                             js=(ROOT/"ui"/"download_game_chart.js").read_text(encoding="utf-8"))
        # Only seek submits the cursor. A queued seek can refer to an earlier, longer route.
        def seek_position(s, requested, selected_budget, az, el, show_heat):
            if s.mode!="replay":
                return tuple(gr.skip() for _ in outputs)
            return handler("seek")(s,selected_budget,az,el,show_heat,
                                   s.rules.span,s.rules.random_clock,s.building.name,event_value=requested)

        position.input(seek_position,[session,position,budget,azimuth,elevation,heat],outputs,preprocess=False,api_name=False,
                       show_progress="hidden",concurrency_id="render",concurrency_limit=1)
        def prepare_auto(config_file, name, span, randomize, bonus):
            append_activity("AUTOMATIC_TRAINING_REQUESTED", building=name,
                            stair_interval=int(span), random_stairs=bool(randomize),
                            floor_bonus=bool(bonus), config_selected=bool(config_file))
            try:
                cfg = visible_settings(config_file,name,span,randomize,bonus)
            except (ValueError,OSError) as exc:
                cfg = str(exc)
            return cfg,gr.update(interactive=False),batch_progress_bar(0,"מכין את המודלים לאימון")

        started = auto_start.click(prepare_auto,[auto_config,picker,interval,random_clock,floor_bonus],
                                   [requested_config,auto_start,auto_toolbar],
                                   concurrency_id="render",concurrency_limit=1,api_name=False)
        finished = started.success(automatic_training,[requested_config],
                                   [auto_toolbar,completed_batch],
                                   show_progress="hidden",api_name=False)
        synced = finished.success(handler("batch_ready"), inputs, outputs, api_name=False, show_progress="hidden",
                                  concurrency_id="render",concurrency_limit=1)
        for event in (finished.failure,synced.then):
            event(lambda:gr.update(interactive=True),outputs=auto_start,api_name=False)
        auto_config.upload(handler("config"),inputs+[auto_config],outputs,api_name=False,
                           concurrency_id="render",concurrency_limit=1)
        auto_play.click(handler("load_auto"),inputs+[auto_config],outputs,api_name=False,
                        show_progress="hidden",concurrency_id="render",concurrency_limit=1)
        for speed,button in zip(WALK_SPEEDS,speed_buttons):
            button.click(handler("speed",speed),inputs,outputs,api_name=False,show_progress="hidden",
                         concurrency_id="render",concurrency_limit=1)

        def app_loaded(s):
            append_activity("SESSION_OPENED", building=s.building.name, method=s.method,
                            mode=s.mode, seed=s.seed)
            return status(s)

        app.load(app_loaded,inputs=session,outputs=readout,api_name=False,show_progress="hidden")
        activity_timer.tick(read_activity,outputs=activity_view,api_name=False,show_progress="hidden")
        activity_refresh.click(read_activity,outputs=activity_view,api_name=False,show_progress="hidden")
        activity_clear.click(clear_activity,outputs=activity_view,api_name=False,show_progress="hidden")
        export.click(export_session,[session],run_file,api_name=False,concurrency_id="render",concurrency_limit=1)
    with app.route("ניסויים","experiments") as page:
        gr.Navbar(main_page_name="סימולטור")
        experiment_page.build_page(page)
    return app


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port",type=int,default=None)
    parser.add_argument("--open-browser",action="store_true")
    args=parser.parse_args()
    create_app().launch(server_name="127.0.0.1",server_port=args.port,share=False,
                        inbrowser=args.open_browser,css=CSS+experiment_page.PAGE_CSS,
                        theme=gr.themes.Soft(primary_hue="teal",neutral_hue="slate"),
                        footer_links=[],show_error=True)
