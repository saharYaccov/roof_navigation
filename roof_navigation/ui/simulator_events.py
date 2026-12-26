"""What happens when a control of the simulator is used, and which parts of the page change as a result.

Every event goes through respond(): find the settings the user asked for, apply the event to the session, and
collect the changes of the page by component name. A component that is not mentioned stays as it is.
"""

from __future__ import annotations

import secrets
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import gradio as gr
import orjson

from agents.model_catalog import NAMES, RL_NAMES
from agents.neural_policy import NeuralPolicy
from environment.building import BUILDINGS, CUBE, Building, Rules
from environment.cube_rules import frame_motion
from training import auto_train
from training.training_run import MAX_BUDGET, MIN_BUDGET, TrainingRun
from ui.activity_log import append_activity
from ui.automatic_training import (
    automatic_outputs,
    compare_playable_policies,
    finish_live_comparison,
    visible_settings,
)
from ui.cube_view import cube_board
from ui.game_behavior import behavior_plot
from ui.learning_view import (
    comparison_plot,
    diagnostics,
    direction_table,
    equations,
    history_plot,
)
from ui.map_legend import game_legend
from ui.notation import course_readout
from ui.render_3d import draw_scene
from ui.result_panels import result_table, rl_game_panel, stage_header, status
from ui.session import SAVED, WALK_SPEEDS, Session

PLAY_MODES = [("אימון בזמן אמת", "learn"), ("משחק אמיתי", "game"), ("שחזור מסלול", "replay")]
LIVE_REFRESH = 0.24
WALK_REFRESH = 0.10
# Events that wait while the cube animation is on screen.
PAUSED_BY_ANIMATION = ("timer", "next", "seek", "back", "speed", "view", "focus")

BATCH_OUTPUTS = (
    "auto_message",
    *(f"auto_file_{i}" for i in range(len(auto_train.MODELS))),
    "auto_logs",
    "batch_report",
    "auto_chart",
    "auto_results",
)
# The components an event can change, by their names in simulator_page.py.
OUTPUTS = (
    "session",
    "scene",
    "cube_scene",
    "readout",
    "play",
    "timer",
    "position",
    "previous",
    "training_controls",
    "mode",
    "learning",
    "chart",
    "math_text",
    "symbols",
    "directions",
    "budget",
    "budget_text",
    "interval",
    "random_clock",
    "floor_bonus",
    "header",
    "walking_controls",
    "speed_label",
    *(f"speed_{speed}" for speed in WALK_SPEEDS),
    "picker",
    "method",
    "game_stats",
    "live_chart",
    "live_log",
    "legend",
    "behavior_panel",
    "behavior",
    "download_chart",
    "live_results",
    "auto_group",
    *BATCH_OUTPUTS,
)


@dataclass(frozen=True)
class Request:
    """One event, with the values of the controls at that moment."""

    event: str
    value: object  # the new value of the control that raised the event, when it has one
    multiplier: int | None  # walking speed of the pressed speed button
    budget: int
    azimuth: float
    elevation: float
    show_heat: bool
    span: int
    random_stairs: bool
    building_name: str
    batch: dict | None
    focus: str
    floor_bonus: bool

    @property
    def steps(self):
        return max(MIN_BUDGET, min(int(self.budget), MAX_BUDGET))


@dataclass
class Target:
    """The settings the session should have after the event."""

    method: str
    mode: str
    world: Building
    rules: Rules
    batch: dict | None = None  # play the models of this finished automatic training
    models: dict | None = None  # or these saved models: method -> (settings, policy, steps, best)


@dataclass(frozen=True)
class Before:
    """What the page showed before the event."""

    new_run: bool
    playing: bool
    finished: bool
    cursor: int


def make_handler(event, multiplier=None):
    """The Gradio callback of one event. The arguments follow the `inputs` list of the page."""

    def update(
        session,
        budget,
        azimuth,
        elevation,
        show_heat,
        span,
        random_stairs,
        building_name,
        batch=None,
        focus="all",
        floor_bonus=None,
        event_value=None,
    ):
        bonus = session.rules.floor_bonus if floor_bonus is None else bool(floor_bonus)
        return respond(
            session,
            Request(
                event,
                event_value,
                multiplier,
                budget,
                azimuth,
                elevation,
                show_heat,
                span,
                random_stairs,
                building_name,
                batch,
                focus,
                bonus,
            ),
        )

    return update


def nothing_changed():
    return tuple(gr.skip() for _ in OUTPUTS)


def respond(session, request):
    event = request.event
    if session.cube_motion_token and event in PAUSED_BY_ANIMATION:
        return nothing_changed()
    if event == "timer" and not session.playing:
        return nothing_changed()
    if event not in ("timer", "batch_ready"):
        log_request(session, request)

    target = requested_settings(session, request)
    if event == "batch_ready" and request.batch:
        take_finished_batch(session, request.batch)
    changed = (
        target.rules != session.rules
        or target.world is not session.building
        or (target.method, target.mode) != (session.method, session.mode)
    )
    before = Before(
        new_run=changed or event in ("reset", "load_auto"),
        playing=session.playing,
        finished=session.mode == "game" and session.attempt.finished is not None,
        cursor=session.cursor,
    )
    session = apply_event(session, request, target, before)
    if session.mode == "learn" and session.run and not session.run.active:
        session.playing = False
    changes = page_changes(session, request, target, before)
    return tuple(changes.get(name, gr.skip()) for name in OUTPUTS)


def log_request(session, request):
    event = request.event
    append_activity(
        event.upper(),
        building=request.building_name,
        method=request.value if event == "method" else session.method,
        mode=request.value if event == "mode" else session.mode,
        seed=session.seed,
        steps=int(request.budget),
        stair_interval=int(request.span),
        random_stairs=bool(request.random_stairs),
        floor_bonus=request.floor_bonus,
        walk_speed=request.multiplier if event == "speed" else None,
    )


# ---------------------------------------------------------------- the requested settings
def requested_settings(session, request):
    event = request.event
    method = request.value if event == "method" and request.value in NAMES else session.method
    mode = request.value if event == "mode" else session.mode
    if mode == "learn" and method not in RL_NAMES:
        mode = "game"
    world = BUILDINGS[request.building_name] if event == "building" else session.building
    rules = session.rules
    if event in ("rules", "building"):
        rules = Rules(
            5 if world is CUBE else int(request.span),
            bool(request.random_stairs and world.stage in (3, 4)),
            floor_bonus=request.floor_bonus,
        )
    target = Target(method, mode, world, rules)
    if event == "config" and request.value:
        use_settings_file(target, request.value)
    if event == "load_auto":
        find_saved_training(session, target, request.value)
    return target


def use_settings_file(target, path):
    try:
        data = orjson.loads(Path(path).read_bytes())
        cfg = auto_train.Settings.from_dict(data.get("config", data))
    except (ValueError, OSError, AttributeError) as exc:
        raise gr.Error(str(exc)) from exc
    target.world, target.rules = cfg.world, cfg.rules


def find_saved_training(session, target, path):
    """Choose what to play: the models tested in this session, a model file, or the saved automatic training."""
    target.mode = "game"
    try:
        data = orjson.loads(Path(path).read_bytes()) if path else None
        is_model = isinstance(data, dict) and "format" in data
        template = auto_train.Settings.from_dict(data.get("config", data)) if isinstance(data, dict) else None
        cfg = visible_settings(
            template,
            target.world.name,
            target.rules.span,
            target.rules.random_clock,
            target.rules.floor_bonus,
        )
        batch = session.tested_batches.get((cfg.building, cfg.rules))
        if not is_model and batch and (not path or batch["seed"] == cfg.seed):
            target.batch, target.method = batch, batch["method"]
            return
        target.models = {
            cfg.method: (cfg, saved["policy"], saved["steps"], auto_train.minimum_success_steps(saved))
            for cfg, saved in auto_train.load_game_models(data if is_model else cfg)
        }
    except (ValueError, OSError) as exc:
        raise gr.Error(str(exc)) from exc
    cfg = next(iter(target.models.values()))[0]
    target.method, target.world, target.rules = cfg.method, cfg.world, cfg.rules


# ---------------------------------------------------------------- applying the event to the session
def take_finished_batch(session, batch):
    with session.run.lock if session.run else nullcontext():
        session.use_completed_batch(batch)
        if session.showing_batch(batch) and session.comparison_summary:
            session.comparison_summary = {}
            session.comparison_ready = True


def apply_event(session, request, target, before):
    """Returns the session to continue with: a new one when the settings changed."""
    event = request.event
    if before.new_run:
        session = session.switch(target.method, target.mode, target.world, target.rules)
        if target.batch:
            session.use_completed_batch(target.batch)
        elif target.models:
            play_saved_models(session, target)
    elif event == "play" and not (session.mode == "learn" and session.converged):
        session = toggle_play(session, request, target)
    elif event == "speed":
        session.toggle_walk_speed(request.multiplier)
    elif event == "next":
        session.stop()
        # Pausing a fast walk can land on a transformation that must be shown first.
        moved = session.cursor != before.cursor
        if not (target.world is CUBE and moved and frame_motion(session.frames[session.cursor])):
            session.advance()
    elif event == "timer" and session.mode != "learn":
        session.advance_walking()
    elif event in ("back", "seek") and session.mode == "replay":
        session.stop()
        step = session.cursor - 1 if event == "back" else int(request.value)
        session.cursor = max(0, min(step, len(session.frames) - 1))
    return session


def play_saved_models(session, target):
    session.tested_batches.pop((target.world.name, target.rules), None)
    for cfg, policy, steps, best in target.models.values():
        session.register_policy(cfg, policy, steps, best)
    network_path = auto_train.neural_checkpoint(cfg)
    if network_path.is_file():
        network = NeuralPolicy.from_record(orjson.loads(network_path.read_bytes()))
        session.checkpoints[cfg.building, "Neural", cfg.rules] = network
    session.start_frozen_policy()
    session.remember_final_test(compare_playable_policies(session), "loaded")
    session.pin_final_test()


def toggle_play(session, request, target):
    if session.playing:
        session.stop()
        return session
    if session.mode == "learn":
        start_training(session, request.steps)
        return session
    if session.mode == "game":
        if session.attempt.finished is not None:
            session = session.switch(target.method, "game", target.world, target.rules)
    elif session.cursor == len(session.frames) - 1:
        # The replay ended. Start again, with the newer models if a training finished meanwhile.
        if session.active_batch != session.tested_batches.get((target.world.name, target.rules)):
            session = session.switch(target.method, "replay", target.world, target.rules)
        else:
            session.cursor = 0
    session.start_walking()
    return session


def start_training(session, budget):
    session.comparison_ready = False
    session.comparison_summary = {}
    session.run = TrainingRun(budget)

    def finish(run):
        if not session.journal:
            return
        reason = (
            "error"
            if run.error
            else "converged" if session.converged else "budget" if run.completed == run.budget else "paused"
        )
        session.learner.trace.event(
            "RUN_END",
            reason=reason,
            completed=run.completed,
            elapsed=run.elapsed,
            budget=run.budget,
            error=run.error,
        )
        if reason in ("converged", "budget"):
            finish_live_comparison(session)
        session.journal.commit()

    session.run.start(session.train_step, finish)
    session.playing = True


# ---------------------------------------------------------------- what changes on the page
def page_changes(session: Session, request, target, before):
    """Component name -> new value, for everything the event changed."""
    learning = session.mode == "learn"
    view, progress = session.snapshot()
    toggled = before.new_run or before.playing != session.playing
    changes = {"session": session}
    changes |= board_changes(session, view, request, target, before)
    changes |= learning_changes(session, view, target)
    changes |= live_training_changes(session, request, before, toggled)
    changes |= batch_changes(session)
    changes |= final_test_changes(session, request, before, toggled)
    changes |= {
        "readout": status(view, progress),
        "play": "עצירה" if session.playing else play_label(session),
        "symbols": course_readout(view, SAVED["buildings"][target.world.name]),
        "directions": direction_table(view),
    }
    changes |= walking_changes(session, view, request, before, toggled)
    changes |= game_changes(session, view, request, before)
    if toggled:
        changes |= {
            "budget": gr.update(value=request.steps, interactive=not session.playing),
            "budget_text": gr.update(value=f"נבחרו **{request.steps:,}** צעדים"),
        }
    if before.new_run:
        changes |= new_run_changes(session, target, learning)
    if request.event in ("load_auto", "config"):
        changes["picker"] = gr.update(value=target.world.name)
    if before.new_run or request.event == "method":
        changes["method"] = gr.update(value=target.method)
    return changes


def new_run_changes(session, target, learning):
    method, world, rules = target.method, target.world, target.rules
    has_values = method in RL_NAMES
    return {
        "training_controls": gr.update(visible=learning),
        "mode": gr.update(value=session.mode, choices=PLAY_MODES if has_values else PLAY_MODES[1:]),
        "math_text": gr.update(value=equations(method) if has_values else "", visible=has_values),
        "interval": gr.update(
            value=rules.span, visible=world is not CUBE, interactive=not rules.random_clock
        ),
        "random_clock": gr.update(value=rules.random_clock, visible=world.stage in (3, 4)),
        "floor_bonus": gr.update(value=rules.floor_bonus),
        "header": stage_header(world, rules),
        "walking_controls": gr.update(visible=not learning),
        "legend": game_legend(world),
        "behavior_panel": gr.update(visible=session.mode == "game"),
    }


def board_changes(session, view, request, target, before):
    """The 3D building, or the rotating cube."""
    learning = session.mode == "learn"
    moved = view.cursor != before.cursor
    camera = request.azimuth, request.elevation, request.show_heat
    if target.world is CUBE:
        changes = {"scene": gr.update(visible=False)} if before.new_run else {}
        motion = frame_motion(view.frames[view.cursor])
        if moved and not learning and request.event in ("next", "timer", "play", "speed") and motion:
            session.cube_motion_token = secrets.token_hex(12)
        if before.new_run or moved or learning or request.event == "view":
            board = cube_board(view, session.cube_motion_token, *camera)
            changes["cube_scene"] = gr.update(value=board, visible=True)
        return changes
    changes = {"cube_scene": gr.update(visible="hidden", value="")} if before.new_run else {}
    if request.event != "timer" or learning or moved:
        drawing = draw_scene(
            view.frames,
            view.cursor,
            *camera,
            building=target.world,
            visual_seed=view.visual_seed,
            frame_id=view.learner.ticks if learning else view.cursor,
        )
        changes["scene"] = gr.update(value=drawing, visible=True) if before.new_run else drawing
    return changes


def learning_changes(session, view, target):
    """The numbers of the last update and the chart of the recent ones, or a note about the policy in use."""
    if session.mode == "learn":
        last = view.updates[-1] if view.updates else None
        info = diagnostics(target.method, last, view.episode_reward)
    else:
        info = f'<p dir="rtl">{policy_note(session, target.method)}</p>'
    show_chart = session.mode == "learn" and bool(view.updates)
    chart = (
        gr.Plot(value=history_plot(view.updates), visible=True) if show_chart else gr.update(visible=False)
    )
    return {"learning": info, "chart": chart}


def policy_note(session, method):
    if session.mode == "game":
        if session.active_auto_steps is not None:
            return f"הסוכן משחק לפי האימון האוטומטי השמור · {session.active_auto_steps:,} צעדים."
        if not session.project_policy:
            return "הסוכן משחק לפי המדיניות שלמד באימון הנוכחי."
        return "הסוכן משחק לפי המודל המאומן השמור בפרויקט."
    if method in RL_NAMES:
        return "הסוכן עוקב אחר מדיניות קפואה. הפעילו אימון בזמן אמת כדי לראות עדכוני Q ומדיניות."
    return "המסלול מחושב באמצעות השיטה הנבחרת וכללי השעון שנבחרו."


def play_label(session):
    if session.mode == "learn":
        return "התחלת אימון מהיר"
    if session.mode == "replay":
        return "הפעלה"
    if session.attempt.finished is not None:
        return "משחק נוסף"
    return "המשך משחק" if session.cursor else "התחלת משחק"


def batch_replaced_live(session, request):
    """A finished automatic training took the place of the comparison made after live training."""
    return (
        request.event == "batch_ready"
        and session.showing_batch(request.batch)
        and not session.comparison_summary
    )


def training_ended(session):
    run = session.run
    if session.playing or not session.journal or (run and run.error):
        return False
    return session.converged or (run and run.completed >= run.budget)


def live_training_changes(session, request, before, toggled):
    """The comparison chart and the log file, once live training ends."""
    learning = session.mode == "learn"
    changes = {}
    if before.new_run or batch_replaced_live(session, request) or (learning and session.playing and toggled):
        changes["live_chart"] = gr.update(visible=False)
    if before.new_run:
        changes["live_log"] = gr.update(visible=False)
    if not learning:
        return changes
    if not session.comparison_ready and training_ended(session):
        if not session.comparison_summary:
            finish_live_comparison(session)
        changes["live_chart"] = gr.update(
            value=comparison_plot(session.comparison_summary["runs"]), visible=True
        )
        changes["live_log"] = gr.update(value=str(session.journal.path), visible=True)
        session.comparison_ready = True
    elif not session.playing and (before.playing or request.event == "next") and session.journal:
        changes["live_log"] = gr.update(value=str(session.journal.path), visible=True)
    return changes


def batch_changes(session):
    """The results of the automatic training, when a different one becomes the current one."""
    current = session.current_batch()
    current_id = current["id"] if current else None
    if current_id == session.displayed_batch_id:
        return {}
    session.displayed_batch_id = current_id
    changes = dict(zip(BATCH_OUTPUTS, automatic_outputs(current))) if current else {}
    return changes | {"auto_group": gr.update(visible=bool(current))}


def final_test_changes(session, request, before, toggled):
    """The table of the final test of all models."""
    learning = session.mode == "learn"
    test = session.active_final_test
    started = request.event in ("play", "batch_ready")
    if learning and session.comparison_ready and session.comparison_summary:
        return {"live_results": gr.update(value=result_table(session.comparison_summary), visible=True)}
    if session.mode == "game" and test and test["scope"] in ("live", "loaded"):
        if before.new_run or started:
            return {"live_results": gr.update(value=result_table(test, test["scope"]), visible=True)}
        return {}
    if before.new_run or batch_replaced_live(session, request) or (learning and toggled) or started:
        return {"live_results": gr.update(visible=False)}
    return {}


def walking_changes(session, view, request, before, toggled):
    """The clock that moves the agent, the speed buttons and the replay position."""
    replay = session.mode == "replay"
    changes = {"previous": gr.update(visible=replay, interactive=view.cursor > 0)}
    speed_changed = request.event == "speed" or before.new_run
    if toggled or (speed_changed and session.playing):
        changes["timer"] = gr.Timer(
            LIVE_REFRESH if session.mode == "learn" else WALK_REFRESH, active=session.playing
        )
    if replay:
        changes["position"] = gr.update(maximum=max(1, len(view.frames) - 1), value=view.cursor, visible=True)
    elif before.new_run:
        changes["position"] = gr.update(value=0, visible=False)
    if speed_changed:
        changes["speed_label"] = f"**מהירות הליכה** · ×{session.walk_speed}"
        for speed in WALK_SPEEDS:
            changes[f"speed_{speed}"] = gr.update(
                variant="primary" if speed == session.walk_speed else "secondary"
            )
    return changes


def game_changes(session, view, request, before):
    """The score table and the behaviour chart of a scored game."""
    changes = {}
    if session.mode == "game":
        changes["game_stats"] = gr.update(value=rl_game_panel(view), visible=True)
        if before.new_run or view.cursor != before.cursor:
            changes["behavior"] = behavior_plot(view, request.focus)
    elif before.new_run:
        changes["game_stats"] = gr.update(visible=False)
    finished = view.mode == "game" and view.attempt.finished is not None
    if finished != before.finished:
        changes["download_chart"] = gr.update(visible=finished)
    return changes
