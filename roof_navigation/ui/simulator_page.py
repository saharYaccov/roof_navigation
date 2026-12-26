"""The simulator page: the map, the controls, automatic training and the learning data.

The build functions create the components in the order they appear on the page and keep them on `ui`, under the
names used by simulator_events.OUTPUTS. connect() then attaches the events.
"""

from __future__ import annotations

from types import SimpleNamespace

import gradio as gr

from agents.model_catalog import NAMES
from environment.building import (
    BUILDINGS,
    CUBE,
    DEFAULT,
    FLOOR_BONUS,
    MAX_SPAN,
    MIN_SPAN,
)
from paths import RESULTS_DIR, ROOT
from training import auto_train
from training.reports import ARCHIVE, REPORT
from training.training_run import MAX_BUDGET, MIN_BUDGET, STEPS_PER_SECOND
from ui.activity_log import append_activity, clear_activity, read_activity
from ui.automatic_training import automatic_training, visible_settings
from ui.game_behavior import behavior_plot
from ui.learning_view import DIRECTIONS, diagnostics, direction_table, equations
from ui.map_legend import game_legend
from ui.notation import course_readout
from ui.render_3d import draw_scene
from ui.result_panels import batch_progress_bar, stage_header, status
from ui.session import SAVED, WALK_SPEEDS, Session
from ui.session_report import export_session
from ui.simulator_events import (
    LIVE_REFRESH,
    OUTPUTS,
    PLAY_MODES,
    make_handler,
    nothing_changed,
)

MODELS = [(label, method) for method, label in NAMES.items()]
INITIAL_METHOD = "Plus"
SCRIPTS = ROOT / "ui"
# Events that draw share one queue slot, so an older picture never replaces a newer one.
RENDER = dict(api_name=False, concurrency_id="render", concurrency_limit=1)
QUIET = dict(api_name=False, show_progress="hidden")


def build_page(app):
    """Fill the gr.Blocks `app` with the simulator and connect its events."""
    session = Session.new(INITIAL_METHOD, 0, "learn")
    append_activity("APPLICATION_STARTED")
    ui = SimpleNamespace()
    gr.Navbar(main_page_name="סימולטור")
    ui.session = gr.State(session, delete_callback=lambda s: s.close())
    ui.completed_batch = gr.State(None)
    ui.requested_config = gr.State(None)
    ui.timer = gr.Timer(LIVE_REFRESH, active=False)
    ui.picker = gr.Radio(
        [
            (f"{w.stage} · {w.name}" + (" · קוביית האלים" if w is CUBE else ""), w.name)
            for w in BUILDINGS.values()
        ],
        value=DEFAULT.name,
        label="בחירת מפה",
        elem_id="map-picker",
        interactive=True,
    )
    ui.header = gr.HTML(stage_header(session.building, session.rules))
    with gr.Row():
        with gr.Column(scale=7, min_width=305):
            build_board(ui, session)
        with gr.Column(scale=4, min_width=270, elem_id="controlbar"):
            build_controls(ui)
    build_automatic_training(ui)
    build_learning_data(ui, session)
    build_downloads(ui)
    build_activity_log(ui)
    connect(ui, app)


def build_board(ui, session):
    with gr.Group(elem_classes=["game-board"]):
        ui.scene = gr.Plot(
            draw_scene(session.frames, 0, building=session.building, visual_seed=session.visual_seed),
            format="png",
            show_label=False,
            elem_id="scene",
        )
        ui.cube_scene = gr.HTML(
            visible="hidden", elem_id="cube-scene", js_on_load=(SCRIPTS / "cube_view.js").read_text()
        )
        ui.legend = gr.HTML(game_legend(session.building))
    ui.directions = gr.HTML(direction_table(session))
    ui.readout = gr.HTML(status(session), elem_id="clockread")
    with gr.Group(visible=False, elem_id="game-behavior") as ui.behavior_panel:
        gr.HTML(
            '<section class="behavior-intro" dir="rtl"><h3>בחירות הסוכן לאורך המשחק</h3><p>כל קו מציג את אחוז'
            " הבחירות בפעולה ב־20 הצעדים האחרונים. בתחילת המשחק נספרים הצעדים שבוצעו עד כה. בחרו פעולה במקרא"
            ' כדי לבודד אותה.</p><ul class="behavior-events" aria-label="סימוני אירועים"><li><b'
            ' style="color:#3769a2">▲</b> עלייה בקומה</li><li><b style="color:#3769a2">▼</b> ירידה'
            ' בקומה</li><li><b style="color:#a73556">×</b> נפילה</li><li><b style="color:#14764c">◆</b> הגעה'
            ' לגג</li><li><b style="color:#5c6675">■</b> מכסת צעדים</li></ul></section>'
        )
        ui.behavior = gr.Plot(show_label=False, container=False, elem_id="behavior-lines", buttons=[])
        ui.focus = gr.Radio(
            [("כל הפעולות", "all"), *((label, str(a)) for a, label in DIRECTIONS)],
            value="all",
            label="מקרא הפעולות",
            elem_id="behavior-filter",
            rtl=True,
        )
        ui.download_chart = gr.Button("הורדת הגרף המלא · PNG", visible=False)


def build_controls(ui):
    ui.method = gr.Dropdown(
        MODELS,
        value=INITIAL_METHOD,
        label="שיטת ניווט",
        filterable=False,
        interactive=True,
        elem_id="model-picker",
    )
    ui.mode = gr.Radio(PLAY_MODES, value="learn", label="מצב הסוכן", rtl=True)
    ui.interval = gr.Slider(MIN_SPAN, MAX_SPAN, value=5, step=1, label="צעדים בין פתיחת המדרגות לסגירתן")
    ui.random_clock = gr.Checkbox(value=False, visible=False, label="משך אקראי בכל החלפה · 4 עד 8 צעדים")
    ui.floor_bonus = gr.Checkbox(
        value=False,
        label=f"פרס קטן על עלייה בקומה · {FLOOR_BONUS:+g} לכל קומה",
        info=(
            f"ירידה או נפילה מורידות {FLOOR_BONUS:g}, כך שאין רווח מעלייה וירידה חוזרות. משפיע על התגמול"
            " באימון."
        ),
        elem_id="floor-bonus",
    )
    with gr.Group() as ui.training_controls:
        ui.budget = gr.Slider(
            MIN_BUDGET,
            MAX_BUDGET,
            value=20_000,
            step=1,
            precision=0,
            label="מספר צעדים לאימון",
            info=f"קצב יעד של {STEPS_PER_SECOND:,} צעדים בשנייה. אפשר לבחור עד {MAX_BUDGET:,} צעדים בכל מפה.",
        )
        ui.budget_text = gr.Markdown("נבחרו **20,000** צעדים", rtl=True)
    with gr.Group(visible=False) as ui.walking_controls:
        ui.speed_label = gr.Markdown("**מהירות הליכה** · ×1", rtl=True)
        with gr.Row(elem_id="walking-speeds"):
            speed_buttons = [gr.Button(f"×{speed}", min_width=50, size="sm") for speed in WALK_SPEEDS]
        gr.Markdown("לחיצה נוספת על המהירות שנבחרה מחזירה למהירות רגילה.", rtl=True)
    with gr.Row():
        ui.play = gr.Button("התחלת אימון מהיר", variant="primary", min_width=85)
        ui.forward = gr.Button("צעד קדימה", min_width=85)
    ui.reset = gr.Button("התחלה מחדש", min_width=95)
    ui.game_stats = gr.HTML(visible=False, elem_id="rl-game-results")
    ui.previous = gr.Button("צעד אחורה", visible=False)
    ui.position = gr.Slider(0, 1, value=0, step=1, label="צעד בשחזור", visible=False)
    with gr.Accordion("זווית תצוגה ומפת ביקורים", open=False):
        ui.azimuth = gr.Slider(-180, 180, -58, step=2, label="סיבוב אופקי")
        ui.elevation = gr.Slider(5, 80, 20, step=1, label="גובה המצלמה")
        ui.heat = gr.Checkbox(value=True, label="צביעת התאים לפי מספר הביקורים במסלול")
    for speed, button in zip(WALK_SPEEDS, speed_buttons):
        setattr(ui, f"speed_{speed}", button)


def build_automatic_training(ui):
    with gr.Accordion("אימון אוטומטי מקובץ JSON", open=False):
        gr.Markdown(
            "האימון משתמש במפה ובמדרגות שמוצגות למעלה. העלאת קובץ הגדרות בוחרת את המפה ואת המדרגות מתוכו. כל"
            " אחד מתשעת מודלי החיזוקים מקבל את יעד הצעדים שבקובץ. הרשת לומדת את הצעד הבא מדוגמאות. בסיום, כל"
            " 11 המודלים נבחנים בזה אחר זה באותה מפה ובאותו זרע במהירות ×1000.",
            rtl=True,
        )
        ui.auto_config = gr.File(
            label="הגדרות לאימון או מודל למשחק · ריק לשימוש ב־auto_train.json",
            file_types=[".json"],
            type="filepath",
        )
        with gr.Row():
            ui.auto_start = gr.Button("התחלת אימון אוטומטי")
            ui.auto_play = gr.Button("טעינת האימון השמור למשחק")
        ui.auto_toolbar = gr.HTML(batch_progress_bar(0, "ממתין להתחלת אימון"), elem_id="all-models-progress")
        with gr.Group(visible=False) as ui.auto_group:
            ui.auto_results = gr.HTML(elem_id="final-auto-results")
            ui.auto_message = gr.HTML(elem_id="auto-training-summary")
            with gr.Row():
                auto_files = [
                    gr.File(label=f"{algorithm} · JSON", interactive=False) for algorithm in auto_train.MODELS
                ]
            for i, file in enumerate(auto_files):
                setattr(ui, f"auto_file_{i}", file)
            ui.auto_logs = gr.File(
                label="יומני אימון מצטברים לפי מודל · TSV.GZ", file_count="multiple", interactive=False
            )
            ui.batch_report = gr.File(label="נתוני ההשוואה · JSON", interactive=False)
            ui.auto_chart = gr.Plot(
                visible=False,
                format="png",
                label="השוואה אחרי אימון אוטומטי · מרחק וצעדים לפי זמן בדיקת המשחק",
            )


def build_learning_data(ui, session):
    ui.live_results = gr.HTML(visible=False)
    ui.live_chart = gr.Plot(
        visible=False,
        format="png",
        label="אחרי האימון · השוואת המדיניות הנוכחית למדינויות השמורות, באותו זרע",
    )
    ui.live_log = gr.File(visible=False, interactive=False, label="יומן האימון החי · TSV.GZ")
    ui.learning = gr.HTML(diagnostics(INITIAL_METHOD, None, 0), elem_id="learning-data")
    ui.chart = gr.Plot(
        visible=False,
        format="png",
        label="48 הצעדים האמיתיים האחרונים · ערך והסתברות הפעולה שנבחרה בכל מצב",
        elem_id="history",
    )
    with gr.Accordion("סימוני הקורס במעבר הנוכחי", open=True):
        ui.symbols = gr.HTML(course_readout(session, SAVED["buildings"][session.building.name]))
    ui.math_text = gr.Markdown(
        equations(INITIAL_METHOD),
        rtl=True,
        elem_id="equations",
        latex_delimiters=[{"left": "$$", "right": "$$", "display": True}],
    )


def build_downloads(ui):
    with gr.Accordion("קבצים ונתונים להורדה", open=True):
        with gr.Row():
            for label, filename in (
                ("הורדת סיכום הניסוי המקורי · TXT", REPORT),
                ("תוצאות 11 המודלים בארבע המפות · TSV", "post_training_results.tsv"),
                ("רשומות האימון המלאות · ZIP של קובצי TXT", ARCHIVE),
            ):
                report_path = RESULTS_DIR / filename
                if report_path.is_file():
                    gr.DownloadButton(label, value=str(report_path))
        ui.export = gr.Button("הפקת סיכום להרצה הנוכחית")
        ui.run_file = gr.File(label="הסיכום שהופק בלחיצה האחרונה · TXT", interactive=False)


def build_activity_log(ui):
    with gr.Accordion("יומן פעילות האפליקציה", open=False):
        gr.Markdown(
            "הפעולות נשמרות מקומית עם תאריך ושעה, מצטברות בין הפעלות, ומוצגות כאן. ניקוי היומן מתחיל קובץ"
            " חדש.",
            rtl=True,
        )
        ui.activity_view = gr.Textbox(
            value=read_activity, lines=12, interactive=False, label="פעולות אחרונות · שעון מקומי"
        )
        with gr.Row():
            ui.activity_refresh = gr.Button("רענון היומן")
            ui.activity_clear = gr.Button("ניקוי יסודי של היומן")
    ui.activity_timer = gr.Timer(2, active=True)


def connect(ui, app):
    """Attach the events.

    A handler gets `inputs` in this order, then the new value of its control when that is not one of them.
    """
    inputs = [
        ui.session,
        ui.budget,
        ui.azimuth,
        ui.elevation,
        ui.heat,
        ui.interval,
        ui.random_clock,
        ui.picker,
        ui.completed_batch,
        ui.focus,
        ui.floor_bonus,
    ]
    outputs = [getattr(ui, name) for name in OUTPUTS]

    ui.budget.input(
        fn=None,
        inputs=ui.budget,
        outputs=ui.budget_text,
        queue=False,
        js="n => 'נבחרו **' + Number(n).toLocaleString('en-US') + '** צעדים'",
    )
    ui.budget.release(log_budget, [ui.session, ui.budget], outputs=[], **QUIET)
    ui.cube_scene.click(cube_animation_done, ui.session, outputs=[], show_progress="hidden", **RENDER)
    for trigger, event in (
        (ui.play.click, "play"),
        (ui.forward.click, "next"),
        (ui.timer.tick, "timer"),
        (ui.previous.click, "back"),
        (ui.reset.click, "reset"),
        (ui.azimuth.release, "view"),
        (ui.elevation.release, "view"),
        (ui.heat.input, "view"),
        (ui.interval.input, "rules"),
        (ui.random_clock.input, "rules"),
        (ui.floor_bonus.input, "rules"),
        (ui.picker.input, "building"),
    ):
        trigger(make_handler(event), inputs, outputs, show_progress="hidden", **RENDER)
    # Other controls follow the session even while the browser is replacing the available modes.
    for control, event in ((ui.method, "method"), (ui.mode, "mode")):
        control.input(make_handler(event), inputs + [control], outputs, show_progress="hidden", **RENDER)
    ui.focus.input(set_behavior_focus, [ui.session, ui.focus], ui.behavior, show_progress="hidden", **RENDER)
    ui.download_chart.click(
        fn=None,
        inputs=ui.behavior,
        outputs=[],
        queue=False,
        js=(SCRIPTS / "download_game_chart.js").read_text(encoding="utf-8"),
    )
    ui.position.input(
        seek_position,
        [ui.session, ui.position, ui.budget, ui.azimuth, ui.elevation, ui.heat],
        outputs,
        preprocess=False,
        show_progress="hidden",
        **RENDER,
    )
    connect_automatic_training(ui, inputs, outputs)
    for speed in WALK_SPEEDS:
        getattr(ui, f"speed_{speed}").click(
            make_handler("speed", speed), inputs, outputs, show_progress="hidden", **RENDER
        )
    app.load(app_loaded, inputs=ui.session, outputs=ui.readout, **QUIET)
    ui.activity_timer.tick(read_activity, outputs=ui.activity_view, **QUIET)
    ui.activity_refresh.click(read_activity, outputs=ui.activity_view, **QUIET)
    ui.activity_clear.click(clear_activity, outputs=ui.activity_view, **QUIET)
    ui.export.click(export_session, [ui.session], ui.run_file, **RENDER)


def connect_automatic_training(ui, inputs, outputs):
    started = ui.auto_start.click(
        prepare_automatic_training,
        [ui.auto_config, ui.picker, ui.interval, ui.random_clock, ui.floor_bonus],
        [ui.requested_config, ui.auto_start, ui.auto_toolbar],
        **RENDER,
    )
    finished = started.success(
        automatic_training, [ui.requested_config], [ui.auto_toolbar, ui.completed_batch], **QUIET
    )
    synced = finished.success(make_handler("batch_ready"), inputs, outputs, show_progress="hidden", **RENDER)
    for event in (finished.failure, synced.then):
        event(lambda: gr.update(interactive=True), outputs=ui.auto_start, api_name=False)
    ui.auto_config.upload(make_handler("config"), inputs + [ui.auto_config], outputs, **RENDER)
    ui.auto_play.click(
        make_handler("load_auto"), inputs + [ui.auto_config], outputs, show_progress="hidden", **RENDER
    )


def log_budget(session, steps):
    append_activity(
        "TRAINING_BUDGET_SELECTED", steps=int(steps), building=session.building.name, method=session.method
    )


def cube_animation_done(session, event: gr.EventData):
    if session.cube_motion_token and getattr(event, "token", None) == session.cube_motion_token:
        session.finish_cube_motion()


def set_behavior_focus(session, action):
    append_activity(
        "BEHAVIOR_FILTER_SELECTED",
        building=session.building.name,
        method=session.method,
        mode=session.mode,
        action=action,
    )
    return behavior_plot(session, action) if session.mode == "game" else gr.skip()


def seek_position(session, requested, budget, azimuth, elevation, show_heat):
    """Only seek submits the cursor: a queued seek can refer to an earlier, longer route."""
    if session.mode != "replay":
        return nothing_changed()
    return make_handler("seek")(
        session,
        budget,
        azimuth,
        elevation,
        show_heat,
        session.rules.span,
        session.rules.random_clock,
        session.building.name,
        event_value=requested,
    )


def prepare_automatic_training(config_file, building_name, span, random_stairs, floor_bonus):
    append_activity(
        "AUTOMATIC_TRAINING_REQUESTED",
        building=building_name,
        stair_interval=int(span),
        random_stairs=bool(random_stairs),
        floor_bonus=bool(floor_bonus),
        config_selected=bool(config_file),
    )
    try:
        cfg = visible_settings(config_file, building_name, span, random_stairs, floor_bonus)
    except (ValueError, OSError) as exc:
        cfg = str(exc)
    return cfg, gr.update(interactive=False), batch_progress_bar(0, "מכין את המודלים לאימון")


def app_loaded(session):
    append_activity(
        "SESSION_OPENED",
        building=session.building.name,
        method=session.method,
        mode=session.mode,
        seed=session.seed,
    )
    return status(session)
