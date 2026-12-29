"""The experiments page: choose an experiment, set it up, check and run it, see the results."""

from __future__ import annotations

import gradio as gr

from environment.building import COURSE_BUILDINGS
from ui.activity_log import append_activity
from ui.experiment_form import (
    CORES,
    build_config,
    check,
    describe,
    field_updates,
    for_kind,
    form_values,
)
from ui.experiment_presets import (
    CUSTOM,
    CUSTOM_ABOUT,
    FLAGS,
    FORM,
    METHOD_CHOICES,
    NUMBERS,
    OBSERVE,
    OBSERVE_LABEL,
    POLICIES,
    PRESET_CHOICES,
    PRESETS,
    STEPS,
    TIME,
    preset_config,
    size_choices,
)
from ui.experiment_runs import (
    RUNNER,
    message,
    progress_html,
    run_choices,
    run_results,
    saved_results,
)


def build_page(page):
    """Fill the route `page` (a gr.Blocks) with the experiments form, its controls and its results."""
    start = form_values(*preset_config(CUSTOM))
    updates = dict(zip(FORM, field_updates(start)))
    c = {}
    with gr.Column(elem_id="experiments-page"):
        gr.Markdown(
            "# ניסויים\nארבעה שלבים: בוחרים ניסוי, מגדירים אותו, מריצים, ורואים גרפים וטבלאות.", rtl=True
        )

        gr.Markdown("## 1 · בחירת ניסוי", rtl=True)
        with gr.Row():
            preset = gr.Dropdown(
                PRESET_CHOICES,
                value=CUSTOM,
                label="ניסוי",
                filterable=False,
                scale=3,
                elem_id="experiment-preset",
                info="E1 עד E10 הם ניסויים מוכנים: בוחרים אחד וכל ההגדרות שלו מתמלאות לבד.",
            )
            size = gr.Radio(
                size_choices("E2"),
                value="full",
                label="גודל ההרצה",
                scale=2,
                visible=False,
                info="הרצה קצרה מתאימה לבדיקה מהירה. התוצאות שלה פחות מדויקות.",
            )
        about = gr.Markdown(CUSTOM_ABOUT, rtl=True)

        gr.Markdown("## 2 · הגדרת הניסוי", rtl=True)
        no_settings = gr.Markdown("בניסוי הזה אין מה להגדיר. עברו לשלב 3.", visible=False, rtl=True)
        with gr.Column() as form_box:
            with gr.Row():
                c["buildings"] = gr.CheckboxGroup(
                    list(COURSE_BUILDINGS),
                    label="על אילו מפות לאמן?",
                    info="מהקטנה לגדולה. מפה גדולה צריכה הרבה יותר צעדים.",
                )
                c["methods"] = gr.CheckboxGroup(
                    METHOD_CHOICES, label="אילו שיטות לאמן?", info="כל שיטה מתאמנת בנפרד על כל מפה."
                )
            with gr.Row():
                c["kind"] = gr.Radio(
                    [("לפי מספר צעדים", STEPS), ("לפי זמן, עד ההגעה לגג", TIME)], label="מתי האימון נעצר?"
                )
                c["steps"] = gr.Number(
                    label="כמה צעדים לכל הרצה?", precision=0, minimum=1, info="אפשר כל מספר, גם מיליונים."
                )
                c["minutes"] = gr.Number(
                    label="כמה דקות לכל הניסוי?", minimum=0, info="הזמן מתחלק בין ההרצות אם אין מספיק ליבות."
                )
                c["seeds"] = gr.Textbox(
                    label="אילו חזרות? (seeds)",
                    info="כל seed הוא אימון חוזר עם אקראיות אחרת. 100-104 הן חמש חזרות.",
                )
            c["compare"] = gr.Dropdown(
                [],
                multiselect=True,
                label="מה להשוות? (לא חובה)",
                filterable=False,
                elem_id="experiment-compare",
                info=(
                    "בחרו הגדרה כדי לבדוק כמה ערכים שלה. בכל השוואה משתנה רק הגדרה אחת, והשאר נשארות בערך"
                    " הרגיל."
                ),
            )
            with gr.Row():
                c["observe_compare"] = gr.CheckboxGroup(
                    OBSERVE, label=f"להשוות: {OBSERVE_LABEL}", min_width=260
                )
                for s in NUMBERS:
                    c[f"{s.key}_compare"] = gr.Textbox(
                        label=f"להשוות: {s.label}", info="ערכים מופרדים בפסיק", min_width=260
                    )
            with gr.Accordion("הגדרות מתקדמות · אפשר להשאיר כמו שהן", open=False):
                with gr.Row():
                    c["observe"] = gr.Radio(OBSERVE, label=OBSERVE_LABEL)
                    for s in FLAGS:
                        c[s.key] = gr.Checkbox(label=s.label, info=s.info)
                for i in range(0, len(NUMBERS), 3):
                    with gr.Row():
                        for s in NUMBERS[i : i + 3]:
                            c[s.key] = gr.Number(
                                label=s.label, info=s.info, precision=0 if s.kind is int else None
                            )
                with gr.Row():
                    c["eval_every"] = gr.Number(
                        label="בדיקה כל כמה צעדים", precision=0, minimum=1, info="כל בדיקה היא נקודה בגרף"
                    )
                    c["eval_seconds"] = gr.Number(
                        label="בדיקה כל כמה שניות", minimum=0, info="כל בדיקה היא נקודה בגרף"
                    )
                    c["workers"] = gr.Slider(
                        1,
                        CORES,
                        step=1,
                        label="הרצות במקביל",
                        info=(
                            f"כמה אימונים ירוצו בו־זמנית. זוהו במחשב הזה {CORES} ליבות לוגיות. מומלץ"
                            f" {max(1, CORES - 1)}, ופחות אם עובדים עליו במקביל."
                        ),
                    )
            reset = gr.Button("איפוס ההגדרות", size="sm")
        for name, update in updates.items():
            for prop in ("choices", "value", "visible"):
                if prop in update:
                    setattr(c[name], prop, update[prop])
        fields = [c[name] for name in FORM]

        gr.Markdown('## 3 · בדיקה והרצה\nזה מה שירוץ. אם זה נכון, לחצו על "הרצת הניסוי".', rtl=True)
        plan = gr.HTML(describe(CUSTOM, "full", start), elem_id="experiment-plan")
        with gr.Row():
            run = gr.Button("הרצת הניסוי", variant="primary", scale=2)
            stop = gr.Button("עצירה וציור מה שנאסף", interactive=False, scale=1)
        status = gr.HTML(progress_html(0, "עוד לא הופעל ניסוי"), elem_id="experiment-status")

        gr.Markdown(
            "## 4 · תוצאות\nבסוף ההרצה הגרפים והטבלה מופיעים כאן לבד. אפשר גם לפתוח הרצה קודמת, או את התוצאות"
            " השמורות של ניסוי E2 עד E10 שנבחר בשלב 1.",
            rtl=True,
        )
        with gr.Row():
            history = gr.Dropdown([], label="הרצות קודמות מהממשק", scale=3, interactive=True)
            show_run = gr.Button("הצגת ההרצה", scale=1, interactive=False)
            show_saved = gr.Button("הצגת תוצאות שמורות", scale=1, interactive=False)
        title = gr.Markdown(rtl=True)
        gallery = gr.Gallery(
            visible=False,
            label="גרפים",
            columns=2,
            height="auto",
            object_fit="contain",
            format="png",
            elem_id="experiment-gallery",
            buttons=["download", "fullscreen"],
        )
        summary = gr.Markdown(elem_id="experiment-summary")
        files = gr.File(visible=False, label="קובצי הנתונים", file_count="multiple", interactive=False)
    seen = gr.State(None)
    timer = gr.Timer(2, active=True)
    shown = [title, gallery, summary, files]

    def refresh(key, chosen_size, *values):
        return describe(key, chosen_size, dict(zip(FORM, values)))

    def choose(key, chosen_size):
        kind, cfg = preset_config(key, chosen_size == "demo")
        form = form_values(kind, cfg)
        sizes = size_choices(key)
        has_form = kind != POLICIES
        return (
            PRESETS[key].about if key != CUSTOM else CUSTOM_ABOUT,
            gr.update(choices=sizes, visible=True) if sizes else gr.update(visible=False),
            gr.update(visible=has_form),
            gr.update(visible=not has_form),
            gr.update(interactive=key != CUSTOM and bool(PRESETS[key].saved)),
            describe(key, chosen_size, form),
            *field_updates(form),
        )

    def reshape(key, chosen_size, *values):
        form = for_kind(dict(zip(FORM, values)))
        return describe(key, chosen_size, form), *field_updates(form)

    def buttons():
        running = RUNNER.running
        return (
            RUNNER.status(),
            gr.update(interactive=not running),
            gr.update(interactive=running and not RUNNER.stopped),
        )

    def begin(key, chosen_size, *values):
        form = dict(zip(FORM, values))
        try:
            if key != CUSTOM and PRESETS[key].kind == POLICIES:
                kind, cfg, count = POLICIES, {}, 36
            else:
                kind, cfg = build_config(form)
                count, _ = check(kind, cfg, int(form["workers"]))
            label = PRESETS[key].title if key != CUSTOM else "ניסוי חופשי"
            if kind != POLICIES and key != CUSTOM:
                original = build_config(form_values(*preset_config(key)))
                if (kind, cfg) != original:
                    demo = build_config(form_values(*preset_config(key, True)))
                    label += " · הרצה קצרה" if (kind, cfg) == demo else " · הגדרות ששונו"
            RUNNER.start(key, label, kind, cfg, int(form["workers"]), count)
        except (ValueError, TypeError) as exc:
            raise message(str(exc)) from exc
        append_activity(
            "EXPERIMENT_STARTED", experiment=key, size=chosen_size, runs=count, folder=RUNNER.folder.name
        )
        return (*buttons(), describe(key, chosen_size, form))

    def halt():
        append_activity("EXPERIMENT_STOPPED", folder=RUNNER.folder.name if RUNNER.folder else None)
        RUNNER.stop()
        return buttons()

    def tick(last_seen):
        state = buttons()
        if RUNNER.running or RUNNER.finished_id == last_seen:
            return (*state, last_seen, gr.skip(), *(gr.skip() for _ in shown))
        choices = run_choices()
        name = RUNNER.folder.name
        return (*state, RUNNER.finished_id, gr.update(choices=choices, value=name), *run_results(name))

    def opened():
        choices = run_choices()
        return (
            *buttons(),
            RUNNER.finished_id,
            gr.update(choices=choices, value=choices[0][1] if choices else None),
        )

    quiet = dict(api_name=False, show_progress="hidden")
    chosen = [about, size, form_box, no_settings, show_saved, plan, *fields]
    shape = (c["kind"], c["compare"])
    gr.on([preset.input, size.input, reset.click], choose, [preset, size], chosen, **quiet)
    gr.on([field.input for field in shape], reshape, [preset, size, *fields], [plan, *fields], **quiet)
    # Text pasted with the mouse gives no input event, so the plan is also refreshed when the field is left.
    typed = [field.blur for field in fields if isinstance(field, (gr.Textbox, gr.Number))]
    gr.on(
        [field.input for field in fields if field not in shape] + typed,
        refresh,
        [preset, size, *fields],
        plan,
        trigger_mode="multiple",
        **quiet,
    )
    run.click(begin, [preset, size, *fields], [status, run, stop, plan], **quiet)
    stop.click(halt, None, [status, run, stop], **quiet)
    timer.tick(tick, seen, [status, run, stop, seen, history, *shown], **quiet)
    show_saved.click(
        saved_results, preset, shown, api_name=False, concurrency_id="render", concurrency_limit=1
    )
    history.change(lambda name: gr.update(interactive=bool(name)), history, show_run, **quiet)
    show_run.click(run_results, history, shown, api_name=False)
    page.load(opened, None, [status, run, stop, seen, history], **quiet)
