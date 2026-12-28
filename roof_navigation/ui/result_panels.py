"""HTML panels of the simulator page: mission status, map header and result tables."""

from html import escape

from agents.model_catalog import NAMES, RL_NAMES
from environment.building import CUBE
from environment.missions import (
    LABELS,
    best_game_runs,
    game_statistics,
    last_result,
    score,
)
from training.training_metrics import explain_run, score_explanation, weighted_scores
from ui.learning_view import ACTION_HE
from ui.session import REPLAY_INTERVAL, SAVED
from ui.stage_details import stage_details

# Both tables use the recorded, three-valued result of the same final test.
TEST_VERDICTS = {
    True: ("model-success", "✓", "עבר"),
    False: ("model-failure", "✗", "לא עבר"),
    None: ("", "—", "לא הורץ"),
}


def status(session, progress=""):
    frame = session.frames[session.cursor]
    z, r, c = frame.cell
    last_action = ACTION_HE[frame.action] if frame.action is not None else "כניסה לבניין"
    if frame.blocked:
        last_action += " · ניסיון חסום"
    if frame.cell == session.building.goal:
        last_action += " · הגעה לגג"
    elif frame.event in ("trap_fall", "lava_fall", "destroyed"):
        last_action += (
            " · "
            + {"trap_fall": "נפילה ממלכודת", "lava_fall": "נפילה מאריח לבה", "destroyed": "הושמד"}[
                frame.event
            ]
        )
    elif session.cursor == session.building.limit:
        last_action += " · מגבלת צעדים"
    if session.mode == "learn":
        source = f"אימון · אפיזודה {session.episode}"
    elif session.mode == "game":
        source = f"משחק אמיתי · צעד {session.cursor}"
    else:
        source = f"שחזור · צעד {session.cursor} מתוך {len(session.frames)-1}"
    scoring = session.mode == "game"
    points = score(session.building.name) if scoring else 0
    label = LABELS[session.attempt.result]
    if session.mode == "replay" and session.cursor > session.played_through:
        label = "תצוגה מקדימה"
    elif session.attempt.started is None:
        label = "מוכן להתחלה"
    points_text = f"{points:+d}" if points else "0"
    metrics = (
        f'<div class="scoreline"><strong dir="ltr">Points {points_text}</strong>'
        f"<span>זמן משימה {session.attempt.elapsed():.2f} ש׳</span><span>{label}</span></div>"
    )
    if session.mode == "learn":
        metrics += (
            '<div class="training-counter"><span>צעדי הסוכן באימון</span>'
            f'<output dir="ltr" aria-label="צעדי הסוכן באימון">{session.learner.ticks:,}</output></div>'
        )
    if scoring:
        metrics += "<small>הגעה לגג ‎+2 · השמדה, מיצוי צעדים או נטישה ‎−2</small>"
    previous = last_result(session.building.name) if scoring else None
    if previous:
        result, delta, seconds = previous
        metrics += (
            f"<div>משימה אחרונה במפה · {LABELS[result]} · <bdi>{delta:+d} Points</bdi> · {seconds:.2f}"
            " ש׳</div>"
        )
    if session.building is CUBE:
        st = frame.state
        allowance = (
            f"{st.roof_budget-st.roof_steps} / {st.roof_budget}"
            if st.roof_budget >= 0
            else "ייקבע בכניסה לשכבה 3"
        )
        event = {
            "cube_turn": f"סיבוב · {st.right} ימינה ואז {st.left} שמאלה",
            "cube_swap": "החלפה בין שכבות 1 ו־2",
            "step_limit": "מכסת הצעדים הסתיימה",
        }.get(frame.event, last_action)
        return (
            '<section class="clockbox" id="cube-readout"'
            f' dir="rtl"><div>{source}</div>{metrics}<div>{progress}</div><h3>קוביית האלים · שכבה {z+1} ·'
            f" שורה {r+1} · עמודה {c+1}</h3><p>צעדים בשכבות 1 ו־2: <b>{st.lower_steps}</b> · צעדים שנותרו"
            f" בשכבה 3: <b>{allowance}</b></p><p>צעד במשימה: <b>{st.steps}</b> · {event}</p></section>"
        )
    return (
        f'<section class="clockbox" dir="rtl"><div>{source}</div>{metrics}<div>{progress}</div>'
        f'<h3>כל המדרגות {"פתוחות" if frame.phase>0 else "סגורות"}</h3>'
        f"<p>צעדים עד החלפה <b>{abs(frame.phase)}</b> · קומה <b>{z}</b> · שורה {r} · עמודה {c}<br>"
        f"פעולה אחרונה　<b>{last_action}</b></p></section>"
    )


def model_details(method, scope, explanation, score_text="", css="", mark=""):
    identifier = f"model-details-{scope}-{method}"
    name = f"<bdi>{escape(NAMES[method])}</bdi>"
    if mark:
        name += f' <span aria-hidden="true">{mark}</span>'
    return (
        f'<button type="button" class="result-link" popovertarget="{identifier}" aria-haspopup="dialog"><span'
        f' class="{css}">{name}</span></button><div id="{identifier}" class="outcome-popup" popover="auto"'
        f' role="dialog" dir="ltr" lang="en" aria-labelledby="{identifier}-title"><h3'
        f' id="{identifier}-title">{escape(NAMES[method])} · Run details</h3><p>{escape(explanation)}</p>'
        + (f"<p>{escape(score_text)}</p>" if score_text else "")
        + f'<button type="button" popovertarget="{identifier}"'
        ' popovertargetaction="hide">Close</button></div>'
    )


def result_table(summary, scope="live"):
    rows = summary.get("results", [])
    if not rows:
        return ""
    body = []
    source_labels = {
        "project": "מודל הפרויקט",
        "session": "מדיניות שנשמרה בהפעלה זו",
        "current live training": "האימון החי הנוכחי",
        "automatic RL checkpoint": "האימון האוטומטי",
        "supervised fit for this batch": "הרשת שאומנה בהרצה זו",
    }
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
        button = model_details(
            row["method"], scope, row["explanation"], row.get("score_explanation", ""), css
        )
        body.append(
            f"<tr><th>{button}</th><td"
            f' class="{css}">{label}</td><td>{reason}</td><td>{steps}</td><td>{seconds}</td><td>{source}</td></tr>'
        )
    schedule = summary["rules"]
    clock = "מחזור אקראי של 4–8 צעדים" if schedule["random_clock"] else f'מחזור של {schedule["span"]} צעדים'
    if summary["building"] == CUBE.name:
        clock = "שינוי בשכבה הפעילה בכל 5 צעדים"
    source = {"auto": "אימון אוטומטי", "live": "אימון חי", "loaded": "מבחן לאחר טעינת המודלים"}[scope]
    context = f'{source} · <bdi>{escape(summary["building"])}</bdi> · {clock} · זרע {summary["seed"]}'
    return (
        '<section class="readout" dir="rtl"><h3>מבחן סיום לכל המודלים ·'
        f" ×1000</h3><p>{context}</p><table><thead><tr><th>מודל</th><th>תוצאה</th><th>סיבת"
        " סיום</th><th>צעדים</th><th>שניות במבחן</th><th>המדיניות"
        f' שנבחנה</th></tr></thead><tbody>{"".join(body)}</tbody></table></section>'
    )


def stage_header(world, rules):
    sections = "".join(
        f"<div><dt>{escape(label)}</dt><dd>{escape(description)}</dd></div>"
        for label, description in stage_details(world, rules).items()
    )
    return (
        f'<header class="building-head" dir="rtl"><h1 lang="en" dir="ltr">{world.name}</h1>'
        f"<p><bdi>sonexaII</bdi> · שלב {world.stage} · {world.size}×{world.size} בכל קומה</p></header>"
        '<div class="stage-definition" lang="en" dir="ltr" role="region" aria-labelledby="stage-rule-title">'
        f'<h2 id="stage-rule-title">Stage {world.stage} rules</h2><dl>{sections}</dl></div>'
    )


def rl_game_panel(session):
    stats, first, latest = game_statistics(session.building.name, session.rules, NAMES, include_latest=True)
    scores = weighted_scores(stats, {m: r["outcome"] for m, r in latest.items()})
    test = session.active_final_test
    verdicts = {r["method"]: r for r in test["results"]} if test else {}
    test_caption = (
        f'סימוני מבחן הסיום · זרע {test["seed"]}'
        if test
        else f"סימוני המשחקים שהסתיימו בהפעלה זו · זרע {session.seed}"
    )
    rows = []
    for method, record in best_game_runs(session.building.name, session.rules, NAMES).items():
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
            scoring = tested.get("score_explanation", "")
        else:
            color, mark, _ = TEST_VERDICTS[None]
            description = "טרם נרשמה תוצאה"
            explanation = "No completed run is available for this policy and game seed."
            scoring = ""
            key = (session.building.name, method, session.rules)
            game = session.completed_games.get(key)
            policy = (
                session.game_profile.get(method)
                if method == session.method
                else session.checkpoints.get(key, SAVED["buildings"][session.building.name].get(method))
            )
            if game and game[0] == session.seed and game[1] is policy:
                run = game[2]
                color, mark, label = TEST_VERDICTS[run["outcome"] == "success"]
                description = f"משחק אמיתי · {label}"
                explanation = explain_run(session.building, run)
                scoring = score_explanation(method, run["outcome"], scores[method], stats, "games")
            elif method in latest:
                recent = latest[method]
                explanation += " Latest scored game: " + explain_run(session.building, recent)
                scoring = score_explanation(method, recent["outcome"], scores[method], stats, "games")
        button = model_details(method, "game", explanation, scoring, color, mark)
        label = NAMES[method]
        rows.append(
            f'<tr><th scope="row" title="{description}" aria-label="{label}, {description}">{button}</th>'
            f"<td>{training_text}</td><td>{steps}</td><td>{seconds}</td><td>{first_time}</td><td>{weighted}</td></tr>"
        )
    available = [scores[m] for m in RL_NAMES if scores[m] is not None]
    overall = f"{sum(available)/len(available):.1f}" if available else "—"
    simulated = session.cursor * REPLAY_INTERVAL + (
        session.walk_credit_ns / 1e9 if session.next_action is not None else 0.0
    )
    result = LABELS[session.attempt.result] if session.attempt.started is not None else "מוכן להתחלה"
    newer = session.tested_batches.get((session.building.name, session.rules))
    next_game_note = (
        "<p>אימון חדש הסתיים. תוצאותיו יופיעו כשתתחילו משחק חדש.</p>"
        if newer and newer != session.active_batch
        else ""
    )
    return (
        '<section class="clockbox readout" dir="rtl"><h3>המשחק הנוכחי ·'
        f' <bdi>{NAMES[session.method]}</bdi></h3><div class="game-timer" role="timer" aria-label="שעון'
        f' משחק">זמן משחק <strong dir="ltr">{session.attempt.elapsed():.3f} s</strong> · זמן הליכה'
        f' <bdi>{simulated:.2f} s</bdi> · ×{session.walk_speed}</div><div class="scoreline"><span>צעדים'
        f" <strong>{session.cursor:,}</strong></span></div><p>{result}</p>{next_game_note}<div"
        f' class="game-table-scroll"><table><caption>{test_caption} · שיאי המשחקים מכל'
        " הזרעים</caption><thead><tr><th>שיטה</th><th>באימון החיזוקים שנטען</th><th>במשחק"
        " אמיתי</th><th>שניות במשחק השיא</th><th>שניות בהצלחה הראשונה</th><th>מדד חיזוקים במשחקים /"
        f' 100</th></tr></thead><tbody>{"".join(rows)}</tbody><tfoot><tr><th colspan="5">ממוצע מודלי החיזוקים'
        " עם משחקים שהסתיימו"
        f" ({len(available)}/{len(RL_NAMES)})</th><td>{overall}</td></tr></tfoot></table></div><small>משחק"
        " אחרון שנכשל מקבל 0. לאחר הצלחה, מדד החיזוקים משקלל 70% שיעור הצלחות ו־30% יעילות צעדים באותה מפה"
        " ובאותם כללים. לחצו על שם מודל להסבר באנגלית. מקף מציין שאין מדד.</small></section>"
    )


def batch_progress_bar(percent, message):
    return (
        '<div dir="rtl" class="batch-progress"><div><strong>התקדמות האימון והמבחן</strong>'
        f'<bdi>{percent}%</bdi></div><progress aria-label="התקדמות האימון והמבחן" max="100" '
        f'value="{percent}"></progress><span role="status">{escape(message)}</span></div>'
    )
