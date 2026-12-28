"""Rolling action frequencies for one scored game's recorded transitions."""

import plotly.graph_objects as go

from agents.model_catalog import NAMES
from environment.building import ACTIONS
from environment.missions import LABELS
from ui.learning_view import ACTION_HE, DIRECTIONS

WINDOW = 20
# Indexed by the environment's action ID, independently of legend order.
LINE_STYLES = (
    ("#23724e", "longdash"),
    ("#bc5610", "solid"),
    ("#245fab", "solid"),
    ("#8952a2", "dash"),
    ("#007f88", "dashdot"),
    ("#ae354e", "dash"),
    ("#48576a", "dot"),
)
RESULTS = {
    "move": "תנועה",
    "wait": "המתנה",
    "blocked": "המדרגות סגורות",
    "lava_visit": "כניסה לאריח לבה",
    "trap_fall": "נפילה ממלכודת",
    "lava_fall": "נפילה מאריח לבה",
    "destroyed": "נפילה מתחת לקומת הקרקע",
    "success": "הגעה לגג",
    "cube_turn": "סיבוב השכבה",
    "cube_swap": "החלפת אריחים",
    "step_limit": "מיצוי מכסת הצעדים",
}


def event_marker(previous_floor, frame, final_result):
    if frame.event in ("trap_fall", "lava_fall", "destroyed"):
        return "x", "#a73556"
    if frame.event == "success":
        return "diamond", "#14764c"
    if frame.cell[0] != previous_floor:
        return ("triangle-up" if frame.cell[0] > previous_floor else "triangle-down"), "#3769a2"
    if final_result == "step_limit":
        return "square", "#5c6675"
    return None


def behavior_plot(session, focus="all"):
    """Use the same snapshot as the map. Frame zero is an initial state, not an action."""
    n = session.cursor
    finished = session.attempt.finished is not None
    first = 1 if finished else max(1, n - WINDOW + 1)
    steps = list(range(first, n + 1))
    counts = [0] * len(ACTIONS)
    # Seed the window preceding the leftmost visible point, including batched steps.
    for frame in session.frames[max(1, first - WINDOW + 1) : first]:
        counts[frame.action] += 1
    shares = [[] for _ in ACTIONS]
    details = []
    event_steps, symbols, colors, event_text = [], [], [], []
    for t in steps:
        frame = session.frames[t]
        counts[frame.action] += 1
        if t > first and t > WINDOW:
            counts[session.frames[t - WINDOW].action] -= 1
        size = min(t, WINDOW)
        for action, count in enumerate(counts):
            shares[action].append(count / size)

        previous_floor = session.frames[t - 1].cell[0]
        offset = int(session.building.stage == 5)
        previous_floor += offset
        floor = frame.cell[0] + offset
        location = f"L{floor}" if floor >= 0 else "מחוץ לבניין"
        if floor != previous_floor:
            location = f"L{previous_floor} → {location}"
        result = RESULTS[frame.event]
        final_result = session.attempt.result if t == n else None
        if final_result == "step_limit":
            result += " · מכסת הצעדים הסתיימה"
        info = f"{location} · {ACTION_HE[frame.action]} · {result}"
        details.append(info)
        marker = event_marker(previous_floor - offset, frame, final_result)
        if marker:
            event_steps.append(t)
            symbols.append(marker[0])
            colors.append(marker[1])
            event_text.append(info)

    fig = go.Figure()
    for action, label in DIRECTIONS:
        color, dash = LINE_STYLES[action]
        fig.add_scatter(
            name=label,
            x=steps,
            y=shares[action],
            text=details,
            visible=focus in ("all", str(action)),
            mode="markers" if n == 1 else "lines",
            line=dict(color=color, width=2.6, dash=dash),
            marker=dict(color=color, size=7),
            hovertemplate=f"<b>{label} · %{{y:.1%}}</b><br>צעד %{{x}}<br>%{{text}}<extra></extra>",
        )
    fig.add_scatter(
        name="אירועי משחק",
        x=event_steps,
        y=[0.5] * len(event_steps),
        yaxis="y2",
        mode="markers",
        showlegend=False,
        cliponaxis=False,
        text=event_text,
        marker=dict(symbol=symbols, color=colors, size=10, line=dict(color="white", width=1)),
        hovertemplate="<b>צעד %{x}</b><br>%{text}<extra></extra>",
    )
    ticks = list(range(5)) if n < 5 else [first + round(i * (n - first) / 4) for i in range(5)]
    fig.update_layout(
        template="none",
        height=290,
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font=dict(family="Arial, sans-serif", size=13, color="#263a41"),
        margin=dict(l=63, r=17, t=6, b=47),
        hovermode="closest",
        hoverlabel=dict(bgcolor="#ffffff", font=dict(color="#192e34", size=13)),
        showlegend=False,
        xaxis=dict(
            title="צעד במשחק",
            range=[0 if first == 1 else first - 0.5, max(4, n + 0.5)],
            tickvals=ticks,
            tickformat="d",
            fixedrange=True,
        ),
        yaxis=dict(
            title="שכיחות הבחירה",
            domain=[0, 0.84],
            range=[-0.015, 1.015],
            tickvals=[0, 0.25, 0.5, 0.75, 1],
            tickformat=".0%",
            fixedrange=True,
            gridcolor="#dce5e4",
            zeroline=False,
        ),
        yaxis2=dict(domain=[0.89, 1], range=[0, 1], visible=False, fixedrange=True),
    )
    fig.add_annotation(
        xref="paper",
        yref="y2",
        x=0,
        y=0.5,
        xanchor="right",
        xshift=-5,
        text="אירועים",
        font=dict(size=11, color="#54666c"),
        showarrow=False,
    )
    if finished:
        model = NAMES.get(session.method, session.method)
        fig.update_layout(
            title=dict(text=f"סיכום המשחק · {n} צעדים", x=0.98, xanchor="right", font=dict(size=16)),
            margin_t=40,
            height=335,
            dragmode="zoom",
            xaxis_range=[0.5, n + 0.5],
            xaxis_fixedrange=False,
            xaxis_tickvals=None,
            xaxis_nticks=6,
            xaxis_minallowed=0.5,
            xaxis_maxallowed=n + 0.5,
            xaxis_dtick=1 if n < 6 else None,
            meta=dict(
                building=session.building.name,
                model=model,
                steps=n,
                outcome=LABELS[session.attempt.result],
                filename=f"sonexaII_{session.building.name.replace(' ', '_')}_{session.method}_{n}_steps",
            ),
        )
    if not n:
        fig.add_annotation(
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.43,
            showarrow=False,
            text="הגרף יתמלא בצעד הראשון",
            bgcolor="white",
        )
    return fig
