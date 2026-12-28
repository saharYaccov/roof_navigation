"""Course diagnostics for the actual transition, including stochastic clock changes."""

from random import Random

from agents.navigation import rollout
from agents.rl_agent import GAMMA, epsilon
from environment.building import ACTIONS


def course_readout(session, saved=None):
    b = session.building
    f = session.frames[session.cursor]
    rows = []

    def row(symbol, label, value):
        rows.append(f'<tr><th dir="ltr">{symbol}</th><td>{label}</td><td><bdi>{value}</bdi></td></tr>')

    row("Sₜ", "מצב הקובייה" if b.stage == 5 else "מצב נוכחי (מיקום, שעון, זיכרון לבה)", f.state)
    row("A(S)", "פעולות אפשריות", ", ".join(ACTIONS[a] for a in b.actions(f.state)) or "סיום")
    row("γ", "מקדם היוון", GAMMA)
    if b.lava_index:
        row(
            "h",
            "כניסות שנרשמו לאריחי לבה",
            ", ".join(
                f"{cell} × {b.visits(cell,f.state.lava)}"
                for cell in b.lava_index
                if b.visits(cell, f.state.lava)
            )
            or "0",
        )
    if session.cursor:
        prev = session.frames[session.cursor - 1]
        row("Sₜ → Sₜ₊₁", "המעבר שהוצג", f"{prev.state} → {f.state}")
        row("Aₜ", "פעולה", ACTIONS[f.action])
        row("Rₜ₊₁", "תגמול הסביבה", f.reward)
        cube = b.stage == 5
        row(
            "p(s′|s,a)",
            "הסתברות המעבר שנצפה",
            (
                1 / 36
                if f.event == "cube_turn"
                else 0.2 if session.rules.random_clock and abs(prev.phase) == 1 else 1.0
            ),
        )
        if session.mode == "learn":
            u = session.updates[-1]
            row("π(a|s)", "הסתברות בחירת הפעולה לפני העדכון", f"{u.prob_before[u.action]:.2%}")
            row("Q(s,a)", "ערך הפעולה לפני ואחרי", f"{u.before[u.action]:.3f} → {u.after[u.action]:.3f}")
            pi = session.learner.policy(prev.state, epsilon(session.learner.ticks))
            row(
                "ΣπQ",
                "אומדן ערך המצב מתוך טבלת הסוכן",
                f"{sum(p*session.learner.q[prev.state][a] for a,p in pi.items()):.3f}",
            )
        rules = session.rules
        if session.mode == "learn":
            probabilities = session.learner.policy(prev.state, epsilon(session.learner.ticks))
        else:
            probabilities = {f.action: 1.0}
        pr = {}
        r_mean = 0.0
        for a, prob in probabilities.items():
            hop = b.step(prev.state, a, rules, Random(0))
            r_mean += prob * hop.reward
            if cube and hop.event == "cube_turn":
                from environment.cube_rules import turn

                states = [
                    hop.next_state._replace(
                        cell=turn(hop.entered, r - l),
                        orientation=(prev.state.orientation + r - l) % 4,
                        right=r,
                        left=l,
                    )
                    for r in range(1, 7)
                    for l in range(1, 7)
                ]
            elif rules.random_clock and abs(prev.phase) == 1:
                sign = 1 if prev.phase < 0 else -1
                states = [hop.next_state._replace(clock=sign * d) for d in range(4, 9)]
            else:
                states = [hop.next_state]
            for nxt in states:
                observation = (nxt.cell, nxt.orientation) if cube else nxt
                pr[observation] = pr.get(observation, 0.0) + prob / len(states)
        label = "התפלגות המיקום וכיוון המשטח לאחר הצעד" if cube else "התפלגות המצבים הבאים לפי מדיניות הצעד"
        row(
            "P<sup>π</sup>(s,·)",
            label,
            " · ".join(
                f"{s[0]} / {90*s[1]}°: {p:.1%}" if cube else f"{s.cell}/{s.clock}/{s.lava}: {p:.1%}"
                for s, p in pr.items()
                if p > 0
            ),
        )
        row("r<sup>π</sup>(s)", "תגמול מיידי צפוי לפי המדיניות", f"{r_mean:+.3f}")
        if b.stage <= 2 and not rules.random_clock:
            # One stair per interface and no fall mechanics: shortest safe paths are optimal.
            def best_value(state):
                if state.cell == b.goal:
                    return 0.0
                # Use the full route including waits for arbitrary user-selected intervals.
                ref = rollout(b, "BFS", {}, rules, 0, state)
                return sum(GAMMA**i * t.reward for i, t in enumerate(ref[1:]))

            vstar = best_value(prev.state)
            row("v*(s)", "ערך מיטבי מהמצב לפני ההחלטה", f"{vstar:+.3f}")
            row("q*(s,a)", "ערך מיטבי אחרי הפעולה שנבחרה", f"{f.reward+GAMMA*best_value(f.state):+.3f}")
            optimal = []
            for a in b.actions(prev.state):
                h = b.step(prev.state, a, rules, Random(0))
                if abs(h.reward + GAMMA * best_value(h.next_state) - vstar) < 1e-8:
                    optimal.append(ACTIONS[a])
            row("A*(s)", "פעולות מיטביות במצב ההחלטה", " / ".join(optimal))
        if session.frames[-1].event in ("success", "destroyed", "step_limit"):
            g = sum(GAMMA**i * frame.reward for i, frame in enumerate(session.frames[session.cursor :]))
            row("Gₜ", "תשואה מהוונת עד סיום המשימה", f"{g:.3f}")
            if session.mode == "replay" and session.method != "DFS" and not rules.random_clock:
                row(
                    "v<sup>π</sup>(s) = q<sup>π</sup>(s,a)",
                    "ערך המדיניות הקפואה עבור הפעולה שביצעה בשחזור הדטרמיניסטי",
                    f"{g:.3f}",
                )
        row(
            "Hₜ",
            "פעולות אחרונות",
            " → ".join(
                ACTIONS[x.action] for x in session.frames[max(1, session.cursor - 4) : session.cursor + 1]
            ),
        )
    return '<div class="readout" dir="rtl"><table>' + "".join(rows) + "</table></div>"
