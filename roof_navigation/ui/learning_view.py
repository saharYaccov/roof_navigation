"""Hebrew telemetry and KaTeX descriptions for actual online updates."""

from matplotlib.figure import Figure

from agents.model_catalog import PLANNERS
from agents.rl_agent import ALPHA, GAMMA, KAPPA, PLANNING_STEPS, epsilon
from environment.cube_rules import CubeState

ACTION_HE = ("עלייה", "מזרחה", "צפונה", "דרומה", "מערבה", "ירידה", "המתנה")
DIRECTIONS = (
    (2, "↑ למעלה"),
    (3, "↓ למטה"),
    (1, "→ ימינה"),
    (4, "← שמאלה"),
    (0, "עלייה בקומה"),
    (5, "ירידה בקומה"),
    (6, "המתנה"),
)


def number(value):
    return f'<bdi dir="ltr">{value}</bdi>'


from agents.mcts import EXPLORATION, HORIZON, SIMULATIONS


def diagnostics(method, update, episode_reward):
    n = PLANNING_STEPS if method in PLANNERS else 0
    params = f"α = {ALPHA:.2f}　 γ = {GAMMA:.2f}　 n = {n}"
    if method == "MCTS":
        params += f"　 UCT: {SIMULATIONS} simulations, horizon {HORIZON}, c = {EXPLORATION}"
    if method == "Plus":
        params += f"　 κ = {KAPPA:.3f}"
    intro = f'<div class="readout" dir="rtl"><h3>העדכון האחרון</h3><p>הגדרות האימון　{number(params)}</p>'
    if update is None:
        return intro + (
            "<p>טבלת Q באימון החי מתחילה באפס. בצעד הראשון כל הפעולות האפשריות שוות בסיכוייהן. לחצו על צעד"
            " קדימה או על הפעלה כדי לראות את המדידה הראשונה.</p></div>"
        )
    u = update
    a = u.action
    detail = (
        f"<p>פעולה אמיתית {number(u.tick)} · מצב ההחלטה {number(str(u.state[0]))} · מופע {u.state[1]}"
        f' · {ACTION_HE[a]} · {"דגימת חקר" if u.exploring else "בחירה גרידית"} · {u.visits} ביקורים בזוג המצב'
        " והפעולה</p>"
        '<div class="measurements">'
    )

    def metric(label, val):
        return f"<div><small>{label}</small><strong>{number(val)}</strong></div>"

    detail += metric("תגמול הצעד", f"{u.hop.reward:+.2f}")
    detail += metric("תגמול מצטבר במסלול", f"{episode_reward:+.2f}")
    if method in ("MC", "MCTS"):
        detail += metric("עדכון ערכים", "בסוף האפיזודה לפי התשואה")
    elif method == "Double":
        detail += metric("יעד לטבלה שנבחרה", f"{u.target:+.3f}")
        detail += metric("ממוצע שתי הטבלאות", f"{u.direct:+.3f}")
    else:
        detail += metric("יעד העדכון", f"{u.target:+.3f}")
        detail += metric("שגיאת TD", f"{u.target-u.before[a]:+.3f}")
        detail += metric("Q אחרי העדכון הישיר", f"{u.direct:+.3f}")
    detail += metric("הסתברות החקר בצעד", f"{u.eps:.6f}")
    detail += "</div>"
    detail += (
        f'<p>רכיבי התגמול　עלות צעד {number("−1")} · קנס חסימה {number("−0.25" if u.hop.blocked else "0")} ·'
        f' בונוס גג {number("+20" if u.hop.event=="success" else "0")} · קנס השמדה'
        f' {number("−60" if u.hop.event=="destroyed" else "0")}.</p>'
    )
    rows = []
    for b in u.prob_before:
        chosen = ' class="chosen"' if a == b else ""
        rows.append(
            f'<tr{chosen}><td>{ACTION_HE[b]}{" ●" if a==b else ""}</td>'
            f'<td>{number(f"{u.before[b]:+.3f}")}</td><td>{number(f"{u.after[b]:+.3f}")}</td>'
            f'<td>{number(f"{100*u.prob_before[b]:.1f}%")}</td>'
            f'<td>{number(f"{100*u.prob_after[b]:.1f}%")}</td></tr>'
        )
    detail += (
        "<h3>מדיניות במצב שבו נבחרה הפעולה</h3><table><thead><tr><th>פעולה</th><th>Q לפני</th><th>Q אחרי</th>"
        "<th>מדיניות לפני</th><th>מדיניות אחרי</th></tr></thead>"
        f'<tbody>{"".join(rows)}</tbody></table>'
        "<p>העמודה האחרונה מחושבת לאותו מצב אחרי כל עדכוני הצעד, עם הסתברות החקר של הצעד הבא.</p>"
    )
    if method == "ReplayQ" and u.planned:
        detail += f"<p>נדגמו {n} מעברים מהזיכרון. יעד העדכון האחרון {u.planned.target:.3f}.</p>"
    elif u.planned is not None:
        last = u.planned
        detail += (
            f"<h3>המודל והתכנון</h3><p>המודל שמר מהמפגש האמיתי את המצב הבא "
            f"{number(str(u.hop.next_state))}, תגמול {number(u.hop.reward)} וסיום "
            f'{"כן" if u.hop.done else "לא"}.</p><p>עדכון מדומה {n} מתוך {n} · '
            f"מצב {number(str(last.state))} · {ACTION_HE[last.action]} · מצב הבא לפי המודל "
            f'{number(str(last.next_state))} · תגמול מודל {number(f"{last.model_reward:+.2f}")}'
            f' · יעד תכנון {number(f"{last.target:+.3f}")}.</p>'
        )
        if method == "Plus":
            detail += (
                f"<p>גיל הפעולה המדומה {number(last.age)} צעדים · בונוס חקר "
                f'{number(f"{last.bonus:+.5f}")} · תגמול כולל בתכנון '
                f'{number(f"{last.model_reward+last.bonus:+.5f}")}.</p>'
            )
    return intro + detail + "</div>"


def history_plot(history):
    fig = Figure(figsize=(9, 3.7), dpi=95, facecolor="#f6f8f7")
    axes = fig.subplots(3, 1, sharex=True)
    fig.subplots_adjust(left=0.075, right=0.98, top=0.96, bottom=0.14, hspace=0.34)
    updates = list(history)
    ticks = [u.tick for u in updates]

    def line(ax, ys, label, color):
        ax.plot(ticks, ys, color=color, lw=1.7, marker=".", ms=4, label=label)

    line(axes[0], [u.before[u.action] for u in updates], "Q before", "#7b8a9e")
    line(axes[0], [u.after[u.action] for u in updates], "Q after", "#176656")
    line(axes[1], [u.prob_before[u.action] for u in updates], "P(action)", "#4550ad")
    line(axes[1], [u.eps for u in updates], "epsilon", "#a15d2a")
    line(axes[2], [u.hop.reward for u in updates], "reward", "#24698c")
    line(axes[2], [-0.25 * int(u.hop.blocked) for u in updates], "blocking penalty", "#a24258")
    axes[1].set_ylim(-0.08, 1.08)
    axes[-1].set_xlabel("Real training step", fontsize=9)
    for ax, title in zip(axes, ("Q", "P", "Reward")):
        ax.set_ylabel(title, fontsize=8)
        ax.grid(axis="y", color="#dce5e1", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
        ax.legend(loc="upper left", ncol=2, fontsize=7, framealpha=0.85)
    if len(ticks) == 1:
        axes[0].set_xlim(ticks[0] - 0.5, ticks[0] + 0.5)
    return fig


def equations(method):
    if method == "MCTS":
        return "\n\n".join(
            (
                "### Monte Carlo Tree Search · UCT",
                (
                    f"בכל החלטה מחפשים בעץ בעזרת {SIMULATIONS} סימולציות של חוקי הבניין, עד עומק {HORIZON}. לאחר"
                    " הרחבה ממשיכים בסימולציית מסלול עד לאופק."
                ),
                r"$$a_{UCT}=\arg\max_a \left[\bar G(s,a)+c\sqrt{\frac{\ln N(s)}{N(s,a)}}\right],\quad c=1.4$$",
                r"$$G=\sum_{k=0}^{h-1}r_{t+k+1}+V_{leaf},\quad \bar G(s,a)=W(s,a)/N(s,a)$$",
                (
                    "במצב סופי ערך ההמשך הוא אפס. בקצה האופק הוא 20 פחות המרחק המרחבי לגג, בהנחת מדרגות פתוחות."
                    " כל מעבר בסימולציה עצמה משתמש בשעון ובמצב הלבה."
                ),
                (
                    r"$$a_{game}=\arg\max_a N(s_0,a),\quad"
                    r" \pi_{train}(a|s)=(1-\epsilon)\mathbf{1}_{a=a_{game}}+\epsilon/|A(s)|$$"
                ),
                (
                    r"$$G_t^{real}=r_{t+1}+0.97G_{t+1}^{real},\quad Q(s_t,a_t)\leftarrow"
                    r" Q(s_t,a_t)+0.2[G_t^{real}-Q(s_t,a_t)]$$"
                ),
                (
                    "ערכי הפעולות שנלמדו מאפיזודות אמיתיות מעניקים עדיפות להרחבת פעולה בשורש. בסיום החיפוש נבחר"
                    " הענף שבוקר הכי הרבה."
                ),
            )
        )
    terms = [
        (
            "מצב ושעון הבניין",
            (
                r"s=(z,r,c,k,h),\quad d\in\{1,\dots,20\}\ \mathrm{or}\ d\sim U\{4,5,6,7,8\},\quad"
                r" k<0:\mathrm{closed},\ k>0:\mathrm{open}"
            ),
        ),
        (
            "תגמול אמיתי. עלות הצעד ומחיר החסימה קבועים, והסכום תלוי במה שקרה",
            (
                r"r=-1-0.25\,\mathbf{1}_{\rm blocked}+20\,\mathbf{1}_{\rm roof}-60\,\mathbf{1}_{\rm"
                r" destroyed},\qquad R_{\rm trip}=\sum_i r_i"
            ),
        ),
        ("תשואה מהוונת מהצעד הנבחר עד הגג", r"G_t=\sum_{j=0}^{T-t-1}\gamma^j R_{t+j+1}"),
        (
            "ערכי פעולה ומצב של המדיניות המוצגת, לפי משוואת בלמן בתוחלת על מצבי ההמשך",
            (
                r"q^\pi(s,a)=r(s,a)+\gamma\sum_{s'}p(s'|s,a)v^\pi(s'),\qquad v^\pi(s)=\sum_{a\in"
                r" A(s)}\pi(a\mid s)q^\pi(s,a),\quad v^\pi(s_{\rm roof})=0"
            ),
        ),
        (
            "הערך המיטבי והפעולות שמשיגות אותו",
            (
                r"q^*(s,a)=r(s,a)+\gamma\sum_{s'}p(s'|s,a)v^*(s'),\quad v^*(s)=\max_{a\in A(s)}q^*(s,a),\quad"
                r" A^*(s)=\arg\max_{a\in A(s)}q^*(s,a)"
            ),
        ),
        ("לוח החקר, לפי מספר הצעדים האמיתיים שכבר הושלמו", r"\epsilon_j=0.30-0.25\min(j/30000,1)"),
        (
            "מדיניות ההתנהגות. מחלקים שוויון בין כל הפעולות הגרידיות, בתוך מסכת הפעולות הקבועה",
            (
                r"G(s)=\arg\max_{b\in A(s)}Q(s,b),\quad \pi_j(a\mid"
                r" s)=\frac{\epsilon_j}{|A(s)|}+(1-\epsilon_j)\frac{\mathbf{1}_{a\in G(s)}}{|G(s)|}"
            ),
        ),
        (
            "יעד הלמידה ושגיאת החיזוי. d שווה 1 בהגעה לגג או בהשמדה. חיתוך מסלול בזמן אינו סיום המשימה",
            r"y=\begin{cases}r&d=1\\r+\gamma\max_{b\in A(s')}Q(s',b)&d=0\end{cases},\qquad \delta=y-Q(s,a)",
        ),
        (
            "ערך הפעולה שנלמד ומונה הביקורים האמיתיים",
            (
                r"Q(s,a)\leftarrow Q(s,a)+\alpha\delta,\quad N(s,a)\leftarrow N(s,a)+1,\quad"
                r" \alpha=0.20,\ \gamma=0.97"
            ),
        ),
    ]
    alternatives = {
        "Sarsa": (
            "הפעולה הבאה נדגמת ומבוצעת בפועל",
            r"y=r+\gamma(1-d)Q(s',a'),\quad a'\sim\pi_\epsilon(\cdot\mid s')",
        ),
        "Expected": ("יעד בתוחלת לפי המדיניות", r"y=r+\gamma(1-d)\sum_b\pi_\epsilon(b\mid s')Q(s',b)"),
        "Double": (
            "נבחרת טבלה באקראי. הטבלה השנייה מעריכה את הפעולה",
            r"y=r+\gamma(1-d)Q_j(s',\arg\max_b Q_i(s',b)),\quad i\ne j",
        ),
        "MC": ("תשואה עד סוף האפיזודה לכל ביקור", r"G_T=0,\quad G_t=r_{t+1}+\gamma G_{t+1}"),
    }
    if method in alternatives:
        terms[-2] = alternatives[method]
    if method == "Double":
        terms[-1] = (
            "עדכון הטבלה שנבחרה ומדיניות לפי הממוצע",
            r"Q_i\leftarrow Q_i+\alpha(y-Q_i),\quad Q=(Q_1+Q_2)/2",
        )
    if method == "MC":
        terms[-1] = (
            "עדכון לכל ביקור בסיום האפיזודה",
            r"Q(s_t,a_t)\leftarrow Q(s_t,a_t)+\alpha[G_t-Q(s_t,a_t)]",
        )
    if method == "ReplayQ":
        terms.append(
            (
                "עשר דגימות חוזרות ממאגר של עד 2,048 מעברים",
                r"(s,a,r,s',d)\sim U(\mathcal{D}),\quad |\mathcal{D}|\le 2048",
            )
        )
    if method in ("Dyna", "Plus"):
        terms.append(
            (
                "מודל המעברים הנלמד. כל תצפית מחליפה את הקודמת עבור אותו זוג",
                (
                    r"\widehat M(s,a)\leftarrow(s',r,d),\qquad (\tilde s',\hat r,\hat d)=\widehat M(\tilde"
                    r" s,\tilde a)"
                ),
            )
        )
        if method == "Plus":
            terms.append(
                (
                    (
                        "גיל פעולה ובונוס חקר. זמן הביקור מתעדכן רק בניסיון אמיתי. לפעולה שטרם נוסתה משתמשים בזמן"
                        " גילוי המצב"
                    ),
                    (
                        r"\tau_t(s,a)=t-t_{\rm last}(s,a),\quad b_t=\kappa\sqrt{\tau_t},\quad r_{\rm plan}=\hat"
                        r" r+b_t,\quad\kappa=0.002"
                    ),
                )
            )
        else:
            terms.append(("תגמול במעבר מדומה", r"r_{\rm plan}=\hat r"))
        terms.append(
            (
                "עדכון תכנון. דוגמים מצב ממודל הסוכן ופעולה מאותו מצב",
                (
                    r"y_{\rm plan}=\begin{cases}r_{\rm plan}&\hat d=1\\r_{\rm plan}+\gamma\max_b Q(\tilde"
                    r" s',b)&\hat d=0\end{cases}"
                ),
            )
        )
        terms.append(
            (
                "אותה טבלת ערכים מקבלת עשרה עדכונים מדומים לכל פעולה אמיתית",
                (
                    r"Q(\tilde s,\tilde a)\leftarrow Q(\tilde s,\tilde a)+\alpha[y_{\rm plan}-Q(\tilde s,\tilde"
                    r" a)],\quad n=10"
                ),
            )
        )
    return "### משוואות המודל\n\n" + "\n\n".join(
        f"**{i}. {description}**\n\n$$\n{formula}\n$$" for i, (description, formula) in enumerate(terms, 1)
    )


def direction_table(session):
    """Distribution of the *next* action in the state currently shown on the map."""
    frame = session.frames[session.cursor]
    state = frame.state
    if (
        session.mode == "learn"
        and frame.event not in ("success", "destroyed", "step_limit")
        and session.cursor < session.building.limit
    ):
        learner = session.learner
        probabilities = learner.policy(state, epsilon(learner.ticks))
        note = (
            "ההסתברויות הן לבחירת הפעולה הבאה בלבד."
            if session.building.stage == 5
            else (
                "ההסתברויות הן לבחירת הפעולה הבאה. ליד פתח מדרגות הסוכן יכול לנסות לעלות או לרדת גם כשהגרם"
                " חסר."
            )
        )
    elif session.mode == "game" and session.next_action is not None:
        probabilities = {session.next_action: 1.0}
        note = "הפעולה שהסוכן עומד לבצע לפי המדיניות שלו במשחק."
    elif session.mode == "replay" and session.cursor + 1 < len(session.frames):
        probabilities = {session.frames[session.cursor + 1].action: 1.0}
        note = "בשחזור מוצגת הבחירה הדטרמיניסטית הבאה במסלול."
    else:
        probabilities = None
        note = "המסלול הסתיים. אין פעולה הבאה במיקום זה."
    headers = "".join(f'<th scope="col">{label}</th>' for _, label in DIRECTIONS)
    values = "".join(
        "<td>—</td>" if probabilities is None else f"<td><bdi>{100*probabilities.get(a,0.):.2f}%</bdi></td>"
        for a, _ in DIRECTIONS
    )
    if isinstance(state, CubeState):
        headers += '<th scope="col"><bdi>E</bdi> · תקציב הגג</th>'
        if state.roof_budget < 0:
            values += f"<td><bdi>{state.lower_steps // 2}</bdi><br><small>זמני</small></td>"
        else:
            remaining = state.roof_budget - state.roof_steps
            values += f"<td><bdi>{state.roof_budget}</bdi><br><small>נותרו {remaining}</small></td>"
        note += " תקציב הגג נקבע בעלייה הראשונה לשכבה 3 לפי מחצית הצעדים שנעשו בשכבות 1 ו־2, בעיגול מטה."
    return (
        '<div class="readout direction-table" dir="rtl"><table><caption>הסתברות לכל כיוון ·'
        " <bdi>π(a|s)</bdi></caption>"
        f"<thead><tr>{headers}</tr></thead><tbody><tr>{values}</tr></tbody></table><p>{note}</p></div>"
    )


def comparison_plot(runs):
    from agents.model_catalog import NAMES, RL_NAMES, SUPERVISED_LABELS

    fig = Figure(figsize=(11, 5.5), dpi=100, layout="constrained")
    axes = fig.subplots(2, 2, sharex="col", sharey="row", gridspec_kw={"width_ratios": [3, 1]})
    for column, methods in enumerate((RL_NAMES, SUPERVISED_LABELS)):
        end = 0.0
        for method in methods:
            if method not in runs:
                continue
            run = runs[method]
            t = run["seconds"]
            end = max(end, t[-1])
            label = NAMES[method]
            for ax, values in zip(axes[:, column], (run["distance"], range(len(t)))):
                (line,) = ax.plot(t, values, label=label, lw=1.25)
                if values[-1] is not None:
                    marker = "o" if run["outcome"] == "success" else "x"
                    ax.plot(t[-1], values[-1], marker, color=line.get_color(), markersize=5)
        axes[0, column].set_xlim(0, end if end else 1)
        axes[0, column].set_title(("Reinforcement learning", "Supervised models")[column], fontsize=10)
        axes[1, column].set_xlabel("Evaluation time (seconds)")
        for ax in axes[:, column]:
            ax.grid(alpha=0.2)
            ax.tick_params(labelsize=8)
            ax.ticklabel_format(axis="x", style="plain", useOffset=False)
    axes[0, 0].set_ylabel("Remaining grid steps")
    axes[1, 0].set_ylabel("Actions taken")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    other_handles, other_labels = axes[0, 1].get_legend_handles_labels()
    handles += other_handles
    labels += other_labels
    if handles:
        fig.legend(handles, labels, loc="outside lower center", ncol=4, fontsize=8)
    return fig
