"""Experiment summary, complete evaluation paths, fitted values and training traces."""

from contextlib import contextmanager
from io import TextIOWrapper
from statistics import mean
from time import perf_counter

import orjson

from agents.model_catalog import NAMES
from agents.navigation import key, rollout
from environment.building import ACTIONS, Rules, State
from environment.building import COURSE_BUILDINGS as BUILDINGS
from environment.missions import OUTCOMES, encode_frames, falls, outcome
from paths import POLICY_DIR

ARCHIVE = "course_training_records.zip"
REPORT = "course_report.txt"
POLICIES = "course_policies.json"
TRACE_GUIDE = """UTF-8 records. State = floor,row,column,signed stair countdown,lava history.
Negative countdown means closed. Lava uses two bits per tile in the order listed for each map.
REAL and PLAN are individual backups. \
EPISODE records give the outcome, elapsed wall seconds and zero game points during training.
An unfinished training-budget tail is identified as in_progress and has no score.
"""


def bundled_policies():
    from environment.building import CUBE

    project = orjson.loads((POLICY_DIR / POLICIES).read_bytes())
    project["buildings"][CUBE.name] = orjson.loads((POLICY_DIR / "cube_policies.json").read_bytes())["policy"]
    return project


state_code = key


class TrainingTrace:
    def __init__(self, stream):
        self.stream = stream
        self.episode = 1
        stream.write(
            "kind\ttick\tepisode\ts\ta\ts_next\tr\tblocked_or_age\tbonus\ttarget\tQ_before\t"
            "Q_after\tterminal\n"
        )

    def record(self, kind, tick, s, a, nxt, reward, flag, bonus, target, before, after, done):
        self.stream.write(
            f"{kind}\t{tick}\t{self.episode}\t{key(s)}\t{ACTIONS[a]}\t{key(nxt)}\t{reward:g}\t"
            f"{int(flag)}\t{bonus!r}\t{target!r}\t{before!r}\t{after!r}\t{int(done)}\n"
        )

    def event(self, kind, **data):
        self.stream.write(
            kind + "\t" + orjson.dumps(data, default=tuple, option=orjson.OPT_NON_STR_KEYS).decode() + "\n"
        )

    def decision(self, u, guided, pending):
        self.event(
            "DECISION",
            tick=u.tick,
            episode=self.episode,
            state=u.state,
            action=u.action,
            next_state=u.hop.next_state,
            entered=u.hop.entered,
            event=u.hop.event,
            reward=u.hop.reward,
            blocked=u.hop.blocked,
            terminal=u.hop.done,
            guided=guided,
            exploring=u.exploring,
            epsilon=u.eps,
            next_epsilon=u.next_eps,
            visits=u.visits,
            q_before=u.before,
            q_after=u.after,
            policy_before=u.prob_before,
            policy_after=u.prob_after,
            direct=u.direct,
            target=u.target,
            pending=pending,
        )


@contextmanager
def archive_trace(archive, world, method):
    with archive.open(f"{world.name}/{NAMES[method]}.txt", "w", force_zip64=True) as raw:
        with TextIOWrapper(raw, encoding="utf-8") as stream:
            yield TrainingTrace(stream)


def fitted_rl(learner):
    lines = ["state\taction\tQ_final\tgreedy\tvisits\tmodel_next_reward_terminal\tlast_real_or_discovery"]
    for s, values in learner.q.items():
        best = learner.greedy(s)[0]
        for a in learner.building.actions(s):
            m = learner.model.get(s, {}).get(a)
            model = f"{key(m[0])}/{m[1]:g}/{int(m[2])}" if m else "-"
            lines.append(
                f"{key(s)}\t{ACTIONS[a]}\t{values[a]:.9g}\t{int(a==best)}\t"
                f"{learner.visits[s,a]}\t{model}\t{learner.last_real.get((s,a),'-')}"
            )
    return "\n".join(lines)


def evaluate(world, method, profile):
    cases = [
        (Rules(), p, 7, State(world.start, c)) for p, c in enumerate((-5, -4, -3, -2, -1, 5, 4, 3, 2, 1))
    ]
    if world.stage >= 3:
        cases.extend((Rules(5, True), i, seed, None) for i, seed in enumerate(range(71, 76)))
    for rules, case, seed, start in cases:
        t = perf_counter()
        frames = rollout(world, method, profile, rules, seed, start)
        yield rules, case, seed, frames, perf_counter() - t


def write_report(path, profiles, seed, steps, archive):
    data = {}
    benchmarks = {name: list(evaluate(world, "BFS", {})) for name, world in BUILDINGS.items()}
    for name, b in BUILDINGS.items():
        for method in NAMES:
            data[name, method] = list(evaluate(b, method, profiles[name]))
    with path.open("w", encoding="utf-8") as out:
        out.write(
            f"sonexaII | דוח ניסוי | ארבע מפות, {len(NAMES)} שיטות, זרע {seed}, עד {steps:,} צעדי אימון לכל"
            " סוכן RL בכל מפה\n"
        )
        out.write(
            "עמודת evaluation_points משווה תוצאות ניסוי לפי ‎+2 להצלחה ו־‎−2 לכישלון. מד Points האישי מתעדכן"
            " רק במשחק אמיתי. זמני ההערכה הם זמני ביצוע בפועל במחשב, בשניות. בממשק נמדד זמן המשימה"
            " האינטראקטיבית.\n"
        )
        out.write(
            "בכל מפה נבדקו עשרה היסטי שעון קבוע. מופע הבדיקה 0 מתחיל בחמישה צעדים סגורים. במפות 3–4 נבדקו גם"
            " חמישה זרעים לשעון האקראי.\n"
        )
        out.write(
            "building\tmodel\tclock\truns\tsuccess\tdestroyed\tstep_limit\tevaluation_points\t"
            "mean_steps_success\tmean_sec_success\tmean_reward_all\tblocked_all\t"
            "mean_steps_above_BFS_success\n"
        )
        for (name, m), runs in data.items():
            for random in sorted({r.random_clock for r, *_ in runs}):
                batch = [
                    (frames, sec, outcome(BUILDINGS[name], frames))
                    for r, _, _, frames, sec in runs
                    if r.random_clock == random
                ]
                wins = [(f, t) for f, t, o in batch if o == "success"]
                stats = (
                    f"{mean(len(f)-1 for f,t in wins):.2f}\t{mean(t for f,t in wins):.6f}"
                    if wins
                    else "NA\tNA"
                )
                outcomes = [o for f, t, o in batch]
                avg_reward = mean(sum(f.reward for f in frames[1:]) for frames, _, _ in batch)
                blocked = sum(f.blocked for frames, _, _ in batch for f in frames[1:])
                references = {
                    (r.random_clock, case, sd): len(frames) - 1 for r, case, sd, frames, _ in benchmarks[name]
                }
                gaps = [
                    len(frames) - 1 - references[r.random_clock, case, sd]
                    for r, case, sd, frames, _ in runs
                    if r.random_clock == random and frames[-1].event == "success"
                ]
                extra = f"{mean(gaps):.2f}" if gaps else "NA"
                out.write(
                    f"{name}\t{NAMES[m]}\t{'random 4–8' if random else 'fixed 5'}\t{len(batch)}\t"
                    f"{len(wins)}\t{outcomes.count('destroyed')}\t"
                    f"{outcomes.count('step_limit')}\t{sum(OUTCOMES[o] for o in outcomes)}\t"
                    f"{stats}\t{avg_reward:.3f}\t{blocked}\t{extra}\n"
                )
        out.write(
            "\n[Methods]\n"
            + ", ".join(NAMES.values())
            + ". Demo RL runs mix guided and exploratory episodes. Random Forest and the five-hidden-layer"
            " next-action network learn from route demonstrations. Full transition, policy, planning and"
            " return updates are in the accompanying archive.\n"
        )
        out.write(
            "Paths use [action,floor,row,col,signed_clock,lava_history,event,reward,entered_tile]. Action"
            " order: " + str(ACTIONS) + "\n"
        )
        for name, b in BUILDINGS.items():
            out.write(f"{name}\t{b.size}x{b.size}\tlimit={b.limit}\tlava_bits={list(b.lava_index)}\n")
        out.write(
            "\n[All evaluation missions and complete trajectories]\n"
            "building\tmethod\trandom_clock\tcase\tseed\toutcome\t"
            "evaluation_points\tsteps\tseconds\tfall_count\tpath\n"
        )
        for (name, m), runs in data.items():
            for rules, case, s, frames, seconds in runs:
                result = outcome(BUILDINGS[name], frames)
                out.write(
                    f"{name}\t{NAMES[m]}\t{int(rules.random_clock)}\t{case}\t{s}\t{result}\t"
                    f"{OUTCOMES[result]}\t{len(frames)-1}\t{seconds:.8f}\t{falls(frames)}\t"
                    f"{encode_frames(frames)}\n"
                )
        out.write("\n[Fitted parameters and supervised examples]\n")
        for filename in archive.namelist():
            if "/fit_" in filename:
                out.write("\n[" + filename + "]\n")
                out.write(archive.read(filename).decode() + "\n")
    return data
