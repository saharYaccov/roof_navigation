"""The downloadable text report of the current session."""

import gzip
import shutil
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

from agents.model_catalog import NAMES
from environment.building import CUBE
from environment.missions import best_game_runs, export_history, game_statistics, score
from training.reports import TRACE_GUIDE, fitted_rl, state_code
from training.training_metrics import weighted_scores
from ui.activity_log import append_activity


def export_session(session):
    append_activity(
        "REPORT_EXPORTED",
        building=session.building.name,
        method=session.method,
        mode=session.mode,
        seed=session.seed,
    )
    with session.run.lock if session.run else nullcontext():
        return _write_session(session)


def _write_session(session):
    if session.report_folder is None:
        session.report_folder = TemporaryDirectory(prefix="sonexaII-report-")
    world = session.building
    session.attempt.save(session, session.observed_frames())
    path = Path(session.report_folder.name) / f"sonexaII_{world.name.replace(' ','_')}_{session.method}.txt"
    with path.open("w", encoding="utf-8", newline="\n") as out:
        out.write(f"sonexaII | {world.name} | {NAMES[session.method]}\n")
        out.write(
            f"mode={session.mode}, seed={session.seed}, entry_phase={session.entry},"
            f" episode={session.episode}, cursor={session.cursor}\n"
        )
        out.write(
            f"span={session.rules.span}, random_clock={session.rules.random_clock},"
            f" result={session.attempt.result}, elapsed_seconds={session.attempt.elapsed():.6f},"
            f" game_points_total={score(world.name) if session.mode=='game' else 0}\n"
        )
        if world is CUBE:
            state = session.frames[session.cursor].state
            out.write(
                f"cube_lower_steps={state.lower_steps}, roof_budget={state.roof_budget},"
                f" roof_steps={state.roof_steps}, lower_limit={world.lower_limit}\n"
            )
        out.write("Action IDs: 0=UP, 1=E, 2=N, 3=S, 4=W, 5=DOWN, 6=WAIT.\n")
        if session.mode == "learn":
            out.write(f"Real interactions since last reset: {session.learner.ticks}\n")
            out.write(TRACE_GUIDE + "\n")
            if session.learner.trace:
                session.journal.flush()
                with gzip.open(session.journal.path, "rt", encoding="utf-8") as stream:
                    shutil.copyfileobj(stream, out)
            if session.comparison_summary:
                out.write("\n[Post-training tests at 1000x]\nmodel\tresult\tsteps\tseconds\n")
                for row in session.comparison_summary["results"]:
                    status = {True: "PASS", False: "FAIL", None: "NOT RUN"}[row["passed"]]
                    out.write(f"{row['label']}\t{status}\t{row['steps']}\t{row['seconds']}\n")
            out.write("\n[Current fitted parameters]\n" + fitted_rl(session.learner) + "\n")
        elif session.mode == "game":
            source = "saved session policy" if not session.project_policy else "project policy"
            if session.active_auto_steps is not None:
                source = f"automatic JSON training ({session.active_auto_steps:,} steps)"
            out.write(f"Scored game using {source}. Agent steps executed: {session.cursor}\n")
            stats, first, latest = game_statistics(world.name, session.rules, NAMES, include_latest=True)
            scores = weighted_scores(stats, {m: r["outcome"] for m, r in latest.items()})
            out.write(
                "\n[Shortest successful runs on this map and stair schedule]\n"
                "algorithm\tloaded_RL_training_min_steps\tgame_min_steps\tseconds_of_best_game\t"
                "first_success_seconds\tweighted_RL_score\n"
            )
            for method, best in best_game_runs(world.name, session.rules, NAMES).items():
                training = session.training_bests.get((world.name, method, session.rules))
                steps, seconds = (best[0], f"{best[1]:.6f}") if best else ("NA", "NA")
                out.write(
                    f"{NAMES[method]}\t{training if training is not None else 'NA'}\t{steps}\t"
                    f"{seconds}\t{first.get(method,'NA')}\t"
                    f"{scores[method] if scores[method] is not None else 'NA'}\n"
                )
        else:
            out.write(
                "Frozen-policy replay up to the displayed frame. State code ="
                " floor,row,col,signed_clock,lava_history.\n"
            )
        out.write(
            "\n[Current episode through displayed frame]\nt\ts\ta\ts_next\tr\tblocked\tevent\tentered\n"
        )
        for t, (prev, f) in enumerate(
            zip(session.frames[: session.cursor], session.frames[1 : session.cursor + 1])
        ):
            out.write(
                f"{t}\t{state_code(prev.state)}\t{f.action}\t{state_code(f.state)}\t"
                f"{f.reward:g}\t{int(f.blocked)}\t{f.event}\t{f.entered}\n"
            )
        export_history(out, world.name)
    return str(path)
