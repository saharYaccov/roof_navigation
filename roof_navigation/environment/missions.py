"""Auditable outcomes and map scores shared by the UI and TXT export."""

import json
import os
import sqlite3
from pathlib import Path
from time import monotonic
from uuid import uuid4

from agents.model_catalog import RL_NAMES
from environment.building import CUBE, Frame
from environment.cube_rules import LAYOUT_VERSION
from paths import ROOT

DB = Path(os.environ.get("SONEXA_HISTORY", ROOT / "mission_history.sqlite3"))
OUTCOMES = {"success": 2, "destroyed": -2, "step_limit": -2, "abandoned": -2}
LABELS = {
    "success": "הצלחה",
    "destroyed": "הושמד",
    "step_limit": "מכסת צעדים",
    "abandoned": "הופסקה",
    "running": "במהלך המשימה",
}


def connect():
    db = sqlite3.connect(DB, timeout=15)
    db.execute("""CREATE TABLE IF NOT EXISTS missions
        (id TEXT PRIMARY KEY, created TEXT DEFAULT CURRENT_TIMESTAMP, building TEXT, method TEXT, mode TEXT,
         seed INTEGER, span INTEGER, random_clock INTEGER, result TEXT, steps INTEGER, seconds REAL,
         falls INTEGER, points INTEGER, trajectory TEXT)""")
    db.execute("""CREATE TABLE IF NOT EXISTS game_finishes
        (mission_id TEXT PRIMARY KEY, at REAL NOT NULL)""")
    db.execute("""CREATE TABLE IF NOT EXISTS mission_layouts
        (mission_id TEXT PRIMARY KEY, layout TEXT NOT NULL)""")
    return db


def current_layout(building):
    if building == CUBE.name:
        return " AND missions.id IN (SELECT mission_id FROM mission_layouts WHERE layout=?)", (
            LAYOUT_VERSION,
        )
    return "", ()


def game_points(mode, result):
    return OUTCOMES.get(result, 0) if mode == "game" else 0


def record(mission_id, world, method, mode, seed, rules, result, frames, seconds):
    if result not in (*OUTCOMES, "running"):
        raise ValueError(result)
    with connect() as db:
        db.execute(
            """INSERT INTO missions
            (id,building,method,mode,seed,span,random_clock,result,steps,seconds,falls,points,trajectory)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
            ON CONFLICT(id) DO UPDATE SET result=excluded.result,steps=excluded.steps,
            seconds=excluded.seconds,falls=excluded.falls,points=excluded.points,trajectory=excluded.trajectory
            WHERE missions.result='running'""",
            (
                mission_id,
                world.name,
                method,
                mode,
                seed,
                rules.span,
                rules.random_clock,
                result,
                len(frames) - 1,
                seconds,
                falls(frames),
                game_points(mode, result),
                encode_frames(frames),
            ),
        )
        if world is CUBE:
            db.execute("INSERT OR IGNORE INTO mission_layouts VALUES (?,?)", (mission_id, LAYOUT_VERSION))
        if mode == "game" and result in OUTCOMES:
            db.execute(
                """INSERT OR IGNORE INTO game_finishes SELECT id,julianday('now')
                          FROM missions WHERE id=? AND result!='running'""",
                (mission_id,),
            )
    db.close()


def score(building):
    db = connect()
    try:
        return db.execute(
            "SELECT COALESCE(SUM(points),0) FROM missions WHERE building=? AND mode='game'", (building,)
        ).fetchone()[0]
    finally:
        db.close()


def last_result(building):
    db = connect()
    try:
        clause, params = current_layout(building)
        return db.execute(
            "SELECT result,points,seconds FROM missions WHERE building=? AND mode='game' AND"
            " result!='running'" + clause + " ORDER BY rowid DESC LIMIT 1",
            (building, *params),
        ).fetchone()
    finally:
        db.close()


def best_game_runs(building, rules, methods=RL_NAMES):
    """Shortest successful scored run for each requested method, then quickest on ties."""
    db = connect()
    try:
        db.execute("""CREATE INDEX IF NOT EXISTS game_success_steps
                      ON missions(building, random_clock, method, steps, seconds, span)
                      WHERE mode='game' AND result='success'""")
        clause, params = current_layout(building)
        query = f"""SELECT steps,seconds FROM missions
                   WHERE mode='game' AND result='success' AND building=? AND method=?
                     AND random_clock=? AND (random_clock=1 OR span=?)
                   {clause} ORDER BY steps,seconds LIMIT 1"""
        return {
            method: db.execute(query, (building, method, rules.random_clock, rules.span, *params)).fetchone()
            for method in methods
        }
    finally:
        db.close()


def export_history(out, building):
    db = connect()
    try:
        out.write(f"\n[Persistent UI missions for {building}]\n")
        layout = (
            ",COALESCE((SELECT layout FROM mission_layouts WHERE mission_id=missions.id),'cube-v1') AS layout"
            if building == CUBE.name
            else ""
        )
        cur = db.execute(
            "SELECT id,created,method,mode,seed,span,random_clock,result,steps,seconds,falls,CASE WHEN"
            f" mode='game' THEN points ELSE 0 END AS points,trajectory{layout} FROM missions WHERE building=?"
            " ORDER BY rowid",
            (building,),
        )
        out.write("\t".join(c[0] for c in cur.description) + "\n")
        for row in cur:
            out.write("\t".join(map(str, row)) + "\n")
    finally:
        db.close()


def falls(frames):
    return sum(f.event in ("trap_fall", "lava_fall", "destroyed") for f in frames)


def encode_frames(frames):
    return json.dumps(
        [
            [
                f.action,
                *f.cell,
                f.phase,
                f.state.lava,
                f.event,
                f.reward,
                f.entered,
                *([f.state._asdict()] if hasattr(f.state, "roof_budget") else []),
            ]
            for f in frames
        ],
        separators=(",", ":"),
    )


def outcome(world, frames):
    if frames[-1].event in ("success", "destroyed", "step_limit"):
        return frames[-1].event
    return "step_limit" if len(frames) - 1 >= world.limit else "running"


def advance_frame(a, hop):
    return Frame(hop.next_state, a, hop.blocked, hop.reward, hop.event, hop.entered)


class Attempt:
    def __init__(self):
        self.id = None
        self.started = None
        self.finished = None
        self.result = "running"
        self.paused_at = None
        self.paused_seconds = 0.0

    def start_clock(self):
        if self.started is None:
            self.started = monotonic()
        if self.paused_at is not None:
            self.paused_seconds += monotonic() - self.paused_at
            self.paused_at = None

    def pause(self):
        if self.started is not None and self.finished is None and self.paused_at is None:
            self.paused_at = monotonic()

    def start(self, s):
        self.start_clock()
        if self.id is None:
            self.id = uuid4().hex
            self.save(s, s.frames[:1])

    def elapsed(self):
        if self.started is None:
            return 0.0
        end = self.paused_at if self.paused_at is not None else monotonic()
        return (self.finished if self.finished is not None else end) - self.started - self.paused_seconds

    def save(self, s, frames):
        if self.id is not None and self.finished is None:
            record(self.id, s.building, s.method, s.mode, s.seed, s.rules, "running", frames, self.elapsed())

    def finish(self, s, result, frames):
        if self.finished is not None or self.id is None:
            return
        end = self.paused_at if self.paused_at is not None else monotonic()
        record(
            self.id,
            s.building,
            s.method,
            s.mode,
            s.seed,
            s.rules,
            result,
            frames,
            end - self.started - self.paused_seconds,
        )
        self.finished, self.result = end, result


def game_statistics(building, rules, methods, *, include_latest=False):
    """First successful duration and aggregate figures for the same building and clock."""
    db = connect()
    try:
        clause, params = current_layout(building)
        rows = db.execute(
            f"""SELECT method,result,steps,seconds,falls FROM missions LEFT JOIN game_finishes ON mission_id=missions.id
            WHERE building=? AND random_clock=? AND (random_clock=1 OR span=?)
            AND mode='game' AND result!='running' {clause}
            ORDER BY COALESCE(at,julianday(created)+seconds/86400.0),COALESCE(game_finishes.rowid,missions.rowid)""",
            (building, rules.random_clock, rules.span, *params),
        )
        stats = {method: [0, 0, None] for method in methods}
        first = {}
        latest = {}
        for method, result, steps, seconds, falls_count in rows:
            if method not in stats:
                continue
            latest[method] = dict(outcome=result, steps=steps, seconds=seconds, falls=falls_count)
            row = stats[method]
            row[0] += 1
            if result == "success":
                first.setdefault(method, seconds)
                row[1] += 1
                row[2] = steps if row[2] is None else min(row[2], steps)
        return (stats, first, latest) if include_latest else (stats, first)
    finally:
        db.close()
