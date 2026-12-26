"""Regression checks for the history-dependent rules and idempotent map scores."""

from collections import deque
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from agents.navigation import rollout
from environment.building import (
    BUILDINGS,
    COURSE_BUILDINGS,
    WAIT,
    Rules,
    State,
    destination,
)
from environment.missions import advance_frame, record, score


def route_to_hazard(world, target):
    """Find a walk from the entrance that enters the chosen hazard last."""
    queue = deque([world.start])
    parents = {world.start: None}
    hazards = world.traps | world.lava_index.keys()
    while queue:
        cell = queue.popleft()
        if cell == target:
            actions = []
            while cell != world.start:
                cell, action = parents[cell]
                actions.append(action)
            return actions[::-1]
        for action in world.candidates(cell):
            nxt = destination(cell, action)
            if nxt in parents or (nxt != target and nxt in hazards):
                continue
            parents[nxt] = (cell, action)
            queue.append(nxt)
    raise AssertionError(f"{target} cannot be reached in {world.name}")


class MissionTests(TestCase):
    def test_sidebar_uses_shortest_success_and_its_time(self):
        from agents.model_catalog import NAMES as MODEL_LABELS
        from agents.rl_agent import RL_NAMES
        from environment.missions import best_game_runs, game_statistics
        from ui.result_panels import rl_game_panel
        from ui.session import Session

        world = BUILDINGS["Moss Court"]
        rules = Rules()
        session = Session.new("Q", 0, "game", world)
        frames = rollout(world, "BFS", {}, rules, 7)
        with TemporaryDirectory() as root, patch("environment.missions.DB", Path(root) / "history.sqlite3"):

            def run(key, steps, seconds, mode="game", result="success", method="Q", schedule=rules):
                record(key, world, method, mode, 7, schedule, result, frames[: steps + 1], seconds)

            run("slow", 10, 8.0)
            run("same length", 10, 7.0)
            run("longer but faster", 15, 0.5)
            run("unrelated clock", 2, 0.1, schedule=Rules(3))
            run("random", 3, 0.3, schedule=Rules(5, True))
            run("failed", 1, 0.1, result="destroyed")
            run("learned", 1, 0.1, mode="learn")
            run("replayed", 1, 0.1, mode="replay")
            run("planner", 12, 2.0, method="Plus")
            run("tree", 16, 3.0, method="Forest")
            run("timed out", 2, 0.1, result="step_limit", method="MC")
            run("MC replay", 2, 0.1, mode="replay", method="MC")
            run("other schedule", 2, 0.1, method="MC", schedule=Rules(3))
            run("still playing", 2, 0.1, result="running", method="Expected")
            run("neural", 18, 4.0, method="MLP")
            run("search", 20, 5.0, method="DFS")
            self.assertEqual(
                best_game_runs(world.name, rules),
                {m: {"Q": (10, 7.0), "Plus": (12, 2.0)}.get(m) for m in RL_NAMES},
            )
            self.assertEqual(best_game_runs(world.name, Rules(8, True))["Q"], (3, 0.3))
            with patch("environment.missions.monotonic", return_value=10.0):
                session.start_walking()
            with patch("environment.missions.monotonic", return_value=12.0):
                session.advance()
                self.assertEqual(session.attempt.elapsed(), 2.0)
                session.attempt.finish(session, "step_limit", session.frames)
            with patch("environment.missions.monotonic", return_value=90.0):
                panel = rl_game_panel(session)
            self.assertIn("2.000", panel)
            self.assertIn("<td>10</td><td>7.000</td>", panel)
            self.assertIn("צעדים <strong>1</strong>", panel)
            self.assertIn("מכסת צעדים", panel)
            for label in MODEL_LABELS.values():
                self.assertIn(label, panel)
            self.assertIn("<td>לא חל</td><td>16</td>", panel)
            self.assertEqual(game_statistics(world.name, rules, MODEL_LABELS)[1]["Q"], 8.0)
            self.assertNotIn(">MLP<", panel)
            for method in ("Plus", "Forest", "Q", "MC"):
                self.assertIn(
                    f'<span class=""><bdi>{MODEL_LABELS[method]}</bdi> <span aria-hidden="true">—</span>',
                    panel,
                )
            self.assertIn("RL score: 0/100 because this run did not reach the roof goal.", panel)
            self.assertIn(f'aria-label="{MODEL_LABELS["Expected"]}, טרם נרשמה תוצאה"', panel)

    def test_stair_moves_match_landings_and_clock_on_every_floor(self):
        for world in COURSE_BUILDINGS.values():
            lower = {low for low, high in world.stairs}
            upper = {high for low, high in world.stairs}
            self.assertEqual(sorted(cell[0] for cell in lower), [0, 1, 2])
            self.assertEqual(sorted(cell[0] for cell in upper), [1, 2, 3])
            self.assertEqual({c for c in world.cells if 0 in world.candidates(c)}, lower)
            self.assertEqual({c for c in world.cells if 5 in world.candidates(c)}, upper)
            schedules = [Rules(1), Rules(5), Rules(20)]
            if world.stage >= 3:
                schedules.append(Rules(random_clock=True))
            for rules in schedules:
                rng = Random(17)
                state = world.initial(rules, rng)
                for tick in range(max(40, 2 * rules.span + 1)):
                    if not rules.random_clock:
                        self.assertEqual(state.clock > 0, (tick // rules.span) % 2 == 1)
                    for low, high in world.stairs:
                        for start, end, action in ((low, high, 0), (high, low, 5)):
                            hop = world.step(State(start, state.clock), action, rules, Random(tick))
                            self.assertEqual(hop.blocked, state.clock < 0)
                            self.assertEqual(hop.next_state.cell, start if hop.blocked else end)
                    state = world.step(state, 6, rules, rng).next_state

    def test_stale_replay_cursor_after_reset(self):
        import asyncio

        from gradio.state_holder import SessionState

        from app import create_app
        from ui.session import Session

        with TemporaryDirectory() as root, patch("environment.missions.DB", Path(root) / "history.sqlite3"):
            demo = create_app()
            seek = next(fn for fn in demo.fns.values() if fn.fn and fn.fn.__name__ == "seek_position")
            cursor = seek.inputs[1]
            self.assertEqual(sum(cursor in fn.inputs for fn in demo.fns.values()), 1)
            state = SessionState(demo)
            sid = seek.inputs[0]._id
            for mode in ("game", "replay"):
                session = Session.new("Forest", 0, mode)
                state[sid] = session
                asyncio.run(demo.process_api(seek._id, [None, 112, 1000, -58, 20, True], state=state))
                self.assertEqual(session.cursor, len(session.frames) - 1 if mode == "replay" else 0)

    def test_layouts_and_reachable_roofs(self):
        for stage, world in enumerate(COURSE_BUILDINGS.values(), 1):
            with self.subTest(building=world.name):
                self.assertEqual(world.size, 2 ** (stage + 2))
                self.assertEqual(bool(world.locations("B")), stage >= 2)
                self.assertEqual(bool(world.traps), stage >= 3)
                self.assertTrue(all(tile[0] == 2 for tile in world.traps))
                self.assertEqual(bool(world.lava_index), stage == 4)
                schedules = [Rules(1), Rules(5), Rules(20)]
                if stage >= 3:
                    schedules.append(Rules(random_clock=True))
                for rules in schedules:
                    frames = rollout(world, "BFS", {}, rules, 17)
                    self.assertEqual(frames[-1].event, "success")
                    self.assertLess(frames[0].phase, 0)
                    for before, after in zip(frames, frames[1:]):
                        if abs(before.phase) == 1:
                            self.assertLess(before.phase * after.phase, 0)
                            if rules.random_clock:
                                self.assertIn(abs(after.phase), range(4, 9))
                            else:
                                self.assertEqual(abs(after.phase), rules.span)

    def test_walk_into_every_advanced_hazard(self):
        for world in BUILDINGS.values():
            for tile in sorted(world.traps | world.lava_index.keys()):
                route = route_to_hazard(world, tile)
                for rules in (Rules(), Rules(random_clock=True)):
                    with self.subTest(building=world.name, tile=tile, rules=rules):
                        rng = Random(17)
                        state = world.initial(rules, rng)
                        steps = 0
                        for action in route[:-1]:
                            if action in (0, 5):
                                while state.clock < 0:
                                    state = world.step(state, WAIT, rules, rng).next_state
                                    steps += 1
                            hop = world.step(state, action, rules, rng)
                            self.assertEqual(hop.event, "move")
                            state = hop.next_state
                            steps += 1
                        approach, entry = state.cell, route[-1]
                        if tile in world.lava_index:
                            back = next(a for a in world.candidates(tile) if destination(tile, a) == approach)
                            for visits in (1, 2):
                                hop = world.step(state, entry, rules, rng)
                                self.assertEqual((hop.event, hop.next_state.cell), ("lava_visit", tile))
                                wait = world.step(hop.next_state, WAIT, rules, rng)
                                self.assertEqual(world.visits(tile, wait.next_state.lava), visits)
                                state = world.step(wait.next_state, back, rules, rng).next_state
                                steps += 3
                        self.assertLess(steps, world.limit)
                        hop = world.step(state, entry, rules, rng)
                        frame = advance_frame(entry, hop)
                        z, row, col = tile
                        expected = "trap_fall" if tile in world.traps else "lava_fall" if z else "destroyed"
                        self.assertEqual(
                            (frame.event, frame.entered, frame.cell), (expected, tile, (z - 1, row, col))
                        )
                        self.assertEqual(hop.done, z == 0)
                        if z:
                            self.assertIn(frame.cell, world.cells)
                            self.assertEqual(
                                rollout(world, "BFS", {}, rules, 17, frame.state)[-1].event, "success"
                            )

    def test_lava_counts_entries_per_tile_and_resets(self):
        world = BUILDINGS["Olympus Citadel"]
        rules, rng = Rules(), Random(7)
        state = world.initial(rules, rng)
        events = []
        for action in (1, 6, 4, 1, 4, 1):
            hop = world.step(state, action, rules, rng)
            events.append(hop.event)
            state = hop.next_state
        self.assertEqual(events, ["lava_visit", "wait", "move", "lava_visit", "move", "destroyed"])
        self.assertEqual(world.visits((0, 1, 2), state.lava), 3)
        self.assertEqual(world.initial(rules, rng).lava, 0)
        cell = next(c for c in world.lava_index if c[0] == 1)
        z, r, c = cell
        history = 2 << (2 * world.lava_index[cell])
        hop = world.step(State((z, r, c - 1), -2, history), 1, rules, rng)
        self.assertEqual(hop.next_state.cell, (0, r, c))
        self.assertFalse(hop.done)
        again = world.step(State((z, r, c - 1), 1, hop.next_state.lava), 1, rules, rng)
        self.assertEqual(again.event, "lava_fall")

    def test_scores_survive_reopening_and_double_delivery(self):
        world = BUILDINGS["Olympus Citadel"]
        frames = rollout(world, "BFS", {}, Rules(), 7)
        with TemporaryDirectory() as root, patch("environment.missions.DB", Path(root) / "history.sqlite3"):

            def save(mission, result):
                record(mission, world, "BFS", "game", 7, Rules(), result, frames, 1.25)

            save("a", "running")
            save("a", "success")
            save("a", "success")
            save("a", "abandoned")
            self.assertEqual(score(world.name), 2)
            save("b", "destroyed")
            self.assertEqual(score(world.name), 0)
            self.assertEqual(score("Moss Court"), 0)

    def test_training_and_replay_never_score_including_old_records(self):
        from io import StringIO

        from environment.missions import connect, export_history, last_result

        world = BUILDINGS["Moss Court"]
        frames = rollout(world, "BFS", {}, Rules(), 7)
        with TemporaryDirectory() as root, patch("environment.missions.DB", Path(root) / "history.sqlite3"):
            for mode in ("learn", "replay"):
                for result in ("success", "destroyed", "step_limit", "abandoned"):
                    record(mode + result, world, "Q", mode, 7, Rules(), result, frames, 1)
            db = connect()
            self.assertEqual(db.execute("SELECT COUNT(*) FROM missions WHERE points != 0").fetchone()[0], 0)
            db.execute("UPDATE missions SET points=-2")
            db.commit()
            db.close()
            self.assertEqual(score(world.name), 0)
            self.assertIsNone(last_result(world.name))
            record("scored", world, "Q", "game", 7, Rules(), "success", frames, 1)
            self.assertEqual(score(world.name), 2)
            out = StringIO()
            export_history(out, world.name)
            self.assertEqual(
                [row.split("\t")[-2] for row in out.getvalue().splitlines() if row.startswith("learn")],
                ["0"] * 4,
            )

    def test_live_step_counter_and_policy_handoff(self):
        from ui.result_panels import status
        from ui.session import Session

        world = BUILDINGS["Moss Court"]
        with TemporaryDirectory() as root, patch("environment.missions.DB", Path(root) / "history.sqlite3"):
            training = Session.new("Plus", 0, "learn", world)
            for _ in range(world.limit + 1):
                training.advance()
            total = world.limit + 1
            self.assertGreater(training.episode, 1)
            self.assertEqual(training.learner.ticks, total)
            self.assertIn(f">{total}</output>", status(training))
            self.assertIn("Points 0", status(training))
            game = training.switch("Plus", "game", world, training.rules)
            self.assertEqual(game.next_action, training.learner.greedy(game.frames[0].state)[0])
            self.assertEqual(len(game.frames), 1)
            game.advance()
            self.assertEqual(training.learner.ticks, total)
            game.close()
            self.assertEqual(score(world.name), -2)
            self.assertIn("Points 0", status(training))

    def test_walk_speed_counts_real_actions_and_handles_live_changes(self):
        from ui.session import WALK_SPEEDS, WALK_STEP_NS, Session

        world = BUILDINGS["Moss Court"]
        with (
            TemporaryDirectory() as root,
            patch("environment.missions.DB", Path(root) / "history.sqlite3"),
            patch("ui.session.monotonic_ns") as clock,
        ):
            for mode in ("game", "replay"):
                for speed in WALK_SPEEDS:
                    with self.subTest(mode=mode, speed=speed):
                        s = Session.new("BFS", 0, mode, world)
                        self.assertEqual(s.walk_speed, 1)
                        clock.return_value = 0
                        s.start_walking()
                        clock.return_value = WALK_STEP_NS // 2
                        s.toggle_walk_speed(speed)
                        self.assertEqual(s.cursor, 0)
                        clock.return_value += 5 * WALK_STEP_NS // speed
                        s.advance_walking()
                        self.assertEqual(s.cursor, 5)
                        s.toggle_walk_speed(speed)
                        self.assertEqual(s.walk_speed, 1)
                        clock.return_value += WALK_STEP_NS // 2
                        s.advance_walking()
                        self.assertEqual(s.cursor, 6)
                        s.stop()
                        clock.return_value += 100 * WALK_STEP_NS
                        s.advance_walking()
                        self.assertEqual(s.cursor, 6)
                        s.toggle_walk_speed(100)
                        s.advance()
                        self.assertEqual(s.cursor, 7)
                        s.start_walking()
                        s.advance_walking()
                        self.assertEqual(s.cursor, 7)
                        clock.return_value += WALK_STEP_NS
                        s.advance_walking()
                        self.assertFalse(s.playing)
                        expected = rollout(world, "BFS", {}, s.rules, s.seed)
                        self.assertEqual(s.frames, expected)
                        self.assertEqual(s.cursor, len(expected) - 1)
                        self.assertEqual(s.attempt.result, "success")
            self.assertEqual(score(world.name), 2 * len(WALK_SPEEDS))
