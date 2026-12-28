"""Physical permutations, budget boundaries and the integrated scored/training paths."""

import json
from dataclasses import replace
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from agents.navigation import key, rollout
from environment.building import CUBE, WAIT, Frame, Rules
from environment.cube_rules import (
    WHITE,
    YELLOW,
    CubeState,
    frame_motion,
    paired_tiles,
    swap_pairs,
    tile_color,
    tile_layout,
    turn,
)
from environment.missions import advance_frame, outcome
from training.auto_train import (
    DEFAULT_CONFIG,
    Settings,
    Training,
    decode_state,
    train_all,
)
from training.training_metrics import measure_run


class GodsCubeTests(TestCase):
    def test_board_and_colours(self):
        self.assertEqual((len(CUBE.floors), CUBE.size, len(CUBE.cells), CUBE.goal), (3, 8, 192, (2, 0, 7)))
        self.assertFalse(CUBE.traps or CUBE.lava_index or CUBE.locations("B") or CUBE.locations("#"))
        _, sr, sc = CUBE.stairs[-1][1]
        roof = [(abs(r - sr) + abs(c - sc), (2, r, c)) for z, r, c in CUBE.cells if z == 2]
        self.assertEqual(max(roof), (CUBE.roof_distance, CUBE.goal))
        self.assertEqual(CUBE.roof_distance, 10)
        base = tile_layout([])
        self.assertEqual(sum(tile_color((0, r, c)) == YELLOW for r in range(8) for c in range(8)), 52)
        for r in range(8):
            for c in range(8):
                self.assertNotEqual(tile_color((0, r, c)), tile_color((1, r, c)))
                self.assertEqual(tile_color((2, r, c)), WHITE)
        self.assertEqual(len(set(base.values())), 192)

    def test_fifth_action_transports_agent_and_open_stair_through_both_turn_sequences(self):
        state = CubeState(CUBE.stairs[0][0], steps=4)
        for right in range(1, 7):
            for left in range(1, 7):
                rng = Mock()
                rng.randint.side_effect = [right, left]
                hop = CUBE.step(state, WAIT, Rules(), rng)
                self.assertEqual(rng.randint.call_count, 2)
                f = advance_frame(WAIT, hop)
                self.assertEqual(f.state.steps, 5)
                self.assertEqual(f.event, "cube_turn")
                self.assertEqual(f.cell, turn(state.cell, right - left))
                self.assertIn(0, CUBE.actions(f.state))
                self.assertEqual(frame_motion(f).seconds, (right + left) / 10)
                lower, upper = CUBE.landings(f.state.orientation)[0]
                self.assertEqual((f.cell, upper[1:]), (lower, lower[1:]))
                self.assertEqual(tile_layout([f])[lower], state.cell)
                self.assertEqual(CUBE.step(f.state, 0, Rules(), rng).next_state.cell, upper)
                self.assertEqual(
                    sum(
                        0 in CUBE.actions(f.state._replace(cell=(0, r, c)))
                        for r in range(8)
                        for c in range(8)
                    ),
                    1,
                )

    def test_deterministic_pairs_swap_tile_identity_and_carry_the_occupant(self):
        self.assertEqual(paired_tiles([1, 3, 3, 1, 1, 3, 4, 5] * 2), ((1, 3), (3, 1), (4, 5)))
        for bad in ([1] * 15, [0] * 16, [9] * 16):
            with self.assertRaises(ValueError):
                paired_tiles(bad)
        pairs = swap_pairs(1)
        r, c = pairs[0]
        upper = (1, r - 1, c - 1)
        lower = (0, r - 1, c - 1)
        f = advance_frame(WAIT, CUBE.step(CubeState(upper, 4), WAIT, Rules(), Mock(spec=[])))
        self.assertEqual((f.event, f.cell, f.state.steps), ("cube_swap", lower, 5))
        tiles = tile_layout([f])
        self.assertEqual((tiles[lower], tiles[upper]), (upper, lower))
        self.assertEqual(len(set(tiles.values())), 192)
        self.assertEqual(sum(tiles[k] != k for k in tiles), 2 * len(set(pairs)))
        no_event = CUBE.step(CubeState(upper, 3), WAIT, Rules(), Mock(spec=[]))
        self.assertEqual((no_event.event, no_event.next_state.cell), ("wait", upper))
        self.assertEqual(CUBE.step(CubeState((2, 0, 0), 4, 0, 8), WAIT, Rules(), Mock(spec=[])).event, "wait")

    def test_ten_extra_swaps_are_distinct_and_apply_to_the_board_and_agent(self):
        for cycle in range(1, 65):
            original = paired_tiles(
                1 + (i * (i + 1) // 2 + 3 * cycle + (i // 2) * cycle) % 8 for i in range(16)
            )
            pairs = swap_pairs(cycle)
            self.assertEqual(pairs[: len(original)], original)
            self.assertEqual(len(set(pairs)), len(original) + 10)
            self.assertEqual(len(pairs), len(set(pairs)))
            self.assertTrue(all(1 <= v <= 8 for rc in pairs for v in rc))
        step = 5
        row, col = swap_pairs(1)[-1]
        pos = (1, row - 1, col - 1)
        frame = advance_frame(WAIT, CUBE.step(CubeState(pos, step - 1), WAIT, Rules(), Random(7)))
        self.assertEqual(frame.cell, (0, *pos[1:]))
        self.assertEqual(tile_layout([frame])[frame.cell], pos)
        self.assertEqual(frame_motion(frame).pairs, swap_pairs(1))

    def test_old_cube_records_keep_points_but_do_not_set_current_route_records(self):
        from environment.missions import (
            best_game_runs,
            connect,
            game_statistics,
            last_result,
            record,
            score,
        )

        with TemporaryDirectory() as temp, patch("environment.missions.DB", Path(temp) / "games.sqlite3"):
            frames = [Frame(CubeState(CUBE.goal))]
            record("legacy", CUBE, "Q", "game", 7, Rules(), "success", frames, 0.1)
            with connect() as db:
                db.execute("DELETE FROM mission_layouts WHERE mission_id='legacy'")
            db.close()
            self.assertEqual(score(CUBE.name), 2)
            self.assertIsNone(best_game_runs(CUBE.name, Rules(), ["Q"])["Q"])
            self.assertIsNone(last_result(CUBE.name))
            record("new", CUBE, "Q", "game", 7, Rules(), "success", frames, 0.3)
            self.assertEqual(best_game_runs(CUBE.name, Rules(), ["Q"])["Q"], (0, 0.3))
            self.assertEqual(game_statistics(CUBE.name, Rules(), ["Q"])[1], {"Q": 0.3})
            self.assertEqual(score(CUBE.name), 4)

    def test_policy_table_displays_frame_budget_separately_from_probabilities(self):
        from types import SimpleNamespace

        from environment.building import DEFAULT
        from ui.learning_view import direction_table

        frames = [
            Frame(CubeState(CUBE.start, steps=19)),
            Frame(CubeState(CUBE.stairs[-1][1], steps=20, roof_budget=10)),
            Frame(CubeState(CUBE.goal, steps=30, roof_steps=10, roof_budget=10), event="success"),
        ]
        session = SimpleNamespace(building=CUBE, frames=frames, cursor=0, mode="game", next_action=1)
        table = direction_table(session)
        self.assertEqual(table.count('scope="col"'), 8)
        self.assertEqual(table.count("%"), 7)
        self.assertIn("<bdi>9</bdi><br><small>זמני", table)
        session.cursor = 1
        self.assertIn("<bdi>10</bdi><br><small>נותרו 10", direction_table(session))
        session.cursor = 2
        session.next_action = None
        self.assertIn("<bdi>10</bdi><br><small>נותרו 0", direction_table(session))
        session.building = DEFAULT
        session.frames = [Frame(DEFAULT.initial(Rules(), Random(4)))]
        session.cursor = 0
        self.assertEqual(direction_table(session).count('scope="col"'), 7)

    def test_allowance_floors_odd_counts_counts_ascent_and_accepts_last_action(self):
        step = lambda s, a: CUBE.step(s, a, Rules(), Random(41))
        state = step(CubeState(CUBE.stairs[1][0], steps=18), 0).next_state
        self.assertEqual((state.lower_steps, state.roof_steps, state.roof_budget), (19, 0, 9))
        for _ in range(8):
            hop = step(state, WAIT)
            self.assertFalse(hop.done)
            state = hop.next_state
        lost = step(state, WAIT)
        self.assertTrue(lost.done)
        self.assertEqual(lost.next_state.roof_steps, 9)
        self.assertEqual(outcome(CUBE, [Frame(state), advance_frame(WAIT, lost)]), "step_limit")
        won = step(state._replace(cell=(2, CUBE.goal[1], CUBE.goal[2] - 1)), 1)
        self.assertTrue(won.done)
        self.assertEqual(
            (won.event, won.next_state.cell, won.next_state.roof_steps), ("success", CUBE.goal, 9)
        )
        start = CubeState(CUBE.stairs[1][1], steps=19, roof_budget=9)
        below = step(start, 5).next_state
        self.assertEqual(below.cell, CUBE.stairs[1][0])
        again = step(below, 0).next_state
        self.assertEqual((again.roof_budget, again.roof_steps), (9, 1))
        self.assertFalse(CUBE.actions(lost.next_state))

    def test_train_resume_and_real_game_match_the_frozen_policy_run(self):
        from ui.session import SAVED, Session

        cfg = replace(Settings.read(DEFAULT_CONFIG), building=CUBE.name, algorithm="Dyna-Q+", total_steps=78)
        a = Training(cfg)
        a.advance(29)
        seed_state = a.state
        self.assertEqual(decode_state(key(seed_state)), seed_state)
        b = Training(cfg, json.loads(json.dumps(a.snapshot())))
        a.advance(49)
        b.advance(49)
        self.assertEqual((a.state, a.actions, a.agent.q), (b.state, b.actions, b.agent.q))
        with TemporaryDirectory() as d, patch("environment.missions.DB", Path(d) / "missions.sqlite3"):
            for method in ("Forest", "Q", "Neural", "MCTS"):
                game = Session.new(method, 0, "game", CUBE, seed=7)
                measured = measure_run(CUBE, method, SAVED["buildings"][CUBE.name], Rules(), 7, transfer=True)
                for _ in range(CUBE.limit):
                    if game.next_action is None:
                        break
                    game.advance()
                self.assertEqual((game.attempt.result, game.cursor), (measured["outcome"], measured["steps"]))
                self.assertEqual(game.frames[-1].state.roof_budget, measured["roof_budget"])
        for seed in range(36):
            route = rollout(CUBE, "BFS", {}, Rules(), seed)
            self.assertEqual(route[-1].cell, CUBE.goal)
            self.assertLessEqual(route[-1].state.roof_steps, route[-1].state.roof_budget)

    def test_automatic_evaluation_and_all_eleven_scored_games_agree(self):
        from agents.model_catalog import NAMES
        from ui.session import Session

        cfg = replace(
            Settings.read(DEFAULT_CONFIG), building=CUBE.name, total_steps=130, checkpoint_every=100
        )
        with TemporaryDirectory() as temp, patch("environment.missions.DB", Path(temp) / "games.sqlite3"):
            trained = train_all(cfg, root=temp)
            report = Path(next(iter(trained.values()))["comparison_file"])
            data = json.loads(report.read_bytes())
            game = Session.new("Q", 0, "game", CUBE, seed=7)
            game.use_completed_batch({"id": report.stem, "comparison_file": str(report)})
            self.assertEqual([r["method"] for r in data["results"]], list(NAMES))
            for row in data["results"]:
                self.assertIsNotNone(row["passed"])
                game = game.switch(row["method"], "game", CUBE, Rules())
                while game.next_action is not None:
                    game.advance()
                self.assertEqual((game.attempt.result, game.cursor), (row["outcome"], row["steps"]))
                self.assertEqual(row["passed"], game.frames[-1].cell == CUBE.goal)
