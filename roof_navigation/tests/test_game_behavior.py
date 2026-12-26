from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from environment.building import Frame, State
from ui.game_behavior import WINDOW, behavior_plot
from ui.learning_view import DIRECTIONS


class GameBehaviorTests(TestCase):
    def test_signal_matches_every_recorded_action_at_100x(self):
        from ui.session import WALK_STEP_NS, Session

        with (
            TemporaryDirectory() as root,
            patch("environment.missions.DB", Path(root) / "test.sqlite3"),
            patch("ui.session.monotonic_ns") as clock,
        ):
            game = Session.new("BFS", 0, "game")
            self.assertFalse(behavior_plot(game).data[0].x)
            clock.return_value = 0
            game.toggle_walk_speed(100)
            game.start_walking()
            for elapsed_steps in (1, 20, 21, 27, 180):
                clock.return_value = elapsed_steps * WALK_STEP_NS // 100
                game.advance_walking()
                view, _ = game.snapshot()
                figure = behavior_plot(view)
                first = max(1, view.cursor - WINDOW + 1) if game.playing else 1
                steps = list(range(first, view.cursor + 1))
                self.assertEqual(len(figure.data), 8)
                for (action, name), line in zip(DIRECTIONS, figure.data):
                    self.assertEqual(line.name, name)
                    self.assertEqual(list(line.x), steps)
                    for t, value in zip(steps, line.y):
                        window = view.frames[max(1, t - WINDOW + 1) : t + 1]
                        self.assertAlmostEqual(value, sum(f.action == action for f in window) / len(window))
            self.assertEqual(game.attempt.result, "success")
            self.assertGreater(game.cursor, WINDOW)
            self.assertEqual(figure.data[0].x[0], 1)
            self.assertEqual(figure.layout.meta["steps"], game.cursor)
            self.assertEqual(figure.data[-1].x[-1], game.cursor)
            self.assertEqual(figure.data[-1].marker.symbol[-1], "diamond")
            fresh = game.switch(game.method, game.mode, game.building, game.rules)
            self.assertFalse(behavior_plot(fresh).data[0].x)

    def test_floor_events_and_falls_use_actual_outcomes(self):
        from ui.session import Session

        game = Session.new("Q", 0, "game")
        transitions = [
            (0, 0, "blocked"),
            (1, 0, "move"),
            (2, 0, "move"),
            (1, 1, "trap_fall"),
            (2, 0, "move"),
            (1, 5, "move"),
            (0, 1, "lava_fall"),
            (0, 6, "wait"),
            (-1, 1, "destroyed"),
        ]
        for floor, action, event in transitions:
            game.frames.append(Frame(State((floor, 0, 0), -1), action, event=event))
        game.cursor = len(transitions)
        marks = behavior_plot(game).data[-1]
        self.assertEqual(list(marks.x), [2, 3, 4, 5, 6, 7, 9])
        self.assertEqual(
            list(marks.marker.symbol),
            ["triangle-up", "triangle-up", "x", "triangle-up", "triangle-down", "x", "x"],
        )
        self.assertIn("נפילה ממלכודת", marks.text[2])
        self.assertIn("מחוץ לבניין", marks.text[-1])

    def test_failures_reveal_early_floor_changes_and_falls(self):
        from ui.session import Session

        for outcome, final_floor, final_event, symbol in (
            ("destroyed", -1, "destroyed", "x"),
            ("step_limit", 0, "wait", "square"),
        ):
            with self.subTest(outcome=outcome):
                game = Session.new("Q", 0, "game")
                for floor, action, event in [(1, 0, "move"), (0, 1, "trap_fall")] + [(0, 6, "wait")] * WINDOW:
                    game.frames.append(Frame(State((floor, 0, 0), -1), action, event=event))
                game.cursor = len(game.frames) - 1
                self.assertFalse(behavior_plot(game).data[-1].x)
                game.frames.append(
                    Frame(
                        State((final_floor, 0, 0), -1), 6 if final_event == "wait" else 1, event=final_event
                    )
                )
                game.cursor += 1
                game.attempt.result = outcome
                game.attempt.finished = 1
                figure = behavior_plot(game, focus="6")
                self.assertEqual(list(figure.data[0].x), list(range(1, game.cursor + 1)))
                self.assertEqual(list(figure.data[-1].x), [1, 2, game.cursor])
                self.assertEqual(list(figure.data[-1].marker.symbol), ["triangle-up", "x", symbol])
                self.assertEqual(sum(line.visible for line in figure.data[:-1]), 1)
