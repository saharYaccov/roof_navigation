"""The style sheets of both pages. The colours of the action filter follow the lines of the behaviour chart."""

from pathlib import Path

from ui.game_behavior import LINE_STYLES
from ui.learning_view import DIRECTIONS

FOLDER = Path(__file__).resolve().parent


def action_filter_css():
    rules = []
    for index, (action, _) in enumerate(DIRECTIONS, start=2):
        color, pattern = LINE_STYLES[action]
        style = {"solid": "solid", "dot": "dotted"}.get(pattern, "dashed")
        rules.append(
            "#behavior-filter"
            f" label:nth-of-type({index}):has(input){{--line-style:{style};--line-color:{color}}}\n"
        )
    return "".join(rules)


SIMULATOR_CSS = "\n" + (FOLDER / "simulator.css").read_text(encoding="utf-8") + action_filter_css()
EXPERIMENTS_CSS = "\n" + (FOLDER / "experiment_page.css").read_text(encoding="utf-8")
