"""English map rules shared by the live game and its standalone replay."""

from environment.building import FLOOR_BONUS, Building, Rules


def stage_details(world: Building, rules: Rules) -> dict[str, str]:
    details = map_details(world, rules)
    if rules.floor_bonus:
        details["Floor bonus"] = (
            f"Each floor climbed adds {FLOOR_BONUS:+g} to the reward. "
            f"Each floor lost, by stairs or a fall, adds {-FLOOR_BONUS:+g}."
        )
    return details


def map_details(world: Building, rules: Rules) -> dict[str, str]:
    if world.stage == 5:
        return {
            "Layers": "Three open 8 × 8 layers. Yellow and white are decorative. Coordinates start at 1.",
            "Layer 1": (
                "On every fifth agent action ending here, draw two integers from 1 to 6. Turn right and then"
                " left in 90° steps. The agent and staircase ride the platform."
            ),
            "Layer 2": (
                "On a fifth action ending here, a fixed formula produces 16 coordinates from 1 to 8. Adjacent"
                " values form eight ordered row/column pairs. Skip repeats and add ten more distinct pairs."
                " Each selected tile exchanges with the tile below, carrying its occupant."
            ),
            "Stairs": (
                "One permanently open ascent per lower layer. The lower shaft follows the rotating platform."
                " A tile exchange preserves each staircase on its own layer."
            ),
            "Roof": (
                f"Flag at row {world.goal[1]+1}, column {world.goal[2]+1}, the farthest corner from the roof"
                f" stairs ({world.roof_distance} walking steps). On first arrival, E is half the number of"
                " actions taken on layers 1–2, rounded down. The ascent counts below. Reach the flag within"
                " E roof actions, including waits."
            ),
            "Motion": (
                "The simulation takes no actions during a transformation. Each visual quarter-turn or"
                " exchange plays at 10×."
            ),
        }
    if rules.random_clock:
        timing = "All switch together after a fresh random interval of 4 to 8 actions."
    else:
        unit = "action" if rules.span == 1 else "actions"
        timing = f"They switch together every {rules.span} {unit}."
    stairs = (
        f"{len(world.stairs)} stairways, one up from each floor below the roof. They start closed. {timing}"
    )

    barriers = "Walls block movement."
    crates = len(world.locations("B"))
    if crates:
        barriers += f" Crates block {crates} more tiles. Walk around them."
    if world.stage == 4:
        barriers += " Use the gaps in the courtyard walls."

    details = {"Stairs": stairs, "Barriers": barriers}
    if world.traps:
        (floor,) = {cell[0] for cell in world.traps}
        details["Falling tiles"] = (
            f"Entering any of the {len(world.traps)} purple traps on L{floor} drops the agent "
            f"to the same row and column on L{floor - 1}. The run continues."
        )
    else:
        details["Floor tiles"] = "All walkable tiles are safe. Reach the green flag on the roof."
    if world.lava_index:
        details["Lava tiles"] = (
            f"Each of the {len(world.lava_index)} orange tiles opens on its third entry and stays "
            "open for the rest of the run. Waiting does not count. Falling drops the agent one "
            "floor. A fall from L0 ends the run."
        )
    return details
