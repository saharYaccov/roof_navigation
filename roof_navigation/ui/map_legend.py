"""English labels for the colors visible in the live map and standalone replay."""

from html import escape

from ui.render_3d import (
    AGENT,
    AGENT_NAME,
    FLAG_GREEN,
    FLOOR_COLORS,
    LAVA_COLORS,
    STAIR_RED,
    TRAIL,
    TRAP_COLOR,
    VISITS,
    WALK,
)


def legend_items(world, *, replay=False):
    if world.stage == 5:
        return [
            ("#ffdb36", "Yellow tiles · Decorative pattern"),
            ("#ffffff", "White tiles · Decorative pattern"),
            (AGENT, "Gold marker · sonexaII"),
            (STAIR_RED, "Red · Open stairway"),
            (FLAG_GREEN, f"Green flag · Goal ({world.goal[1]+1}, {world.goal[2]+1})"),
            ("#37795c", "Small green dots · Visits on the active layer"),
        ]
    items = []
    if world.traps:
        items.append((TRAP_COLOR, "Purple · Fall trap (drops one floor)"))
    if world.lava_index:
        items.extend(
            [
                (
                    f"linear-gradient(90deg,{','.join(LAVA_COLORS[:3])})",
                    "Orange · Lava (opens on the third entry)",
                ),
                (LAVA_COLORS[3], "Burnt orange · Open lava (fall on entry)"),
            ]
        )
    items.extend(
        [
            (AGENT, f"Yellow · {AGENT_NAME} (agent)"),
            (FLAG_GREEN, "Bright green flag · Roof goal"),
            ("#60b796", "Mint green · Entrance"),
            (STAIR_RED, "Red triangles · Stairs up ▲ or down ▼"),
            ("#353444", "Dark cross × · Closed stairs"),
            ("#85938d", "Gray · Wall"),
        ]
    )
    if world.stage >= 2:
        items.append(("#965429", "Brown · Blocking crate"))
    items.append(("#ffffff" if replay else WALK, "Pale tile · Walkable floor"))
    if not replay:
        items.extend(
            [
                (TRAIL, "Copper line · Agent’s path"),
                ("linear-gradient(90deg,#36324d,#294536,#4d3030)", "Dark changing lines · Wall edges"),
            ]
        )
        if world.lava_index:
            items.append(("#a12a25", "Dark red cross × · Agent destroyed"))
    visits = ("#d7eee2", "#125a4c") if replay else (VISITS[0], VISITS[-1])
    items.extend(
        [
            (f"linear-gradient(90deg,{','.join(visits)})", "Green shading · Darker means more visits"),
            (f"linear-gradient(90deg,{','.join(FLOOR_COLORS)})", "Green borders · Floors L0 to L3"),
        ]
    )
    return items


def game_legend(world):
    items = "".join(
        f'<li><i aria-hidden="true" style="background:{paint}"></i>{escape(label)}</li>'
        for paint, label in legend_items(world)
    )
    return (
        '<section class="map-legend" lang="en" dir="ltr" aria-labelledby="map-legend-heading">'
        f'<h3 id="map-legend-heading">Map color key</h3><ul>{items}</ul></section>'
    )
