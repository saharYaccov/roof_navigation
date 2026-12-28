"""Render a cutaway building with a floor visit map using Matplotlib mplot3d."""

from collections import Counter
from math import cos, tau
from random import Random

import matplotlib

matplotlib.use("Agg")
from functools import lru_cache
from itertools import groupby

import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure
from matplotlib.offsetbox import AnnotationBbox, DrawingArea
from matplotlib.patches import Circle, Wedge
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

from environment.building import DEFAULT

PAPER = "#f3f6f4"
WALK = "#e6ece8"
TRAIL = "#c65c18"
AGENT = "#ffdf12"
AGENT_NAME = "sonexaII"
RIM = ("#ee8b09", "#aabb16", "#fff4a0")
FLOOR_COLORS = ("#064a32", "#1e784b", "#439c50", "#78ad27")
STAIR_RED = "#e03232"
FLAG_GREEN = "#16ff18"
TRAP_COLOR = "#9628e8"
# Entry counts 0, 1, 2, then the open tile from the third entry onward.
LAVA_COLORS = ("#ff961c", "#ff8114", "#f26a08", "#bc4900")


def rim_colors(seed, frame):
    # Alternate permutation parity: adjacent frames always differ, even on WAIT.
    colors = [RIM[0], RIM[2], RIM[1]] if frame % 2 else list(RIM)
    offset = Random(f"{seed}:{frame}").randrange(3)
    return colors[offset:] + colors[:offset]


def draw_agent(ax, xyz, colors):
    symbol = DrawingArea(22, 22)
    symbol.add_artist(Circle((11, 11), 10, facecolor=AGENT, edgecolor="#51451a", linewidth=1))
    for i, color in enumerate(colors):
        symbol.add_artist(Wedge((11, 11), 9.5, i * 120, (i + 1) * 120, width=3, facecolor=color))
    px, py, _ = proj3d.proj_transform(*xyz, ax.get_proj())
    box = AnnotationBbox(
        symbol, (px, py), xycoords="data", box_alignment=(0.5, 0.5), frameon=False, pad=0, zorder=9
    )
    ax.add_artist(box)


VISITS = ("#d2e8db", "#a8d5c0", "#79b99e", "#50a084", "#307f69")


class Surfaces:
    def __init__(self):
        self.faces = []
        self.colors = []

    def face(self, vertices, color):
        self.faces.append(vertices)
        self.colors.append(color)

    def tile_strip(self, first_col, last_col, y, z, color):
        left, right = first_col - 0.5, last_col + 0.5
        self.face([(left, y - 0.5, z), (right, y - 0.5, z), (right, y + 0.5, z), (left, y + 0.5, z)], color)

    def block(self, x0, x1, y0, y1, base, top, color, *, draw_lid=True):
        bottom = [(x0, y0, base), (x1, y0, base), (x1, y1, base), (x0, y1, base)]
        lid = [(x, y, top) for x, y, _ in bottom]
        rgb = to_rgb(color)
        for i, shade in enumerate((0.80, 0.72, 0.84, 0.91)):
            j = (i + 1) % 4
            self.face([bottom[i], bottom[j], lid[j], lid[i]], tuple(v * shade for v in rgb))
        if draw_lid:
            self.face(lid, color)


def barrier_color(phase, position=0):
    angle = tau * (phase / 10 + position)
    return tuple(0.12 + 0.24 * (0.5 + 0.5 * cos(angle - channel * tau / 3)) for channel in range(3))


@lru_cache(maxsize=4)
def staircase_geometry(building):
    """Fold each cutaway stair back to the column shared by its two landings."""
    mesh = Surfaces()
    rails = []
    routes = {}
    n = building.size
    rise = n * 0.48
    run, width = max(1.35, n * 0.14), max(0.85, n * 0.072)
    count = 6
    step_height = rise / (2 * count)
    for lower, upper in building.stairs:
        z0, row, col = lower
        y = n - 1 - row
        direction = 1 if col < n / 2 else -1
        start = col + direction * width * 0.20
        turn = start + direction * run
        route = [(col, y, z0 * rise + 0.15)]
        # Two adjacent flights meet at a half-floor landing. Vertical risers join the treads.
        for flight, (x0, x1) in enumerate(((start, turn), (turn, start))):
            low_y = y - width / 2 + flight * width / 2
            high_y = low_y + width / 2
            outer_y = low_y if flight == 0 else high_y
            rail = []
            for i in range(count):
                a = x0 + (x1 - x0) * i / count
                b = x0 + (x1 - x0) * (i + 1) / count
                base = (z0 + flight / 2) * rise + i * step_height
                top = base + step_height
                route.append(((a + b) / 2, (low_y + high_y) / 2, top + 0.15))
                mesh.face([(a, low_y, top), (b, low_y, top), (b, high_y, top), (a, high_y, top)], "#fa6357")
                mesh.face([(a, low_y, base), (a, high_y, base), (a, high_y, top), (a, low_y, top)], STAIR_RED)
                for side in (low_y, high_y):
                    mesh.face(
                        [
                            (a, side, base - step_height * 0.22),
                            (b, side, top - step_height * 0.22),
                            (b, side, top),
                            (a, side, top),
                        ],
                        "#982729",
                    )
                if i in (0, count // 2, count - 1):
                    foot = ((a + b) / 2, outer_y, top)
                    cap = (foot[0], outer_y, top + rise * 0.09)
                    rails.append((foot, cap))
                    rail.append(cap)
            rails.append(rail)
            if flight == 0:
                route.append((turn + direction * width * 0.15, y, (z0 + 0.5) * rise + 0.15))
        for a, b, height in (
            (col - direction * width * 0.2, start, z0 * rise),
            (turn, turn + direction * width * 0.30, (z0 + 0.5) * rise),
            (col - direction * width * 0.2, start, upper[0] * rise),
        ):
            mesh.block(
                min(a, b),
                max(a, b),
                y - width / 2,
                y + width / 2,
                height - step_height * 0.23,
                height,
                STAIR_RED,
            )
        route.append((col, y, upper[0] * rise + 0.15))
        routes[lower, upper] = route
        routes[upper, lower] = route[::-1]
    return mesh, rails, routes


@lru_cache(maxsize=4)
def geometry(building):
    """Compress runs of adjacent cells; a 64×64 floor needs no per-frame cell mesh."""
    n = building.size
    mesh = Surfaces()
    accents = []
    for level, floor in enumerate(building.floors):
        z = level * n * 0.48
        has_hazards = any("T" in row or "L" in row for row in floor)
        # Tile the surface itself so depth sorting cannot paint a slab over a hazard.
        mesh.block(-0.5, n - 0.5, -0.5, n - 0.5, z - 0.06, z, WALK, draw_lid=not has_hazards)
        for r, row in enumerate(floor):
            for token, items in groupby(enumerate(row), key=lambda pair: pair[1]):
                cols = [c for c, _ in items]
                x0, x1 = cols[0] - 0.48, cols[-1] + 0.48
                y = n - 1 - r
                if has_hazards and token != "L":
                    mesh.tile_strip(cols[0], cols[-1], y, z, TRAP_COLOR if token == "T" else WALK)
                if token in "#B":
                    h = 0.18 if token == "#" else 0.75
                    color = "#a3b2ab" if token == "#" else "#ac6533"
                    mesh.block(x0, x1, y - 0.48, y + 0.48, z, z + h, color)
                    if token == "#":
                        accents.append([(x0, y - 0.46, z + h + 0.01), (x1, y - 0.46, z + h + 0.01)])
    return mesh, accents


def draw_scene(
    frames, cursor, azimuth=-58, elevation=20, heat=True, *, building=DEFAULT, visual_seed=0, frame_id=None
):
    n = building.size
    frame = frames[cursor]
    shown = frames[: cursor + 1]
    counts = Counter(f.cell for f in shown)

    def xyz(cell, lift=0.0):
        z, r, c = cell
        return c, n - 1 - r, z * n * 0.48 + lift

    fig = Figure(figsize=(8, 5.9), dpi=120 if n >= 32 else 96, facecolor=PAPER)
    fig.text(0.035, 0.946, building.name, size=19, weight="bold", color="#164733")
    fig.text(0.035, 0.90, f"Stage {building.stage}    /    {n} × {n}", size=10, color="#36584b")
    ax = fig.add_axes((-0.055, -0.035, 0.86, 0.97), projection="3d", computed_zorder=False)
    ax.set_axis_off()
    ax.set_facecolor(PAPER)
    ax.set_proj_type("ortho")
    ax.set(xlim=(-1, n), ylim=(-1, n), zlim=(-0.6, 1.7 * n))
    ax.set_box_aspect((1, 1, 1.55), zoom=1.02)
    ax.view_init(elev=elevation, azim=azimuth)
    # Static floors and obstacles share a depth-sorted collection.
    base, accents = geometry(building)
    mesh = Surfaces()
    mesh.faces = list(base.faces)
    mesh.colors = list(base.colors)

    def square(cell, color):
        x, y, z = xyz(cell, 0.07)
        mesh.face(
            [
                (x - 0.45, y - 0.45, z),
                (x + 0.45, y - 0.45, z),
                (x + 0.45, y + 0.45, z),
                (x - 0.45, y + 0.45, z),
            ],
            color,
        )

    if heat:
        for cell, count in counts.items():
            if cell in building.cells and building.tile(cell) not in "TL":
                square(cell, VISITS[min(count, len(VISITS)) - 1])
    lava_colors = {cell: LAVA_COLORS[building.visits(cell, frame.state.lava)] for cell in building.lava_index}
    for cell, color in lava_colors.items():
        x, y, z = xyz(cell)
        mesh.tile_strip(x, x, y, z, color)
    ax.add_collection3d(
        Poly3DCollection(mesh.faces, facecolors=mesh.colors, edgecolors="none", zorder=2), autolim=False
    )
    if accents:
        ax.add_collection3d(
            Line3DCollection(
                accents,
                colors=[barrier_color(frame.phase, i / 19) for i in range(len(accents))],
                linewidths=0.65,
                zorder=3,
            ),
            autolim=False,
        )
    grid = []
    for z in range(4):
        h = z * n * 0.48 + 0.015
        for k in range(n + 1):
            grid.extend(
                [[(k - 0.5, -0.5, h), (k - 0.5, n - 0.5, h)], [(-0.5, k - 0.5, h), (n - 0.5, k - 0.5, h)]]
            )
    ax.add_collection3d(
        Line3DCollection(grid, colors=[(0.23, 0.36, 0.28, 0.16)], linewidths=0.28, zorder=3), autolim=False
    )
    for z, col in enumerate(FLOOR_COLORS):
        h = z * n * 0.48
        ax.plot(
            [-0.5, n - 0.5, n - 0.5, -0.5, -0.5],
            [-0.5, -0.5, n - 0.5, n - 0.5, -0.5],
            [h] * 5,
            color=col,
            lw=1.8,
            zorder=4,
        )
        ax.text(-0.9, -0.6, h, f"L{z}", color=col, fontweight="bold", ha="right", zorder=6)
    # Show the inter-floor connectors in the cutaway even when a projected floor overlaps them.
    is_open = frame.phase > 0
    gate_color = barrier_color(frame.phase)
    stairs, rails, stair_routes = staircase_geometry(building)
    if is_open:
        ax.add_collection3d(
            Poly3DCollection(stairs.faces, facecolors=stairs.colors, edgecolors="none", zorder=5),
            autolim=False,
        )
        ax.add_collection3d(
            Line3DCollection(rails, colors="#9e2e2d", linewidths=0.85, zorder=5.1), autolim=False
        )
    else:
        gates = [xyz(cell, 0.08) for edge in building.stairs for cell in edge]
        ax.scatter(
            *zip(*gates), marker="x", s=47, linewidths=2, color=[gate_color], depthshade=False, zorder=5
        )
    x, y, z = xyz(building.goal, 0.1)
    scale = max(0.8, n / 22)
    ax.plot([x, x], [y, y], [z, z + scale], color="black", zorder=6)
    ax.add_collection3d(
        Poly3DCollection(
            [[(x, y, z + scale), (x + scale, y, z + 0.75 * scale), (x, y, z + 0.5 * scale)]],
            facecolors=FLAG_GREEN,
            edgecolors="black",
            zorder=7,
        ),
        autolim=False,
    )
    path = []
    for i, f in enumerate(shown):
        if i and f.action in (0, 5):
            route = stair_routes.get((shown[i - 1].cell, f.cell))
            if route:
                path.extend(route[1:-1])
        if f.entered and f.entered != f.cell:
            path.append(xyz(f.entered, 0.15))
        path.append(xyz(f.cell, 0.15))
    if len(path) > 1:
        ax.plot(*zip(*path), color=TRAIL, lw=1.7, zorder=7)
    destroyed = frame.event == "destroyed"
    marked = frame.entered if destroyed else frame.cell
    pos = xyz(marked, 0.19)
    if destroyed:
        ax.scatter(*pos, marker="x", color="#a12a25", s=70, zorder=9)
    else:
        draw_agent(ax, pos, rim_colors(visual_seed, cursor if frame_id is None else frame_id))
    ax.text(
        *xyz(marked, max(0.65, n * 0.055)),
        AGENT_NAME + " · DESTROYED" if destroyed else AGENT_NAME,
        ha="center",
        fontsize=9,
        zorder=10,
        color="#55430d",
        bbox=dict(facecolor="#fffae2", alpha=0.9, edgecolor="none", pad=1.1),
    )
    # A true tile map keeps single squares legible even on Olympus.
    z = max(0, frame.cell[0])
    top = fig.add_axes((0.65, 0.20, 0.33, 0.56) if n >= 32 else (0.72, 0.28, 0.26, 0.42))
    colors = {
        "#": "#85938d",
        "B": "#965429",
        "T": TRAP_COLOR,
        "L": LAVA_COLORS[0],
        "G": FLAG_GREEN,
        "S": "#60b796",
        ".": WALK,
    }
    pixels = np.array([[to_rgb(colors[ch]) for ch in row] for row in building.floors[z]])
    if heat:
        for (level, r, c), count in counts.items():
            if level == z and building.floors[z][r][c] == ".":
                pixels[r, c] = to_rgb(VISITS[min(count, len(VISITS)) - 1])
    for (level, r, c), color in lava_colors.items():
        if level == z:
            pixels[r, c] = to_rgb(color)
    top.imshow(pixels, interpolation="nearest")
    landings = {
        cell: marker
        for lower, upper in building.stairs
        for cell, marker in ((lower, "^"), (upper, "v"))
        if cell[0] == z
    }
    if destroyed:
        top.scatter(marked[2], marked[1], marker="x", s=48, color="#a12a25", zorder=5)
    elif marked in lava_colors:
        for color, width in (("#533e13", 3.0), (AGENT, 1.6)):
            top.scatter(
                marked[2], marked[1], s=42, facecolors="none", edgecolors=color, linewidths=width, zorder=5
            )
    else:
        top.scatter(
            marked[2],
            marked[1],
            s=138 if marked in landings else 42,
            facecolor=AGENT,
            edgecolor="#533e13",
            zorder=5,
        )
    for cell, marker in landings.items():
        _, r, c = cell
        size = 31 if cell == marked else 58
        if is_open:
            top.scatter(
                c,
                r,
                marker=marker,
                s=size,
                facecolor=STAIR_RED,
                edgecolor="#751c21",
                linewidths=0.8,
                zorder=6,
            )
        else:
            top.scatter(c, r, marker="x", s=size * 0.75, color=[gate_color], linewidths=1.8, zorder=6)
    top.set_xlabel(
        "▲ Up     ▼ Down" if is_open else "× Closed", fontsize=9, color=STAIR_RED if is_open else gate_color
    )
    top.set_title(f"Floor {z}   ·   {n} × {n}", fontsize=10, color=FLOOR_COLORS[z])
    top.set_xticks(np.arange(n + 1) - 0.5, minor=True)
    top.set_yticks(np.arange(n + 1) - 0.5, minor=True)
    top.grid(which="minor", color="#5e7768", alpha=0.22, linewidth=0.3)
    top.tick_params(which="both", bottom=False, left=False, labelbottom=False, labelleft=False)
    for spine in top.spines.values():
        spine.set_color(FLOOR_COLORS[z])
        spine.set_linewidth(1.8)
    return fig
