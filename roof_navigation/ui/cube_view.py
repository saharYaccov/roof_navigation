"""Build one replayable board snapshot for the animated cube renderer."""

import json
from html import escape

from environment.cube_rules import frame_motion, tile_color, tile_layout


def cube_board(session, token=None, azimuth=-58, elevation=20, heat=True):
    frames = session.frames[: session.cursor + 1]
    end = frames[-1]
    motion = frame_motion(end) if token else None
    source = frames[-2] if motion else end
    tiles = tile_layout(frames[:-1] if motion else frames)
    pads = session.building.landings(source.state.orientation)
    counts = {}
    if heat:
        for f in frames:
            counts[f.cell] = counts.get(f.cell, 0) + 1
    data = dict(
        tiles=[[z, r, c, tile_color(tile)] for (z, r, c), tile in tiles.items()],
        agent=end.entered if motion else end.cell,
        final=end.cell,
        goal=session.building.goal,
        pads=pads,
        visits=[[*cell, n] for cell, n in counts.items()],
        turn=[motion.right, motion.left] if motion else [0, 0],
        swaps=motion.pairs if motion else [],
        duration=motion.seconds if motion else 0,
        token=token,
        step=end.state.steps,
        azimuth=azimuth,
        elevation=elevation,
    )
    payload = escape(json.dumps(data, separators=(",", ":")), quote=True)
    return (
        f'<div class="cube-frame" data-frame="{payload}"><canvas width="960" height="700" '
        'style="width:100%;height:auto;background:#f3f6f4;border-radius:10px" '
        'aria-label="Gods’ Cube, three 8 by 8 layers and the active floor"></canvas></div>'
    )
