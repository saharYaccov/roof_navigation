"""Reversible tile permutations and the agent's observations in the Gods' Cube."""

from functools import lru_cache
from typing import NamedTuple

SIZE = 8
PERIOD = 5
MOTION_SPEED = 10
EXTRA_SWAP_PAIRS = 10
LAYOUT_VERSION = "cube-v2"
YELLOW, WHITE = "#ffdb36", "#ffffff"


class CubeState(NamedTuple):
    cell: tuple[int, int, int]
    steps: int = 0
    roof_steps: int = 0
    roof_budget: int = -1  # Set once, on the first ascent to layer three.
    orientation: int = 0
    right: int = 0
    left: int = 0

    @property
    def clock(self):
        return PERIOD - self.steps % PERIOD

    @property
    def lava(self):
        return 0

    @property
    def lower_steps(self):
        return self.steps - self.roof_steps


def turn(cell, quarters):
    z, row, col = cell
    for _ in range(quarters % 4):
        row, col = col, SIZE - 1 - row
    return z, row, col


def paired_tiles(values):
    """Sixteen one-based coordinates, paired in input order, duplicates removed."""
    values = tuple(values)
    if len(values) != 16 or any(type(v) is not int or not 1 <= v <= SIZE for v in values):
        raise ValueError("Expected 16 integer coordinates from 1 to 8")
    return tuple(dict.fromkeys(zip(values[::2], values[1::2])))


@lru_cache(maxsize=256)
def swap_pairs(cycle):
    # Integer arithmetic only. Two cycles with the same index always exchange the same tiles.
    original = paired_tiles(1 + (i * (i + 1) // 2 + 3 * cycle + (i // 2) * cycle) % SIZE for i in range(16))
    pairs = list(original)
    # A stride of 17 visits all 64 positions before repeating.
    for offset in range(SIZE * SIZE):
        row, col = divmod((11 * cycle + 17 * offset) % (SIZE * SIZE), SIZE)
        position = (row + 1, col + 1)
        if position not in pairs:
            pairs.append(position)
            if len(pairs) == len(original) + EXTRA_SWAP_PAIRS:
                break
    return tuple(pairs)


class Motion(NamedTuple):
    right: int = 0
    left: int = 0
    pairs: tuple = ()

    @property
    def seconds(self):
        return (self.right + self.left if not self.pairs else 1) / MOTION_SPEED

    def carry(self, cell):
        z, r, c = cell
        if self.pairs:
            if z < 2 and (r + 1, c + 1) in self.pairs:
                return 1 - z, r, c
        elif z == 0:
            return turn(cell, self.right - self.left)
        return cell


def frame_motion(frame):
    if frame.event == "cube_turn":
        return Motion(frame.state.right, frame.state.left)
    if frame.event == "cube_swap":
        return Motion(pairs=swap_pairs(frame.state.steps // PERIOD))
    return None


def tile_color(tile):
    z, r, c = tile
    inside = (r - 3.5) ** 2 + (c - 3.5) ** 2 <= 4**2
    return YELLOW if (z == 0 and inside) or (z == 1 and not inside) else WHITE


def tile_layout(frames):
    """Map current coordinates to material tile IDs, without replaying agent decisions."""
    tiles = {(z, r, c): (z, r, c) for z in range(3) for r in range(SIZE) for c in range(SIZE)}
    for frame in frames:
        motion = frame_motion(frame)
        if motion:
            tiles = {motion.carry(pos): tile for pos, tile in tiles.items()}
    return tiles
