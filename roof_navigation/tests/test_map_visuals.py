import json
from unittest import TestCase

import numpy as np
from matplotlib.colors import to_rgb

from environment.building import BUILDINGS, COURSE_BUILDINGS, Frame, State
from paths import DOCS_DIR
from ui.map_legend import legend_items
from ui.render_3d import LAVA_COLORS, TRAP_COLOR, draw_scene, geometry


class MapVisualTests(TestCase):
    def test_hazards_fill_the_grid_and_keep_their_colors_with_heat(self):
        world = BUILDINGS["Olympus Citadel"]
        mesh, _ = geometry(world)
        for level, row, col in world.traps:
            y, z = world.size - 1 - row, level * world.size * 0.48
            corners = {(col + dx, y + dy, z) for dx in (-0.5, 0.5) for dy in (-0.5, 0.5)}
            self.assertTrue(
                any(
                    color == TRAP_COLOR and set(face) == corners
                    for color, face in zip(mesh.colors, mesh.faces)
                )
            )
        lava = next(cell for cell in world.lava_index if cell[0] == 2)
        trap = next(iter(world.traps))
        for visits, color in enumerate(LAVA_COLORS):
            history = visits << (2 * world.lava_index[lava])
            frames = [Frame(State(trap, -5)), Frame(State(lava, -4, history))]
            fig = draw_scene(frames, 1, heat=True, building=world)
            pixels = fig.axes[1].images[0].get_array()
            np.testing.assert_allclose(pixels[lava[1:]], to_rgb(color))
            np.testing.assert_allclose(pixels[trap[1:]], to_rgb(TRAP_COLOR))
            fig.clear()

    def test_bundled_replay_has_the_english_key_for_each_map(self):
        page = (DOCS_DIR / "building_heatmap.html").read_text(encoding="utf-8")
        data = json.loads(page.split('id="dataset">', 1)[1].split("</script>", 1)[0])
        for name, world in COURSE_BUILDINGS.items():
            self.assertEqual(
                data["buildings"][name]["legend"], [list(item) for item in legend_items(world, replay=True)]
            )
