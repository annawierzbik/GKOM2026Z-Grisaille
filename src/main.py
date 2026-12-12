"""Grisaille entry point: connects the window and renderer with gameplay.

Until the HUD and Lucienne's model exist, the palette state is shown in the window title and the
player as a wireframe box.

Usage: python -m src.main [L1|L2|L3|F]
"""

from __future__ import annotations

import argparse
from itertools import combinations

from pyglm import glm

from src.core import AABB, Color, WorldObject
from src.gameplay.palette import Palette, Pigment, mix_colors
from src.gameplay.session import Session
from src.level_loading import load_level
from src.render.glb_loader import LEVEL_GLB_PATHS
from src.render.renderer3d import DebugOverlayFlags, Renderer3D
from src.render.window import Window
from src.ui import controls
from src.ui.controls import Action

_PLAYER_BOX = "DEBUG_player"
_KEY_M = 77  # TEMPORARY: mixes two slots until the HUD has the mixing tray


def mix_first_pair(palette: Palette) -> str:
    """TEMPORARY stand-in for the mixing tray: mix the first two slots that can be mixed."""
    for a, b in combinations(range(len(palette.slots)), 2):
        first, second = palette.slots[a], palette.slots[b]
        if first and second and mix_colors(first.color, second.color):
            palette.drop_slot_in_tray(a)
            palette.drop_slot_in_tray(b)
            palette.take_tray_result(a)
            return f"MIXED {palette.slots[a].color.value.upper()}"
    return "NOTHING_TO_MIX"


class App:
    def __init__(self, level_id: str = "L1", *, visible: bool = True) -> None:
        self.window = Window(title="Grisaille", visible=visible)
        self.renderer = Renderer3D(self.window.ctx)
        scene, self.resources = load_level(self.window.ctx, level_id)
        self.session = Session(scene)
        self._box = WorldObject(_PLAYER_BOX)
        scene.objects[_PLAYER_BOX] = self._box
        self._elapsed = 0.0
        self._show_debug = False
        self._message = ""
        self.window.tick()  # don't count loading time as the first frame

    def step_frame(self) -> None:
        dt = self.window.tick()
        self._elapsed += dt
        inp = self.window.poll_input()

        if controls.pressed(inp, Action.PAUSE):
            self.window.request_close()
        if controls.pressed(inp, Action.FULLSCREEN):
            self.window.toggle_fullscreen()
        if controls.pressed(inp, Action.DEBUG):
            self._show_debug = not self._show_debug
        self.window.set_cursor_locked(not controls.held(inp, Action.FREE_CURSOR))

        self.session.update(dt, controls.player_command(inp))
        if _KEY_M in inp.keys_pressed:
            self._message = mix_first_pair(self.session.palette)
        self._update_title()
        self.draw()
        self.window.swap_buffers()

    def draw(self) -> None:
        if self.window.is_minimized:
            return
        body = self.session.body
        half = glm.vec3(body.radius, 0.0, body.radius)
        top = half + glm.vec3(0.0, body.height, 0.0)
        self._box.aabb = AABB(body.position - half, body.position + top)
        debug = self._show_debug
        self.window.sync_viewport()
        self.renderer.render(
            self.session.scene,
            self.resources,
            self.window.aspect_ratio,
            elapsed_time=self._elapsed,
            debug_overlay=DebugOverlayFlags(
                enabled=True,
                show_colliders=debug,
                show_triggers=debug,
                show_markers=debug,
                show_lights=debug,
            ),
            selected_object_name=_PLAYER_BOX,
        )

    def _update_title(self) -> None:
        def show(pigment: Pigment | None) -> str:
            return pigment.color.value if pigment else "-"

        palette = self.session.palette
        if self.session.results:
            self._message = self.session.results[-1].name
        for event in self.session.events:
            print(event)  # until the UI shows them
        selected = palette.selected
        if isinstance(selected, Color):
            selected = selected.value
        elif selected is not None:
            selected += 1
        self.window.set_title(
            f"Grisaille | target: {self.session.target or '-'}"
            f" | pipette: {show(palette.pipette)}"
            f" | slots: {' '.join(show(p) for p in palette.slots)}"
            f" | selected: {selected or '-'} | {self._message}"
        )

    def close(self) -> None:
        self.resources.release()
        self.renderer.release()
        self.window.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Grisaille")
    parser.add_argument("level", nargs="?", default="L1", choices=sorted(LEVEL_GLB_PATHS))
    app = App(parser.parse_args().level)
    try:
        while not app.window.should_close:
            app.step_frame()
    finally:
        app.close()


if __name__ == "__main__":
    main()
