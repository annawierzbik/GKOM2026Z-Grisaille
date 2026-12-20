"""Grisaille entry point: connects the window and the renderers with the game flow.

Usage: python -m src.main            start from the menu
       python -m src.main L2         jump straight into a level (L1, L2, L3, F)
"""

from __future__ import annotations

import argparse

from pyglm import glm

from src.core import AABB, LevelScene, WorldObject
from src.level_loading import load_level
from src.render.animator import CHARACTER_GLB_PATHS, CharacterRigGPU, load_character_glb
from src.render.glb_loader import LEVEL_GLB_PATHS, REPO_ROOT, GPUResources
from src.render.renderer3d import DebugOverlayFlags, Renderer3D
from src.render.ui_renderer import UIRenderer
from src.render.window import Window
from src.ui import controls
from src.ui.controls import Action
from src.ui.flow import Flow, Progress, Request
from src.ui.screens import Slides

_PLAYER_BOX = "DEBUG_player"
_PROGRESS_FILE = REPO_ROOT / "progress.txt"


class App:
    def __init__(
        self, level_id: str | None = None, *, visible: bool = True, save_progress: bool = True
    ) -> None:
        self.window = Window(title="Grisaille", visible=visible)
        self.renderer = Renderer3D(self.window.ctx)
        self.ui = UIRenderer(self.window.ctx)
        self.resources: GPUResources | None = None
        self.character_rigs: dict[str, CharacterRigGPU] = {}
        self.flow = Flow(Progress(_PROGRESS_FILE if save_progress else None), level_id)
        self._box = WorldObject(_PLAYER_BOX)
        self._elapsed = 0.0
        self._show_debug = False
        self.window.tick()  # don't count loading time as the first frame

    def step_frame(self) -> None:
        dt = self.window.tick()
        self._elapsed += dt
        inp = self.window.poll_input()
        if controls.pressed(inp, Action.FULLSCREEN):
            self.window.toggle_fullscreen()
        if controls.pressed(inp, Action.DEBUG):
            self._show_debug = not self._show_debug

        showed_slides = isinstance(self.flow.page, Slides)
        request = self.flow.update(inp, dt)
        if showed_slides and not isinstance(self.flow.page, Slides):
            # The slides are full-screen images; drop them all from the sprite cache.
            self.ui.release()
            self.ui = UIRenderer(self.window.ctx)
        if request is Request.LOAD_LEVEL:
            self._load_level(self.flow.wanted_level)
        elif request is Request.QUIT:
            self.window.request_close()

        free = self.flow.wants_cursor or controls.held(inp, Action.FREE_CURSOR)
        self.window.set_cursor_locked(not free)
        self.draw()
        self.window.swap_buffers()

    def _load_level(self, level_id: str) -> None:
        if self.resources is not None:
            self.resources.release()
        scene, self.resources = load_level(self.window.ctx, level_id)
        scene.objects[_PLAYER_BOX] = self._box
        self.flow.level_loaded(scene)
        self._ensure_character_rigs(scene)
        self.window.tick()

    def _ensure_character_rigs(self, scene: LevelScene) -> None:
        for name in scene.characters:
            if name not in self.character_rigs and name in CHARACTER_GLB_PATHS:
                path = CHARACTER_GLB_PATHS[name]
                if path.is_file():
                    self.character_rigs[name] = load_character_glb(self.window.ctx, path, name=name)

    def draw(self) -> None:
        if self.window.is_minimized:
            return
        self.window.sync_viewport()
        if self.flow.shows_world:
            self._draw_world()
        with self.ui.frame(*self.window.framebuffer_size):
            self.flow.draw(self.ui, self.window.aspect_ratio)

    def _draw_world(self) -> None:
        body = self.flow.session.body
        half = glm.vec3(body.radius, 0.0, body.radius)
        top = half + glm.vec3(0.0, body.height, 0.0)
        self._box.aabb = AABB(body.position - half, body.position + top)
        debug = self._show_debug
        show_box = debug or "lucienne" not in self.character_rigs
        self.renderer.render(
            self.flow.session.scene,
            self.resources,
            self.window.aspect_ratio,
            elapsed_time=self._elapsed,
            character_rigs=self.character_rigs,
            debug_overlay=DebugOverlayFlags(
                enabled=show_box,
                show_colliders=debug,
                show_triggers=debug,
                show_markers=debug,
                show_lights=debug,
                show_selected_aabb=show_box,
            ),
            selected_object_name=_PLAYER_BOX if show_box else None,
        )

    def close(self) -> None:
        if self.resources is not None:
            self.resources.release()
        for rig in self.character_rigs.values():
            rig.release()
        self.character_rigs.clear()
        self.ui.release()
        self.renderer.release()
        self.window.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Grisaille")
    parser.add_argument("level", nargs="?", choices=sorted(LEVEL_GLB_PATHS))
    app = App(parser.parse_args().level)
    try:
        while not app.window.should_close:
            app.step_frame()
    finally:
        app.close()


if __name__ == "__main__":
    main()
