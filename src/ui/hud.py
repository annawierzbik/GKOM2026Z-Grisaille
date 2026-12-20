"""In-game overlay: palette, mixing tray, pipette, prompts, subtitles and the Lady's eye."""

from __future__ import annotations

import math
import random
from collections.abc import Iterable

from pyglm import glm

from src.core.input_state import InputState
from src.core.scene import CameraState
from src.core.types import Color
from src.core.ui_interface import VIRTUAL_HEIGHT, VIRTUAL_WIDTH, UI2DRenderer
from src.gameplay.events import Bark, Event
from src.gameplay.palette import PERMANENT_ORDER, Palette, Pigment
from src.gameplay.session import Session

from . import texts
from .controls import Action, label

Circle = tuple[float, float, float]  # centre x, y and radius on the virtual screen
Place = tuple[str, int]  # ("slot" | "permanent" | "input" | "result" | "pipette", index)

BARK_TIME = 2.5
BARK_COOLDOWN = 10.0

_CENTER_X, _CENTER_Y = VIRTUAL_WIDTH / 2, VIRTUAL_HEIGHT / 2
_PALETTE = (36.0, 745.0, 0.69)  # x, y and scale of UI/palette.png
_TRAY = (1500.0, 900.0, 0.8)
_PIPETTE = (1670.0, 680.0, 210.0)
_BLOB_FILL = 2.0 / 0.94  # the blob fills ~94% of its square

# Centres and radii from UI/palette_slots.txt and UI/mixing_tray_slots.txt.
_SLOTS = ((171, 136, 54), (337, 106, 54), (499, 140, 54))
_PERMANENT = ((541, 291, 36), (428, 360, 36), (304, 380, 36))
_INPUTS = ((79, 39, 27), (79, 102, 26))
_RESULT = (368, 67, 68)


def _on_screen(origin: tuple[float, float, float], circle: tuple[int, int, int]) -> Circle:
    x, y, scale = origin
    return x + circle[0] * scale, y + circle[1] * scale, circle[2] * scale


CIRCLES: dict[Place, Circle] = {
    **{("slot", i): _on_screen(_PALETTE, c) for i, c in enumerate(_SLOTS)},
    **{("permanent", i): _on_screen(_PALETTE, c) for i, c in enumerate(_PERMANENT)},
    **{("input", i): _on_screen(_TRAY, c) for i, c in enumerate(_INPUTS)},
    ("result", 0): _on_screen(_TRAY, _RESULT),
    ("pipette", 0): (_PIPETTE[0] + 105.0, _PIPETTE[1] + 105.0, 80.0),
}


def place_at(x: float, y: float) -> Place | None:
    for place, (cx, cy, radius) in CIRCLES.items():
        if math.hypot(x - cx, y - cy) <= radius:
            return place
    return None


def over_tray(x: float, y: float) -> bool:
    left, top, scale = _TRAY
    return left <= x <= left + 480 * scale and top <= y <= top + 180 * scale


def pigment_at(palette: Palette, place: Place) -> Pigment | None:
    kind, index = place
    if kind == "slot":
        return palette.slots[index]
    if kind == "permanent":
        color = PERMANENT_ORDER[index]
        return Pigment(color) if color in palette.permanent else None
    if kind == "input":
        return palette.tray[index]
    return palette.tray_result if kind == "result" else palette.pipette


def drop(palette: Palette, source: Place, target: Place | None, on_tray: bool) -> None:
    """Finish a drag. Letting go where it started counts as a click."""
    kind, index = source
    if kind in ("slot", "permanent"):
        if on_tray and kind == "slot":
            palette.drop_slot_in_tray(index)
        elif on_tray:
            palette.drop_permanent_in_tray(PERMANENT_ORDER[index])
        return
    if target is None or target[0] not in ("slot", kind):
        return
    slot = target[1] if target[0] == "slot" else palette.free_slot()
    if kind == "pipette":
        palette.pour()
    elif kind == "result" and slot is not None:
        palette.take_tray_result(slot)
    elif kind == "input":
        # A permanent colour needs no slot, so it can leave the tray even when all are full.
        palette.take_tray_input(index, slot if slot is not None else 0)


def project(camera: CameraState, aspect: float, point: glm.vec3) -> tuple[float, float] | None:
    """World point to virtual screen coordinates; None behind the camera."""
    view = glm.lookAt(camera.position, camera.target, glm.vec3(0.0, 1.0, 0.0))
    proj = glm.perspective(glm.radians(camera.fov_deg), aspect, camera.near, camera.far)
    clip = proj * view * glm.vec4(point, 1.0)
    if clip.w <= 0.0:
        return None
    # The virtual screen is a 16:9 area centred in a window of any shape.
    half_w = max(VIRTUAL_WIDTH / 2, VIRTUAL_HEIGHT / 2 * aspect)
    half_h = half_w / aspect
    return (
        VIRTUAL_WIDTH / 2 + clip.x / clip.w * half_w,
        VIRTUAL_HEIGHT / 2 - clip.y / clip.w * half_h,
    )


def prompts(session: Session) -> list[str]:
    """What the player can do with the highlighted object, each with its key."""
    name = session.target
    if name is None:
        return []
    script, paint = session.script, session.paint
    lines = []
    if paint.is_source(name) and script.can_take(name):
        lines.append(f"[{label(Action.TAKE)}] {texts.TAKE}")
    if paint.is_paintable(name) and session.palette.selected_pigment is not None:
        lines.append(f"[{label(Action.PAINT)}] {texts.PAINT}")
    if "note_screen" in session.scene.objects[name].extras:
        lines.append(f"[{label(Action.INTERACT)}] {texts.READ}")
    elif script.can_interact(name):
        lines.append(f"[{label(Action.INTERACT)}] {script.interact_label(name)}")
    return lines


class Hud:
    def __init__(self, rng: random.Random | None = None) -> None:
        self._rng = rng or random.Random()
        self._time = 0.0
        self._bark = ""
        self._bark_until = 0.0
        self._last_said: dict[Bark, float] = {}
        self.dragging: Place | None = None
        self._cursor = (0.0, 0.0)
        self._cursor_free = False

    def show(self, events: Iterable[Event]) -> None:
        for event in events:
            if isinstance(event, Bark):
                said = self._last_said.get(event, -math.inf)
                if self._time - said >= BARK_COOLDOWN:
                    self._last_said[event] = self._time
                    self._bark = self._rng.choice(texts.BARKS[event])
                    self._bark_until = self._time + BARK_TIME

    @property
    def subtitle(self) -> str:
        return self._bark if self._time < self._bark_until else ""

    def update(self, inp: InputState, palette: Palette, dt: float, cursor_free: bool) -> None:
        self._time += dt
        self._cursor = (inp.mouse_x, inp.mouse_y)
        self._cursor_free = cursor_free
        if not cursor_free:
            self.dragging = None
            return
        here = place_at(*self._cursor)
        if 0 in inp.mouse_pressed and here and pigment_at(palette, here):
            self.dragging = here
            if here[0] == "slot":
                palette.select_slot(here[1])
            elif here[0] == "permanent":
                palette.select_permanent(PERMANENT_ORDER[here[1]])
        if 0 in inp.mouse_released and self.dragging:
            drop(palette, self.dragging, here, over_tray(*self._cursor))
            self.dragging = None

    # --- Drawing ---

    def draw(self, ui: UI2DRenderer, session: Session, aspect: float) -> None:
        if not self._cursor_free:
            # The sky, lilies and ponds are picked by looking at them.
            ui.draw_rect(_CENTER_X - 4.0, _CENTER_Y - 4.0, 8.0, 8.0, (0.0, 0.0, 0.0, 0.5))
            ui.draw_rect(_CENTER_X - 2.0, _CENTER_Y - 2.0, 4.0, 4.0, (1.0, 1.0, 1.0, 0.9))
        self._draw_prompts(ui, session, aspect)
        self._draw_palette(ui, session.palette)
        eye = session.script.lady_eye
        if eye is not None:
            ui.draw_sprite(f"UI/{eye.value}.png", 862.0, 20.0, 196.0, 131.0)
        if self.subtitle:
            _text(ui, self.subtitle, _CENTER_X, 960.0, 40)

    def _draw_palette(self, ui: UI2DRenderer, palette: Palette) -> None:
        x, y, scale = _PALETTE
        ui.draw_sprite("UI/palette.png", x, y, 660 * scale, 460 * scale)
        x, y, scale = _TRAY
        ui.draw_sprite("UI/mixing_tray.png", x, y, 480 * scale, 180 * scale)
        px, py, size = _PIPETTE
        held = palette.pipette
        name = held.color.value if held else "empty"
        ui.draw_sprite(f"UI/pipette_{name}.png", px, py, size, size)

        selected = palette.selected
        for place, circle in CIRCLES.items():
            pigment = pigment_at(palette, place)
            if pigment is None or place[0] == "pipette":
                continue
            # A permanent colour stays on the palette while a copy is dragged.
            if place != self.dragging or place[0] == "permanent":
                _blob(ui, pigment.color, circle)
            if selected == (
                PERMANENT_ORDER[place[1]] if place[0] == "permanent" else place[1]
            ) and place[0] in ("slot", "permanent"):
                cx, cy, radius = circle
                ring = radius * 3.2
                ui.draw_sprite("UI/highlight_ring.png", cx - ring / 2, cy - ring / 2, ring, ring)
        if self.dragging is not None:
            pigment = pigment_at(palette, self.dragging)
            if pigment is not None:
                _blob(ui, pigment.color, (*self._cursor, 34.0))

        if held is not None:
            _text(ui, texts.POUR_HINT, px + size / 2, py - 24.0, 28)
        if not self._cursor_free and any(palette.slots):
            _text(ui, texts.TRAY_HINT, 1692.0, 1042.0, 22)

    def _draw_prompts(self, ui: UI2DRenderer, session: Session, aspect: float) -> None:
        lines = prompts(session)
        if not lines:
            return
        box = session.scene.objects[session.target].aabb
        top = glm.vec3((box.min_pt + box.max_pt) * 0.5)
        top.y = box.max_pt.y
        point = project(session.scene.camera, aspect, top)
        if point is None:
            return
        x = min(max(point[0], 200.0), VIRTUAL_WIDTH - 200.0)
        y = min(max(point[1] - 50.0 - 36.0 * len(lines), 170.0), 700.0)
        for i, line in enumerate(lines):
            _text(ui, line, x, y + 36.0 * i, 30)


def _blob(ui: UI2DRenderer, color: Color, circle: Circle) -> None:
    x, y, radius = circle
    size = radius * _BLOB_FILL
    ui.draw_sprite(f"UI/paint_{color.value}.png", x - size / 2, y - size / 2, size, size)


def _text(ui: UI2DRenderer, text: str, x: float, y: float, size: int) -> None:
    """Centred light text with a dark shadow, readable on any background."""
    ui.draw_text(text, x + 2, y + 2, size, color=(0.0, 0.0, 0.0, 0.85), align="center")
    ui.draw_text(text, x, y, size, color=(0.96, 0.93, 0.85, 1.0), align="center")
