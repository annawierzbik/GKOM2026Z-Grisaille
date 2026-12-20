"""Moves colour between the palette and world objects, and keeps their visual state in sync."""

from __future__ import annotations

from enum import Enum, auto

from src.core.extras import get_accepted_colors, parse_color
from src.core.scene import LevelScene, WorldObject
from src.core.types import Color, ObjectState

from .palette import Palette, Pigment

# Lights whose name does not follow the LIGHT_<object name without level prefix> rule.
_LIGHT_BY_OBJECT: dict[str, str] = {
    "L1_lantern": "LIGHT_lantern_porch",
    "L1_gazebo_lantern": "LIGHT_gazebo",
    "F_hearth": "LIGHT_forge",
    "F_well_water": "LIGHT_well",
}


class TakeResult(Enum):
    TAKEN = auto()
    NOT_A_SOURCE = auto()
    PIPETTE_FULL = auto()


class PaintResult(Enum):
    PAINTED = auto()
    NO_COLOR = auto()  # nothing selected on the palette
    NOT_PAINTABLE = auto()
    OCCUPIED = auto()  # already painted: take its colour first
    REJECTED = auto()  # the object does not accept this colour


def linked_light_name(object_name: str) -> str:
    return _LIGHT_BY_OBJECT.get(object_name) or f"LIGHT_{object_name.partition('_')[2]}"


class PaintSystem:
    """The only code that changes the painted state of objects."""

    def __init__(self, scene: LevelScene, palette: Palette) -> None:
        self._scene = scene
        self._palette = palette
        self.pigments: dict[str, Pigment] = {}  # pigment currently on each painted object
        # Objects that take several coats (L3 ponds): the pigments below the visible one.
        self._under: dict[str, list[Pigment]] = {}
        self._source_colors: dict[str, Color] = {}
        self._primary: dict[str, str] = {}  # linked object -> the one that holds the pigment
        self._glowing = {name for name, obj in scene.objects.items() if obj.glow_visible}

        for name, obj in scene.objects.items():
            color = parse_color(obj.extras.get("color"))
            if obj.extras.get("color_source") and color is not Color.NONE:
                self._source_colors[name] = color
                self._put(name, Pigment(color, (name,)))

    def link(self, primary: str, *others: str) -> None:
        """Make several objects share one pigment, like the two halves of a footbridge."""
        self._primary.update(dict.fromkeys(others, primary))

    def allow_coats(self, name: str) -> None:
        """Let an object be painted again and again; the pipette takes the coats off in turn."""
        self._under[name] = []

    def coats(self, name: str) -> list[Pigment]:
        """Every pigment on an object, the visible one last."""
        top = self.pigments.get(name)
        return [*self._under.get(name, ()), *([top] if top else [])]

    def is_source(self, name: str) -> bool:
        return self._primary.get(name, name) in self.pigments

    def is_paintable(self, name: str) -> bool:
        obj = self._scene.objects.get(name)
        if obj is None or not obj.extras.get("paintable"):
            return False
        return name in self._under or not self.is_source(name)

    def take(self, name: str) -> TakeResult:
        """Draw the colour of an object into the pipette; the object turns grey."""
        name = self._primary.get(name, name)
        if name not in self.pigments:
            return TakeResult.NOT_A_SOURCE
        if self._palette.pipette is not None:
            return TakeResult.PIPETTE_FULL
        self._palette.pipette = self._clear(name)
        return TakeResult.TAKEN

    def paint(self, name: str) -> PaintResult:
        """Move the selected colour onto an object. On failure the colour stays on the palette."""
        name = self._primary.get(name, name)
        pigment = self._palette.selected_pigment
        if pigment is None:
            return PaintResult.NO_COLOR
        obj = self._scene.objects.get(name)
        if obj is None or not obj.extras.get("paintable"):
            return PaintResult.NOT_PAINTABLE
        if name in self.pigments and name not in self._under:
            return PaintResult.OCCUPIED
        if pigment.color not in get_accepted_colors(obj):
            return PaintResult.REJECTED
        self._palette.take_selected()
        self._put(name, pigment)
        return PaintResult.PAINTED

    def wash(self, name: str) -> None:
        """Turn an object grey and send its colour back to where it came from."""
        if name in self.pigments:
            self.return_to_origin(self._clear(name))

    def let_go_selected(self) -> bool:
        """Free the selected slot and send its colour back to the objects it was taken from.

        A mix of permanent colours only has no origins and simply disappears.
        """
        if not isinstance(self._palette.selected, int):
            return False
        pigment = self._palette.take_selected()
        if pigment is None:
            return False
        self.return_to_origin(pigment)
        return True

    def return_to_origin(self, pigment: Pigment) -> None:
        """Repaint every origin of a pigment with its own colour."""
        pending = list(pigment.origins)
        while pending:
            name = pending.pop()
            # The origin may hold another colour by now (an L2 channel): send that one home too.
            while name in self.pigments:
                pending.extend(self._clear(name).origins)
            self._put(name, Pigment(self._source_colors[name], (name,)))

    # --- Internals ---

    def _group(self, name: str) -> list[WorldObject]:
        names = [name, *(other for other, primary in self._primary.items() if primary == name)]
        return [self._scene.objects[n] for n in names]

    def _put(self, name: str, pigment: Pigment) -> None:
        if name in self.pigments:
            self._under[name].append(self.pigments[name])
        self.pigments[name] = pigment
        for obj in self._group(name):
            obj.state = ObjectState.PAINTED
            obj.painted_color = pigment.color
            obj.glow_visible = obj.name in self._glowing
        self._set_light(name, True)

    def _clear(self, name: str) -> Pigment:
        for obj in self._group(name):
            obj.state = ObjectState.GREY
            obj.painted_color = Color.NONE
            obj.glow_visible = False
        self._set_light(name, False)
        pigment = self.pigments.pop(name)
        if self._under.get(name):
            self._put(name, self._under[name].pop())
        return pigment

    def _set_light(self, name: str, enabled: bool) -> None:
        light = self._scene.lights.get(linked_light_name(name))
        if light is not None:
            light.enabled = enabled
