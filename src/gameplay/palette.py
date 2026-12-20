"""Pure colour inventory: pigments, 3-slot palette, pipette and mixing tray."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto

from src.core.types import Color

SLOT_COUNT = 3
PERMANENT_ORDER: tuple[Color, ...] = (Color.YELLOW, Color.RED, Color.BLUE)

_MIXES: dict[frozenset[Color], Color] = {
    frozenset({Color.YELLOW, Color.BLUE}): Color.GREEN,
    frozenset({Color.YELLOW, Color.RED}): Color.ORANGE,
    frozenset({Color.RED, Color.BLUE}): Color.VIOLET,
}


@dataclass(frozen=True)
class Pigment:
    """A colour being carried, with the names of the objects it was taken from.

    Permanent colours have no origins. A mix keeps the origins of both parts, so every colour
    can always be sent back to where it came from.
    """

    color: Color
    origins: tuple[str, ...] = ()


def mix_colors(a: Color, b: Color) -> Color | None:
    """Return the mix of two primary colours, or None when they don't mix."""
    return _MIXES.get(frozenset({a, b}))


class PourResult(Enum):
    POURED = auto()
    ABSORBED = auto()  # the colour is already permanent, so no slot is needed
    PIPETTE_EMPTY = auto()
    NO_ROOM = auto()


class Palette:
    """Player inventory. Pigments only move between places here; they are never destroyed,
    except for pigments of a permanent (unlimited) colour."""

    def __init__(self, permanent: set[Color] | None = None) -> None:
        self.slots: list[Pigment | None] = [None] * SLOT_COUNT
        self.permanent: set[Color] = set(permanent or ())
        self.pipette: Pigment | None = None
        self.tray: list[Pigment | None] = [None, None]
        self.tray_result: Pigment | None = None
        self._selected: int | Color | None = None  # slot index or permanent colour

    # --- Selection ---

    @property
    def selected(self) -> int | Color | None:
        return self._selected

    @property
    def selected_pigment(self) -> Pigment | None:
        if isinstance(self._selected, Color):
            return Pigment(self._selected) if self._selected in self.permanent else None
        if self._selected is None:
            return None
        return self.slots[self._selected]

    def select_slot(self, index: int) -> bool:
        if self.slots[index] is None:
            return False
        self._selected = index
        return True

    def select_permanent(self, color: Color) -> bool:
        if color not in self.permanent:
            return False
        self._selected = color
        return True

    def take_selected(self) -> Pigment | None:
        """Remove and return the selected pigment. A permanent colour stays on the palette."""
        pigment = self.selected_pigment
        if pigment is not None and isinstance(self._selected, int):
            self._clear_slot(self._selected)
        return pigment

    # --- Pipette ---

    def pour(self) -> PourResult:
        """Empty the pipette into the first free slot."""
        if self.pipette is None:
            return PourResult.PIPETTE_EMPTY
        if self.pipette.color in self.permanent:
            self.pipette = None
            return PourResult.ABSORBED
        slot = self.free_slot()
        if slot is None:
            return PourResult.NO_ROOM
        self.slots[slot] = self.pipette
        self.pipette = None
        return PourResult.POURED

    def free_slot(self) -> int | None:
        return next((i for i, p in enumerate(self.slots) if p is None), None)

    # --- Mixing tray ---

    def drop_slot_in_tray(self, index: int) -> bool:
        pigment = self.slots[index]
        if pigment is None or not self._drop_in_tray(pigment):
            return False
        self._clear_slot(index)
        return True

    def drop_permanent_in_tray(self, color: Color) -> bool:
        return color in self.permanent and self._drop_in_tray(Pigment(color))

    def take_tray_result(self, slot: int) -> bool:
        """Move the finished mix into a free slot."""
        if self.tray_result is None or self.slots[slot] is not None:
            return False
        self.slots[slot] = self.tray_result
        self.tray_result = None
        return True

    def take_tray_input(self, index: int, slot: int) -> bool:
        """Take an unmixed colour back out of the tray into a free slot."""
        pigment = self.tray[index]
        if pigment is None:
            return False
        if pigment.color in self.permanent:
            self.tray[index] = None
            return True
        if self.slots[slot] is not None:
            return False
        self.slots[slot] = pigment
        self.tray[index] = None
        return True

    # --- Internals ---

    def _drop_in_tray(self, pigment: Pigment) -> bool:
        if self.tray_result is not None or not pigment.color.is_primary:
            return False
        other = next((p for p in self.tray if p is not None), None)
        if other is None:
            self.tray[0] = pigment
            return True
        mixed = mix_colors(other.color, pigment.color)
        if mixed is None:
            return False
        self.tray = [None, None]
        self.tray_result = Pigment(mixed, other.origins + pigment.origins)
        return True

    def _clear_slot(self, index: int) -> None:
        self.slots[index] = None
        if self._selected == index:
            self._selected = None
