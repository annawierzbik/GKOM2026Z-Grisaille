"""Things gameplay asks the UI to show. Texts for them are in docs/ingame_text.md."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Bark(Enum):
    """Lucienne's lines, shown as a subtitle. The UI applies the repeat cooldown."""

    TOO_DARK = "too_dark"
    WRONG_COLOR = "wrong_color"
    PIPETTE_FULL = "pipette_full"
    NO_ROOM = "no_room"
    FIRST_COLOR = "first_color"
    LADY_SEES = "lady_sees"
    CAUGHT = "caught"
    RESPAWN = "respawn"


class Card(Enum):
    """Tutorial cards; each is shown once per session."""

    PIPETTE = "T1"
    PALETTE = "T2"
    PAINTING = "T3"
    MIXING = "T4"
    NOTHING_IS_LOST = "T5"
    JOY = "T6a"
    ANGER = "T6b"
    SADNESS = "T6c"
    LADY = "T7"


@dataclass(frozen=True)
class Note:
    """A readable note: a ready image, or plain text when the level has no image for it."""

    image: str | None = None
    text: str | None = None


@dataclass(frozen=True)
class LevelFinished:
    level_id: str


Event = Bark | Card | Note | LevelFinished
