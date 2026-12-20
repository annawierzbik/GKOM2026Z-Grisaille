"""Everything the player reads during play, from docs/ingame_text.md."""

from __future__ import annotations

from src.gameplay.events import Bark, Card

from .controls import Action, label

CARDS: dict[Card, tuple[str, str]] = {
    Card.PIPETTE: (
        "The Pipette",
        (
            "Colours are emotions — and they can be taken. Aim at something glowing and draw its "
            f"colour out with the pipette [{label(Action.TAKE)}]."
        ),
    ),
    Card.PALETTE: (
        "The Palette",
        (
            f"The pipette holds one colour. Pour it onto your palette [{label(Action.POUR)}] — "
            "you have three slots."
        ),
    ),
    Card.PAINTING: (
        "Painting",
        (
            f"Choose a colour on the palette and paint something grey [{label(Action.PAINT)}]. "
            "Not everything accepts every colour."
        ),
    ),
    Card.MIXING: (
        "Mixing",
        (
            "Drag two colours into the mixing tray. Yellow and blue make green. Yellow and red make "
            "orange. Red and blue make violet. Mixing uses up both colours."
        ),
    ),
    Card.NOTHING_IS_LOST: (
        "Nothing is lost",
        "Every colour can be taken back with the pipette. You can always try again.",
    ),
    Card.JOY: (
        "Joy",
        "Joy is yours now. Yellow stays on your palette for good — it never runs out.",
    ),
    Card.ANGER: (
        "Anger",
        "Anger is yours now. Red stays on your palette for good — it never runs out.",
    ),
    Card.SADNESS: (
        "Sadness",
        "Sadness is yours now. Blue stays on your palette for good — it never runs out.",
    ),
    Card.LADY: (
        "The Lady",
        "The Lady sees only pure colours — yellow, red and blue. Mixed colours are safe from her.",
    ),
}

BARKS: dict[Bark, tuple[str, ...]] = {
    Bark.TOO_DARK: ("I can't see anything here.", "Too dark. I need light."),
    Bark.WRONG_COLOR: ("No… not this one.", "It doesn't want this colour."),
    Bark.PIPETTE_FULL: ("My pipette is full.",),
    Bark.NO_ROOM: ("No room on my palette. I should mix something — or let a colour go.",),
    Bark.FIRST_COLOR: ("It's warm.",),
    Bark.LADY_SEES: ("She's looking at me.",),
    Bark.CAUGHT: ("She found me.",),
    Bark.RESPAWN: ("Again. Carefully this time.",),
}

TAKE, PAINT, READ = "Take colour", "Paint", "Read"
TRAY_HINT = f"Hold [{label(Action.FREE_CURSOR)}] to use the palette"
POUR_HINT = f"[{label(Action.POUR)}] Pour"
CLICK_TO_CLOSE = "click to close"
CLICK_TO_CONTINUE = "click to continue"
LOADING = "…"
