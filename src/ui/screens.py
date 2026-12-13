"""Full-screen pages and overlays: menu, pause, cards, notes, transitions and story slides."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.core.input_state import InputState
from src.core.ui_interface import VIRTUAL_HEIGHT, VIRTUAL_WIDTH, UI2DRenderer
from src.gameplay.events import Card, Note

from . import controls, texts
from .controls import Action

_CENTER = VIRTUAL_WIDTH / 2
_INK = (0.16, 0.12, 0.10, 1.0)
_LIGHT = (0.93, 0.90, 0.82, 1.0)
_BUTTON = (440.0, 120.0)
_ORDER_FILE = Path(__file__).resolve().parents[2] / "UI" / "story" / "order.txt"

SLIDE_FADE = 0.5


def cover(ui: UI2DRenderer, color: tuple[float, float, float, float]) -> None:
    """Fill the whole window, also outside the centred 16:9 area."""
    ui.draw_rect(-VIRTUAL_WIDTH, -VIRTUAL_HEIGHT, VIRTUAL_WIDTH * 3, VIRTUAL_HEIGHT * 3, color)


@dataclass(frozen=True)
class Button:
    text: str
    y: float
    image: str | None = None  # a ready-made button, with the text on it

    def contains(self, x: float, y: float) -> bool:
        left = _CENTER - _BUTTON[0] / 2
        return left <= x <= left + _BUTTON[0] and self.y <= y <= self.y + _BUTTON[1]

    def draw(self, ui: UI2DRenderer, hovered: bool) -> None:
        suffix = "_hover" if hovered else ""
        image = self.image or "button"
        ui.draw_sprite(f"UI/{image}{suffix}.png", _CENTER - _BUTTON[0] / 2, self.y, *_BUTTON)
        if self.image is None:
            ui.draw_text(self.text, _CENTER, self.y + 40.0, 38, color=_INK, align="center")


class ButtonPage:
    """A column of buttons; `update` returns the text of the clicked one."""

    def __init__(self, buttons: list[Button]) -> None:
        self.buttons = buttons
        self._cursor = (0.0, 0.0)

    def update(self, inp: InputState, dt: float) -> str | None:
        self._cursor = (inp.mouse_x, inp.mouse_y)
        if 0 in inp.mouse_pressed:
            return next((b.text for b in self.buttons if b.contains(*self._cursor)), None)
        return None

    def draw(self, ui: UI2DRenderer) -> None:
        for button in self.buttons:
            button.draw(ui, button.contains(*self._cursor))


class Menu(ButtonPage):
    NEW_GAME, CONTINUE, QUIT = "New Game", "Continue", "Quit"

    def __init__(self, can_continue: bool) -> None:
        names = [(self.NEW_GAME, "button_new_game")]
        if can_continue:
            names.append((self.CONTINUE, "button_continue"))
        names.append((self.QUIT, "button_quit"))
        super().__init__([Button(t, 420.0 + 160.0 * i, f) for i, (t, f) in enumerate(names)])

    def draw(self, ui: UI2DRenderer) -> None:
        cover(ui, (0.07, 0.07, 0.09, 1.0))
        ui.draw_sprite("UI/logo.png", _CENTER - 450.0, 100.0, 900.0, 230.0)
        super().draw(ui)


class Pause(ButtonPage):
    RESUME, RESTART, TO_MENU = "Resume", "Restart level", "Main menu"

    def __init__(self) -> None:
        names = (self.RESUME, self.RESTART, self.TO_MENU)
        super().__init__([Button(t, 330.0 + 150.0 * i) for i, t in enumerate(names)])

    def update(self, inp: InputState, dt: float) -> str | None:
        if controls.pressed(inp, Action.PAUSE):
            return self.RESUME
        return super().update(inp, dt)

    def draw(self, ui: UI2DRenderer) -> None:
        cover(ui, (0.0, 0.0, 0.0, 0.65))
        ui.draw_sprite("UI/panel.png", _CENTER - 450.0, 220.0, 900.0, 640.0)
        super().draw(ui)


class Reading:
    """A tutorial card or a note over the dimmed game; `update` returns True when closed."""

    FADE = 0.2

    def __init__(self, content: Card | Note) -> None:
        self.content = content
        self._age = 0.0

    def update(self, inp: InputState, dt: float) -> bool:
        self._age += dt
        return controls.advanced(inp) or any(
            controls.pressed(inp, a) for a in (Action.INTERACT, Action.PAUSE)
        )

    def draw(self, ui: UI2DRenderer) -> None:
        alpha = min(1.0, self._age / self.FADE)
        white, ink = (1.0, 1.0, 1.0, alpha), (*_INK[:3], alpha)
        cover(ui, (0.0, 0.0, 0.0, 0.65 * alpha))
        if isinstance(self.content, Card):
            title, text = texts.CARDS[self.content]
            ui.draw_sprite("UI/panel.png", _CENTER - 450.0, 200.0, 900.0, 640.0, white)
            ui.draw_text(title, _CENTER, 330.0, 60, color=ink, align="center")
            ui.draw_text(text, _CENTER, 450.0, 36, "italic", ink, "center", max_width=600.0)
        elif self.content.image:
            ui.draw_sprite(self.content.image, _CENTER - 350.0, 70.0, 700.0, 900.0, white)
        else:
            text = self.content.text or ""
            ui.draw_sprite("UI/note_background.png", _CENTER - 350.0, 70.0, 700.0, 900.0, white)
            ui.draw_text(text, _CENTER, 330.0, 38, "italic", ink, "center", max_width=480.0)
        hint = (*_LIGHT[:3], 0.8 * alpha)
        ui.draw_text(texts.CLICK_TO_CLOSE, _CENTER, 1005.0, 28, "italic", hint, "center")


class Transition:
    """The framed painting shown while a level loads; `update` returns True to enter it."""

    FADE = 0.6

    def __init__(self, level_id: str) -> None:
        self.level_id = level_id
        self.loaded = False
        self._age = 0.0

    def update(self, inp: InputState, dt: float) -> bool:
        self._age += dt
        return self.loaded and controls.advanced(inp)

    def draw(self, ui: UI2DRenderer) -> None:
        cover(ui, (0.0, 0.0, 0.0, 1.0))
        alpha = min(1.0, self._age / self.FADE)
        tint = (1.0, 1.0, 1.0, alpha)
        ui.draw_sprite(f"UI/transition_{self.level_id}.png", 160.0, 20.0, 1600.0, 1000.0, tint)
        hint = texts.CLICK_TO_CONTINUE if self.loaded else texts.LOADING
        ui.draw_text(hint, _CENTER, 1028.0, 28, "italic", _LIGHT, "center")


def story_slides(chapter: str) -> list[str]:
    """Slide files of "prologue" or "epilogue" in the order of UI/story/order.txt."""
    lines = _ORDER_FILE.read_text(encoding="utf-8").splitlines()
    files = [line.split("\t")[0] for line in lines if line.strip()]
    return [f"UI/story/{name}" for name in files if name.startswith(chapter)]


def _frame(path: str) -> str:
    """Slides of one frame share a number: prologue_05a and prologue_05b."""
    return Path(path).stem.split("_")[1][:2]


class Slides:
    """Story slides; `update` returns True after the last one, or when skipped with Esc."""

    def __init__(self, files: list[str]) -> None:
        self.files = files
        self.index = 0
        self._previous: str | None = None
        self._age = 0.0

    def update(self, inp: InputState, dt: float) -> bool:
        self._age += dt
        if controls.pressed(inp, Action.PAUSE):
            return True
        if controls.advanced(inp):
            if self.index == len(self.files) - 1:
                return True
            before, self.index = self.files[self.index], self.index + 1
            # Crossfade between frames, instant cut between lines of the same frame.
            same = _frame(before) == _frame(self.files[self.index])
            self._previous = None if same else before
            self._age = SLIDE_FADE if same else 0.0
        return False

    def draw(self, ui: UI2DRenderer) -> None:
        cover(ui, (0.0, 0.0, 0.0, 1.0))
        area = (0.0, 0.0, float(VIRTUAL_WIDTH), float(VIRTUAL_HEIGHT))
        alpha = min(1.0, self._age / SLIDE_FADE)
        if self._previous is not None and alpha < 1.0:
            ui.draw_sprite(self._previous, *area)
        ui.draw_sprite(self.files[self.index], *area, (1.0, 1.0, 1.0, alpha))
