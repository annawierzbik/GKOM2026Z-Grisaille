"""The course of the game: which page is shown and what follows it (no OpenGL)."""

from __future__ import annotations

from collections import deque
from enum import Enum, auto
from pathlib import Path

from src.core.input_state import InputState
from src.core.scene import LevelScene
from src.core.ui_interface import UI2DRenderer
from src.gameplay.events import Card, LevelFinished, Note
from src.gameplay.session import Session

from . import controls
from .controls import Action
from .hud import Hud
from .screens import Menu, Pause, Reading, Slides, Transition, cover, story_slides

LEVEL_ORDER = ("L1", "L2", "L3", "F")


class Request(Enum):
    """What the application has to do, as only it can touch the window and the GPU."""

    LOAD_LEVEL = auto()  # the level is in `Flow.wanted_level`
    QUIT = auto()


class Progress:
    """Remembers the last level reached, for the Continue button."""

    def __init__(self, path: Path | None) -> None:
        self._path = path

    def load(self) -> str | None:
        if self._path is None or not self._path.is_file():
            return None
        level = self._path.read_text(encoding="utf-8").strip()
        return level if level in LEVEL_ORDER else None

    def save(self, level_id: str) -> None:
        if self._path is not None:
            self._path.write_text(level_id, encoding="utf-8")

    def clear(self) -> None:
        if self._path is not None:
            self._path.unlink(missing_ok=True)


class Flow:
    def __init__(self, progress: Progress, start_level: str | None = None) -> None:
        self._progress = progress
        self.session: Session | None = None
        self.hud = Hud()
        self.wanted_level: str | None = None
        self._seen_cards: set[Card] = set()  # each card is shown once per game
        self._readings: deque[Reading] = deque()
        self._after_slides: str | None = None
        self._drawn_transition = False
        self.page: Menu | Pause | Slides | Transition | None = None  # None while playing
        if start_level is None:
            self._open_menu()
        else:
            self._open_transition(start_level)

    @property
    def wants_cursor(self) -> bool:
        return self.page is not None or bool(self._readings)

    @property
    def shows_world(self) -> bool:
        return self.session is not None and (self.page is None or isinstance(self.page, Pause))

    # --- Pages ---

    def _open_menu(self) -> None:
        self.session = None
        self._readings.clear()
        self.page = Menu(self._progress.load() is not None)

    def _open_transition(self, level_id: str) -> None:
        self.session = None
        self._readings.clear()
        self.wanted_level = level_id
        self._drawn_transition = False
        self.page = Transition(level_id)

    def _open_slides(self, chapter: str, then: str | None) -> None:
        self.session = None
        self._after_slides = then
        self.page = Slides(story_slides(chapter))

    def level_loaded(self, scene: LevelScene) -> None:
        self.session = Session(scene, self._seen_cards)
        self.hud = Hud()
        self.wanted_level = None
        self._progress.save(scene.level_id)
        if isinstance(self.page, Transition):
            self.page.loaded = True

    # --- Frame ---

    def update(self, inp: InputState, dt: float) -> Request | None:
        page = self.page
        if isinstance(page, Menu):
            return self._update_menu(page.update(inp, dt))
        if isinstance(page, Slides):
            if page.update(inp, dt):
                if self._after_slides is None:
                    self._open_menu()
                else:
                    self._open_transition(self._after_slides)
        elif isinstance(page, Transition):
            if page.update(inp, dt):
                self.page = None
            elif self.wanted_level and self._drawn_transition:
                return Request.LOAD_LEVEL  # only now, so the painting is already on screen
        elif isinstance(page, Pause):
            self._update_pause(page.update(inp, dt))
        elif self._readings:
            if self._readings[0].update(inp, dt):
                self._readings.popleft()
        else:
            self._play(inp, dt)
        return None

    def _update_menu(self, choice: str | None) -> Request | None:
        if choice == Menu.NEW_GAME:
            self._seen_cards.clear()
            self._progress.clear()
            self._open_slides("prologue", then=LEVEL_ORDER[0])
        elif choice == Menu.CONTINUE:
            self._open_transition(self._progress.load() or LEVEL_ORDER[0])
        elif choice == Menu.QUIT:
            return Request.QUIT
        return None

    def _update_pause(self, choice: str | None) -> None:
        if choice == Pause.RESUME:
            self.page = None
        elif choice == Pause.RESTART:
            self._open_transition(self.session.scene.level_id)
        elif choice == Pause.TO_MENU:
            self._open_menu()

    def _play(self, inp: InputState, dt: float) -> None:
        if controls.pressed(inp, Action.PAUSE):
            self.page = Pause()
            return
        session = self.session
        self.hud.update(inp, session.palette, dt, controls.held(inp, Action.FREE_CURSOR))
        session.update(dt, controls.player_command(inp))
        self.hud.show(session.events)
        for event in session.events:
            if isinstance(event, (Card, Note)):
                self._readings.append(Reading(event))
            elif isinstance(event, LevelFinished):
                self._finish(event.level_id)
                return

    def _finish(self, level_id: str) -> None:
        following = LEVEL_ORDER.index(level_id) + 1
        if following < len(LEVEL_ORDER):
            self._open_transition(LEVEL_ORDER[following])
        else:
            self._progress.clear()
            self._open_slides("epilogue", then=None)

    def draw(self, ui: UI2DRenderer, aspect: float) -> None:
        if self.shows_world:
            self.hud.draw(ui, self.session, aspect)
            scene = self.session.scene
            if scene.fade_alpha > 0.0:
                cover(ui, (*scene.fade_color, scene.fade_alpha))
            if self._readings and self.page is None:
                self._readings[0].draw(ui)
        if self.page is not None:
            self.page.draw(ui)
        self._drawn_transition = isinstance(self.page, Transition)
