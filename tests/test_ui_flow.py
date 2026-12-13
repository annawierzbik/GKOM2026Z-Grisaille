"""HUD and game flow without OpenGL: a fake renderer records what is drawn."""

from __future__ import annotations

from pathlib import Path

import pytest
from pyglm import glm

from src.core import CameraState, Color, InputState
from src.core.scene import LevelScene
from src.gameplay.events import Bark, Card, LevelFinished, Note
from src.gameplay.palette import Palette, Pigment
from src.level_loading import load_level_cpu
from src.ui import texts
from src.ui.flow import Flow, Progress, Request
from src.ui.hud import BARK_COOLDOWN, CIRCLES, Hud, place_at, project, prompts
from src.ui.screens import Menu, Pause, Slides, Transition, story_slides

ROOT = Path(__file__).resolve().parents[1]
ESC, SPACE, KEY_E, KEY_W = 256, 32, 69, 87
ASPECT = 16 / 9
Y, R, B = Color.YELLOW, Color.RED, Color.BLUE


class FakeUI:
    def __init__(self) -> None:
        self.sprites: list[str] = []
        self.texts: list[str] = []

    def draw_sprite(self, texture_path, *args, **kwargs) -> None:
        assert (ROOT / texture_path).is_file(), texture_path
        self.sprites.append(texture_path)

    def draw_rect(self, *args, **kwargs) -> None: ...

    def draw_text(self, text, *args, **kwargs) -> None:
        self.texts.append(text)


@pytest.fixture
def level_scene() -> LevelScene:
    return load_level_cpu("L1", decode_images=False).scene


def click(x: float, y: float) -> InputState:
    return InputState(mouse_pressed={0}, mouse_x=x, mouse_y=y)


def drag(hud: Hud, palette: Palette, source, target) -> None:
    (x0, y0, _), (x1, y1, _) = CIRCLES[source], CIRCLES[target]
    hud.update(click(x0, y0), palette, 0.1, True)
    hud.update(InputState(mouse_released={0}, mouse_x=x1, mouse_y=y1), palette, 0.1, True)


# --- HUD ---


def test_every_text_exists() -> None:
    assert set(texts.CARDS) == set(Card) and set(texts.BARKS) == set(Bark)


def test_colours_are_mixed_by_dragging() -> None:
    hud, palette = Hud(), Palette({Y})
    palette.slots[1] = Pigment(B, ("flower",))
    drag(hud, palette, ("slot", 1), ("input", 0))
    assert palette.slots == [None] * 3 and palette.tray[0].color is B
    drag(hud, palette, ("permanent", 0), ("input", 1))
    assert palette.tray_result.color is Color.GREEN and Y in palette.permanent
    drag(hud, palette, ("result", 0), ("slot", 2))
    assert palette.slots[2] == Pigment(Color.GREEN, ("flower",))


def test_clicks_select_pour_and_take_colours_out_of_the_tray() -> None:
    hud, palette = Hud(), Palette()
    palette.pipette = Pigment(R, ("rose",))
    drag(hud, palette, ("pipette", 0), ("pipette", 0))
    assert palette.slots[0].color is R
    drag(hud, palette, ("slot", 0), ("slot", 0))
    assert palette.selected == 0
    drag(hud, palette, ("slot", 0), ("input", 0))
    drag(hud, palette, ("input", 0), ("input", 0))
    assert palette.slots[0].color is R and palette.tray == [None, None]


def test_dropping_a_colour_nowhere_leaves_it_in_place() -> None:
    hud, palette = Hud(), Palette()
    palette.slots[0] = Pigment(R, ("rose",))
    x, y, _ = CIRCLES["slot", 0]
    hud.update(click(x, y), palette, 0.1, True)
    assert hud.dragging == ("slot", 0)
    hud.update(InputState(mouse_released={0}, mouse_x=960, mouse_y=300), palette, 0.1, True)
    assert palette.slots[0].color is R and hud.dragging is None


def test_hud_places_do_not_overlap() -> None:
    assert all(place_at(x, y) == place for place, (x, y, _) in CIRCLES.items())


def test_barks_have_a_cooldown() -> None:
    hud, palette = Hud(), Palette()
    hud.show([Bark.NO_ROOM])
    assert hud.subtitle == texts.BARKS[Bark.NO_ROOM][0]
    hud.update(InputState(), palette, 3.0, False)
    hud.show([Bark.NO_ROOM])
    assert hud.subtitle == ""
    hud.update(InputState(), palette, BARK_COOLDOWN, False)
    hud.show([Bark.NO_ROOM])
    assert hud.subtitle


@pytest.mark.parametrize("aspect", [16 / 9, 4 / 3, 21 / 9])
def test_projection(aspect: float) -> None:
    camera = CameraState(glm.vec3(0, 0, 5), glm.vec3(0, 0, 0))
    assert project(camera, aspect, glm.vec3(0)) == pytest.approx((960, 540))
    right = project(camera, aspect, glm.vec3(1, 0, 0))
    up = project(camera, aspect, glm.vec3(0, 1, 0))
    assert right[0] - 960 == pytest.approx(540 - up[1], rel=1e-4)  # no distortion
    assert project(camera, aspect, glm.vec3(0, 0, 9)) is None


# --- Flow ---


def start(tmp_path: Path, scene: LevelScene, level: str | None = None) -> Flow:
    flow = Flow(Progress(tmp_path / "progress.txt"), level)
    if level:
        enter_level(flow, scene)
    return flow


def enter_level(flow: Flow, scene: LevelScene) -> None:
    assert isinstance(flow.page, Transition)
    assert flow.update(InputState(), 0.1) is None  # drawn before the long load
    flow.draw(FakeUI(), ASPECT)
    assert flow.update(InputState(), 0.1) is Request.LOAD_LEVEL
    flow.level_loaded(scene)
    assert flow.update(InputState(keys_pressed={SPACE}), 0.1) is None
    assert flow.page is None and flow.session.scene is scene


def press_button(flow: Flow, text: str) -> Request | None:
    button = next(b for b in flow.page.buttons if b.text == text)
    return flow.update(click(960, button.y + 60), 0.1)


def test_from_the_menu_to_the_first_level(tmp_path: Path, level_scene: LevelScene) -> None:
    flow = start(tmp_path, level_scene)
    assert [b.text for b in flow.page.buttons] == [Menu.NEW_GAME, Menu.QUIT]
    press_button(flow, Menu.NEW_GAME)
    assert isinstance(flow.page, Slides)
    ui = FakeUI()
    for _ in story_slides("prologue"):
        flow.draw(ui, ASPECT)
        flow.update(InputState(keys_pressed={SPACE}), 1.0)
    assert set(story_slides("prologue")) <= set(ui.sprites)
    enter_level(flow, level_scene)
    assert not flow.wants_cursor

    flow.update(InputState(keys_pressed={ESC}), 0.1)
    assert isinstance(flow.page, Pause) and flow.shows_world
    flow.draw(FakeUI(), ASPECT)
    press_button(flow, Pause.TO_MENU)
    assert Menu.CONTINUE in [b.text for b in flow.page.buttons]
    assert press_button(flow, Menu.QUIT) is Request.QUIT


def test_levels_follow_each_other_up_to_the_epilogue(
    tmp_path: Path, level_scene: LevelScene
) -> None:
    flow = start(tmp_path, level_scene, "L1")
    for level, following in (("L1", "L2"), ("L2", "L3"), ("L3", "F"), ("F", None)):
        finished = LevelFinished(level)
        flow.session.script.update = lambda dt, e=finished: flow.session.emit(e)
        flow.update(InputState(), 0.1)
        if following:
            assert flow.wanted_level == following
            enter_level(flow, level_scene)
    assert isinstance(flow.page, Slides) and flow.page.files == story_slides("epilogue")
    flow.update(InputState(keys_pressed={ESC}), 0.1)
    assert isinstance(flow.page, Menu)


def test_cards_and_notes_pause_the_game_until_closed(
    tmp_path: Path, level_scene: LevelScene
) -> None:
    flow = start(tmp_path, level_scene, "L1")
    session = flow.session
    events = [Card.JOY, Note(text="hello"), Note(image="UI/notes/note_L2.png")]
    session.script.update = lambda dt: session.events.extend(events)
    flow.update(InputState(), 0.1)
    del session.script.update
    before = glm.vec3(session.body.position)
    for shown in ("Joy", "hello", texts.CLICK_TO_CLOSE):
        assert flow.wants_cursor
        ui = FakeUI()
        flow.draw(ui, ASPECT)
        assert shown in ui.texts
        flow.update(InputState(keys_down={KEY_W}), 0.1)
        assert session.body.position == before
        flow.update(InputState(keys_pressed={KEY_E}), 0.1)
    assert not flow.wants_cursor


def test_prompts_match_what_the_player_can_do(tmp_path: Path, level_scene: LevelScene) -> None:
    flow = start(tmp_path, level_scene, "L1")
    session = flow.session
    session.place(glm.vec3(12.9, 0, -3.0))
    session.facing = glm.vec2(0, -1)
    session.camera.yaw = 0.0
    flow.update(InputState(), 0.1)
    assert session.target == "L1_marigolds"
    assert prompts(session) == ["[LMB] Take colour"]
    ui = FakeUI()
    flow.draw(ui, ASPECT)
    assert "[LMB] Take colour" in ui.texts and "UI/palette.png" in ui.sprites
