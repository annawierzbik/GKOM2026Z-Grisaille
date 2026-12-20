"""Level 1 played on the real level file, following docs/level_design.md."""

from __future__ import annotations

import random

import pytest
from pyglm import glm

from src.core import Color
from src.gameplay.events import Bark, Card, LevelFinished, Note
from src.gameplay.levels.level1 import (
    BRIDGE_LEFT,
    BRIDGE_RIGHT,
    DRAWING,
    FLOWERS,
    GAZEBO_LANTERN,
    IVY,
    SUN,
    flowerbed_solved,
)
from src.gameplay.painting import PaintResult
from src.gameplay.palette import Pigment
from src.gameplay.session import Session
from src.level_loading import load_level_cpu
from tests.support_bot import Bot

Y, R, B = Color.YELLOW, Color.RED, Color.BLUE
SOLUTION = (Y, R, B, R, Y)


@pytest.fixture
def bot() -> Bot:
    return Bot(Session(load_level_cpu("L1", decode_images=False).scene))


def paint_flower(bot: Bot, index: int, color: Color) -> None:
    x = 22.5 + 1.25 * index
    bot.walk((x, -14.6))
    bot.paint(FLOWERS[index], color)


def plant_flowerbed(bot: Bot, colors=SOLUTION) -> None:
    """Colours for the two outer flowers are yellow, then red, red and blue."""
    bot.walk((14.2, -4.4))
    bot.take("L1_marigolds")
    bot.walk((14.0, -11.2))
    bot.take("L1_lantern")
    bot.walk((20.0, -13.5))
    paint_flower(bot, 0, colors[0])
    paint_flower(bot, 4, colors[4])
    bot.walk((30.0, -13.0))
    bot.take("L1_apple_1")
    bot.walk((33.5, -10.4))
    bot.take("L1_apple_2")
    bot.walk((30.0, -7.0))
    bot.take("L1_cornflower_1")
    for i in (1, 2, 3):
        paint_flower(bot, i, colors[i])


def open_bridge(bot: Bot) -> None:
    plant_flowerbed(bot)
    bot.wait(2.0)
    bot.walk((25.0, -14.6))
    bot.take(FLOWERS[2])  # the flowerbed wilts, the gate stays open
    bot.walk((18.7, -15.0), (18.7, -20.0), (14.5, -25.0))
    bot.take("L1_rose")
    bot.mix(R, B)
    bot.walk((20.0, -28.8))
    bot.paint(BRIDGE_LEFT, Color.VIOLET)
    bot.wait(2.0)


def test_flowerbed_rule() -> None:
    assert flowerbed_solved([Y, R, None, R, Y], SOLUTION) is None
    assert flowerbed_solved([Y, R, B, R, Y], SOLUTION) is True
    assert flowerbed_solved([Y, B, R, R, Y], SOLUTION) is False


def test_full_playthrough(bot: Bot) -> None:
    session, scene = bot.session, bot.session.scene

    bot.walk((18.7, -16.2))
    bot.target(DRAWING)
    bot.step(interact=True)
    assert any(isinstance(e, Note) and "Yellows" in e.text for e in bot.events)

    open_bridge(bot)
    assert session.script.gate_open
    assert scene.objects["L1_apple_1"].painted_color is R  # the wilted colours went home
    assert scene.objects[BRIDGE_RIGHT].painted_color is Color.VIOLET

    bot.walk((10.2, -24.0))
    bot.take("L1_sunflower")
    bot.walk((14.0, -24.5), (10.0, -22.8))
    bot.take("L1_dragonfly")
    bot.walk((20.0, -28.8), (20.0, -35.5), (31.0, -36.2))
    bot.take("L1_butterfly")
    bot.mix(Y, B)
    bot.walk((12.5, -38.4))
    bot.paint(IVY, Color.GREEN)
    bot.target(IVY)
    bot.step(interact=True)
    bot.wait(6.0)
    assert session.body.position.y == pytest.approx(5.0)

    bot.walk((20.0, -45.0))
    bot.target(SUN)
    bot.step(select=bot.slot(Y), paint=True)
    assert session.events == [Bark.TOO_DARK]  # the gazebo comes first

    bot.walk((28.5, -48.0))
    assert not bot.try_walk((32.0, -48.0), timeout=2.0)
    assert Bark.TOO_DARK in bot.events
    bot.paint(GAZEBO_LANTERN, Y)
    assert not scene.objects["L1_gazebo_darkness"].visible
    bot.walk((32.0, -48.0))
    bot.take(GAZEBO_LANTERN)  # from inside: the player must still be able to leave
    bot.walk((28.0, -48.0))
    assert not bot.try_walk((32.0, -48.0), timeout=2.0)

    bot.paint(SUN, Y)
    bot.wait(5.0)
    assert scene.level_saturation == 1.0 and not scene.objects["L1_crack"].visible
    bot.walk((19.0, -52.0))
    assert scene.objects["L1_crack"].visible and Y in session.palette.permanent
    bot.walk((28.0, -57.5))
    assert bot.events.count(LevelFinished("L1")) == 1

    cards = [e for e in bot.events if isinstance(e, Card)]
    assert cards == [Card.PIPETTE, Card.PALETTE, Card.PAINTING, Card.MIXING, Card.JOY]
    assert bot.events.count(Bark.FIRST_COLOR) == 1


def test_wrong_arrangement_wilts_and_returns_colours(bot: Bot) -> None:
    plant_flowerbed(bot, (Y, B, R, R, Y))
    assert bot.session.target is None  # flowers can't be touched while they wilt
    bot.wait(2.0)
    assert Card.NOTHING_IS_LOST in bot.events
    assert not bot.session.script.gate_open
    assert not any(bot.session.paint.is_source(f) for f in FLOWERS)
    for source in ("L1_marigolds", "L1_lantern", "L1_apple_1", "L1_apple_2", "L1_cornflower_1"):
        assert bot.session.paint.is_source(source)


def test_colours_cannot_be_recovered_from_the_far_side(bot: Bot) -> None:
    open_bridge(bot)
    bot.walk((20.0, -35.5))
    bot.wait(0.5)
    script = bot.session.script
    assert not script.can_take(BRIDGE_LEFT)
    bot.walk((20.0, -28.8))
    assert script.can_take(BRIDGE_LEFT)
    bot.take(BRIDGE_LEFT)
    assert not bot.session.paint.is_source(BRIDGE_RIGHT)
    assert not bot.try_walk((20.0, -35.5), timeout=2.0)


def test_ivy_can_be_climbed_down_again(bot: Bot) -> None:
    session = bot.session
    session.body.position = glm.vec3(12.5, 5.0, -42.0)
    session.palette.slots[0] = Pigment(Color.GREEN, ("L1_sunflower", "L1_butterfly"))
    session.palette.select_slot(0)
    assert session.paint.paint(IVY) is PaintResult.PAINTED
    bot.walk((12.5, -41.3))
    bot.target(IVY)
    assert not session.script.can_take(IVY)
    bot.step(interact=True)
    bot.wait(6.0)
    assert session.body.position.y == pytest.approx(0.0)
    bot.walk((15.0, -36.5))


@pytest.mark.parametrize("seed", range(5))
def test_any_mess_can_be_undone(bot: Bot, seed: int) -> None:
    """Random taking, mixing and painting never loses a colour: everything can go home again."""
    rng = random.Random(seed)
    session = bot.session
    paint, palette = session.paint, session.palette
    sources = set(paint.pigments)
    names = list(session.scene.objects)

    for _ in range(3000):
        action = rng.randrange(6)
        if action == 0:
            paint.take(rng.choice(sorted(paint.pigments) or names))
        elif action == 1:
            palette.pour()
        elif action == 2:
            palette.select_slot(rng.randrange(3))
            paint.paint(rng.choice([*FLOWERS, BRIDGE_RIGHT, IVY, GAZEBO_LANTERN, SUN]))
        elif action == 3:
            palette.drop_slot_in_tray(rng.randrange(3))
        elif action == 4:
            slot = rng.randrange(3)
            palette.take_tray_result(slot) or palette.take_tray_input(0, slot)
        elif rng.random() < 0.3:
            palette.select_slot(rng.randrange(3))
            paint.let_go_selected()

        carried = [*palette.slots, *palette.tray, palette.tray_result, palette.pipette]
        origins = [o for p in (*paint.pigments.values(), *carried) if p for o in p.origins]
        assert sorted(origins) == sorted(sources)

    def empty_slots() -> None:
        for i in range(3):
            if palette.select_slot(i):
                assert paint.let_go_selected()

    empty_slots()
    palette.take_tray_result(0) or palette.take_tray_input(0, 0)
    palette.pour()
    empty_slots()
    for name in set(paint.pigments) - sources:
        paint.take(name)
        palette.pour()
        empty_slots()
    assert set(paint.pigments) == sources
