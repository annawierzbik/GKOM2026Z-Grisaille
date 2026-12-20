"""The finale played on the real level file, following docs/level_design.md."""

from __future__ import annotations

from itertools import product

import pytest
from pyglm import glm

from src.core import Color
from src.gameplay.events import Bark, Card, LevelFinished
from src.gameplay.lady_ai import LadyState
from src.gameplay.levels.finale import (
    ANCHORS,
    CART,
    CAT,
    CYPRESS,
    DOWN,
    FIGURE,
    HEARTH,
    IVY,
    LANTERN,
    MOON,
    SHUTTERS,
    STARS,
    VORTICES,
    WELL,
    WINDOWS,
    rotate,
)
from src.gameplay.session import Session
from src.level_loading import load_level_cpu
from tests.support_bot import Bot

Y, R, B = Color.YELLOW, Color.RED, Color.BLUE
G, O, V = Color.GREEN, Color.ORANGE, Color.VIOLET
START = (0, 1, 3)


@pytest.fixture
def bot() -> Bot:
    """Ready to play: the Lady has just taken the palette and stands at her first point."""
    bot = Bot(Session(load_level_cpu("F", decode_images=False).scene))
    bot.until_free()
    return bot


def teleport(bot: Bot, x: float, z: float, y: float = 0.0) -> None:
    bot.session.place(glm.vec3(x, y, z))
    bot.step()


def send_lady_away(bot: Bot) -> None:
    """For tests about puzzles only: the Lady stays out of the game."""
    bot.session.script._update_lady = lambda dt: None


# --- Rules ---


def test_vortex_solution() -> None:
    state = START
    for index in (1, 1, 2):
        state = rotate(state, index)
    assert state == (DOWN,) * 3
    for length in (1, 2):
        for moves in product(range(3), repeat=length):
            state = START
            for index in moves:
                state = rotate(state, index)
            assert state != (DOWN,) * 3


def test_stitched_vortex_jams_its_neighbours() -> None:
    assert rotate((2, 1, 3), 1, {0}) is None
    assert rotate((2, 1, 3), 2, {0}) == (2, 0, 0)


# --- Puzzles, with the Lady away ---


def test_playthrough(bot: Bot) -> None:
    session, scene = bot.session, bot.session.scene
    script = session.script
    assert not session.palette.permanent
    assert bot.events.count(Card.LADY) == 1
    send_lady_away(bot)

    bot.walk((5.0, -13.8))
    bot.take(WELL)
    assert session.palette.permanent == {B} and session.palette.slots == [None] * 3

    # The cat from behind, then the lantern.
    bot.walk((11.0, -12.0), (21.0, -11.0), (24.0, -6.0), (24.0, -1.5), (29.0, -1.5))
    bot.take(CAT)
    assert not script.cat_awake
    bot.step()
    assert scene.objects[CAT].active_variant == "F_cat_sleeping"
    bot.walk((24.0, -1.5), (24.0, -6.0), (29.0, -6.8))
    bot.take(LANTERN)
    assert not scene.lights["LIGHT_lantern"].enabled

    # Yellow opens the forge window, behind which is the red.
    bot.walk((36.0, -11.0), (50.0, -12.0), (54.6, -12.0))
    assert not script.can_take(HEARTH)
    bot.paint(IVY, Y)
    bot.step()
    assert scene.objects[SHUTTERS].active_variant == "F_forge_shutters_open"
    bot.take(HEARTH)
    assert session.palette.permanent == {Y, R, B}

    bot.walk((50.0, -12.5), (41.0, -15.0))
    bot.target(WINDOWS[2])
    bot.select(G)
    bot.step(paint=True)  # green near the fire will never abide
    assert G in [p.color for p in session.palette.slots if p] and not script.houses_open
    bot.mix(Y, R)
    bot.paint(WINDOWS[2], O)
    bot.walk((29.0, -15.0))
    bot.mix(R, B)
    bot.paint(WINDOWS[1], V)
    bot.walk((17.0, -15.0))
    bot.paint(WINDOWS[0], G)
    bot.wait(2.0)
    assert script.houses_open == {1, 2, 3}

    # Through the baker's house to the cypress.
    bot.walk((16.95, -15.5), (16.95, -19.0), (17.05, -21.0), (17.05, -25.0), (30.0, -34.5))
    bot.mix(Y, B)
    bot.paint(MOON, Y)
    bot.paint(CYPRESS, G)
    assert scene.objects[CYPRESS].active_variant == "F_cypress_sideways"  # the orange window
    assert not script.can_interact(CYPRESS)
    bot.take(CYPRESS)
    bot.walk((17.05, -25.0), (17.05, -21.0), (16.95, -19.0), (16.95, -15.5), (41.0, -15.0))
    bot.take(WINDOWS[2])
    bot.wait(0.5)
    bot.walk((40.95, -15.5), (40.95, -19.0), (41.05, -21.0), (41.05, -25.0), (30.0, -34.5))
    bot.paint(CYPRESS, G)
    assert scene.objects[CYPRESS].active_variant == "F_cypress_upright"
    bot.interact(CYPRESS)
    bot.until_free()
    assert session.body.position.y > 8.0

    bot.walk((30.0, -50.0))
    assert not script.can_target(ANCHORS[0])
    bot.paint(STARS[2], Y)
    for index, vortex in enumerate((1, 1, 2)):
        if index:
            bot.mix(Y, R)
        bot.paint(VORTICES[vortex], O)
        bot.wait(1.5)
        assert not session.paint.is_source(VORTICES[vortex])
    assert script.directions == (DOWN,) * 3
    for anchor in ANCHORS:
        box, center = scene.objects[anchor].aabb, scene.objects[anchor].transform.position
        assert box.max_pt.y < center.y  # it hangs below the vortex now
        bot.mix(R, B)
        bot.paint(anchor, V)
    assert not scene.objects["F_rip"].visible and scene.objects[FIGURE].visible
    bot.walk((30.0, -52.5))
    bot.paint(FIGURE, B)
    bot.until_free()
    assert scene.fade_alpha == 1.0 and scene.fade_color == glm.vec3(1.0)
    assert bot.events.count(LevelFinished("F")) == 1


def test_anchor_takes_violet_only_when_it_points_at_the_rip(bot: Bot) -> None:
    script = bot.session.script
    assert not script.can_paint(ANCHORS[0], V)
    script.directions = (DOWN, 1, 3)
    assert script.can_paint(ANCHORS[0], V)


# --- The Lady in the village ---


def test_cat_brings_the_lady_unless_it_sleeps(bot: Bot) -> None:
    script, paint = bot.session.script, bot.session.paint
    teleport(bot, 29.0, -6.8)
    bot.take(LANTERN)
    assert script.lady.state is LadyState.INVESTIGATE

    bot.session.palette.pipette = None
    script.lady.reset()
    teleport(bot, 29.0, -1.5)
    bot.take(CAT)
    assert script.lady.state is LadyState.PATROL
    paint.let_go_selected()


def test_cat_is_only_taken_from_behind(bot: Bot) -> None:
    script = bot.session.script
    teleport(bot, 29.0, -4.2)
    assert not script.can_take(CAT)
    teleport(bot, 29.0, -1.5)
    assert script.can_take(CAT)


def test_cart_lures_the_lady_long_enough_to_take_the_lantern(bot: Bot) -> None:
    script, scene = bot.session.script, bot.session.scene
    bot.session.palette.permanent.add(B)
    bot.session.paint.take(CAT)
    bot.session.palette.pipette = None
    for _ in range(3000):  # wait for her at the square end of the street, walking towards us
        bot.step()
        if script.lady.position.x > 44.0:
            break
    teleport(bot, 49.2, -15.5)
    bot.paint(CART, B)
    bot.walk((46.0, -15.8), (36.0, -14.0), (29.0, -9.8))
    bot.take(LANTERN)
    assert Bark.CAUGHT not in bot.events
    bot.wait(8.0)
    assert not bot.session.paint.is_source(CART)  # painted over
    assert scene.objects[CART].lady_grey_progress == 0.0


def test_the_lady_leaves_the_villages_own_colours_alone(bot: Bot) -> None:
    teleport(bot, 30.0, -30.0)
    bot.wait(90.0)
    paint = bot.session.paint
    assert all(paint.is_source(n) for n in (LANTERN, WELL, HEARTH))


def test_getting_caught_keeps_progress(bot: Bot) -> None:
    session, script = bot.session, bot.session.script
    session.palette.permanent |= {Y, B}
    script._open_house(1)
    session.palette.select_permanent(B)
    session._paint(CART)
    ahead = script.lady.position + glm.vec3(0.7, 0.0, 0.0)
    teleport(bot, ahead.x, ahead.z)
    assert Bark.CAUGHT in bot.events
    bot.until_free()
    spawn = session.scene.markers["SPAWN"].position
    assert glm.distance(session.body.position, spawn) < 0.5
    assert not session.paint.is_source(CART)
    assert session.palette.permanent == {Y, B} and script.houses_open == {1}
    assert session.scene.fade_alpha == 0.0
