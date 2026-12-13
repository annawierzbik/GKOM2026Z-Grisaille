"""Level 2 played on the real level file, following docs/level_design.md."""

from __future__ import annotations

from itertools import combinations

import pytest
from pyglm import glm

from src.core import Color
from src.gameplay.events import Bark, Card, LevelFinished
from src.gameplay.levels.level2 import (
    ANCHOR,
    CHANNELS,
    CLIFF_CHANNEL,
    EMBERS,
    FLAMES,
    HORSE,
    LANTERN,
    LIFT,
    VINE,
    heated_nodes,
    next_horse_node,
    seals_melt,
)
from src.gameplay.palette import Pigment
from src.gameplay.session import Session
from src.level_loading import load_level_cpu
from tests.support_bot import Bot

Y, R, B = Color.YELLOW, Color.RED, Color.BLUE


def channel(name: str) -> str:
    return f"L2_channel_{name}"


SOLUTION = {channel(c) for c in ("S_A", "A_P1", "S_B", "B_D", "D_P2", "D_P3")}


@pytest.fixture
def bot() -> Bot:
    return Bot(Session(load_level_cpu("L2", decode_images=False).scene))


def teleport(bot: Bot, x: float, y: float, z: float) -> None:
    bot.session.place(glm.vec3(x, y, z))
    bot.step()


def fill(bot: Bot, name: str, color: Color = R) -> None:
    """Paint without walking there, for tests about the rules only."""
    bot.session.palette.slots[0] = Pigment(color, ())
    bot.session.palette.select_slot(0)
    bot.session._paint(name)


def use_channel(bot: Bot, name: str, take: bool) -> None:
    """Stand in the middle of a channel and take or paint it."""
    a, b = (bot.session.scene.markers[f"NODE_{n}"].position for n in CHANNELS[channel(name)])
    middle = (a + b) * 0.5
    bot.walk((middle.x, middle.z))
    if take:
        bot.take(channel(name))
    else:
        bot.paint(channel(name), R)


def ride_lift(bot: Bot) -> None:
    bot.walk((23.0, -10.8))
    bot.take("L2_stone_3")
    bot.mix(Y, R)
    bot.walk((25.0, -13.2))
    bot.paint(LIFT, Color.ORANGE)
    bot.walk((25.0, -16.5))
    bot.until_free()


# --- Rules ---


def test_crack_solution_is_the_only_one_with_six_reds() -> None:
    solutions = [
        set(names)
        for n in range(1, 7)
        for names in combinations(CHANNELS, n)
        if seals_melt(heated_nodes(CHANNELS[c] for c in names))
    ]
    assert solutions == [SOLUTION]


def horse_route(lantern: bool, cliff: bool, steps: int = 8) -> list[str]:
    route = ["S2", "L2"]
    for _ in range(steps):
        route.append(next_horse_node(route[-2], route[-1], lantern, cliff))
    return route


def test_horse_routes() -> None:
    loop = ["S2", "L2", "L3", "L4", "S2", "L2"]
    assert horse_route(False, False)[:6] == loop
    assert horse_route(False, True)[:6] == loop  # it picks the familiar way
    assert horse_route(True, False)[:6] == ["S2", "L2", "L3", "L2", "S2", "L2"]
    assert horse_route(True, True)[-3:] == ["K", "K", "K"]


# --- Playing ---


def test_full_playthrough(bot: Bot) -> None:
    session, scene = bot.session, bot.session.scene
    assert not bot.try_walk((25.0, -21.0), timeout=4.0)

    bot.walk((20.5, -9.0))
    bot.take("L2_stone_1")
    bot.walk((28.5, -8.0))
    bot.take("L2_stone_2")
    ride_lift(bot)
    assert session.body.position.y == pytest.approx(8.0, abs=0.05)
    assert not scene.objects[channel("S_A")].visible
    assert scene.objects[channel("A_C")].visible

    bot.walk((25.0, -21.0))
    assert Bark.TOO_DARK in bot.events
    for torch, x, z in (
        ("B1", 9.5, -21.0), ("B3", 9.5, -32.0), ("B5", 9.5, -41.0),
        ("B6", 40.5, -43.0), ("B4", 40.5, -32.0), ("B2", 40.5, -21.0),
    ):  # fmt: skip
        bot.walk((x, z))
        bot.paint(f"L2_torch_{torch}", Y)
    assert scene.objects[channel("S_A")].visible

    # Two slots hold the stones, so the reds are moved one by one.
    for source, goal in (("A_C", "A_P1"), ("C_P2", "D_P2"), ("C_D", "B_D")):
        use_channel(bot, source, take=True)
        use_channel(bot, goal, take=False)
    use_channel(bot, "S_B", take=False)
    assert scene.objects["L2_gate"].visible
    use_channel(bot, "S_A", take=False)
    bot.step()
    assert session.script.gate_open and not scene.objects["L2_gate"].visible

    bot.walk((25.0, -44.0), (25.0, -58.3))
    assert not bot.try_walk((25.0, -62.0), timeout=2.0)
    bot.take(EMBERS)
    bot.walk((25.0, -62.0), (20.0, -62.0))
    bot.paint("L2_torch_C1", Y)
    bot.walk((16.5, -63.0))
    bot.take(FLAMES[0])
    bot.walk((33.5, -63.0))
    bot.take(FLAMES[1])
    bot.mix(R, B)
    bot.mix(Y, B)
    bot.walk((24.0, -63.2))
    assert not bot.try_walk((24.0, -67.0), timeout=2.0)
    bot.walk((24.0, -63.2))
    bot.paint(ANCHOR, Color.VIOLET)
    bot.wait(6.0)
    bot.walk((26.0, -64.0), (26.0, -67.0), (24.0, -70.5))
    assert not session.script.can_take(ANCHOR)
    bot.paint(VINE, Color.GREEN)
    bot.interact(VINE)
    bot.until_free()
    assert session.body.position.y == pytest.approx(18.0)

    bot.walk((34.0, -76.0), (35.0, -78.5))
    bot.paint(LANTERN, Y)
    bot.walk((35.0, -95.0))
    bot.wait(8.0)
    assert not session.script.horse_waiting

    # Back to the field for two reds, as the gate stays open.
    bot.walk((35.0, -76.0), (24.0, -74.0))
    bot.interact(VINE)
    bot.until_free()
    assert session.body.position.y == pytest.approx(8.0)
    bot.walk((26.0, -67.0), (26.0, -62.0), (25.0, -58.0), (25.0, -44.0))
    use_channel(bot, "D_P2", take=True)
    use_channel(bot, "D_P3", take=True)
    bot.walk((25.0, -43.0), (25.0, -58.0), (26.0, -62.0), (26.0, -67.0), (24.0, -70.5))
    bot.interact(VINE)
    bot.until_free()
    bot.walk((35.0, -76.0), (35.0, -96.0))
    bot.paint(CLIFF_CHANNEL, R)
    bot.wait(12.0)
    assert session.script.horse_waiting
    bot.walk((36.5, -97.0))
    bot.paint(HORSE, R)
    bot.until_free()
    assert session.body.grounded and session.body.position.z < -104.0
    bot.wait(5.0)
    assert scene.level_saturation == 1.0 and scene.objects["L2_crack"].visible
    assert R in session.palette.permanent
    bot.walk((24.0, -105.3))
    assert bot.events.count(LevelFinished("L2")) == 1
    assert [e for e in bot.events if isinstance(e, Card)] == [Card.ANGER]


def test_lift_goes_down_only_with_the_player(bot: Bot) -> None:
    ride_lift(bot)
    script = bot.session.script
    bot.walk((25.0, -20.5))
    assert not script.can_take(LIFT)
    bot.walk((25.0, -17.0))
    bot.take(LIFT)
    bot.until_free()
    assert bot.session.body.position.y == pytest.approx(0.4, abs=0.05)
    bot.walk((25.0, -12.0))


def test_embers_at_the_bridge_reset_the_field(bot: Bot) -> None:
    paint = bot.session.paint
    for name in ("S_A", "A_P1"):  # the obvious shortcut: every seal is hot, but through C
        fill(bot, channel(name))
    bot.wait(4.0)
    assert bot.session.scene.particles_active["bridge_fire"]
    assert not bot.session.script.gate_open
    bot.wait(1.5)
    filled = {c for c in CHANNELS if paint.is_source(c)}
    assert filled == {channel(c) for c in ("A_C", "C_P2", "C_D", "D_P3")}
    assert not bot.session.scene.particles_active["bridge_fire"]


def test_blue_spent_on_the_embers_can_be_recovered(bot: Bot) -> None:
    script, paint = bot.session.script, bot.session.paint
    wall = bot.session.scene.colliders["COL_ember_band"]
    teleport(bot, 25.0, 8.0, -58.0)
    assert wall.enabled
    fill(bot, EMBERS, B)
    bot.step()
    assert not wall.enabled
    paint.take(EMBERS)
    bot.step()
    assert wall.enabled and bot.session.palette.pipette.color is B
    assert script.can_take(EMBERS)


def test_dark_path_hides_the_anchor(bot: Bot) -> None:
    script, paint = bot.session.script, bot.session.paint
    teleport(bot, 24.0, 8.0, -62.5)
    assert script.can_target(ANCHOR)
    for flame in FLAMES:
        paint.take(flame)
        bot.session.palette.pipette = None
    bot.step()
    assert not script.can_target(ANCHOR) and not script.can_target(VINE)
    assert script.can_target("L2_torch_C1")
    assert Bark.TOO_DARK in bot.events
