"""Level 3 played on the real level file, following docs/level_design.md."""

from __future__ import annotations

from collections import defaultdict

import pytest

from src.core import Color
from src.gameplay.events import Card, LevelFinished
from src.gameplay.levels.base import brightest
from src.gameplay.levels.level3 import (
    JETTY,
    KINGFISHER,
    LILIES,
    MOON,
    OPHELIA,
    PAPER_LANTERN,
    PIER,
    RAFT,
    TEAR,
    WILLOW,
)
from src.gameplay.palette import Pigment
from src.gameplay.session import Session
from src.level_loading import load_level_cpu
from tests.support_bot import Bot

Y, R, B = Color.YELLOW, Color.RED, Color.BLUE
G, O, V = Color.GREEN, Color.ORANGE, Color.VIOLET
POND_A, POND_B, POND_C = "L3_water_A", "L3_water_B", "L3_water_C"
SLUICE_AB, SLUICE_BC = "L3_sluice_AB_lock_gates", "L3_sluice_BC_lock_gates"
FLOWERS = "L3_forget_me_nots"


@pytest.fixture
def bot() -> Bot:
    return Bot(Session(load_level_cpu("L3", decode_images=False).scene))


def sail(bot: Bot, target: str) -> None:
    bot.interact(target)
    bot.until_free()


def board_with_two_blues(bot: Bot) -> None:
    bot.walk((5.6, -4.0))
    bot.take(FLOWERS)
    bot.walk((10.0, -2.5), (23.5, -3.0), (23.5, -8.0))
    sail(bot, RAFT)
    assert bot.session.script.aboard
    sail(bot, OPHELIA)
    bot.take(TEAR)


def test_brightest_light_follows_the_order() -> None:
    order = (MOON, PAPER_LANTERN)
    assert brightest(order, order) == MOON
    assert brightest([PAPER_LANTERN], order) == PAPER_LANTERN
    assert brightest([], order) is None


def test_full_playthrough(bot: Bot) -> None:
    session, scene = bot.session, bot.session.scene
    script = session.script

    board_with_two_blues(bot)
    sail(bot, PIER)
    assert not script.can_interact(SLUICE_AB)
    bot.paint_water(POND_B, B, (35.0, -13.0))
    bot.paint_water(POND_B, B, (35.0, -13.0))
    assert script.level("B") == 2
    sail(bot, SLUICE_AB)
    bot.wait(1.0)
    bot.take(KINGFISHER)
    bot.paint_water(POND_C, B, (38.0, -30.0))
    bot.wait(1.5)
    sail(bot, SLUICE_BC)
    sail(bot, JETTY)
    assert not script.aboard and session.body.grounded

    bot.take_water(POND_C, (33.0, -33.0))
    for _ in range(2):
        bot.walk((29.6, -35.8))
        bot.take_water(POND_B, (34.0, -21.5))
    assert [p.color for p in session.palette.slots] == [B, B, B]
    assert not script.can_let_go()

    # Orange is free but needs a slot, so the mixes are made along the way.
    bot.mix(Y, B)
    bot.mix(R, B)
    bot.walk((28.4, -35.0))
    bot.paint(LILIES[0], G)
    bot.mix(Y, B)
    assert not bot.try_walk((24.5, -35.0), timeout=2.0)
    bot.mix(Y, R)
    bot.walk((26.3, -35.0))
    bot.paint(LILIES[1], O)
    bot.walk((24.5, -35.0))
    assert not script.can_take(LILIES[0])
    bot.paint(LILIES[2], V)
    bot.walk((22.7, -35.0))
    bot.paint(LILIES[3], G)
    bot.walk((20.9, -35.0))
    bot.mix(Y, R)
    bot.paint(LILIES[4], O)
    bot.walk((16.0, -35.0))
    assert session.body.position.y == pytest.approx(1.0, abs=0.1)

    bot.take(LILIES[3])
    bot.walk((14.5, -27.0))
    bot.paint(WILLOW, G)
    assert scene.objects[WILLOW].active_variant == "L3_willow_upright"
    assert not script.can_interact(WILLOW)
    bot.take(WILLOW)
    bot.take(MOON)
    bot.paint(PAPER_LANTERN, Y)
    bot.paint(WILLOW, G)
    sail(bot, WILLOW)
    assert scene.characters["ophelia"].animation == "stand_up"
    bot.wait(5.0)
    assert scene.level_saturation == 1.0 and scene.fade_alpha == 0.0
    assert B in session.palette.permanent
    bot.walk((8.0, -38.0), (6.0, -43.0))
    assert bot.events.count(LevelFinished("L3")) == 1
    assert [e for e in bot.events if isinstance(e, Card)] == [Card.SADNESS]


def test_the_exit_cannot_be_reached_on_foot(bot: Bot) -> None:
    assert not bot.try_walk((3.0, -10.0), (3.0, -18.0), (3.0, -23.0), timeout=10.0)


def test_wrong_lily_colour_stays_on_the_palette(bot: Bot) -> None:
    session = bot.session
    session.palette.slots[0] = Pigment(V, (FLOWERS,))
    session.palette.select_slot(0)
    session._paint(LILIES[0])
    assert session.palette.slots[0] is not None
    assert not session.paint.is_source(LILIES[0])


def test_red_sends_painted_blue_home_before_it_lowers_the_pond(bot: Bot) -> None:
    session, script = bot.session, bot.session.script
    session.paint.take(FLOWERS)
    session.palette.pour()
    session.palette.select_slot(0)
    session._paint(POND_B)
    assert script.level("B") == 1 and not session.paint.is_source(FLOWERS)
    session.palette.select_permanent(R)
    session._paint(POND_B)
    assert script.level("B") == 0 and session.paint.is_source(FLOWERS)
    session._paint(POND_B)
    assert script.level("B") == 0
    session._paint(POND_A)
    assert script.level("A") == 1 and not session.paint.is_source(POND_A)
    bot.wait(3.0)
    assert session.scene.objects[RAFT].transform.position.y == pytest.approx(-0.6)
    bot.walk((10.0, -2.5), (23.5, -3.0), (23.5, -8.0))
    sail(bot, RAFT)
    sail(bot, PIER)
    assert session.body.grounded


# --- No dead ends ---

_HOMES = ("flowers", "tear", "bird")


def _moves(state):
    """Every move in a small model of the level: pond bases, place, and where each blue is.

    A blue is at "home", in the "hand" as blue, "green" or "violet" (mixes can't be undone),
    in pond "A", "B" or "C", or in lily "1", "3" or "4". Red, yellow and orange are free.
    """
    (a, b, c), place, blues = state
    base = {"A": a, "B": b, "C": c}
    level = {p: base[p] + blues.count(p) for p in base}
    past_raft = place in ("jetty", "E")

    def at(i, where):
        return (a, b, c), place, (*blues[:i], where, *blues[i + 1 :])

    carried = sum(w in ("hand", "green", "violet") for w in blues)
    for i, where in enumerate(blues):
        if where == "home" and carried < 3:
            source = _HOMES[i]
            if (
                (source == "flowers" and place == "bank")
                or (source == "tear" and place == "ophelia")
                or (source == "bird" and place == "B" and level["B"] == 2)
            ):
                yield at(i, "hand")
        elif where == "hand":
            yield at(i, "green")
            yield at(i, "violet")
            # Ponds can only be reached from next to them.
            near = {
                "bank": "A", "pier": "AB", "ophelia": "A", "B": "ABC", "raftC": "BC",
                "jetty": "BC", "E": "",
            }[place]  # fmt: skip
            for pond in near:
                if level[pond] < 2:
                    yield at(i, pond)
        elif where in ("green", "violet") and past_raft:
            for lily in ("1", "4") if where == "green" else ("3",):
                if lily not in blues:
                    yield at(i, lily)
        elif where in ("A", "B", "C") and carried < 3:
            near = {"bank": "A", "pier": "AB", "ophelia": "A", "B": "ABC"}.get(place, "BC")
            if where in near and place != "E":
                yield at(i, "hand")
        elif where in ("1", "3", "4") and (past_raft or place == "raftC") and carried < 3:
            yield at(i, "violet" if where == "3" else "green")
        if where in ("hand", "green", "violet") and not past_raft:
            yield at(i, "home")

    for pond, near in (("A", ("bank", "pier", "ophelia", "B")), ("B", ("pier", "B", "raftC")),
                       ("C", ("B", "raftC", "jetty"))):  # fmt: skip
        if place in near and level[pond] > 0:
            if pond in blues:
                yield at(blues.index(pond), "home")
            else:
                lower = {**base, pond: base[pond] - 1}
                yield (lower["A"], lower["B"], lower["C"]), place, blues

    go = {"bank": ["pier"], "pier": ["bank", "ophelia"], "ophelia": ["pier"], "jetty": ["raftC"]}
    targets = list(go.get(place, []))
    if level["A"] == level["B"]:
        targets += {"pier": ["B"], "ophelia": ["B"], "B": ["pier"]}.get(place, [])
    if level["B"] == level["C"]:
        targets += {"B": ["raftC"], "raftC": ["B"]}.get(place, [])
    if place == "raftC" and level["C"] == 2:
        targets.append("jetty")
    if {"1", "3", "4"} <= set(blues):
        targets += {"jetty": ["E"], "E": ["jetty"]}.get(place, [])
    for target in targets:
        yield (a, b, c), target, blues


def test_the_exit_bank_is_reachable_from_every_state() -> None:
    start = ((2, 0, 1), "bank", ("home",) * 3)
    seen, todo, before = {start}, [start], defaultdict(list)
    while todo:
        state = todo.pop()
        for following in _moves(state):
            before[following].append(state)
            if following not in seen:
                seen.add(following)
                todo.append(following)
    solved = {s for s in seen if s[1] == "E"}
    assert solved
    todo = list(solved)
    while todo:
        for earlier in before[todo.pop()]:
            if earlier not in solved:
                solved.add(earlier)
                todo.append(earlier)
    assert not seen - solved, sorted(seen - solved, key=str)[:5]
