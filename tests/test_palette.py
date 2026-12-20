"""Colour inventory and painting rules from docs/level_design.md (pure logic, no level files)."""

from __future__ import annotations

import pytest
from pyglm import glm

from src.core import Color, LevelScene, LightObject, ObjectState, WorldObject
from src.gameplay.painting import PaintResult, PaintSystem, TakeResult
from src.gameplay.palette import Palette, Pigment, PourResult, mix_colors

Y, R, B = Color.YELLOW, Color.RED, Color.BLUE


def source(name: str, color: str, **extras) -> WorldObject:
    return WorldObject(name, extras={"color_source": True, "color": color, **extras})


def target(name: str, accepts: str) -> WorldObject:
    return WorldObject(name, extras={"paintable": True, "accepts": accepts})


@pytest.fixture
def world() -> tuple[LevelScene, Palette, PaintSystem]:
    objects = [
        source("L1_lantern", "yellow"),
        source("L1_rose", "red"),
        source("L1_butterfly", "blue"),
        source("channel_1", "red", paintable=True, accepts="red"),
        source("channel_2", "red", paintable=True, accepts="red"),
        target("flower", "yellow,red,blue"),
        target("ivy", "green"),
    ]
    scene = LevelScene("L1", objects={o.name: o for o in objects})
    scene.lights["LIGHT_lantern_porch"] = LightObject(
        "LIGHT_lantern_porch", glm.vec3(0), glm.vec3(1)
    )
    palette = Palette()
    return scene, palette, PaintSystem(scene, palette)


def collect(palette: Palette, paint: PaintSystem, name: str) -> None:
    assert paint.take(name) is TakeResult.TAKEN
    assert palette.pour() is PourResult.POURED


@pytest.mark.parametrize(
    ("a", "b", "mix"), [(Y, B, Color.GREEN), (R, Y, Color.ORANGE), (R, B, Color.VIOLET)]
)
def test_mixes(a: Color, b: Color, mix: Color) -> None:
    assert mix_colors(a, b) is mix_colors(b, a) is mix


def test_tray_mixes_two_slots_and_keeps_both_origins() -> None:
    palette = Palette()
    palette.slots = [Pigment(Y, ("a",)), Pigment(B, ("b",)), Pigment(R, ("c",))]
    assert palette.drop_slot_in_tray(0)
    assert palette.drop_slot_in_tray(1)
    assert palette.slots[:2] == [None, None]
    assert not palette.drop_slot_in_tray(2)  # the finished mix has to be taken out first
    assert not palette.take_tray_result(2)  # occupied slot
    assert palette.take_tray_result(0)
    assert palette.slots[0] == Pigment(Color.GREEN, ("a", "b"))


def test_tray_refuses_bad_pairs_without_losing_colour() -> None:
    palette = Palette()
    palette.slots = [Pigment(Y, ("a",)), Pigment(Y, ("b",)), Pigment(Color.GREEN, ("c",))]
    assert palette.drop_slot_in_tray(0)
    assert not palette.drop_slot_in_tray(1)
    assert not palette.drop_slot_in_tray(2)
    assert palette.take_tray_input(0, 0)
    assert all(p is not None for p in palette.slots)


def test_permanent_colour_is_never_used_up() -> None:
    palette = Palette({Y})
    palette.slots[0] = Pigment(R, ("rose",))
    assert palette.drop_permanent_in_tray(Y) and palette.drop_slot_in_tray(0)
    assert palette.tray_result == Pigment(Color.ORANGE, ("rose",))
    assert palette.permanent == {Y}
    assert palette.select_permanent(Y)
    assert palette.take_selected() == palette.take_selected() == Pigment(Y)


def test_pour_results() -> None:
    palette = Palette({Y})
    assert palette.pour() is PourResult.PIPETTE_EMPTY
    palette.slots = [Pigment(R)] * 3
    palette.pipette = Pigment(B)
    assert palette.pour() is PourResult.NO_ROOM
    assert palette.pipette == Pigment(B)
    palette.pipette = Pigment(Y, ("sun",))
    assert palette.pour() is PourResult.ABSORBED


def test_take_greys_the_source_and_its_light(world) -> None:
    scene, _palette, paint = world
    assert paint.take("L1_lantern") is TakeResult.TAKEN
    assert scene.objects["L1_lantern"].state is ObjectState.GREY
    assert not scene.lights["LIGHT_lantern_porch"].enabled
    assert paint.take("L1_lantern") is TakeResult.NOT_A_SOURCE
    assert paint.take("L1_rose") is TakeResult.PIPETTE_FULL
    assert paint.is_source("L1_rose")


def test_painting_moves_colour_and_makes_a_new_source(world) -> None:
    scene, palette, paint = world
    assert paint.paint("flower") is PaintResult.NO_COLOR
    collect(palette, paint, "L1_rose")
    palette.select_slot(0)
    assert paint.paint("ivy") is PaintResult.REJECTED
    assert palette.slots[0] is not None
    assert paint.paint("L1_lantern") is PaintResult.NOT_PAINTABLE
    assert paint.paint("flower") is PaintResult.PAINTED
    assert scene.objects["flower"].painted_color is R
    assert palette.slots[0] is None and palette.selected is None
    assert paint.take("flower") is TakeResult.TAKEN
    assert palette.pipette == Pigment(R, ("L1_rose",))


def test_painted_object_must_be_emptied_first(world) -> None:
    _, palette, paint = world
    collect(palette, paint, "L1_rose")
    palette.select_slot(0)
    assert paint.paint("channel_1") is PaintResult.OCCUPIED
    assert palette.slots[0] is not None


def test_letting_a_mix_go_restores_every_source(world) -> None:
    scene, palette, paint = world
    collect(palette, paint, "L1_lantern")
    collect(palette, paint, "L1_butterfly")
    palette.drop_slot_in_tray(0)
    palette.drop_slot_in_tray(1)
    palette.take_tray_result(0)
    palette.select_slot(0)
    assert paint.let_go_selected()
    assert scene.objects["L1_lantern"].painted_color is Y
    assert scene.objects["L1_butterfly"].painted_color is B
    assert scene.lights["LIGHT_lantern_porch"].enabled
    assert palette.slots == [None] * 3


def test_returning_home_displaces_a_foreign_colour(world) -> None:
    """channel_1's red was replaced with the rose's: both must end up where they started."""
    _, palette, paint = world
    collect(palette, paint, "channel_1")
    collect(palette, paint, "L1_rose")
    palette.select_slot(1)
    assert paint.paint("channel_1") is PaintResult.PAINTED
    palette.select_slot(0)
    assert paint.let_go_selected()
    assert paint.pigments["channel_1"] == Pigment(R, ("channel_1",))
    assert paint.pigments["L1_rose"] == Pigment(R, ("L1_rose",))


def test_mix_of_permanent_colours_can_be_let_go(world) -> None:
    _, palette, paint = world
    palette.permanent = {Y, R}
    palette.slots[0] = Pigment(Color.ORANGE)
    palette.select_permanent(Y)
    assert not paint.let_go_selected()
    palette.select_slot(0)
    assert paint.let_go_selected()
    assert palette.slots[0] is None
