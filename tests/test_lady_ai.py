"""The Lady's state machine on its own, without a level."""

from __future__ import annotations

import pytest
from pyglm import glm

from src.gameplay.lady_ai import ColorSpot, Lady, LadyEye, LadyState

DT = 1 / 30
FAR_AWAY = glm.vec3(0, 0, 50)


def make(is_clear=lambda a, b: True) -> Lady:
    """Patrols 20 m along the street, starting towards +X."""
    return Lady([glm.vec3(0, 0, -12), glm.vec3(20, 0, -12)], is_clear)


def spot(x: float, z: float = -10.0) -> ColorSpot:
    return ColorSpot(glm.vec3(x, 1, z), glm.vec3(x, 0, z))


def run(lady: Lady, seconds: float, colors=None, player=FAR_AWAY) -> list[str]:
    done = []
    for _ in range(round(seconds / DT)):
        name = lady.update(DT, player, colors or {})
        if name is not None:
            done.append(name)
            colors.pop(name)
    return done


def test_patrols_back_and_forth() -> None:
    lady = make()
    run(lady, 20 / 1.5 + 0.2)
    assert lady.position.x == pytest.approx(20, abs=0.5)
    run(lady, 20 / 1.5)
    assert lady.position.x == pytest.approx(0, abs=0.5)


def test_paints_the_nearest_colour_first_then_patrols_again() -> None:
    lady = make()
    assert run(lady, 12.0, {"far": spot(7.0), "near": spot(4.0)}) == ["near", "far"]
    assert lady.state is LadyState.PATROL


def test_does_not_see_behind_too_far_or_through_walls() -> None:
    lady = make()
    lady.position = glm.vec3(10, 0, -12)
    for colors in ({"behind": spot(5.0, -12.0)}, {"far": spot(19.5, -12.0)}):
        lady.update(DT, FAR_AWAY, colors)
        assert lady.state is LadyState.PATROL
    blind = make(is_clear=lambda a, b: False)
    blind.update(DT, FAR_AWAY, {"hidden": spot(4.0)})
    assert blind.state is LadyState.PATROL


def test_gives_up_when_the_colour_is_taken_back() -> None:
    lady = make()
    lady.update(DT, FAR_AWAY, {"cart": spot(4.0)})
    assert lady.target == "cart"
    lady.update(DT, FAR_AWAY, {})
    assert lady.target is None and lady.state is LadyState.PATROL


def test_goes_where_the_cat_saw_the_player_and_returns() -> None:
    lady = make()
    lady.investigate(glm.vec3(5, 0, -8))
    run(lady, 3.0)
    assert lady.state is LadyState.SEARCH
    assert lady.position.x == pytest.approx(5, abs=0.01)
    run(lady, 2.5)
    assert lady.state is LadyState.PATROL


def test_eye_indicator_and_catching() -> None:
    lady = make()
    lady.update(DT, FAR_AWAY, {})
    assert lady.eye is LadyEye.CLOSED
    lady.update(DT, glm.vec3(-5, 0, -12), {})
    assert lady.eye is LadyEye.WATCHFUL
    lady.update(DT, glm.vec3(5, 0, -12), {})
    assert lady.eye is LadyEye.SEES
    assert not lady.catches(glm.vec3(5, 0, -12))
    assert lady.catches(lady.position + glm.vec3(0.8, 0, 0))
