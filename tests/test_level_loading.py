"""The grey-texture workaround in src/level_loading.py."""

from __future__ import annotations

import pytest

from src.level_loading import load_level_cpu


@pytest.mark.parametrize(
    ("level_id", "grey", "coloured"),
    [
        ("L1", ["L1_footbridge_left", "L1_footbridge_right", "L1_ivy", "L1_sun"], []),
        ("L2", ["L2_torch_B1", "L2_channel_S_A", "L2_vine"], ["L2_channel_A_C"]),
        ("L3", ["L3_willow"], ["L3_moon"]),
        ("F", ["F_moon", "F_star_1", "F_cypress"], []),
    ],
)
def test_grey_reveal_objects_are_tinted(
    level_id: str, grey: list[str], coloured: list[str]
) -> None:
    objects = load_level_cpu(level_id).scene.objects
    assert {objects[n].extras["paint_mode"] for n in grey} == {"tint"}
    assert all(objects[n].extras["paint_mode"] == "reveal" for n in coloured)
