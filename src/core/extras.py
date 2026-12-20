"""Typed readers for glTF `extras` used by gameplay (no OpenGL imports)."""

from __future__ import annotations

from typing import Any

from .scene import WorldObject
from .types import Color


def parse_color(raw: Any) -> Color:
    """Convert an `extras` colour string to a `Color`; anything unknown becomes `Color.NONE`."""
    try:
        return Color(str(raw).strip().lower())
    except ValueError:
        return Color.NONE


def get_accepted_colors(obj: WorldObject) -> list[Color]:
    """Parse comma-separated `obj.extras['accepts']` into a list of unique `Color` values."""
    result: list[Color] = []
    for token in str(obj.extras.get("accepts") or "").split(","):
        color = parse_color(token)
        if color is not Color.NONE and color not in result:
            result.append(color)
    return result
