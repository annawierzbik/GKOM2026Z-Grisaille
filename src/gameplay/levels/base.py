"""Hooks a level script can override, and helpers shared by the scripts."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pyglm import glm

from src.core.scene import WorldObject
from src.core.types import AABB, Color

if TYPE_CHECKING:
    from src.gameplay.session import Session


class LevelScript:
    """Puzzle logic of one level. The session calls the hooks; the defaults allow everything."""

    def __init__(self, session: Session) -> None:
        self.session = session
        self.scene = session.scene

    def can_target(self, name: str) -> bool:
        """False hides an object from targeting completely."""
        return True

    def can_take(self, name: str) -> bool:
        return True

    def can_paint(self, name: str, color: Color) -> bool:
        """Extra condition on top of `accepts`; the script explains a refusal to the player."""
        return True

    def can_interact(self, name: str) -> bool:
        return False

    def on_targeted(self, name: str) -> None: ...

    def on_taken(self, name: str) -> None: ...

    def on_painted(self, name: str) -> None: ...

    def on_interact(self, name: str) -> None: ...

    def on_trigger(self, name: str) -> None:
        """Called once, the first time the player enters a trigger zone."""

    def update(self, dt: float) -> None: ...


def approach(value: float, target: float, max_step: float) -> float:
    """Move a value towards a target without overshooting."""
    if value < target:
        return min(target, value + max_step)
    return max(target, value - max_step)


def move_object(obj: WorldObject, position: glm.vec3) -> None:
    """Move an object together with its bounding box, so that targeting follows it."""
    offset = position - obj.transform.position
    obj.transform.position = glm.vec3(position)
    if obj.aabb is not None:
        obj.aabb = AABB(obj.aabb.min_pt + offset, obj.aabb.max_pt + offset)
