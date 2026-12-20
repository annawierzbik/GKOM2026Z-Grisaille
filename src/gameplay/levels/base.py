"""Hooks a level script can override, and helpers shared by the scripts."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

from pyglm import glm

from src.core.scene import WorldObject
from src.core.types import AABB, Color
from src.gameplay.events import Card, LevelFinished
from src.gameplay.lady_ai import LadyEye

if TYPE_CHECKING:
    from src.gameplay.session import Session


CLOSURE_SPEED = 0.25  # how fast the level takes on colour, per second
CRACK_RADIUS = 1.3


class LevelScript:
    """Puzzle logic of one level. The session calls the hooks; the defaults allow everything."""

    lady_eye: LadyEye | None = None  # the HUD shows her eye only where she is present

    def __init__(self, session: Session) -> None:
        self.session = session
        self.scene = session.scene
        self.paint = session.paint
        self.closed = False  # the last puzzle is solved and the level takes on colour
        self._crack_open = False
        self._finished = False

    def can_target(self, name: str) -> bool:
        """False hides an object from targeting completely."""
        return True

    def can_take(self, name: str) -> bool:
        return True

    def can_paint(self, name: str, color: Color) -> bool:
        """Extra condition on top of `accepts`; the script explains a refusal to the player."""
        return True

    def can_let_go(self) -> bool:
        """False where sending a colour home could leave the player without a way on."""
        return True

    def can_interact(self, name: str) -> bool:
        return False

    def interact_label(self, name: str) -> str:
        """Text of the prompt for `can_interact` objects."""
        return "Climb"

    def on_targeted(self, name: str) -> None: ...

    def on_taken(self, name: str) -> None: ...

    def on_painted(self, name: str) -> None: ...

    def on_interact(self, name: str) -> None: ...

    def on_trigger(self, name: str) -> None:
        """Called once, the first time the player enters a trigger zone."""

    def update(self, dt: float) -> None: ...

    # --- Shared by the levels ---

    def update_closure(
        self, dt: float, color: Color, card: Card, crack: str, trigger: str | None = None
    ) -> None:
        """Colour the level, unlock its emotion for good and open the crack to the next one.

        With `trigger`, the crack opens only once the player gets there.
        """
        scene = self.scene
        scene.level_saturation = approach(scene.level_saturation, 1.0, CLOSURE_SPEED * dt)
        if scene.level_saturation < 1.0:
            return
        if not self._crack_open and (trigger is None or self.session.inside(trigger)):
            self._crack_open = True
            self.session.palette.permanent.add(color)
            self.session.show_card(card)
            scene.objects[crack].visible = True
        position = scene.objects[crack].transform.position
        if (
            self._crack_open
            and not self._finished
            and glm.distance(self.session.body.position, position) < CRACK_RADIUS
        ):
            self._finished = True
            self.session.emit(LevelFinished(scene.level_id))

    def set_barrier(self, name: str, closed: bool) -> None:
        """Open or close a collider, but never close it on a player standing inside."""
        collider, body = self.scene.colliders[name], self.session.body
        lo, hi, pos = collider.aabb.min_pt, collider.aabb.max_pt, body.position
        inside = (
            lo.x - body.radius < pos.x < hi.x + body.radius
            and lo.z - body.radius < pos.z < hi.z + body.radius
            and lo.y - body.height < pos.y < hi.y
        )
        if not closed:
            collider.enabled = False
        elif not inside:
            collider.enabled = True

    def climb(self, path: list[glm.vec3], speed: float, facing: glm.vec2) -> None:
        """Follow a path up, or back down when the player is already near its upper end."""
        middle = (path[0].y + path[-1].y) * 0.5
        if self.session.body.position.y > middle:
            path = path[::-1]
        self.session.follow_path(path, speed, "climb", facing=facing)


def brightest(lit: Iterable[str], order: Iterable[str]) -> str | None:
    """The light a plant grows towards: the first one in `order` that shines."""
    shining = set(lit)
    return next((name for name in order if name in shining), None)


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
