"""Level 1, The Strange Garden: flowerbed, footbridge, ivy, gazebo and sun."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

from pyglm import glm

from src.core.extras import parse_color
from src.core.scene import WorldObject
from src.core.types import Color
from src.gameplay.events import Bark, Card, LevelFinished, Note
from src.gameplay.physics import box_collider

from .base import LevelScript, approach, move_object

if TYPE_CHECKING:
    from src.gameplay.session import Session

FLOWERS = tuple(f"L1_flowerbed_flower_{i}" for i in range(1, 6))
BRIDGE_LEFT, BRIDGE_RIGHT = "L1_footbridge_left", "L1_footbridge_right"
IVY = "L1_ivy"
GAZEBO_LANTERN = "L1_gazebo_lantern"
SUN = "L1_sun"
DRAWING = "L1_drawing"

# There is no note image for this level, so the UI renders the text itself.
DRAWING_TEXT = (
    "Yellows grow at the edges.\nBlue doesn't like a yellow neighbour.\n\n"
    "The dragonfly is too big.\nMadame Céruse will say it's unrealistic."
)

WILT_DELAY = 1.2  # time to see the wrong arrangement before it wilts
GATE_OPEN_ANGLE = math.radians(100.0)
GATE_SPEED = 0.8  # fraction of the full movement per second
BRIDGE_SPEED = 0.8
CLOSURE_SPEED = 0.25
CLIMB_SPEED = 1.5
CRACK_RADIUS = 1.3

# The stream can only be crossed here, so this splits the level into the house side and D.
_STREAM_Z = -29.5
_PLATFORM_Y = 4.0

# Walkable top of the mended, arched footbridge (x range, then z ranges and heights).
_DECK_X = (19.2, 20.8)
_DECK = ((-30.4, -29.4, 0.38), (-33.6, -30.4, 0.55), (-34.6, -33.6, 0.38))

_IVY_FOOT = glm.vec3(12.5, 0.0, -38.7)
_IVY_TOP = glm.vec3(12.5, 5.0, -38.7)
_IVY_EXIT = glm.vec3(12.5, 5.0, -41.0)


def flowerbed_solved(colors: Sequence[Color | None], correct: Sequence[Color]) -> bool | None:
    """None until every flower has a colour, then whether the arrangement is right."""
    if any(c is None for c in colors):
        return None
    return list(colors) == list(correct)


class Flyer:
    """An insect that follows a path and rests on its low points, where it can be caught."""

    SPEED = 1.6
    REST_TIME = 3.5

    def __init__(self, obj: WorldObject, path: list[glm.vec3], rest_below: float) -> None:
        self.obj = obj
        self.path = path
        self._rest_below = rest_below
        self._next = 0
        self._rest_left = self.REST_TIME

    @property
    def resting(self) -> bool:
        return self._rest_left > 0.0

    def follow_path(self, dt: float) -> None:
        if self.resting:
            self._rest_left -= dt
            return
        if self.fly_to(self.path[self._next], dt):
            if self.path[self._next].y <= self._rest_below:
                self._rest_left = self.REST_TIME
            self._next = (self._next + 1) % len(self.path)

    def fly_to(self, goal: glm.vec3, dt: float) -> bool:
        """Move towards a point, facing it; True on arrival."""
        self._rest_left = 0.0
        to_goal = goal - self.obj.transform.position
        distance = glm.length(to_goal)
        step = self.SPEED * dt
        if distance <= step:
            move_object(self.obj, goal)
            return True
        if math.hypot(to_goal.x, to_goal.z) > 1e-3:
            yaw = math.atan2(to_goal.x, to_goal.z)
            self.obj.transform.rotation = glm.angleAxis(yaw, glm.vec3(0.0, 1.0, 0.0))
        move_object(self.obj, self.obj.transform.position + to_goal / distance * step)
        return False


class Level1(LevelScript):
    def __init__(self, session: Session) -> None:
        super().__init__(session)
        scene = self.scene
        self.paint = session.paint
        # One violet mends both halves of the footbridge.
        self.paint.link(BRIDGE_LEFT, BRIDGE_RIGHT)

        self._correct = [parse_color(scene.objects[f].extras["correct_color"]) for f in FLOWERS]
        self._wilt_in: float | None = None
        self.flowerbed_solved = False
        self.gate_open = False
        self._gate = 0.0  # 0 closed .. 1 open
        self._gate_rotation = glm.quat(scene.objects["L1_wicket"].transform.rotation)

        self._bridge = 0.0  # 0 broken .. 1 mended
        self._bridge_rotation = {
            name: glm.quat(scene.objects[name].transform.rotation)
            for name in (BRIDGE_LEFT, BRIDGE_RIGHT)
        }
        self._gazebo_was_lit = False
        self.closed = False  # the sun shines and the level takes on colour
        self._crack_open = False
        self._finished = False

        self.dragonfly = Flyer(scene.objects["L1_dragonfly"], self._path("dragonfly"), 1.5)
        self.butterfly = Flyer(scene.objects["L1_butterfly"], self._path("butterfly"), 1.2)

    def _path(self, name: str) -> list[glm.vec3]:
        prefix = f"PATH_{name}_"
        names = sorted(
            (n for n in self.scene.markers if n.startswith(prefix)),
            key=lambda n: int(n.removeprefix(prefix)),
        )
        return [glm.vec3(self.scene.markers[n].position) for n in names]

    # --- What the player may do ---

    def can_target(self, name: str) -> bool:
        if name in FLOWERS:
            return self._wilt_in is None
        if name == "L1_dragonfly":
            return self.dragonfly.resting and not self.closed
        if name == "L1_butterfly":
            return self.butterfly.resting
        return True

    def can_take(self, name: str) -> bool:
        """The bridge and the ivy only give their colour back on the near side.

        Otherwise the player could strand themselves by sending the colours home.
        """
        pos = self.session.body.position
        if name in (BRIDGE_LEFT, BRIDGE_RIGHT):
            return pos.z > _STREAM_Z
        if name == IVY:
            return pos.y < _PLATFORM_Y
        if name == SUN:
            return not self.closed
        return True

    def can_paint(self, name: str, color: Color) -> bool:
        # The gazebo doesn't physically block the way, so the order is enforced here.
        if name == SUN and not self._gazebo_was_lit:
            self.session.emit(Bark.TOO_DARK)
            return False
        return True

    def can_interact(self, name: str) -> bool:
        return name == DRAWING or (name == IVY and self.paint.is_source(IVY))

    # --- What happens then ---

    def on_targeted(self, name: str) -> None:
        if self.paint.is_source(name):
            self.session.show_card(Card.PIPETTE)
        elif self.paint.is_paintable(name):
            self.session.show_card(Card.PAINTING)

    def on_taken(self, name: str) -> None:
        self.session.show_card(Card.PALETTE)
        if name in FLOWERS and self.flowerbed_solved:
            self._wilt()

    def on_painted(self, name: str) -> None:
        if name in FLOWERS:
            self._check_flowerbed()
        elif name == GAZEBO_LANTERN:
            self._gazebo_was_lit = True
        elif name == SUN:
            self.closed = True

    def on_interact(self, name: str) -> None:
        if name == DRAWING:
            self.session.emit(Note(text=DRAWING_TEXT))
        elif name == IVY:
            path = [_IVY_FOOT, _IVY_TOP, _IVY_EXIT]
            if self.session.body.position.y > _PLATFORM_Y:
                path.reverse()
            self.session.follow_path(path, CLIMB_SPEED, "climb", facing=glm.vec2(0.0, -1.0))

    def on_trigger(self, name: str) -> None:
        if name == "TRIGGER_tutorial_mixing":
            self.session.show_card(Card.MIXING)

    def _check_flowerbed(self) -> None:
        pigments = [self.paint.pigments.get(f) for f in FLOWERS]
        solved = flowerbed_solved([p.color if p else None for p in pigments], self._correct)
        if solved:
            self.flowerbed_solved = True
            # Never closes again: the player must not get locked in with the colours outside.
            self.gate_open = True
        elif solved is False:
            self._wilt_in = WILT_DELAY

    def _wilt(self) -> None:
        self.flowerbed_solved = False
        self._wilt_in = None
        for flower in FLOWERS:
            self.paint.wash(flower)

    # --- Per frame ---

    def update(self, dt: float) -> None:
        if self._wilt_in is not None:
            self._wilt_in -= dt
            if self._wilt_in <= 0.0:
                self._wilt()
                self.session.show_card(Card.NOTHING_IS_LOST)
        self._update_gate(dt)
        self._update_bridge(dt)
        self._update_gazebo()
        self._update_insects(dt)
        if self.closed:
            self._update_closure(dt)

    def _update_gate(self, dt: float) -> None:
        if not self.gate_open or self._gate == 1.0:
            return
        self._gate = approach(self._gate, 1.0, GATE_SPEED * dt)
        gate = self.scene.objects["L1_wicket"]
        turn = glm.angleAxis(self._gate * GATE_OPEN_ANGLE, glm.vec3(0.0, 1.0, 0.0))
        gate.transform.rotation = turn * self._gate_rotation
        self.scene.colliders["COL_wicket"].enabled = False

    def _update_bridge(self, dt: float) -> None:
        mended = self.paint.is_source(BRIDGE_LEFT)
        self._bridge = approach(self._bridge, float(mended), BRIDGE_SPEED * dt)
        for name, rotation in self._bridge_rotation.items():
            obj = self.scene.objects[name]
            angle = obj.extras["rot_x_fixed"] - obj.extras["rot_x_broken"]
            turn = glm.angleAxis(angle * self._bridge, glm.vec3(1.0, 0.0, 0.0))
            obj.transform.rotation = rotation * turn

        passable = self._bridge == 1.0
        self.scene.colliders["COL_footbridge_gap"].enabled = not passable
        pads = self.session.world.pads
        for i, (z0, z1, y) in enumerate(_DECK):
            if passable and f"bridge_{i}" not in pads:
                lo, hi = glm.vec3(_DECK_X[0], y - 0.1, z0), glm.vec3(_DECK_X[1], y, z1)
                pads[f"bridge_{i}"] = box_collider(f"bridge_{i}", lo, hi)
            elif not passable:
                pads.pop(f"bridge_{i}", None)

    def _update_gazebo(self) -> None:
        dark = not self.paint.is_source(GAZEBO_LANTERN)
        self.scene.objects["L1_gazebo_darkness"].visible = dark
        barrier = self.scene.colliders["COL_darkness_gazebo"]
        pos, box = self.session.body.position, barrier.aabb
        margin = self.session.body.radius
        inside = (
            box.min_pt.x - margin < pos.x < box.max_pt.x + margin
            and box.min_pt.z - margin < pos.z < box.max_pt.z + margin
            and pos.y > _PLATFORM_Y
        )
        # Taking the light while standing inside must not wall the player in.
        if not dark:
            barrier.enabled = False
        elif not inside:
            barrier.enabled = True

    def _update_insects(self, dt: float) -> None:
        if self.closed:
            girl = self.scene.objects["L1_girl"].transform.position
            self.dragonfly.fly_to(girl + glm.vec3(0.25, 0.75, 0.1), dt)
        elif self.paint.is_source("L1_dragonfly"):
            self.dragonfly.follow_path(dt)
        else:
            pos = self.dragonfly.obj.transform.position
            self.dragonfly.fly_to(glm.vec3(pos.x, 0.05, pos.z), dt)  # asleep in the grass

        butterfly = self.butterfly.obj
        if self.paint.is_source("L1_butterfly"):
            butterfly.visible = True
            self.butterfly.follow_path(dt)
        elif butterfly.visible:
            away = self.butterfly.path[0] + glm.vec3(4.0, 9.0, -4.0)
            butterfly.visible = not self.butterfly.fly_to(away, dt)

    def _update_closure(self, dt: float) -> None:
        scene = self.scene
        scene.level_saturation = approach(scene.level_saturation, 1.0, CLOSURE_SPEED * dt)
        if scene.level_saturation < 1.0:
            return
        if not self._crack_open and self.session.inside("TRIGGER_final"):
            self._crack_open = True
            self.session.palette.permanent.add(Color.YELLOW)
            self.session.show_card(Card.JOY)
            scene.objects["L1_crack"].visible = True
        crack = scene.objects["L1_crack"].transform.position
        if (
            self._crack_open
            and not self._finished
            and glm.distance(self.session.body.position, crack) < CRACK_RADIUS
        ):
            self._finished = True
            self.session.emit(LevelFinished("L1"))
