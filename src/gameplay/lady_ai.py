"""The Lady: patrols the village, paints primary colours over and catches the player."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum, auto

from pyglm import glm

SIGHT_RANGE = 8.0
SIGHT_HALF_ANGLE = math.radians(60.0)
PATROL_SPEED = 1.5
CHASE_SPEED = 2.5
PAINT_OVER_TIME = 2.0
SEARCH_TIME = 2.0
CATCH_RANGE = 1.0
NEAR_RANGE = 14.0  # the eye indicator opens when she is this close
EYE_HEIGHT = 1.6
TURN_RATE = 6.0
STREET_Z = -12.0  # always free to walk along, so detours lead through it


class LadyState(Enum):
    PATROL = auto()
    GO_TO_COLOR = auto()
    PAINT_OVER = auto()
    INVESTIGATE = auto()  # the cat saw the player, or a shutter banged
    SEARCH = auto()


class LadyEye(Enum):
    """The HUD indicator; the values are the names of the images in UI/."""

    CLOSED = "lady_eye_closed"
    WATCHFUL = "lady_eye_watchful"
    SEES = "lady_eye_sees"


@dataclass(frozen=True)
class ColorSpot:
    """A primary colour painted by the player: where it is seen and where she stands to reach it."""

    look_at: glm.vec3
    stand_at: glm.vec3


def in_sight(
    eye: glm.vec3,
    facing: glm.vec2,
    point: glm.vec3,
    is_clear: Callable[[glm.vec3, glm.vec3], bool],
    sight_range: float = SIGHT_RANGE,
) -> bool:
    """Inside the 120 degree cone, close enough, and with nothing in between."""
    to = point.xz - eye.xz
    distance = glm.length(to)
    if distance > sight_range:
        return False
    if distance > 1e-3 and glm.dot(to / distance, facing) < math.cos(SIGHT_HALF_ANGLE):
        return False
    return is_clear(eye, point)


class Lady:
    """Knows nothing about the level script: it gets positions and reports what she does."""

    def __init__(
        self, patrol: list[glm.vec3], is_clear: Callable[[glm.vec3, glm.vec3], bool]
    ) -> None:
        self._patrol = patrol
        self._is_clear = is_clear
        self.reset()

    def reset(self) -> None:
        """Back to the start of the patrol route."""
        self.position = glm.vec3(self._patrol[0])
        self.facing = glm.vec2(1.0, 0.0)
        self.state = LadyState.PATROL
        self.target: str | None = None  # the object she is heading for or painting over
        self.painting = 0.0  # progress of painting over, 0..1
        self.eye = LadyEye.CLOSED
        self._next, self._step = 1, 1
        self._route: list[glm.vec3] = []
        self._search_left = 0.0

    def investigate(self, point: glm.vec3) -> None:
        self.state = LadyState.INVESTIGATE
        self.target, self.painting = None, 0.0
        self._set_route(point)

    def catches(self, player: glm.vec3) -> bool:
        return glm.distance(self.position, player) < CATCH_RANGE

    def update(self, dt: float, player: glm.vec3, colors: dict[str, ColorSpot]) -> str | None:
        """Advance one frame; returns the object she has just finished painting over."""
        done = None
        if self.target is not None and self.target not in colors:
            self._back_to_patrol()  # the player took the colour back in time
        if self.state in (LadyState.PATROL, LadyState.SEARCH):
            self._look_for_colors(colors)

        if self.state is LadyState.PATROL:
            if self._walk(dt, PATROL_SPEED):
                if not 0 <= self._next + self._step < len(self._patrol):
                    self._step = -self._step
                self._next += self._step
                self._set_route(self._patrol[self._next])
        elif self.state is LadyState.GO_TO_COLOR:
            if self._walk(dt, CHASE_SPEED):
                self.state = LadyState.PAINT_OVER
        elif self.state is LadyState.PAINT_OVER:
            self._turn(colors[self.target].look_at.xz - self.position.xz, dt)
            self.painting = min(1.0, self.painting + dt / PAINT_OVER_TIME)
            if self.painting == 1.0:
                done = self.target
                self._back_to_patrol()
        elif self.state is LadyState.INVESTIGATE:
            if self._walk(dt, CHASE_SPEED):
                self.state = LadyState.SEARCH
                self._search_left = SEARCH_TIME
        elif self.state is LadyState.SEARCH:
            self._search_left -= dt
            if self._search_left <= 0.0:
                self._back_to_patrol()
        self._update_eye(player)
        return done

    def _eye_point(self) -> glm.vec3:
        return self.position + glm.vec3(0.0, EYE_HEIGHT, 0.0)

    def _look_for_colors(self, colors: dict[str, ColorSpot]) -> None:
        seen = [
            (glm.distance(self.position, spot.look_at), name)
            for name, spot in colors.items()
            if in_sight(self._eye_point(), self.facing, spot.look_at, self._is_clear)
        ]
        if seen:
            self.target = min(seen)[1]
            self.state = LadyState.GO_TO_COLOR
            self._set_route(colors[self.target].stand_at)

    def _update_eye(self, player: glm.vec3) -> None:
        chest = player + glm.vec3(0.0, 1.2, 0.0)
        if in_sight(self._eye_point(), self.facing, chest, self._is_clear):
            self.eye = LadyEye.SEES
        elif glm.distance(self.position, player) < NEAR_RANGE:
            self.eye = LadyEye.WATCHFUL
        else:
            self.eye = LadyEye.CLOSED

    def _back_to_patrol(self) -> None:
        self.state = LadyState.PATROL
        self.target, self.painting = None, 0.0
        self._set_route(self._patrol[self._next])

    def _set_route(self, goal: glm.vec3) -> None:
        """Straight to the goal, or along the street when a house is in the way."""
        goal = glm.vec3(goal.x, self.position.y, goal.z)
        up = glm.vec3(0.0, 1.0, 0.0)
        self._route = [goal]
        if not self._is_clear(self.position + up, goal + up):
            self._route = [
                glm.vec3(self.position.x, self.position.y, STREET_Z),
                glm.vec3(goal.x, self.position.y, STREET_Z),
                goal,
            ]

    def _walk(self, dt: float, speed: float) -> bool:
        """Glide along the route; True at its end."""
        if not self._route:
            return True
        to = self._route[0] - self.position
        distance, step = glm.length(to), speed * dt
        if distance <= step:
            self.position = self._route.pop(0)
            return not self._route
        self.position = self.position + to * (step / distance)
        self._turn(to.xz, dt)
        return False

    def _turn(self, direction: glm.vec2, dt: float) -> None:
        if glm.length(direction) < 1e-3:
            return
        current = math.atan2(self.facing.x, self.facing.y)
        wanted = math.atan2(direction.x, direction.y)
        blend = 1.0 - math.exp(-TURN_RATE * dt)
        angle = current + math.remainder(wanted - current, math.tau) * blend
        self.facing = glm.vec2(math.sin(angle), math.cos(angle))
