"""A test player that drives a Session only through PlayerCommand, like a human would."""

from __future__ import annotations

import math

from pyglm import glm

from src.core import Color
from src.gameplay.camera import SENSITIVITY
from src.gameplay.events import Event
from src.gameplay.painting import PaintResult, TakeResult
from src.gameplay.palette import PourResult
from src.gameplay.session import PlayerCommand, Session

DT = 1 / 30


class Bot:
    def __init__(self, session: Session) -> None:
        self.session = session
        self.events: list[Event] = []

    def step(self, **command) -> None:
        self.session.update(DT, PlayerCommand(**command))
        self.events += self.session.events

    def wait(self, seconds: float) -> None:
        for _ in range(round(seconds / DT)):
            self.step()

    def _aim(self, goal: glm.vec3, eye: glm.vec3) -> dict[str, float]:
        camera, to = self.session.camera, goal - eye
        yaw = math.atan2(to.x, -to.z)
        pitch = math.atan2(to.y, math.hypot(to.x, to.z))
        return {
            "look_dx": math.remainder(yaw - camera.yaw, math.tau) / SENSITIVITY,
            "look_dy": -(pitch - camera.pitch) / SENSITIVITY,
        }

    def try_walk(self, *points: tuple[float, float], timeout: float = 25.0) -> bool:
        for x, z in points:
            for _ in range(round(timeout / DT)):
                pos = self.session.body.position
                goal = glm.vec3(x, pos.y, z)
                if glm.distance(pos, goal) < 0.2:
                    break
                self.step(move_forward=1.0, run=True, **self._aim(goal, pos))
            else:
                return False
        return True

    def walk(self, *points: tuple[float, float]) -> None:
        assert self.try_walk(*points), f"stuck at {self.session.body.position} before {points}"

    def target(self, name: str, timeout: float = 60.0) -> None:
        """Face an object (or look at it, for the sky) and wait until it is targeted."""
        for _ in range(round(timeout / DT)):
            if self.session.target == name:
                return
            box = self.session.scene.objects[name].aabb
            center = (box.min_pt + box.max_pt) * 0.5
            pos = self.session.body.position
            if glm.distance(center, pos) > 10.0:
                self.step(**self._aim(center, self.session.scene.camera.position))
            else:
                # Turning on the spot takes a tiny step, as it does for the player.
                self.step(move_forward=0.02, **self._aim(center, pos))
        raise AssertionError(f"{name} never targeted; got {self.session.target}")

    def take(self, name: str) -> None:
        self.target(name)
        self.step(take=True)
        assert self.session.results == [TakeResult.TAKEN], name
        self.step(pour=True)
        assert self.session.results[0] in (PourResult.POURED, PourResult.ABSORBED)

    def paint(self, name: str, color: Color) -> None:
        self.target(name)
        self.step(select=self.slot(color), paint=True)
        assert self.session.results == [PaintResult.PAINTED], (name, color)

    def slot(self, color: Color) -> int:
        slots = self.session.palette.slots
        return next(i for i, p in enumerate(slots) if p is not None and p.color is color)

    def mix(self, a: Color, b: Color) -> None:
        palette = self.session.palette
        assert palette.drop_slot_in_tray(self.slot(a))
        assert palette.drop_slot_in_tray(self.slot(b))
        assert palette.take_tray_result(palette.free_slot())
