"""Third-person camera that orbits the player and pulls in next to obstacles."""

from __future__ import annotations

import math

from pyglm import glm

from src.core.scene import CameraState

from .physics import CollisionWorld

PIVOT_HEIGHT = 1.5
DISTANCE = 3.8
MIN_DISTANCE = 0.6
WALL_MARGIN = 0.25
PITCH_MIN = math.radians(-60.0)
PITCH_MAX = math.radians(70.0)  # high enough to look at the sun, moon and stars
SENSITIVITY = 0.0025  # radians per pixel
EASE_OUT = 6.0  # how fast the camera moves back once an obstacle is gone
HEIGHT_EASE = 12.0  # smooths steps and stairs

# Invisible barriers that must not pull the camera in.
_SEE_THROUGH = (
    "COL_edge",
    "COL_stream",
    "COL_footbridge",
    "COL_darkness",
    "COL_pond",
    "COL_river",
    "COL_sluice",
    "COL_chasm",
    "COL_ember",
    "COL_bridge",
    "COL_outer_ditch",
    "COL_A_",
    "COL_B_west",
    "COL_B_east",
    "COL_B_south",
    "COL_C2",
    "COL_D_",
)


class FollowCamera:
    """Yaw 0 looks towards -Z; positive yaw turns right, positive pitch looks up."""

    def __init__(self, yaw: float = 0.0, pitch: float = math.radians(-12.0)) -> None:
        self.yaw = yaw
        self.pitch = pitch
        self._distance = DISTANCE
        self._pivot_y: float | None = None

    @property
    def forward(self) -> glm.vec3:
        cp = math.cos(self.pitch)
        return glm.vec3(math.sin(self.yaw) * cp, math.sin(self.pitch), -math.cos(self.yaw) * cp)

    @property
    def forward_xz(self) -> glm.vec2:
        return glm.vec2(math.sin(self.yaw), -math.cos(self.yaw))

    def look(self, dx: float, dy: float) -> None:
        self.yaw = math.remainder(self.yaw + dx * SENSITIVITY, math.tau)
        self.pitch = min(PITCH_MAX, max(PITCH_MIN, self.pitch - dy * SENSITIVITY))

    def snap(self) -> None:
        """Forget smoothing, after a teleport or respawn."""
        self._pivot_y = None
        self._distance = DISTANCE

    def update(
        self, out: CameraState, world: CollisionWorld, player_pos: glm.vec3, dt: float
    ) -> None:
        target_y = player_pos.y + PIVOT_HEIGHT
        if self._pivot_y is None:
            self._pivot_y = target_y
        self._pivot_y += (target_y - self._pivot_y) * (1.0 - math.exp(-HEIGHT_EASE * dt))
        pivot = glm.vec3(player_pos.x, self._pivot_y, player_pos.z)

        forward = self.forward
        free = world.segment_hit(pivot, pivot - forward * (DISTANCE + WALL_MARGIN), _SEE_THROUGH)
        wanted = min(DISTANCE, max(MIN_DISTANCE, free * (DISTANCE + WALL_MARGIN) - WALL_MARGIN))
        if wanted < self._distance:
            self._distance = wanted  # pull in at once, so the camera never enters a wall
        else:
            self._distance += (wanted - self._distance) * (1.0 - math.exp(-EASE_OUT * dt))

        out.position = pivot - forward * self._distance
        out.target = pivot + forward
