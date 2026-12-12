"""Chooses the one object the player can act on right now."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

from pyglm import glm

from src.core.scene import CameraState, LevelScene, WorldObject
from src.core.types import AABB

DEFAULT_REACH = 2.0
BELOW_FEET = 1.5
ABOVE_FEET = 4.5  # first-floor windows are painted from the street
MIN_FACING = math.cos(math.radians(70.0))
TOUCHING = 0.4  # this close, the facing direction no longer matters
FAR_CONE = math.radians(5.0)

# Sky objects, picked by looking at them instead of walking up to them.
_FAR_PREFIXES = ("L1_sun", "L3_moon", "F_moon", "F_star_", "F_vortex_", "F_anchor_")


@dataclass
class Targeting:
    reach_overrides: dict[str, float] = field(default_factory=dict)

    def find(
        self,
        scene: LevelScene,
        feet: glm.vec3,
        facing_xz: glm.vec2,
        camera: CameraState,
        is_usable: Callable[[str, WorldObject], bool],
    ) -> str | None:
        """Return the best target name. A sky object under the crosshair beats a near one."""
        best_near: tuple[float, str] | None = None
        best_far: tuple[float, str] | None = None
        for name, obj in scene.objects.items():
            if (
                not obj.visible
                or obj.aabb is None
                or not obj.extras.get("interactive")
                or obj.extras.get("out_of_reach")
            ):
                continue
            far = name.startswith(_FAR_PREFIXES)
            score = (
                _far_score(obj.aabb, camera)
                if far
                else _near_score(
                    obj.aabb, feet, facing_xz, self.reach_overrides.get(name, DEFAULT_REACH)
                )
            )
            if score is None or not is_usable(name, obj):
                continue
            if far:
                best_far = min(best_far or (score, name), (score, name))
            else:
                best_near = min(best_near or (score, name), (score, name))
        best = best_far or best_near
        return best[1] if best else None


def _near_score(box: AABB, feet: glm.vec3, facing_xz: glm.vec2, reach: float) -> float | None:
    if box.max_pt.y < feet.y - BELOW_FEET or box.min_pt.y > feet.y + ABOVE_FEET:
        return None
    closest = glm.clamp(feet, box.min_pt, box.max_pt)
    to_box = glm.vec2(closest.x - feet.x, closest.z - feet.z)
    distance = glm.length(to_box)
    if distance > reach:
        return None
    center = (box.min_pt + box.max_pt) * 0.5
    to_center = glm.vec2(center.x - feet.x, center.z - feet.z)
    length = glm.length(to_center)
    facing = glm.dot(to_center, facing_xz) / length if length > 1e-4 else 1.0
    if facing < MIN_FACING and distance > TOUCHING:
        return None
    # Nearest wins; the facing term only decides between objects at a similar distance.
    return distance + 0.6 * (1.0 - facing)


def _far_score(box: AABB, camera: CameraState) -> float | None:
    """Angle between the view direction and the edge of the object, or None outside the cone."""
    center = (box.min_pt + box.max_pt) * 0.5
    to_center = center - camera.position
    distance = glm.length(to_center)
    if distance < 1e-4:
        return None
    view = glm.normalize(camera.target - camera.position)
    angle = math.acos(max(-1.0, min(1.0, glm.dot(to_center / distance, view))))
    angular_radius = math.atan2(glm.length(box.max_pt - box.min_pt) * 0.25, distance)
    return angle if angle <= FAR_CONE + angular_radius else None
