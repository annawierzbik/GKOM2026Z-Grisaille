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
    # Long floor objects, measured from a line instead of their (overlapping) bounding boxes.
    segments: dict[str, tuple[glm.vec3, glm.vec3]] = field(default_factory=dict)
    # Extra objects picked by looking at them, like the sky ones.
    aimed: set[str] = field(default_factory=set)
    # Water surfaces: picked where the view ray meets them, up to this distance from the player.
    surfaces: dict[str, float] = field(default_factory=dict)

    def find(
        self,
        scene: LevelScene,
        feet: glm.vec3,
        facing_xz: glm.vec2,
        camera: CameraState,
        is_usable: Callable[[str, WorldObject], bool],
    ) -> str | None:
        """Return the best target name. A sky object under the crosshair beats a near one,
        and a water surface only counts when there is nothing else."""
        found: dict[str, list[tuple[float, str]]] = {"far": [], "near": [], "surface": []}
        for name, obj in scene.objects.items():
            if (
                not obj.visible
                or obj.aabb is None
                or not obj.extras.get("interactive")
                or obj.extras.get("out_of_reach")
            ):
                continue
            if name in self.surfaces:
                kind, score = "surface", _surface_score(obj.aabb, feet, camera, self.surfaces[name])
            elif name in self.aimed or name.startswith(_FAR_PREFIXES):
                kind, score = "far", _far_score(obj.aabb, camera)
            elif name in self.segments:
                kind, score = "near", _segment_score(self.segments[name], feet, facing_xz)
            else:
                reach = self.reach_overrides.get(name, DEFAULT_REACH)
                kind, score = "near", _near_score(obj.aabb, feet, facing_xz, reach)
            if score is not None and is_usable(name, obj):
                found[kind].append((score, name))
        best = found["far"] or found["near"] or found["surface"]
        return min(best)[1] if best else None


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


def _segment_score(
    segment: tuple[glm.vec3, glm.vec3], feet: glm.vec3, facing_xz: glm.vec2
) -> float | None:
    start, end = segment
    if abs(feet.y - start.y) > ABOVE_FEET:
        return None
    a, along = start.xz, end.xz - start.xz
    t = glm.dot(feet.xz - a, along) / glm.dot(along, along)
    to_line = a + along * glm.clamp(t, 0.0, 1.0) - feet.xz
    distance = glm.length(to_line)
    if distance > DEFAULT_REACH:
        return None
    # On top of a junction every channel is equally near, so the direction it runs in decides.
    towards = to_line if distance > TOUCHING else a + along * 0.5 - feet.xz
    length = glm.length(towards)
    facing = glm.dot(towards, facing_xz) / length if length > 1e-4 else 1.0
    if facing < MIN_FACING and distance > TOUCHING:
        return None
    return distance + 0.6 * (1.0 - facing)


def _surface_score(
    box: AABB, feet: glm.vec3, camera: CameraState, max_distance: float
) -> float | None:
    """Distance from the player to the point where the view ray meets a horizontal surface."""
    view = glm.normalize(camera.target - camera.position)
    if view.y > -1e-3:
        return None
    hit = camera.position + view * ((box.max_pt.y - camera.position.y) / view.y)
    inside = box.min_pt.x <= hit.x <= box.max_pt.x and box.min_pt.z <= hit.z <= box.max_pt.z
    distance = glm.distance(hit.xz, feet.xz)
    return distance if inside and distance <= max_distance else None
