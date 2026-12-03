"""Core value types shared across rendering and gameplay (no OpenGL imports)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np
from pyglm import glm


class Color(str, Enum):
    NONE = "none"
    YELLOW = "yellow"
    RED = "red"
    BLUE = "blue"
    GREEN = "green"
    ORANGE = "orange"
    VIOLET = "violet"

    @property
    def is_primary(self) -> bool:
        return self in (Color.YELLOW, Color.RED, Color.BLUE)

    @property
    def is_mixed(self) -> bool:
        return self in (Color.GREEN, Color.ORANGE, Color.VIOLET)


class ObjectState(str, Enum):
    SKETCH = "sketch"
    GREY = "grey"
    PAINTED = "painted"


@dataclass
class Transform:
    position: glm.vec3 = field(default_factory=lambda: glm.vec3(0.0, 0.0, 0.0))
    rotation: glm.quat = field(default_factory=lambda: glm.quat(1.0, 0.0, 0.0, 0.0))
    scale: glm.vec3 = field(default_factory=lambda: glm.vec3(1.0, 1.0, 1.0))

    def matrix(self) -> glm.mat4:
        m = glm.translate(glm.mat4(1.0), self.position)
        m = m * glm.mat4_cast(self.rotation)
        return glm.scale(m, self.scale)


@dataclass
class AABB:
    min_pt: glm.vec3
    max_pt: glm.vec3

    def contains_point(self, pt: glm.vec3) -> bool:
        return (
            self.min_pt.x <= pt.x <= self.max_pt.x
            and self.min_pt.y <= pt.y <= self.max_pt.y
            and self.min_pt.z <= pt.z <= self.max_pt.z
        )


@dataclass
class CollisionMesh:
    name: str
    aabb: AABB
    # Shape (N, 3, 3), dtype float32: N world-space triangles
    triangles: np.ndarray
    enabled: bool = True
    is_darkness_blocker: bool = False
    extras: dict[str, Any] = field(default_factory=dict)
