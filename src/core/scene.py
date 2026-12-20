"""Scene state dataclasses representing a loaded level (no OpenGL imports)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from pyglm import glm

from .types import AABB, CollisionMesh, Color, ObjectState, Transform


@dataclass
class WorldObject:
    name: str
    transform: Transform = field(default_factory=Transform)
    aabb: AABB | None = None
    # Rendering & state (written by Gameplay, read by Renderer)
    visible: bool = True
    state: ObjectState = ObjectState.GREY
    painted_color: Color = Color.NONE
    active_variant: str | None = None  # None = base mesh, else variant node name
    glow_visible: bool = False  # controls matching *_glow inverted hull
    highlighted: bool = False  # shows highlight_ring billboard
    lady_grey_progress: float = 0.0  # 0.0..1.0 noise-mask wipe when Lady paints over
    lady_grey_origin: glm.vec3 = field(default_factory=lambda: glm.vec3(0.0))
    # Raw glTF extras populated by glb_loader
    extras: dict[str, Any] = field(default_factory=dict)


@dataclass
class LightObject:
    name: str
    position: glm.vec3
    color: glm.vec3
    intensity: float = 1.0
    radius: float = 12.0
    enabled: bool = True
    extras: dict[str, Any] = field(default_factory=dict)


@dataclass
class TriggerZone:
    name: str
    position: glm.vec3
    aabb: AABB
    triggered: bool = False
    extras: dict[str, Any] = field(default_factory=dict)


@dataclass
class CharacterState:
    name: str  # "lucienne", "lady", "ophelia", "L2_horse"
    transform: Transform = field(default_factory=Transform)
    visible: bool = True
    # Gameplay picks the clip and advances the clock; the renderer only samples it.
    animation: str = "idle"
    animation_time: float = 0.0
    animation_loop: bool = True
    # Paint state, for characters that are also paintable objects (L2_horse)
    state: ObjectState = ObjectState.GREY
    painted_color: Color = Color.NONE
    highlighted: bool = False
    extras: dict[str, Any] = field(default_factory=dict)


@dataclass
class CameraState:
    position: glm.vec3 = field(default_factory=lambda: glm.vec3(0.0, 2.0, 5.0))
    target: glm.vec3 = field(default_factory=lambda: glm.vec3(0.0, 1.0, 0.0))
    fov_deg: float = 60.0
    near: float = 0.1
    far: float = 200.0


@dataclass
class LevelScene:
    level_id: str  # "L1", "L2", "L3", "F"
    objects: dict[str, WorldObject] = field(default_factory=dict)
    lights: dict[str, LightObject] = field(default_factory=dict)
    colliders: dict[str, CollisionMesh] = field(default_factory=dict)
    # Static walkable terrain (COL_* only contains walls and blockers)
    ground: dict[str, CollisionMesh] = field(default_factory=dict)
    triggers: dict[str, TriggerZone] = field(default_factory=dict)
    # Empty markers: SPAWN, CHECKPOINT_*, LADY_PATROL_*, LADY_LURE
    markers: dict[str, Transform] = field(default_factory=dict)
    characters: dict[str, CharacterState] = field(default_factory=dict)
    camera: CameraState = field(default_factory=CameraState)
    # Global visual state
    level_saturation: float = 0.0  # 0.0 = grisaille, animated to 1.0 on level closure
    fade_alpha: float = 0.0  # 0.0 = clear, 1.0 = full fade overlay
    fade_color: glm.vec3 = field(default_factory=lambda: glm.vec3(0.0))
    darkness_fog_density: float = 0.0  # boosted near active dark zones
    particles_active: dict[str, bool] = field(default_factory=dict)  # e.g. L2 sparks/smoke
