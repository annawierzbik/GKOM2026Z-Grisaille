"""3D scene renderer (Grisaille shader, multi-light Blinn-Phong, Normal Mapping, F1 debug overlay)."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image
from pyglm import glm

from src.core.scene import LevelScene, LightObject, TriggerZone, WorldObject
from src.core.types import AABB, CollisionMesh, Color, ObjectState, Transform
from src.render.glb_loader import CPUMaterial, GPUMaterial, GPUMesh, GPUPrimitive, GPUResources

if TYPE_CHECKING:
    import moderngl

REPO_ROOT = Path(__file__).resolve().parents[2]
SHADERS_DIR = REPO_ROOT / "shaders"
HIGHLIGHT_RING_PATH = REPO_ROOT / "UI" / "highlight_ring.png"

# Must match `#define MAX_LIGHTS 24` in shaders/grisaille.frag.
MAX_LIGHTS: int = 24

# OpenGL GL_TEXTURE_CUBE_MAP face upload order (+X, -X, +Y, -Y, +Z, -Z).
SKYBOX_FACE_ORDER: tuple[str, ...] = ("px", "nx", "py", "ny", "pz", "nz")

LEVEL_SKY_DIRS: dict[str, Path] = {
    "L1": REPO_ROOT / "levels" / "L1" / "sky",
    "L2": REPO_ROOT / "levels" / "L2" / "sky",
    "L3": REPO_ROOT / "levels" / "L3" / "sky",
    "F": REPO_ROOT / "levels" / "F" / "sky",
}

# Fallback clear colors when skybox is disabled or unavailable (e.g. calibration scene).
_LEVEL_CLEAR_COLORS: dict[str, tuple[float, float, float, float]] = {
    "L1": (0.12, 0.15, 0.20, 1.0),
    "L2": (0.11, 0.08, 0.09, 1.0),
    "L3": (0.07, 0.11, 0.15, 1.0),
    "F": (0.06, 0.07, 0.13, 1.0),
}

# Painterly gothic pigment sRGB colors for the 6 game emotions + neutral grey.
PAINT_COLOR_SRGB: dict[Color, tuple[float, float, float]] = {
    Color.NONE: (0.58, 0.58, 0.60),
    Color.YELLOW: (0.96, 0.78, 0.26),
    Color.RED: (0.84, 0.20, 0.18),
    Color.BLUE: (0.26, 0.46, 0.88),
    Color.GREEN: (0.28, 0.70, 0.34),
    Color.ORANGE: (0.95, 0.48, 0.18),
    Color.VIOLET: (0.58, 0.32, 0.78),
}

_OBJECT_STATE_CODE: dict[ObjectState, int] = {
    ObjectState.SKETCH: 0,
    ObjectState.GREY: 1,
    ObjectState.PAINTED: 2,
}

_LUMINOUS_PAINT_NAME_TOKENS: tuple[str, ...] = (
    "window",
    "lantern",
    "sun",
    "star",
    "moon",
    "torch",
    "channel",
)

_AABB_EDGE_INDICES: tuple[tuple[int, int], ...] = (
    (0, 1),
    (1, 3),
    (3, 2),
    (2, 0),
    (4, 5),
    (5, 7),
    (7, 6),
    (6, 4),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
)

_PATROL_NUM_RE = re.compile(r"^LADY_PATROL_(\d+)$")
_FLOAT_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)")


@dataclass(frozen=True)
class LevelLightingPreset:
    """Base ambient hemisphere and subtle directional fill for a level."""

    ambient_sky: tuple[float, float, float]
    ambient_ground: tuple[float, float, float]
    dir_light_dir: tuple[float, float, float]
    dir_light_color: tuple[float, float, float]


_LEVEL_LIGHTING_PRESETS: dict[str, LevelLightingPreset] = {
    "L1": LevelLightingPreset(
        ambient_sky=(0.24, 0.28, 0.36),
        ambient_ground=(0.10, 0.11, 0.12),
        dir_light_dir=(0.40, 0.84, 0.36),
        dir_light_color=(0.30, 0.31, 0.34),
    ),
    "L2": LevelLightingPreset(
        ambient_sky=(0.11, 0.10, 0.14),
        ambient_ground=(0.04, 0.04, 0.05),
        dir_light_dir=(-0.35, 0.78, 0.50),
        dir_light_color=(0.16, 0.14, 0.18),
    ),
    "L3": LevelLightingPreset(
        ambient_sky=(0.14, 0.19, 0.24),
        ambient_ground=(0.06, 0.08, 0.09),
        dir_light_dir=(0.30, 0.85, -0.42),
        dir_light_color=(0.18, 0.22, 0.26),
    ),
    "F": LevelLightingPreset(
        ambient_sky=(0.12, 0.15, 0.25),
        ambient_ground=(0.05, 0.06, 0.09),
        dir_light_dir=(0.45, 0.80, -0.38),
        dir_light_color=(0.18, 0.21, 0.30),
    ),
}

_DEFAULT_LIGHTING_PRESET = _LEVEL_LIGHTING_PRESETS["L1"]


@dataclass(frozen=True)
class LevelFogPreset:
    """Atmospheric map-edge fog parameters calibrated to each level's skybox horizon."""

    color_srgb: tuple[float, float, float]
    start: float
    end: float
    max_opacity: float


_LEVEL_FOG_PRESETS: dict[str, LevelFogPreset] = {
    "L1": LevelFogPreset(color_srgb=(0.68, 0.70, 0.63), start=24.0, end=88.0, max_opacity=0.88),
    "L2": LevelFogPreset(color_srgb=(0.19, 0.22, 0.25), start=28.0, end=115.0, max_opacity=0.90),
    "L3": LevelFogPreset(color_srgb=(0.22, 0.27, 0.26), start=24.0, end=100.0, max_opacity=0.88),
    "F": LevelFogPreset(color_srgb=(0.15, 0.19, 0.29), start=26.0, end=105.0, max_opacity=0.88),
}

_DEFAULT_FOG_PRESET = LevelFogPreset(color_srgb=(0.18, 0.20, 0.24), start=30.0, end=110.0, max_opacity=0.80)


@dataclass(frozen=True)
class _DrawShadingState:
    uv_offset: tuple[float, float]
    object_state: int
    paint_color: tuple[float, float, float]
    apply_paint_tint: bool
    paint_emissive: float
    is_color_interactive: bool
    preserve_color: bool


@dataclass
class DebugOverlayFlags:
    """Controls which wireframe debug layers are visible when F1 is active."""

    enabled: bool = False
    show_colliders: bool = True
    show_triggers: bool = True
    show_markers: bool = True
    show_lights: bool = True
    show_selected_aabb: bool = True

    def cache_signature(self) -> tuple[bool, bool, bool, bool]:
        return (self.show_colliders, self.show_triggers, self.show_markers, self.show_lights)


@dataclass
class RenderStats:
    """Per-frame renderer telemetry for title bar and F12 diagnostic JSON."""

    draw_calls: int = 0
    triangles: int = 0
    visible_objects: int = 0
    transparent_draws: int = 0
    glow_draws: int = 0
    billboard_draws: int = 0
    debug_lines: int = 0
    active_lights: int = 0

    def as_dict(self) -> dict[str, int]:
        return {
            "draw_calls": self.draw_calls,
            "triangles": self.triangles,
            "visible_objects": self.visible_objects,
            "transparent_draws": self.transparent_draws,
            "glow_draws": self.glow_draws,
            "billboard_draws": self.billboard_draws,
            "debug_lines": self.debug_lines,
            "active_lights": self.active_lights,
        }


# ---------------------------------------------------------------------------
# Pure CPU Grisaille shader helpers (OpenGL-free, unit-testable)
# ---------------------------------------------------------------------------


def get_level_lighting_preset(level_id: str) -> LevelLightingPreset:
    """Return base ambient & directional fill preset for a level ID."""
    return _LEVEL_LIGHTING_PRESETS.get(level_id.upper(), _DEFAULT_LIGHTING_PRESET)


def get_level_fog_preset(level_id: str) -> LevelFogPreset:
    """Return map-edge atmospheric fog preset matching the level's skybox horizon."""
    return _LEVEL_FOG_PRESETS.get(level_id.upper(), _DEFAULT_FOG_PRESET)


def skybox_face_paths(level_id: str) -> list[Path] | None:
    """Return the 6 skybox PNG paths in OpenGL cubemap order (`+X,-X,+Y,-Y,+Z,-Z`) if present."""
    sky_dir = LEVEL_SKY_DIRS.get(level_id.upper())
    if sky_dir is None or not sky_dir.is_dir():
        return None
    paths = [sky_dir / f"sky_{face}.png" for face in SKYBOX_FACE_ORDER]
    if not all(p.is_file() for p in paths):
        return None
    return paths


def load_skybox_cubemap_cpu(level_id: str) -> tuple[int, bytes] | None:
    """Load all 6 skybox faces as concatenated top-down RGB bytes for `ctx.texture_cube()`.

    Faces in `levels/*/sky/sky_*.png` already match OpenGL's native top-down cubemap layout
    (verified with 0.0 edge diff across all 12 seams), so no flipping or rotation is applied.
    """
    paths = skybox_face_paths(level_id)
    if paths is None:
        return None

    chunks: list[bytes] = []
    face_size: int | None = None
    for path in paths:
        with Image.open(path) as img:
            rgb = img.convert("RGB")
            if face_size is None:
                face_size = min(rgb.width, rgb.height)
            if rgb.size != (face_size, face_size):
                rgb = rgb.resize((face_size, face_size), Image.Resampling.BILINEAR)
            chunks.append(rgb.tobytes())

    if face_size is None or face_size <= 0:
        return None
    return (face_size, b"".join(chunks))


def build_skybox_cube_vertices() -> np.ndarray:
    """Build 36 `(x, y, z)` float32 triangle vertices for a unit skybox cube `[-1, +1]^3`."""
    return np.array(
        [
            # -Z
            [-1.0, 1.0, -1.0], [-1.0, -1.0, -1.0], [1.0, -1.0, -1.0],
            [1.0, -1.0, -1.0], [1.0, 1.0, -1.0], [-1.0, 1.0, -1.0],
            # -X
            [-1.0, -1.0, 1.0], [-1.0, -1.0, -1.0], [-1.0, 1.0, -1.0],
            [-1.0, 1.0, -1.0], [-1.0, 1.0, 1.0], [-1.0, -1.0, 1.0],
            # +X
            [1.0, -1.0, -1.0], [1.0, -1.0, 1.0], [1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0], [1.0, 1.0, -1.0], [1.0, -1.0, -1.0],
            # +Z
            [-1.0, -1.0, 1.0], [-1.0, 1.0, 1.0], [1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0], [1.0, -1.0, 1.0], [-1.0, -1.0, 1.0],
            # +Y
            [-1.0, 1.0, -1.0], [1.0, 1.0, -1.0], [1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0], [-1.0, 1.0, 1.0], [-1.0, 1.0, -1.0],
            # -Y
            [-1.0, -1.0, -1.0], [-1.0, -1.0, 1.0], [1.0, -1.0, -1.0],
            [1.0, -1.0, -1.0], [-1.0, -1.0, 1.0], [1.0, -1.0, 1.0],
        ],
        dtype=np.float32,
    )


def build_billboard_quad_vertices() -> np.ndarray:
    """Build 6 `(qx, qy, u, v)` float32 vertices for a centered unit billboard quad `[-0.5, +0.5]^2`."""
    # Top-down UV layout matching Pillow RGBA bytes: top edge (qy=+0.5) has v=0.0.
    return np.array(
        [
            [-0.5, -0.5, 0.0, 1.0],
            [0.5, -0.5, 1.0, 1.0],
            [0.5, 0.5, 1.0, 0.0],
            [-0.5, -0.5, 0.0, 1.0],
            [0.5, 0.5, 1.0, 0.0],
            [-0.5, 0.5, 0.0, 0.0],
        ],
        dtype=np.float32,
    )


def load_rgba_image_cpu(path: Path) -> tuple[int, int, bytes]:
    """Decode an image file into top-down tightly packed RGBA8 bytes."""
    with Image.open(path) as img:
        rgba = img.convert("RGBA")
        return (rgba.width, rgba.height, rgba.tobytes())


_GLOW_BASE_SRGB: tuple[float, float, float] = (1.0, 0.96, 0.78)

_EXTRA_COLOR_LOOKUP: dict[str, Color] = {
    "yellow": Color.YELLOW,
    "red": Color.RED,
    "blue": Color.BLUE,
    "green": Color.GREEN,
    "orange": Color.ORANGE,
    "violet": Color.VIOLET,
}


def compute_glow_color_srgb(obj: WorldObject) -> tuple[float, float, float]:
    """Compute warm cream-gold aura color for `*_glow`, subtly tinted by the source's colour."""
    color = obj.painted_color
    if color is Color.NONE:
        raw = str(obj.extras.get("color", obj.extras.get("source", ""))).strip().lower()
        color = _EXTRA_COLOR_LOOKUP.get(raw, Color.NONE)

    if color is Color.NONE:
        return _GLOW_BASE_SRGB

    pr, pg, pb = PAINT_COLOR_SRGB[color]
    br, bg, bb = _GLOW_BASE_SRGB
    return (
        br * 0.72 + pr * 0.28,
        bg * 0.72 + pg * 0.28,
        bb * 0.72 + pb * 0.28,
    )


def compute_highlight_billboard_placement(
    obj: WorldObject,
    model: glm.mat4,
    local_aabb: AABB | None,
    camera_pos: glm.vec3,
) -> tuple[glm.vec3, float]:
    """Compute world-space center and diameter (m) for `UI/highlight_ring.png` over `obj`.

    Pulls the ring slightly toward `camera_pos` so the target object's own geometry does not
    slice the billboard in half, while foreground walls/obstacles still occlude it via depth test.
    """
    if local_aabb is not None:
        local_center = (local_aabb.min_pt + local_aabb.max_pt) * 0.5
        center = glm.vec3(model * glm.vec4(local_center, 1.0))
        local_ext = local_aabb.max_pt - local_aabb.min_pt
        scaled_ext = glm.vec3(
            abs(local_ext.x * obj.transform.scale.x),
            abs(local_ext.y * obj.transform.scale.y),
            abs(local_ext.z * obj.transform.scale.z),
        )
        obj_radius = float(glm.length(scaled_ext)) * 0.5
    elif obj.aabb is not None:
        center = (obj.aabb.min_pt + obj.aabb.max_pt) * 0.5
        obj_radius = float(glm.length(obj.aabb.max_pt - obj.aabb.min_pt)) * 0.5
    else:
        center = glm.vec3(model[3].x, model[3].y, model[3].z)
        obj_radius = 0.45

    size = max(0.55, min(2.40, obj_radius * 1.45))

    to_cam = camera_pos - center
    cam_dist = float(glm.length(to_cam))
    if cam_dist > 1e-4:
        pull = min(obj_radius * 0.55 + 0.12, cam_dist * 0.45)
        center = center + (to_cam / cam_dist) * pull

    return (center, size)


def color_to_linear_rgb(color: Color) -> tuple[float, float, float]:
    """Convert a game `Color` enum value to linear RGB for shader uniforms."""
    r, g, b = PAINT_COLOR_SRGB.get(color, PAINT_COLOR_SRGB[Color.NONE])
    return (r**2.2, g**2.2, b**2.2)


def object_state_to_int(state: ObjectState) -> int:
    """Map `ObjectState` to `u_object_state` (`0=SKETCH, 1=GREY, 2=PAINTED`)."""
    return _OBJECT_STATE_CODE.get(state, 1)


def get_paint_mode(obj: WorldObject) -> str | None:
    """Return normalized node `paint_mode` (`'tint'` or `'reveal'`) from `obj.extras`, or `None`."""
    raw = obj.extras.get("paint_mode")
    if not raw:
        return None
    mode = str(raw).strip().lower()
    return mode if mode in ("tint", "reveal") else None


def get_accepted_colors(obj: WorldObject) -> list[Color]:
    """Parse comma-separated `obj.extras['accepts']` into a list of `Color` values."""
    raw = obj.extras.get("accepts")
    if not raw:
        return []
    result: list[Color] = []
    for token in str(raw).split(","):
        color = _EXTRA_COLOR_LOOKUP.get(token.strip().lower())
        if color is not None and color not in result:
            result.append(color)
    return result


def is_color_interactive_object(obj: WorldObject) -> bool:
    """True when the node is marked `color_source` or `paintable` in glTF `extras`."""
    return bool(obj.extras.get("color_source") or obj.extras.get("paintable"))


def should_apply_paint_tint(obj: WorldObject) -> bool:
    """Return True when a painted node uses `paint_mode: 'tint'` (never inspects materials)."""
    return (
        obj.state is ObjectState.PAINTED
        and obj.painted_color is not Color.NONE
        and get_paint_mode(obj) == "tint"
    )


def compute_paint_emissive(obj: WorldObject, *, apply_tint: bool) -> float:
    """Return extra linear self-illumination for tinted nodes (e.g. windows glow, water stays unlit)."""
    if not apply_tint:
        return 0.0
    lower_obj = obj.name.lower()
    if "water" in lower_obj:
        return 0.0
    if any(tok in lower_obj for tok in _LUMINOUS_PAINT_NAME_TOKENS):
        return 0.55
    return 0.10


def should_preserve_grey_color(obj: WorldObject, mat: CPUMaterial) -> bool:
    """Return True for world clues/emissives that keep color even in `GREY` state."""
    if mat.is_reflection:
        return True
    return bool(not is_color_interactive_object(obj) and any(c > 0.0 for c in mat.effective_emissive))


def compute_uv_offset(extras: dict[str, Any], elapsed_time: float) -> tuple[float, float]:
    """Compute per-frame `(du, dv)` UV animation offset from glTF `extras`.

    Supports:
    - `uv_scroll`: e.g. `"x, 0.05 per second"` on `L1_water`, `(vx, vy)` tuple/list, or `{"x": ..., "y": ...}`.
    - `frames`: e.g. `4` on `L1_window_lady` (UVs already span `[0, 1/frames]`, so stepping adds `idx / frames`).
    """
    du = 0.0
    dv = 0.0

    scroll = extras.get("uv_scroll")
    if scroll is not None:
        vx, vy = 0.0, 0.0
        if isinstance(scroll, str):
            lower = scroll.strip().lower()
            nums = _FLOAT_RE.findall(lower)
            speed = float(nums[0]) if nums else 0.0
            if lower.startswith(("y", "v")):
                vy = speed
            else:
                vx = speed
        elif isinstance(scroll, (list, tuple)) and len(scroll) >= 2:
            vx, vy = float(scroll[0]), float(scroll[1])
        elif isinstance(scroll, dict):
            vx = float(scroll.get("x", scroll.get("u", 0.0)))
            vy = float(scroll.get("y", scroll.get("v", 0.0)))

        if vx != 0.0:
            du += (vx * elapsed_time) % 1.0
        if vy != 0.0:
            dv += (vy * elapsed_time) % 1.0

    raw_frames = extras.get("frames")
    if raw_frames is not None:
        try:
            n_frames = int(raw_frames)
        except (TypeError, ValueError):
            n_frames = 0
        if n_frames > 1:
            try:
                fps = float(extras.get("fps", 1.2))
            except (TypeError, ValueError):
                fps = 1.2
            frame_idx = int(max(0.0, elapsed_time) * max(fps, 0.0)) % n_frames
            du += frame_idx / float(n_frames)

    return (du, dv)


def pack_scene_lights(
    lights: dict[str, LightObject],
    camera_pos: glm.vec3,
    *,
    max_lights: int = MAX_LIGHTS,
) -> tuple[int, np.ndarray, np.ndarray]:
    """Pack enabled `LevelScene.lights` into uniform arrays for `grisaille.frag`.

    Returns `(active_count, pos_radius[max_lights, 4], color_intensity[max_lights, 4])`.
    Global/wide lights (`radius >= 50 m`) are prioritized first, then nearest lights to `camera_pos`.
    """
    pos_radius = np.zeros((max_lights, 4), dtype=np.float32)
    color_intensity = np.zeros((max_lights, 4), dtype=np.float32)

    enabled = [
        light
        for light in lights.values()
        if light.enabled and light.intensity > 0.0 and light.radius > 0.0
    ]
    if not enabled:
        return (0, pos_radius, color_intensity)

    if len(enabled) > max_lights:
        enabled.sort(
            key=lambda l: (
                0 if l.radius >= 50.0 else 1,
                float(glm.length2(l.position - camera_pos)),
                l.name,
            )
        )
        enabled = enabled[:max_lights]

    for idx, light in enumerate(enabled):
        pos_radius[idx, 0] = float(light.position.x)
        pos_radius[idx, 1] = float(light.position.y)
        pos_radius[idx, 2] = float(light.position.z)
        pos_radius[idx, 3] = float(light.radius)

        # Gentle gamma linearization gives richer warm gold / ember red / cold blue light pools.
        color_intensity[idx, 0] = max(0.0, float(light.color.x)) ** 1.8
        color_intensity[idx, 1] = max(0.0, float(light.color.y)) ** 1.8
        color_intensity[idx, 2] = max(0.0, float(light.color.z)) ** 1.8
        color_intensity[idx, 3] = float(light.intensity)

    return (len(enabled), pos_radius, color_intensity)


# ---------------------------------------------------------------------------
# Pure CPU wireframe vertex builders (pos.xyz, color.rgb) float32
# ---------------------------------------------------------------------------


def _empty_line_verts() -> np.ndarray:
    return np.zeros((0, 6), dtype=np.float32)


def build_aabb_wireframe_vertices(
    aabb: AABB,
    color: tuple[float, float, float],
) -> np.ndarray:
    """Build 24 line vertices `(x, y, z, r, g, b)` for the 12 edges of an `AABB`."""
    mn, mx = aabb.min_pt, aabb.max_pt
    corners = (
        (mn.x, mn.y, mn.z),
        (mx.x, mn.y, mn.z),
        (mn.x, mx.y, mn.z),
        (mx.x, mx.y, mn.z),
        (mn.x, mn.y, mx.z),
        (mx.x, mn.y, mx.z),
        (mn.x, mx.y, mx.z),
        (mx.x, mx.y, mx.z),
    )
    out = np.empty((24, 6), dtype=np.float32)
    r, g, b = color
    for idx, (i0, i1) in enumerate(_AABB_EDGE_INDICES):
        p0 = corners[i0]
        p1 = corners[i1]
        out[idx * 2] = (p0[0], p0[1], p0[2], r, g, b)
        out[idx * 2 + 1] = (p1[0], p1[1], p1[2], r, g, b)
    return out


def build_collider_wireframe_vertices(colliders: dict[str, CollisionMesh]) -> np.ndarray:
    """Build triangle-edge wireframe vertices for all `COL_*` meshes."""
    chunks: list[np.ndarray] = []
    for col in colliders.values():
        if col.triangles.size == 0:
            continue

        if col.is_darkness_blocker:
            rgb = (1.0, 0.20, 0.85) if col.enabled else (0.42, 0.16, 0.36)
        else:
            rgb = (0.15, 0.90, 0.95) if col.enabled else (0.36, 0.40, 0.44)

        tris = col.triangles  # (T, 3, 3)
        t_count = len(tris)
        edges = np.empty((t_count, 6, 3), dtype=np.float32)
        edges[:, 0, :] = tris[:, 0, :]
        edges[:, 1, :] = tris[:, 1, :]
        edges[:, 2, :] = tris[:, 1, :]
        edges[:, 3, :] = tris[:, 2, :]
        edges[:, 4, :] = tris[:, 2, :]
        edges[:, 5, :] = tris[:, 0, :]

        pos = edges.reshape(-1, 3)
        block = np.empty((len(pos), 6), dtype=np.float32)
        block[:, 0:3] = pos
        block[:, 3] = rgb[0]
        block[:, 4] = rgb[1]
        block[:, 5] = rgb[2]
        chunks.append(block)

    if not chunks:
        return _empty_line_verts()
    return np.ascontiguousarray(np.vstack(chunks), dtype=np.float32)


def build_triggers_wireframe_vertices(triggers: dict[str, TriggerZone]) -> np.ndarray:
    """Build amber AABB + floor-diagonal wireframes for all `TRIGGER_*` zones."""
    chunks: list[np.ndarray] = []
    for trig in triggers.values():
        rgb = (0.30, 1.0, 0.45) if trig.triggered else (1.0, 0.82, 0.18)
        chunks.append(build_aabb_wireframe_vertices(trig.aabb, rgb))

        mn, mx = trig.aabb.min_pt, trig.aabb.max_pt
        y_floor = mn.y + 0.03
        diag = np.array(
            [
                [mn.x, y_floor, mn.z, *rgb],
                [mx.x, y_floor, mx.z, *rgb],
                [mx.x, y_floor, mn.z, *rgb],
                [mn.x, y_floor, mx.z, *rgb],
            ],
            dtype=np.float32,
        )
        chunks.append(diag)

    if not chunks:
        return _empty_line_verts()
    return np.ascontiguousarray(np.vstack(chunks), dtype=np.float32)


def build_markers_wireframe_vertices(markers: dict[str, Transform]) -> np.ndarray:
    """Build colored 3D crosses, vertical beacons, and Lady patrol paths for scene markers."""
    verts: list[tuple[float, float, float, float, float, float]] = []
    patrol_points: list[tuple[int, glm.vec3]] = []

    def add_seg(p0: tuple[float, float, float], p1: tuple[float, float, float], rgb: tuple[float, float, float]) -> None:
        verts.append((p0[0], p0[1], p0[2], rgb[0], rgb[1], rgb[2]))
        verts.append((p1[0], p1[1], p1[2], rgb[0], rgb[1], rgb[2]))

    for name, tr in markers.items():
        p = tr.position
        if name == "SPAWN":
            rgb, arm, height = (0.20, 1.0, 0.35), 0.65, 2.2
        elif name.startswith("CHECKPOINT_"):
            rgb, arm, height = (0.30, 0.95, 0.72), 0.50, 1.7
        elif name.startswith("LADY_PATROL_"):
            rgb, arm, height = (1.0, 0.32, 0.22), 0.45, 1.6
            match = _PATROL_NUM_RE.match(name)
            if match:
                patrol_points.append((int(match.group(1)), p))
        elif name == "LADY_LURE":
            rgb, arm, height = (1.0, 0.62, 0.15), 0.50, 1.5
        else:
            rgb, arm, height = (0.72, 0.58, 1.0), 0.35, 0.8

        y_base = p.y + 0.04
        add_seg((p.x - arm, y_base, p.z), (p.x + arm, y_base, p.z), rgb)
        add_seg((p.x, y_base, p.z - arm), (p.x, y_base, p.z + arm), rgb)
        add_seg((p.x, p.y, p.z), (p.x, p.y + height, p.z), rgb)

    if len(patrol_points) >= 2:
        patrol_points.sort(key=lambda item: item[0])
        route_rgb = (1.0, 0.42, 0.28)
        for i in range(len(patrol_points)):
            a = patrol_points[i][1]
            b = patrol_points[(i + 1) % len(patrol_points)][1]
            add_seg((a.x, a.y + 0.35, a.z), (b.x, b.y + 0.35, b.z), route_rgb)

    if not verts:
        return _empty_line_verts()
    return np.array(verts, dtype=np.float32)


def build_lights_wireframe_vertices(lights: dict[str, LightObject]) -> np.ndarray:
    """Build wireframe octahedra for all `LIGHT_*` markers."""
    verts: list[tuple[float, float, float, float, float, float]] = []

    def add_seg(p0: tuple[float, float, float], p1: tuple[float, float, float], rgb: tuple[float, float, float]) -> None:
        verts.append((p0[0], p0[1], p0[2], rgb[0], rgb[1], rgb[2]))
        verts.append((p1[0], p1[1], p1[2], rgb[0], rgb[1], rgb[2]))

    for light in lights.values():
        p = light.position
        r = 0.42 if light.enabled else 0.28
        rgb = (
            (float(light.color.x), float(light.color.y), float(light.color.z))
            if light.enabled
            else (0.38, 0.40, 0.45)
        )
        top = (p.x, p.y + r, p.z)
        bot = (p.x, p.y - r, p.z)
        ring = (
            (p.x + r, p.y, p.z),
            (p.x, p.y, p.z + r),
            (p.x - r, p.y, p.z),
            (p.x, p.y, p.z - r),
        )
        for i in range(4):
            nxt = ring[(i + 1) % 4]
            add_seg(top, ring[i], rgb)
            add_seg(bot, ring[i], rgb)
            add_seg(ring[i], nxt, rgb)

    if not verts:
        return _empty_line_verts()
    return np.array(verts, dtype=np.float32)


def build_debug_overlay_vertices(scene: LevelScene, flags: DebugOverlayFlags) -> np.ndarray:
    """Combine active debug wireframe layers into one `(N, 6)` float32 array."""
    chunks: list[np.ndarray] = []
    if flags.show_colliders and scene.colliders:
        arr = build_collider_wireframe_vertices(scene.colliders)
        if len(arr) > 0:
            chunks.append(arr)
    if flags.show_triggers and scene.triggers:
        arr = build_triggers_wireframe_vertices(scene.triggers)
        if len(arr) > 0:
            chunks.append(arr)
    if flags.show_markers and scene.markers:
        arr = build_markers_wireframe_vertices(scene.markers)
        if len(arr) > 0:
            chunks.append(arr)
    if flags.show_lights and scene.lights:
        arr = build_lights_wireframe_vertices(scene.lights)
        if len(arr) > 0:
            chunks.append(arr)

    if not chunks:
        return _empty_line_verts()
    return np.ascontiguousarray(np.vstack(chunks), dtype=np.float32)


# ---------------------------------------------------------------------------
# GPU 3D Renderer
# ---------------------------------------------------------------------------


class Renderer3D:
    """Grisaille 3D renderer (multi-light Blinn-Phong, Normal Mapping, states) + F1 debug overlay."""

    def __init__(self, ctx: moderngl.Context, shaders_dir: Path = SHADERS_DIR) -> None:
        self._ctx = ctx
        self._shaders_dir = shaders_dir

        grisaille_vert = (shaders_dir / "grisaille.vert").read_text(encoding="utf-8")
        grisaille_frag = (shaders_dir / "grisaille.frag").read_text(encoding="utf-8")
        self._grisaille_prog = ctx.program(vertex_shader=grisaille_vert, fragment_shader=grisaille_frag)

        skybox_vert = (shaders_dir / "skybox.vert").read_text(encoding="utf-8")
        skybox_frag = (shaders_dir / "skybox.frag").read_text(encoding="utf-8")
        self._skybox_prog = ctx.program(vertex_shader=skybox_vert, fragment_shader=skybox_frag)

        glow_vert = (shaders_dir / "glow.vert").read_text(encoding="utf-8")
        glow_frag = (shaders_dir / "glow.frag").read_text(encoding="utf-8")
        self._glow_prog = ctx.program(vertex_shader=glow_vert, fragment_shader=glow_frag)

        billboard_vert = (shaders_dir / "billboard.vert").read_text(encoding="utf-8")
        billboard_frag = (shaders_dir / "billboard.frag").read_text(encoding="utf-8")
        self._billboard_prog = ctx.program(vertex_shader=billboard_vert, fragment_shader=billboard_frag)

        line_vert = (shaders_dir / "debug_line.vert").read_text(encoding="utf-8")
        line_frag = (shaders_dir / "debug_line.frag").read_text(encoding="utf-8")
        self._line_prog = ctx.program(vertex_shader=line_vert, fragment_shader=line_frag)

        # Fallback 1x1 textures so every sampler unit always holds a valid texture binding.
        self._white_tex = ctx.texture((1, 1), 4, bytes((255, 255, 255, 255)))
        self._flat_normal_tex = ctx.texture((1, 1), 4, bytes((128, 128, 255, 255)))

        # Skybox unit cube VBO/VAO + per-level cubemap texture cache.
        sky_verts = build_skybox_cube_vertices()
        self._skybox_vbo = ctx.buffer(sky_verts.tobytes())
        self._skybox_vao = ctx.vertex_array(self._skybox_prog, [(self._skybox_vbo, "3f", "in_position")])
        self._skybox_level_id: str | None = None
        self._skybox_tex: moderngl.TextureCube | None = None

        # Highlight ring billboard quad VBO/VAO + UI/highlight_ring.png texture.
        bb_verts = build_billboard_quad_vertices()
        self._billboard_vbo = ctx.buffer(bb_verts.tobytes())
        self._billboard_vao = ctx.vertex_array(
            self._billboard_prog,
            [(self._billboard_vbo, "2f 2f", "in_quad_pos", "in_uv")],
        )
        self._highlight_tex = self._load_highlight_texture()

        # Cached static debug wireframe GPU buffers (rebuilt only when level/flags/states change).
        self._debug_vbo: moderngl.Buffer | None = None
        self._debug_vao: moderngl.VertexArray | None = None
        self._debug_vert_count: int = 0
        self._debug_cache_key: tuple[object, ...] | None = None

        # Tiny reusable dynamic buffer for the selected object's AABB (24 vertices x 6 floats).
        self._sel_vbo = ctx.buffer(reserve=24 * 6 * 4)
        self._sel_vao = ctx.vertex_array(
            self._line_prog,
            [(self._sel_vbo, "3f 3f", "in_position", "in_color")],
        )

    def render(
        self,
        scene: LevelScene,
        resources: GPUResources,
        aspect_ratio: float,
        *,
        elapsed_time: float = 0.0,
        normal_mapping: bool = True,
        skybox_enabled: bool = True,
        fog_enabled: bool = True,
        debug_overlay: DebugOverlayFlags | None = None,
        selected_object_name: str | None = None,
    ) -> RenderStats:
        """Render the current `LevelScene` state and optional `F1` debug wireframe overlay."""
        import moderngl

        ctx = self._ctx
        stats = RenderStats()

        clear_rgba = _LEVEL_CLEAR_COLORS.get(scene.level_id, (0.11, 0.12, 0.15, 1.0))
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.BLEND)
        ctx.depth_mask = True
        ctx.cull_face = "back"
        ctx.front_face = "ccw"
        ctx.clear(*clear_rgba)

        cam = scene.camera
        look_dir = cam.target - cam.position
        target = cam.target if glm.length2(look_dir) > 1e-8 else (cam.position + glm.vec3(0.0, 0.0, -1.0))
        view = glm.lookAt(cam.position, target, glm.vec3(0.0, 1.0, 0.0))
        proj = glm.perspective(glm.radians(cam.fov_deg), max(aspect_ratio, 1e-4), cam.near, cam.far)

        preset = get_level_lighting_preset(scene.level_id)
        fog_preset = get_level_fog_preset(scene.level_id)
        num_lights, light_pos_radius, light_color_intensity = pack_scene_lights(scene.lights, cam.position)
        stats.active_lights = num_lights

        level_sat = max(0.0, min(1.0, float(scene.level_saturation)))
        dark_fog = max(0.0, min(1.0, float(scene.darkness_fog_density)))

        prog = self._grisaille_prog
        prog["u_view"].write(view.to_bytes())
        prog["u_proj"].write(proj.to_bytes())
        prog["u_camera_pos"].write(cam.position.to_bytes())
        prog["u_base_color_tex"].value = 0
        prog["u_emissive_tex"].value = 1
        prog["u_normal_tex"].value = 2
        prog["u_normal_mapping_enabled"].value = 1 if normal_mapping else 0
        prog["u_level_saturation"].value = level_sat

        prog["u_ambient_sky"].value = preset.ambient_sky
        prog["u_ambient_ground"].value = preset.ambient_ground
        prog["u_dir_light_dir"].value = preset.dir_light_dir
        prog["u_dir_light_color"].value = preset.dir_light_color
        prog["u_num_lights"].value = num_lights
        prog["u_light_pos_radius"].write(light_pos_radius.tobytes())
        prog["u_light_color_intensity"].write(light_color_intensity.tobytes())

        prog["u_fog_color"].value = fog_preset.color_srgb
        prog["u_fog_start"].value = fog_preset.start
        prog["u_fog_end"].value = fog_preset.end
        prog["u_fog_max_opacity"].value = fog_preset.max_opacity if fog_enabled else 0.0
        prog["u_darkness_fog_density"].value = dark_fog

        cull_enabled = False
        ctx.disable(moderngl.CULL_FACE)

        transparent_queue: list[tuple[float, glm.mat4, GPUPrimitive, GPUMaterial, _DrawShadingState]] = []

        def set_cull(double_sided: bool) -> None:
            nonlocal cull_enabled
            want_cull = not double_sided
            if want_cull != cull_enabled:
                if want_cull:
                    ctx.enable(moderngl.CULL_FACE)
                else:
                    ctx.disable(moderngl.CULL_FACE)
                cull_enabled = want_cull

        def draw_primitive(
            model: glm.mat4,
            prim: GPUPrimitive,
            mat: GPUMaterial,
            shading: _DrawShadingState,
        ) -> None:
            cpu_mat = mat.cpu
            set_cull(cpu_mat.double_sided)

            prog["u_model"].write(model.to_bytes())
            prog["u_uv_offset"].value = shading.uv_offset
            prog["u_base_color_factor"].value = cpu_mat.base_color_factor
            prog["u_emissive_color"].value = cpu_mat.effective_emissive
            prog["u_roughness"].value = cpu_mat.roughness_factor
            prog["u_alpha_cutoff"].value = cpu_mat.alpha_cutoff if cpu_mat.alpha_mode == "MASK" else -1.0
            prog["u_normal_scale"].value = cpu_mat.normal_scale

            prog["u_object_state"].value = shading.object_state
            prog["u_paint_color"].value = shading.paint_color
            prog["u_apply_paint_tint"].value = 1 if shading.apply_paint_tint else 0
            prog["u_paint_emissive"].value = shading.paint_emissive
            prog["u_is_color_interactive"].value = 1 if shading.is_color_interactive else 0
            prog["u_preserve_color"].value = 1 if shading.preserve_color else 0

            if mat.base_color_tex is not None:
                mat.base_color_tex.use(location=0)
                prog["u_has_base_color_tex"].value = 1
            else:
                self._white_tex.use(location=0)
                prog["u_has_base_color_tex"].value = 0

            if mat.emissive_tex is not None:
                mat.emissive_tex.use(location=1)
                prog["u_has_emissive_tex"].value = 1
            else:
                self._white_tex.use(location=1)
                prog["u_has_emissive_tex"].value = 0

            if mat.normal_tex is not None:
                mat.normal_tex.use(location=2)
                prog["u_has_normal_tex"].value = 1
            else:
                self._flat_normal_tex.use(location=2)
                prog["u_has_normal_tex"].value = 0

            vao = prim.get_vao(ctx, prog)
            vao.render(moderngl.TRIANGLES)
            stats.draw_calls += 1
            stats.triangles += prim.index_count // 3

        def submit_world_object(obj: WorldObject, mesh: GPUMesh, model: glm.mat4, center_world: glm.vec3) -> None:
            uv_offset = compute_uv_offset(obj.extras, elapsed_time)
            state_code = object_state_to_int(obj.state)
            paint_rgb = color_to_linear_rgb(obj.painted_color)
            color_interactive = is_color_interactive_object(obj)
            apply_tint = should_apply_paint_tint(obj)
            paint_emissive = compute_paint_emissive(obj, apply_tint=apply_tint)

            for prim in mesh.primitives:
                mat = resources.get_material(prim.material_index)
                shading = _DrawShadingState(
                    uv_offset=uv_offset,
                    object_state=state_code,
                    paint_color=paint_rgb,
                    apply_paint_tint=apply_tint,
                    paint_emissive=paint_emissive,
                    is_color_interactive=color_interactive,
                    preserve_color=should_preserve_grey_color(obj, mat.cpu),
                )
                if mat.cpu.alpha_mode == "BLEND":
                    dist_sq = float(glm.length2(center_world - cam.position))
                    transparent_queue.append((dist_sq, model, prim, mat, shading))
                else:
                    draw_primitive(model, prim, mat, shading)

        def submit_character_mesh(mesh: GPUMesh, model: glm.mat4, center_world: glm.vec3) -> None:
            # Characters (Lucienne, Lady, Ophelia with red poppies, L2_horse) keep their native colors.
            char_shading = _DrawShadingState(
                uv_offset=(0.0, 0.0),
                object_state=1,
                paint_color=(1.0, 1.0, 1.0),
                apply_paint_tint=False,
                paint_emissive=0.0,
                is_color_interactive=False,
                preserve_color=True,
            )
            for prim in mesh.primitives:
                mat = resources.get_material(prim.material_index)
                if mat.cpu.alpha_mode == "BLEND":
                    dist_sq = float(glm.length2(center_world - cam.position))
                    transparent_queue.append((dist_sq, model, prim, mat, char_shading))
                else:
                    draw_primitive(model, prim, mat, char_shading)

        # --- Pass 1: Opaque & MASK WorldObjects ---
        for obj in scene.objects.values():
            if not obj.visible:
                continue
            gpu_mesh = self._resolve_object_mesh(obj, resources)
            if gpu_mesh is None or not gpu_mesh.primitives:
                continue
            model = self._resolve_object_model_matrix(obj, scene, resources)
            center = (
                (obj.aabb.min_pt + obj.aabb.max_pt) * 0.5
                if obj.aabb is not None
                else glm.vec3(model[3].x, model[3].y, model[3].z)
            )
            stats.visible_objects += 1
            submit_world_object(obj, gpu_mesh, model, center)

        # --- Pass 1b: Embedded characters (bind-pose render until Phase 4 skinning) ---
        for char in scene.characters.values():
            if not char.visible:
                continue
            char_ref = resources.character_meshes.get(char.name)
            if char_ref is None:
                continue
            gpu_mesh = resources.meshes[char_ref.mesh_index]
            if not gpu_mesh.primitives:
                continue
            model = char.transform.matrix() * glm.inverse(char_ref.initial_world_matrix)
            stats.visible_objects += 1
            submit_character_mesh(gpu_mesh, model, char.transform.position)

        # --- Pass 1c: Cubemap skybox (GL_LEQUAL at depth=1.0, after opaque & before BLEND) ---
        if skybox_enabled and self._render_skybox(scene.level_id, view, proj, level_sat, dark_fog):
            stats.draw_calls += 1
            stats.triangles += 12
            cull_enabled = False

        # --- Pass 2: Transparent (BLEND) primitives sorted back-to-front ---
        if transparent_queue:
            transparent_queue.sort(key=lambda item: item[0], reverse=True)
            ctx.enable(moderngl.BLEND)
            ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
            ctx.depth_mask = False
            for _dist_sq, model, prim, mat, shading in transparent_queue:
                draw_primitive(model, prim, mat, shading)
                stats.transparent_draws += 1
            ctx.depth_mask = True
            ctx.disable(moderngl.BLEND)

        # --- Pass 2b: Inverted-hull *_glow outlines around active colour sources ---
        glow_calls, glow_tris = self._render_glow_pass(
            scene,
            resources,
            view,
            proj,
            elapsed_time,
            fog_preset,
            fog_enabled=fog_enabled,
            dark_fog=dark_fog,
        )
        stats.glow_draws = glow_calls
        stats.draw_calls += glow_calls
        stats.triangles += glow_tris

        # --- Pass 2c: Camera-facing UI/highlight_ring.png billboards for targeted objects ---
        bb_calls = self._render_highlight_billboards(
            scene,
            resources,
            view,
            proj,
            elapsed_time,
            dark_fog,
        )
        stats.billboard_draws = bb_calls
        stats.draw_calls += bb_calls
        stats.triangles += bb_calls * 2

        # --- Pass 3: Debug wireframe overlay (F1) ---
        if debug_overlay is not None and debug_overlay.enabled:
            stats.debug_lines = self._render_debug_overlay(
                scene,
                view,
                proj,
                debug_overlay,
                selected_object_name,
            )

        return stats

    def invalidate_debug_cache(self) -> None:
        """Force the cached debug wireframe VBO to rebuild on the next F1 frame."""
        self._debug_cache_key = None

    def release(self) -> None:
        self._release_debug_buffers()
        self._release_skybox_texture()
        self._highlight_tex.release()
        self._billboard_vao.release()
        self._billboard_vbo.release()
        self._skybox_vao.release()
        self._skybox_vbo.release()
        self._sel_vao.release()
        self._sel_vbo.release()
        self._flat_normal_tex.release()
        self._white_tex.release()
        self._line_prog.release()
        self._billboard_prog.release()
        self._glow_prog.release()
        self._skybox_prog.release()
        self._grisaille_prog.release()

    # --- Internal helpers ---

    def _load_highlight_texture(self) -> moderngl.Texture:
        import moderngl

        if HIGHLIGHT_RING_PATH.is_file():
            w, h, rgba = load_rgba_image_cpu(HIGHLIGHT_RING_PATH)
            tex = self._ctx.texture((w, h), 4, rgba)
            tex.build_mipmaps()
            tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        else:
            tex = self._ctx.texture((1, 1), 4, bytes((255, 240, 180, 255)))
            tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        tex.repeat_x = False
        tex.repeat_y = False
        return tex

    def _render_glow_pass(
        self,
        scene: LevelScene,
        resources: GPUResources,
        view: glm.mat4,
        proj: glm.mat4,
        elapsed_time: float,
        fog_preset: LevelFogPreset,
        *,
        fog_enabled: bool,
        dark_fog: float,
    ) -> tuple[int, int]:
        import moderngl

        glow_targets = [obj for obj in scene.objects.values() if obj.visible and obj.glow_visible]
        if not glow_targets:
            return (0, 0)

        ctx = self._ctx
        prog = self._glow_prog
        ctx.enable(moderngl.DEPTH_TEST | moderngl.CULL_FACE | moderngl.BLEND)
        ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
        ctx.depth_mask = False
        ctx.front_face = "ccw"

        prog["u_view"].write(view.to_bytes())
        prog["u_proj"].write(proj.to_bytes())
        prog["u_camera_pos"].write(scene.camera.position.to_bytes())
        prog["u_time"].value = float(elapsed_time)
        prog["u_fog_start"].value = fog_preset.start
        prog["u_fog_end"].value = fog_preset.end
        prog["u_fog_max_opacity"].value = fog_preset.max_opacity if fog_enabled else 0.0
        prog["u_darkness_fog_density"].value = dark_fog

        draw_calls = 0
        triangles = 0
        current_cull = ""

        for obj in glow_targets:
            owner_model = self._resolve_object_model_matrix(obj, scene, resources)
            glow_ref = resources.glow_meshes.get(obj.name)

            if glow_ref is not None:
                # Authored *_glow shells in Blender already have flipped inward winding & expansion,
                # so back-face culling hides the front shell and reveals only the outer rim.
                gpu_mesh: GPUMesh | None = resources.meshes[glow_ref.mesh_index]
                glow_model = owner_model * glow_ref.local_transform.matrix()
                want_cull = "back"
                extrude = 0.0
            else:
                # Fallback for thin colour sources without an authored *_glow shell:
                # extrude outward along vertex normals and apply front-face culling.
                gpu_mesh = self._resolve_object_mesh(obj, resources)
                glow_model = owner_model
                want_cull = "front"
                extrude = 0.025

            if gpu_mesh is None or not gpu_mesh.primitives:
                continue

            if want_cull != current_cull:
                ctx.cull_face = want_cull
                current_cull = want_cull

            pos = obj.transform.position
            phase = float((pos.x * 0.73 + pos.z * 1.19) % (2.0 * math.pi))
            prog["u_model"].write(glow_model.to_bytes())
            prog["u_extrude"].value = extrude
            prog["u_glow_color"].value = compute_glow_color_srgb(obj)
            prog["u_pulse_phase"].value = phase

            for prim in gpu_mesh.primitives:
                vao = prim.get_vao(ctx, prog)
                vao.render(moderngl.TRIANGLES)
                draw_calls += 1
                triangles += prim.index_count // 3

        ctx.cull_face = "back"
        ctx.depth_mask = True
        ctx.disable(moderngl.BLEND)
        return (draw_calls, triangles)

    def _render_highlight_billboards(
        self,
        scene: LevelScene,
        resources: GPUResources,
        view: glm.mat4,
        proj: glm.mat4,
        elapsed_time: float,
        dark_fog: float,
    ) -> int:
        import moderngl

        cam_pos = scene.camera.position
        entries: list[tuple[float, glm.vec3, float]] = []
        for obj in scene.objects.values():
            if not (obj.visible and obj.highlighted):
                continue
            model = self._resolve_object_model_matrix(obj, scene, resources)
            gpu_mesh = self._resolve_object_mesh(obj, resources)
            local_aabb = gpu_mesh.local_aabb if gpu_mesh is not None else None
            center, base_size = compute_highlight_billboard_placement(obj, model, local_aabb, cam_pos)
            dist_sq = float(glm.length2(center - cam_pos))
            entries.append((dist_sq, center, base_size))

        if not entries:
            return 0

        entries.sort(key=lambda item: item[0], reverse=True)

        ctx = self._ctx
        prog = self._billboard_prog
        ctx.enable(moderngl.DEPTH_TEST | moderngl.BLEND)
        ctx.disable(moderngl.CULL_FACE)
        ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
        ctx.depth_mask = False

        self._highlight_tex.use(location=0)
        prog["u_billboard_tex"].value = 0
        prog["u_view"].write(view.to_bytes())
        prog["u_proj"].write(proj.to_bytes())
        prog["u_camera_pos"].write(cam_pos.to_bytes())
        prog["u_darkness_fog_density"].value = dark_fog

        pulse_wave = math.sin(elapsed_time * 3.2)
        size_scale = 1.0 + 0.07 * pulse_wave
        alpha_pulse = 0.85 + 0.15 * pulse_wave
        rotation = float(elapsed_time * 0.45)

        prog["u_tint"].value = (1.0, 0.98, 0.90, alpha_pulse)
        prog["u_rotation"].value = rotation

        for _dist_sq, center, base_size in entries:
            prog["u_billboard_center"].write(center.to_bytes())
            prog["u_size"].value = float(base_size * size_scale)
            self._billboard_vao.render(moderngl.TRIANGLES)

        ctx.depth_mask = True
        ctx.disable(moderngl.BLEND)
        return len(entries)

    def _release_skybox_texture(self) -> None:
        if self._skybox_tex is not None:
            self._skybox_tex.release()
            self._skybox_tex = None
        self._skybox_level_id = None

    def _ensure_skybox_texture(self, level_id: str) -> moderngl.TextureCube | None:
        normalized = level_id.upper()
        if normalized == self._skybox_level_id:
            return self._skybox_tex

        import moderngl

        self._release_skybox_texture()
        self._skybox_level_id = normalized
        loaded = load_skybox_cubemap_cpu(normalized)
        if loaded is None:
            return None

        face_size, raw_rgb = loaded
        cube = self._ctx.texture_cube((face_size, face_size), 3, raw_rgb)
        cube.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self._skybox_tex = cube
        return cube

    def _render_skybox(
        self,
        level_id: str,
        view: glm.mat4,
        proj: glm.mat4,
        level_sat: float,
        dark_fog: float,
    ) -> bool:
        import moderngl

        cube = self._ensure_skybox_texture(level_id)
        if cube is None:
            return False

        ctx = self._ctx
        ctx.depth_func = "<="
        ctx.depth_mask = False
        ctx.disable(moderngl.CULL_FACE)
        ctx.disable(moderngl.BLEND)

        cube.use(location=0)
        self._skybox_prog["u_skybox"].value = 0
        self._skybox_prog["u_view"].write(view.to_bytes())
        self._skybox_prog["u_proj"].write(proj.to_bytes())
        self._skybox_prog["u_level_saturation"].value = level_sat
        self._skybox_prog["u_darkness_fog_density"].value = dark_fog
        self._skybox_vao.render(moderngl.TRIANGLES)

        ctx.depth_func = "<"
        ctx.depth_mask = True
        return True

    @staticmethod
    def _resolve_object_mesh(obj: WorldObject, resources: GPUResources) -> GPUMesh | None:
        if obj.active_variant is not None:
            var_ref = resources.variants.get(obj.active_variant)
            if var_ref is not None:
                return resources.meshes[var_ref.mesh_index]
        mesh_idx = resources.object_meshes.get(obj.name)
        if mesh_idx is None:
            return None
        return resources.meshes[mesh_idx]

    @staticmethod
    def _resolve_object_model_matrix(
        obj: WorldObject,
        scene: LevelScene,
        resources: GPUResources,
    ) -> glm.mat4:
        model = obj.transform.matrix()
        link = resources.object_parents.get(obj.name)
        if link is not None:
            parent_obj = scene.objects.get(link.parent_name)
            if parent_obj is not None:
                parent_delta = parent_obj.transform.matrix() * glm.inverse(link.initial_parent_matrix)
                return parent_delta * model
        return model

    def _compute_debug_cache_key(
        self,
        scene: LevelScene,
        flags: DebugOverlayFlags,
    ) -> tuple[object, ...]:
        col_mask = tuple((name, col.enabled) for name, col in scene.colliders.items())
        trig_mask = tuple((name, trig.triggered) for name, trig in scene.triggers.items())
        light_mask = tuple((name, light.enabled) for name, light in scene.lights.items())
        return (id(scene), scene.level_id, flags.cache_signature(), col_mask, trig_mask, light_mask)

    def _ensure_debug_buffers(self, scene: LevelScene, flags: DebugOverlayFlags) -> None:
        key = self._compute_debug_cache_key(scene, flags)
        if key == self._debug_cache_key:
            return

        self._release_debug_buffers()
        verts = build_debug_overlay_vertices(scene, flags)
        self._debug_vert_count = len(verts)
        if self._debug_vert_count > 0:
            self._debug_vbo = self._ctx.buffer(verts.tobytes())
            self._debug_vao = self._ctx.vertex_array(
                self._line_prog,
                [(self._debug_vbo, "3f 3f", "in_position", "in_color")],
            )
        self._debug_cache_key = key

    def _render_debug_overlay(
        self,
        scene: LevelScene,
        view: glm.mat4,
        proj: glm.mat4,
        flags: DebugOverlayFlags,
        selected_object_name: str | None,
    ) -> int:
        import moderngl

        self._ensure_debug_buffers(scene, flags)
        line_count = 0

        identity = glm.mat4(1.0)
        self._line_prog["u_model"].write(identity.to_bytes())
        self._line_prog["u_view"].write(view.to_bytes())
        self._line_prog["u_proj"].write(proj.to_bytes())

        if self._debug_vao is not None and self._debug_vert_count > 0:
            self._ctx.enable(moderngl.DEPTH_TEST)
            self._debug_vao.render(moderngl.LINES)
            line_count += self._debug_vert_count // 2

        if flags.show_selected_aabb and selected_object_name:
            sel_obj = scene.objects.get(selected_object_name)
            if sel_obj is not None and sel_obj.aabb is not None:
                box_verts = build_aabb_wireframe_vertices(sel_obj.aabb, (1.0, 0.96, 0.35))
                self._sel_vbo.write(box_verts.tobytes())
                self._ctx.disable(moderngl.DEPTH_TEST)
                self._sel_vao.render(moderngl.LINES)
                self._ctx.enable(moderngl.DEPTH_TEST)
                line_count += 12

        return line_count

    def _release_debug_buffers(self) -> None:
        if self._debug_vao is not None:
            self._debug_vao.release()
            self._debug_vao = None
        if self._debug_vbo is not None:
            self._debug_vbo.release()
            self._debug_vbo = None
        self._debug_vert_count = 0
        self._debug_cache_key = None
