"""3D scene renderer (Grisaille states, highlight billboard, and F1 debug overlay)."""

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
from src.core.types import AABB, CollisionMesh, Color, ObjectState
from src.render.animator import CharacterRigGPU
from src.render.glb_loader import CPUMaterial, GPUMaterial, GPUMesh, GPUPrimitive, GPUResources

if TYPE_CHECKING:
    import moderngl

REPO_ROOT = Path(__file__).resolve().parents[2]
SHADERS_DIR = REPO_ROOT / "shaders"
HIGHLIGHT_RING_PATH = REPO_ROOT / "UI" / "highlight_ring.png"

# Background clear colors per level.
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

_EXTRA_COLOR_LOOKUP: dict[str, Color] = {
    "yellow": Color.YELLOW,
    "red": Color.RED,
    "blue": Color.BLUE,
    "green": Color.GREEN,
    "orange": Color.ORANGE,
    "violet": Color.VIOLET,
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
    skinned_draws: int = 0
    transparent_draws: int = 0
    billboard_draws: int = 0
    debug_lines: int = 0

    def as_dict(self) -> dict[str, int]:
        return {
            "draw_calls": self.draw_calls,
            "triangles": self.triangles,
            "visible_objects": self.visible_objects,
            "skinned_draws": self.skinned_draws,
            "transparent_draws": self.transparent_draws,
            "billboard_draws": self.billboard_draws,
            "debug_lines": self.debug_lines,
        }


# ---------------------------------------------------------------------------
# Pure CPU Grisaille & billboard helpers (OpenGL-free, unit-testable)
# ---------------------------------------------------------------------------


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


def build_markers_wireframe_vertices(markers: dict[str, Any]) -> np.ndarray:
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
    """Grisaille foundation 3D renderer (states, saturation, UV anim, highlight ring, F1 debug)."""

    def __init__(self, ctx: moderngl.Context, shaders_dir: Path = SHADERS_DIR) -> None:
        self._ctx = ctx
        self._shaders_dir = shaders_dir

        grisaille_vert = (shaders_dir / "grisaille.vert").read_text(encoding="utf-8")
        grisaille_frag = (shaders_dir / "grisaille.frag").read_text(encoding="utf-8")
        self._grisaille_prog = ctx.program(vertex_shader=grisaille_vert, fragment_shader=grisaille_frag)

        skinned_vert = (shaders_dir / "skinned.vert").read_text(encoding="utf-8")
        self._skinned_prog = ctx.program(vertex_shader=skinned_vert, fragment_shader=grisaille_frag)

        billboard_vert = (shaders_dir / "billboard.vert").read_text(encoding="utf-8")
        billboard_frag = (shaders_dir / "billboard.frag").read_text(encoding="utf-8")
        self._billboard_prog = ctx.program(vertex_shader=billboard_vert, fragment_shader=billboard_frag)

        line_vert = (shaders_dir / "debug_line.vert").read_text(encoding="utf-8")
        line_frag = (shaders_dir / "debug_line.frag").read_text(encoding="utf-8")
        self._line_prog = ctx.program(vertex_shader=line_vert, fragment_shader=line_frag)

        # Fallback 1x1 white texture so every sampler unit always holds a valid texture binding.
        self._white_tex = ctx.texture((1, 1), 4, bytes((255, 255, 255, 255)))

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
        character_rigs: dict[str, CharacterRigGPU] | None = None,
        debug_overlay: DebugOverlayFlags | None = None,
        selected_object_name: str | None = None,
    ) -> RenderStats:
        """Render the current `LevelScene` state, skinned characters, highlight rings, and optional `F1` debug."""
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

        level_sat = max(0.0, min(1.0, float(scene.level_saturation)))

        def bind_frame_uniforms(target_prog: moderngl.Program) -> None:
            target_prog["u_view"].write(view.to_bytes())
            target_prog["u_proj"].write(proj.to_bytes())
            target_prog["u_camera_pos"].write(cam.position.to_bytes())
            target_prog["u_base_color_tex"].value = 0
            target_prog["u_emissive_tex"].value = 1
            target_prog["u_level_saturation"].value = level_sat

        prog = self._grisaille_prog
        bind_frame_uniforms(prog)
        skinned_uniforms_bound = False

        def ensure_skinned_frame_uniforms() -> None:
            nonlocal skinned_uniforms_bound
            if not skinned_uniforms_bound:
                bind_frame_uniforms(self._skinned_prog)
                skinned_uniforms_bound = True

        cull_enabled = False
        ctx.disable(moderngl.CULL_FACE)

        transparent_queue: list[
            tuple[float, moderngl.Program, glm.mat4, GPUPrimitive, GPUMaterial, _DrawShadingState, bytes | None]
        ] = []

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
            target_prog: moderngl.Program,
            model: glm.mat4,
            prim: GPUPrimitive,
            mat: GPUMaterial,
            shading: _DrawShadingState,
            *,
            bone_bytes: bytes | None = None,
        ) -> None:
            cpu_mat = mat.cpu
            set_cull(cpu_mat.double_sided)

            if bone_bytes is not None:
                target_prog["u_bones"].write(bone_bytes)

            target_prog["u_model"].write(model.to_bytes())
            target_prog["u_uv_offset"].value = shading.uv_offset
            target_prog["u_base_color_factor"].value = cpu_mat.base_color_factor
            target_prog["u_emissive_color"].value = cpu_mat.effective_emissive
            target_prog["u_alpha_cutoff"].value = cpu_mat.alpha_cutoff if cpu_mat.alpha_mode == "MASK" else -1.0

            target_prog["u_object_state"].value = shading.object_state
            target_prog["u_paint_color"].value = shading.paint_color
            target_prog["u_apply_paint_tint"].value = 1 if shading.apply_paint_tint else 0
            target_prog["u_paint_emissive"].value = shading.paint_emissive
            target_prog["u_is_color_interactive"].value = 1 if shading.is_color_interactive else 0
            target_prog["u_preserve_color"].value = 1 if shading.preserve_color else 0

            if mat.base_color_tex is not None:
                mat.base_color_tex.use(location=0)
                target_prog["u_has_base_color_tex"].value = 1
            else:
                self._white_tex.use(location=0)
                target_prog["u_has_base_color_tex"].value = 0

            if mat.emissive_tex is not None:
                mat.emissive_tex.use(location=1)
                target_prog["u_has_emissive_tex"].value = 1
            else:
                self._white_tex.use(location=1)
                target_prog["u_has_emissive_tex"].value = 0

            vao = prim.get_vao(ctx, target_prog)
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
                    transparent_queue.append((dist_sq, prog, model, prim, mat, shading, None))
                else:
                    draw_primitive(prog, model, prim, mat, shading)

        char_shading = _DrawShadingState(
            uv_offset=(0.0, 0.0),
            object_state=1,
            paint_color=(1.0, 1.0, 1.0),
            apply_paint_tint=False,
            paint_emissive=0.0,
            is_color_interactive=False,
            preserve_color=True,
        )

        def submit_character_mesh(mesh: GPUMesh, model: glm.mat4, center_world: glm.vec3) -> None:
            # Characters (Lucienne, Lady, Ophelia with red poppies, L2_horse) keep their native colors.
            for prim in mesh.primitives:
                mat = resources.get_material(prim.material_index)
                if mat.cpu.alpha_mode == "BLEND":
                    dist_sq = float(glm.length2(center_world - cam.position))
                    transparent_queue.append((dist_sq, prog, model, prim, mat, char_shading, None))
                else:
                    draw_primitive(prog, model, prim, mat, char_shading)

        def submit_skinned_character(
            rig: CharacterRigGPU,
            model: glm.mat4,
            center_world: glm.vec3,
            bone_bytes: bytes,
        ) -> None:
            ensure_skinned_frame_uniforms()
            for prim in rig.mesh.primitives:
                mat = rig.get_material(prim.material_index)
                if mat.cpu.alpha_mode == "BLEND":
                    dist_sq = float(glm.length2(center_world - cam.position))
                    transparent_queue.append(
                        (dist_sq, self._skinned_prog, model, prim, mat, char_shading, bone_bytes)
                    )
                else:
                    draw_primitive(self._skinned_prog, model, prim, mat, char_shading, bone_bytes=bone_bytes)
                    stats.skinned_draws += 1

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

        # --- Pass 1b: Skinned character rigs (Phase 4a: Lucienne) + embedded bind-pose characters ---
        for char in scene.characters.values():
            if not char.visible:
                continue
            rig = character_rigs.get(char.name) if character_rigs is not None else None
            if rig is not None and rig.mesh.primitives:
                bone_bytes = rig.skeleton.evaluate_bone_bytes(
                    char.animation,
                    char.animation_time,
                    loop=char.animation_loop,
                )
                model = char.transform.matrix() * glm.inverse(rig.skeleton.initial_root_matrix)
                stats.visible_objects += 1
                submit_skinned_character(rig, model, char.transform.position, bone_bytes)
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

        # --- Pass 2: Transparent (BLEND) primitives sorted back-to-front ---
        if transparent_queue:
            transparent_queue.sort(key=lambda item: item[0], reverse=True)
            ctx.enable(moderngl.BLEND)
            ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
            ctx.depth_mask = False
            for _dist_sq, target_prog, model, prim, mat, shading, bone_bytes in transparent_queue:
                draw_primitive(target_prog, model, prim, mat, shading, bone_bytes=bone_bytes)
                stats.transparent_draws += 1
                if bone_bytes is not None:
                    stats.skinned_draws += 1
            ctx.depth_mask = True
            ctx.disable(moderngl.BLEND)

        # --- Pass 2b: Camera-facing UI/highlight_ring.png billboards for targeted objects ---
        bb_calls = self._render_highlight_billboards(scene, resources, view, proj, elapsed_time)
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
        self._highlight_tex.release()
        self._billboard_vao.release()
        self._billboard_vbo.release()
        self._sel_vao.release()
        self._sel_vbo.release()
        self._white_tex.release()
        self._line_prog.release()
        self._billboard_prog.release()
        self._skinned_prog.release()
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

    def _render_highlight_billboards(
        self,
        scene: LevelScene,
        resources: GPUResources,
        view: glm.mat4,
        proj: glm.mat4,
        elapsed_time: float,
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
