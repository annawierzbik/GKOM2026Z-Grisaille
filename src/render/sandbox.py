"""Track A standalone sandbox: Free-Cam, L1-F .glb viewer, F1 debug overlay, F12 capture.

Run with:
    python -m src.render.sandbox
    python -m src.render.sandbox --level L2
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from pyglm import glm

from src.core.input_state import InputState
from src.core.scene import CameraState, CharacterState, LevelScene, WorldObject
from src.core.types import Color, ObjectState, Transform
from src.core.ui_interface import VIRTUAL_HEIGHT, VIRTUAL_WIDTH, UI2DRenderer
from src.render.animator import CHARACTER_GLB_PATHS, CharacterRigGPU, load_character_glb
from src.render.glb_loader import LEVEL_GLB_PATHS, GPUResources, load_level_glb
from src.render.renderer3d import DebugOverlayFlags, Renderer3D, RenderStats
from src.render.ui_renderer import UI_DIR, UIRenderer, UIRenderStats
from src.render.window import Window

if TYPE_CHECKING:
    import moderngl

# Standard GLFW integer key / mouse-button codes (kept here so CPU tests need no GLFW import).
KEY_SPACE = 32
KEY_MINUS = 45
KEY_0 = 48
KEY_1 = 49
KEY_2 = 50
KEY_3 = 51
KEY_4 = 52
KEY_EQUAL = 61
KEY_A = 65
KEY_C = 67
KEY_D = 68
KEY_E = 69
KEY_F = 70
KEY_H = 72
KEY_M = 77
KEY_Q = 81
KEY_R = 82
KEY_S = 83
KEY_W = 87
KEY_X = 88
KEY_LEFT_BRACKET = 91
KEY_RIGHT_BRACKET = 93
KEY_ESCAPE = 256
KEY_TAB = 258
KEY_F1 = 290
KEY_F2 = 291
KEY_F11 = 300
KEY_F12 = 301
KEY_LEFT_SHIFT = 340
KEY_RIGHT_SHIFT = 344
MOUSE_BUTTON_LEFT = 0
MOUSE_BUTTON_RIGHT = 1

_STATE_CYCLE: tuple[ObjectState, ...] = (
    ObjectState.SKETCH,
    ObjectState.GREY,
    ObjectState.PAINTED,
)

_COLOR_CYCLE: tuple[Color, ...] = (
    Color.NONE,
    Color.YELLOW,
    Color.RED,
    Color.BLUE,
    Color.GREEN,
    Color.ORANGE,
    Color.VIOLET,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SHADERS_DIR = REPO_ROOT / "shaders"
DEFAULT_CAPTURE_DIR = REPO_ROOT / "debug_captures"

# Palette reference RGB values (linear-ish sRGB) for the 6 game colours + neutral grey.
PALETTE_RGB: dict[Color, tuple[float, float, float]] = {
    Color.NONE: (0.58, 0.58, 0.60),
    Color.YELLOW: (0.95, 0.80, 0.22),
    Color.RED: (0.84, 0.24, 0.22),
    Color.BLUE: (0.24, 0.48, 0.88),
    Color.GREEN: (0.28, 0.72, 0.38),
    Color.ORANGE: (0.93, 0.50, 0.18),
    Color.VIOLET: (0.58, 0.34, 0.78),
}

# Calibration-mode flat-shaded shader (kept for the optional `0` calibration scene).
_CALIBRATION_MESH_VERT = """
#version 330 core

layout(location = 0) in vec3 in_position;
layout(location = 1) in vec3 in_normal;

uniform mat4 u_model;
uniform mat4 u_view;
uniform mat4 u_proj;

out vec3 v_world_pos;
out vec3 v_normal;

void main() {
    vec4 world_pos = u_model * vec4(in_position, 1.0);
    v_world_pos = world_pos.xyz;
    v_normal = normalize(mat3(transpose(inverse(u_model))) * in_normal);
    gl_Position = u_proj * u_view * world_pos;
}
"""

_CALIBRATION_MESH_FRAG = """
#version 330 core

in vec3 v_world_pos;
in vec3 v_normal;

uniform vec3 u_color;
uniform vec3 u_camera_pos;

out vec4 out_color;

void main() {
    vec3 n = normalize(v_normal);
    vec3 light_dir = normalize(vec3(0.55, 0.85, 0.45));
    vec3 view_dir = normalize(u_camera_pos - v_world_pos);
    vec3 half_vec = normalize(light_dir + view_dir);

    float diff = max(dot(n, light_dir), 0.0);
    float spec = pow(max(dot(n, half_vec), 0.0), 32.0) * 0.22;
    float hemi = 0.22 + 0.12 * (n.y * 0.5 + 0.5);

    vec3 rgb = u_color * (hemi + diff * 0.78) + vec3(spec);
    out_color = vec4(rgb, 1.0);
}
"""


@dataclass
class FreeCamera:
    """Right-handed Y-up Free-Cam that writes into ``CameraState``."""

    position: glm.vec3
    yaw_deg: float = -90.0  # -90 deg looks along -Z
    pitch_deg: float = -20.0
    move_speed: float = 8.0
    fast_multiplier: float = 3.0
    sensitivity: float = 0.14
    fov_deg: float = 60.0
    near: float = 0.1
    far: float = 350.0

    @classmethod
    def default(cls) -> FreeCamera:
        return cls(position=glm.vec3(0.0, 4.2, 10.5), yaw_deg=-90.0, pitch_deg=-20.0)

    def set_pose(self, position: glm.vec3, yaw_deg: float, pitch_deg: float) -> None:
        self.position = glm.vec3(position)
        self.yaw_deg = yaw_deg
        self.pitch_deg = max(-89.0, min(89.0, pitch_deg))

    def look_at_point(self, target: glm.vec3, *, distance: float = 6.0, elevation: float = 2.0) -> None:
        """Position camera at a clean viewing angle looking toward `target`."""
        offset = glm.vec3(0.0, elevation, distance)
        self.position = target + offset
        direction = glm.normalize(target - self.position)
        self.yaw_deg = math.degrees(math.atan2(direction.z, direction.x))
        self.pitch_deg = max(-89.0, min(89.0, math.degrees(math.asin(max(-1.0, min(1.0, direction.y))))))

    def reset(self) -> None:
        fresh = FreeCamera.default()
        self.position = glm.vec3(fresh.position)
        self.yaw_deg = fresh.yaw_deg
        self.pitch_deg = fresh.pitch_deg
        self.move_speed = fresh.move_speed
        self.fov_deg = fresh.fov_deg

    @property
    def forward(self) -> glm.vec3:
        yaw = math.radians(self.yaw_deg)
        pitch = math.radians(self.pitch_deg)
        cos_p = math.cos(pitch)
        return glm.normalize(
            glm.vec3(
                math.cos(yaw) * cos_p,
                math.sin(pitch),
                math.sin(yaw) * cos_p,
            )
        )

    @property
    def right(self) -> glm.vec3:
        return glm.normalize(glm.cross(self.forward, glm.vec3(0.0, 1.0, 0.0)))

    def apply_look(self, dx: float, dy: float) -> None:
        self.yaw_deg = (self.yaw_deg + dx * self.sensitivity) % 360.0
        self.pitch_deg = max(-89.0, min(89.0, self.pitch_deg - dy * self.sensitivity))

    def apply_scroll_speed(self, scroll_y: float) -> None:
        if scroll_y == 0.0:
            return
        factor = 1.15**scroll_y
        self.move_speed = max(0.5, min(80.0, self.move_speed * factor))

    def update(self, inp: InputState, dt: float, *, look_active: bool) -> None:
        if look_active and (inp.mouse_dx != 0.0 or inp.mouse_dy != 0.0):
            self.apply_look(inp.mouse_dx, inp.mouse_dy)

        if inp.scroll_y != 0.0:
            self.apply_scroll_speed(inp.scroll_y)

        move_dir = glm.vec3(0.0)
        fwd = self.forward
        right = self.right
        world_up = glm.vec3(0.0, 1.0, 0.0)

        if KEY_W in inp.keys_down:
            move_dir += fwd
        if KEY_S in inp.keys_down:
            move_dir -= fwd
        if KEY_D in inp.keys_down:
            move_dir += right
        if KEY_A in inp.keys_down:
            move_dir -= right
        if KEY_E in inp.keys_down:
            move_dir += world_up
        if KEY_Q in inp.keys_down:
            move_dir -= world_up

        if glm.length2(move_dir) > 1e-8:
            speed = self.move_speed
            if KEY_LEFT_SHIFT in inp.keys_down or KEY_RIGHT_SHIFT in inp.keys_down:
                speed *= self.fast_multiplier
            self.position = self.position + glm.normalize(move_dir) * (speed * dt)

    def sync_to_scene_camera(self, camera: CameraState) -> None:
        camera.position = glm.vec3(self.position)
        camera.target = self.position + self.forward
        camera.fov_deg = self.fov_deg
        camera.near = self.near
        camera.far = self.far


def camera_pose_for_level(scene: LevelScene) -> tuple[glm.vec3, float, float]:
    """Compute a comfortable initial Free-Cam (position, yaw_deg, pitch_deg) near SPAWN."""
    spawn = scene.markers.get("SPAWN")
    base = glm.vec3(spawn.position) if spawn is not None else glm.vec3(0.0, 0.0, 0.0)

    if scene.level_id == "L1":
        return (base + glm.vec3(0.0, 3.2, 4.5), -90.0, -14.0)
    if scene.level_id == "L2":
        return (base + glm.vec3(0.0, 3.8, 5.5), -90.0, -10.0)
    if scene.level_id == "L3":
        return (base + glm.vec3(0.0, 3.5, 4.8), -74.0, -14.0)
    if scene.level_id == "F":
        return (base + glm.vec3(-2.0, 3.5, 5.0), -52.0, -12.0)
    return (glm.vec3(0.0, 4.2, 10.5), -90.0, -20.0)


def _vec3_list(v: glm.vec3) -> list[float]:
    return [round(float(v.x), 4), round(float(v.y), 4), round(float(v.z), 4)]


_CAPTURE_RE = re.compile(r"^capture_(\d+)\.(?:png|json)$")


def next_capture_stem(capture_dir: Path) -> Path:
    """Return the next non-colliding ``capture_XXXX`` path stem inside ``capture_dir``."""
    highest = 0
    if capture_dir.exists():
        for entry in capture_dir.iterdir():
            match = _CAPTURE_RE.match(entry.name)
            if match:
                highest = max(highest, int(match.group(1)))
    return capture_dir / f"capture_{highest + 1:04d}"


def build_capture_metadata(
    scene: LevelScene,
    *,
    fps: float,
    window_size: tuple[int, int],
    framebuffer_size: tuple[int, int],
    fullscreen: bool,
    cursor_locked: bool,
    ui_viewport: tuple[float, float, float, float],
    camera_yaw_deg: float,
    camera_pitch_deg: float,
    selected_object_name: str | None = None,
    debug_overlay: bool = False,
    ui_overlay: str = "off",
    render_stats: RenderStats | None = None,
) -> dict[str, Any]:
    """Build a JSON-serializable diagnostic frame snapshot."""
    selected_info: dict[str, Any] | None = None
    if selected_object_name and selected_object_name in scene.objects:
        obj = scene.objects[selected_object_name]
        selected_info = {
            "name": obj.name,
            "visible": obj.visible,
            "state": obj.state.value,
            "painted_color": obj.painted_color.value,
            "active_variant": obj.active_variant,
            "glow_visible": obj.glow_visible,
            "highlighted": obj.highlighted,
            "position": _vec3_list(obj.transform.position),
        }

    animations = {
        name: {
            "animation": char.animation,
            "time": round(float(char.animation_time), 4),
            "loop": char.animation_loop,
            "visible": char.visible,
        }
        for name, char in scene.characters.items()
    }

    payload: dict[str, Any] = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "level_id": scene.level_id,
        "fps": round(float(fps), 2),
        "debug_overlay": debug_overlay,
        "ui_overlay": ui_overlay,
        "window": {
            "window_size": [int(window_size[0]), int(window_size[1])],
            "framebuffer_size": [int(framebuffer_size[0]), int(framebuffer_size[1])],
            "fullscreen": fullscreen,
            "cursor_locked": cursor_locked,
            "ui_viewport": [round(float(v), 2) for v in ui_viewport],
        },
        "camera": {
            "position": _vec3_list(scene.camera.position),
            "target": _vec3_list(scene.camera.target),
            "yaw_deg": round(float(camera_yaw_deg), 2),
            "pitch_deg": round(float(camera_pitch_deg), 2),
            "fov_deg": round(float(scene.camera.fov_deg), 2),
            "near": float(scene.camera.near),
            "far": float(scene.camera.far),
        },
        "scene": {
            "level_saturation": round(float(scene.level_saturation), 4),
            "fade_alpha": round(float(scene.fade_alpha), 4),
            "fade_color": _vec3_list(scene.fade_color),
            "darkness_fog_density": round(float(scene.darkness_fog_density), 4),
            "object_count": len(scene.objects),
            "light_count": len(scene.lights),
            "collider_count": len(scene.colliders),
            "trigger_count": len(scene.triggers),
            "marker_count": len(scene.markers),
            "character_count": len(scene.characters),
        },
        "selected_object": selected_info,
        "animations": animations,
    }
    if render_stats is not None:
        payload["render_stats"] = render_stats.as_dict()
    return payload


def save_diagnostic_capture(
    window: Window,
    scene: LevelScene,
    free_cam: FreeCamera,
    *,
    capture_dir: Path = DEFAULT_CAPTURE_DIR,
    selected_object_name: str | None = None,
    debug_overlay: bool = False,
    ui_overlay: str = "off",
    render_stats: RenderStats | None = None,
) -> tuple[Path, Path]:
    """Save a paired PNG framebuffer capture and JSON frame-state dump."""
    capture_dir.mkdir(parents=True, exist_ok=True)
    stem = next_capture_stem(capture_dir)
    png_path = stem.with_suffix(".png")
    json_path = stem.with_suffix(".json")

    window.save_framebuffer_png(png_path)
    vp = window.ui_viewport
    metadata = build_capture_metadata(
        scene,
        fps=window.fps,
        window_size=window.window_size,
        framebuffer_size=window.framebuffer_size,
        fullscreen=window.is_fullscreen,
        cursor_locked=window.cursor_locked,
        ui_viewport=(vp.x, vp.y, vp.width, vp.height),
        camera_yaw_deg=free_cam.yaw_deg,
        camera_pitch_deg=free_cam.pitch_deg,
        selected_object_name=selected_object_name,
        debug_overlay=debug_overlay,
        ui_overlay=ui_overlay,
        render_stats=render_stats,
    )
    json_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return (png_path, json_path)


def _build_grid_and_axes_vertices(half_extent: int = 20, step: int = 1) -> np.ndarray:
    """Build interleaved (x, y, z, r, g, b) float32 line vertices for grid + XYZ axes."""
    verts: list[float] = []

    def add_line(p0: tuple[float, float, float], p1: tuple[float, float, float], rgb: tuple[float, float, float]) -> None:
        verts.extend((*p0, *rgb, *p1, *rgb))

    minor_col = (0.24, 0.25, 0.28)
    major_col = (0.38, 0.40, 0.45)

    for i in range(-half_extent, half_extent + 1, step):
        col = major_col if i % 5 == 0 else minor_col
        if i == 0:
            add_line((-float(half_extent), 0.0, 0.0), (0.0, 0.0, 0.0), major_col)
            add_line((3.0, 0.0, 0.0), (float(half_extent), 0.0, 0.0), major_col)
            add_line((0.0, 0.0, -float(half_extent)), (0.0, 0.0, 0.0), major_col)
            add_line((0.0, 0.0, 3.0), (0.0, 0.0, float(half_extent)), major_col)
            continue
        add_line((float(i), 0.0, -float(half_extent)), (float(i), 0.0, float(half_extent)), col)
        add_line((-float(half_extent), 0.0, float(i)), (float(half_extent), 0.0, float(i)), col)

    # Right-handed Y-up world axes (3 m length): +X red, +Y green, +Z blue.
    add_line((0.0, 0.002, 0.0), (3.0, 0.002, 0.0), (0.95, 0.25, 0.25))
    add_line((0.0, 0.0, 0.0), (0.0, 3.0, 0.0), (0.25, 0.90, 0.35))
    add_line((0.0, 0.002, 0.0), (0.0, 0.002, 3.0), (0.30, 0.55, 0.98))

    return np.array(verts, dtype=np.float32)


def _build_flat_unit_cube_vertices() -> np.ndarray:
    """Build 36 CCW flat-shaded vertices (pos.xyz, normal.xyz) for a 1x1x1 cube centered at origin."""
    faces = [
        ((0.0, 0.0, 1.0), ((-0.5, -0.5, 0.5), (0.5, -0.5, 0.5), (0.5, 0.5, 0.5), (-0.5, 0.5, 0.5))),
        ((0.0, 0.0, -1.0), ((0.5, -0.5, -0.5), (-0.5, -0.5, -0.5), (-0.5, 0.5, -0.5), (0.5, 0.5, -0.5))),
        ((1.0, 0.0, 0.0), ((0.5, -0.5, 0.5), (0.5, -0.5, -0.5), (0.5, 0.5, -0.5), (0.5, 0.5, 0.5))),
        ((-1.0, 0.0, 0.0), ((-0.5, -0.5, -0.5), (-0.5, -0.5, 0.5), (-0.5, 0.5, 0.5), (-0.5, 0.5, -0.5))),
        ((0.0, 1.0, 0.0), ((-0.5, 0.5, 0.5), (0.5, 0.5, 0.5), (0.5, 0.5, -0.5), (-0.5, 0.5, -0.5))),
        ((0.0, -1.0, 0.0), ((-0.5, -0.5, -0.5), (0.5, -0.5, -0.5), (0.5, -0.5, 0.5), (-0.5, -0.5, 0.5))),
    ]
    verts: list[float] = []
    for normal, (v0, v1, v2, v3) in faces:
        for p in (v0, v1, v2, v0, v2, v3):
            verts.extend((*p, *normal))
    return np.array(verts, dtype=np.float32)


def build_calibration_scene() -> LevelScene:
    """Create a Phase 1 LevelScene with neutral grey + 6 game-colour reference cubes."""
    scene = LevelScene(level_id="CALIBRATION")

    scene.objects["CAL_center_grey"] = WorldObject(
        name="CAL_center_grey",
        transform=Transform(
            position=glm.vec3(0.0, 1.0, 0.0),
            scale=glm.vec3(1.2, 1.2, 1.2),
        ),
        state=ObjectState.GREY,
        painted_color=Color.NONE,
    )

    palette_order = [
        Color.YELLOW,
        Color.ORANGE,
        Color.RED,
        Color.VIOLET,
        Color.BLUE,
        Color.GREEN,
    ]
    radius = 4.5
    for idx, color in enumerate(palette_order):
        angle_deg = -150.0 + idx * 24.0
        angle = math.radians(angle_deg)
        pos = glm.vec3(math.cos(angle) * radius, 0.65, math.sin(angle) * radius)
        scene.objects[f"CAL_{color.value}"] = WorldObject(
            name=f"CAL_{color.value}",
            transform=Transform(position=pos, scale=glm.vec3(1.0, 1.3, 1.0)),
            state=ObjectState.PAINTED,
            painted_color=color,
        )

    return scene


class CalibrationRenderer:
    """Minimal Phase 1 OpenGL renderer drawing the 3D grid, axes, and calibration cubes."""

    def __init__(self, ctx: moderngl.Context) -> None:
        self._ctx = ctx

        line_vert = (SHADERS_DIR / "debug_line.vert").read_text(encoding="utf-8")
        line_frag = (SHADERS_DIR / "debug_line.frag").read_text(encoding="utf-8")
        self._line_prog = ctx.program(vertex_shader=line_vert, fragment_shader=line_frag)
        self._mesh_prog = ctx.program(
            vertex_shader=_CALIBRATION_MESH_VERT,
            fragment_shader=_CALIBRATION_MESH_FRAG,
        )

        grid_data = _build_grid_and_axes_vertices()
        self._grid_vbo = ctx.buffer(grid_data.tobytes())
        self._grid_vao = ctx.vertex_array(
            self._line_prog,
            [(self._grid_vbo, "3f 3f", "in_position", "in_color")],
        )

        cube_data = _build_flat_unit_cube_vertices()
        self._cube_vbo = ctx.buffer(cube_data.tobytes())
        self._cube_vao = ctx.vertex_array(
            self._mesh_prog,
            [(self._cube_vbo, "3f 3f", "in_position", "in_normal")],
        )

    def render(self, scene: LevelScene, aspect_ratio: float) -> RenderStats:
        import moderngl

        ctx = self._ctx
        ctx.enable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
        ctx.cull_face = "back"
        ctx.front_face = "ccw"
        ctx.clear(0.11, 0.12, 0.14, 1.0)

        cam = scene.camera
        view = glm.lookAt(cam.position, cam.target, glm.vec3(0.0, 1.0, 0.0))
        proj = glm.perspective(glm.radians(cam.fov_deg), aspect_ratio, cam.near, cam.far)
        identity = glm.mat4(1.0)

        self._line_prog["u_model"].write(identity.to_bytes())
        self._line_prog["u_view"].write(view.to_bytes())
        self._line_prog["u_proj"].write(proj.to_bytes())
        self._grid_vao.render(moderngl.LINES)

        self._mesh_prog["u_view"].write(view.to_bytes())
        self._mesh_prog["u_proj"].write(proj.to_bytes())
        self._mesh_prog["u_camera_pos"].write(cam.position.to_bytes())

        stats = RenderStats()
        for obj in scene.objects.values():
            if not obj.visible:
                continue
            model = obj.transform.matrix()
            rgb = PALETTE_RGB.get(obj.painted_color, PALETTE_RGB[Color.NONE])
            self._mesh_prog["u_model"].write(model.to_bytes())
            self._mesh_prog["u_color"].value = rgb
            self._cube_vao.render(moderngl.TRIANGLES)
            stats.draw_calls += 1
            stats.triangles += 12
            stats.visible_objects += 1

        return stats

    def release(self) -> None:
        self._grid_vao.release()
        self._grid_vbo.release()
        self._cube_vao.release()
        self._cube_vbo.release()
        self._line_prog.release()
        self._mesh_prog.release()


_SLOT_RE = re.compile(r"\(\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\)\s*r(\d+(?:\.\d+)?)")
_SIZE_RE = re.compile(r"(\d+)\s*x\s*(\d+)")


@dataclass(frozen=True)
class SlotCircle:
    """Circular paint slot defined in source sprite pixel coordinates (sandbox F2 helper)."""

    cx: float
    cy: float
    radius: float

    def to_virtual_center(self, origin_x: float, origin_y: float, scale: float = 1.0) -> tuple[float, float]:
        return (origin_x + self.cx * scale, origin_y + self.cy * scale)

    def to_virtual_rect(
        self,
        origin_x: float,
        origin_y: float,
        scale: float = 1.0,
    ) -> tuple[float, float, float, float]:
        diameter = self.radius * 2.0 * scale
        return (
            origin_x + (self.cx - self.radius) * scale,
            origin_y + (self.cy - self.radius) * scale,
            diameter,
            diameter,
        )

    def contains_point(
        self,
        vx: float,
        vy: float,
        origin_x: float,
        origin_y: float,
        scale: float = 1.0,
    ) -> bool:
        cx, cy = self.to_virtual_center(origin_x, origin_y, scale)
        r = self.radius * scale
        dx = vx - cx
        dy = vy - cy
        return (dx * dx + dy * dy) <= (r * r)


@dataclass(frozen=True)
class PaletteSlotLayout:
    image_width: int
    image_height: int
    collected: tuple[SlotCircle, ...]
    permanent: tuple[SlotCircle, ...]


@dataclass(frozen=True)
class MixingTraySlotLayout:
    image_width: int
    image_height: int
    input_1: SlotCircle
    input_2: SlotCircle
    result: SlotCircle


def _parse_slot_circles(line: str) -> list[SlotCircle]:
    return [
        SlotCircle(cx=float(m.group(1)), cy=float(m.group(2)), radius=float(m.group(3)))
        for m in _SLOT_RE.finditer(line)
    ]


def load_palette_slots(path: Path = UI_DIR / "palette_slots.txt") -> PaletteSlotLayout:
    """Parse ``UI/palette_slots.txt`` for the F2 sandbox mock HUD."""
    lines = path.read_text(encoding="utf-8").splitlines()
    img_w, img_h = 660, 460
    collected: list[SlotCircle] = []
    permanent: list[SlotCircle] = []

    for line in lines:
        lower = line.lower()
        if "palette.png" in lower:
            match = _SIZE_RE.search(line)
            if match:
                img_w, img_h = int(match.group(1)), int(match.group(2))
        elif "collected" in lower:
            collected = _parse_slot_circles(line)
        elif "permanent" in lower:
            permanent = _parse_slot_circles(line)

    if len(collected) != 3 or len(permanent) != 3:
        raise ValueError(
            f"Expected 3 collected and 3 permanent slots in {path}, "
            f"found {len(collected)} and {len(permanent)}"
        )

    return PaletteSlotLayout(
        image_width=img_w,
        image_height=img_h,
        collected=tuple(collected),
        permanent=tuple(permanent),
    )


def load_mixing_tray_slots(path: Path = UI_DIR / "mixing_tray_slots.txt") -> MixingTraySlotLayout:
    """Parse ``UI/mixing_tray_slots.txt`` for the F2 sandbox mock HUD."""
    lines = path.read_text(encoding="utf-8").splitlines()
    img_w, img_h = 480, 180
    input_1: SlotCircle | None = None
    input_2: SlotCircle | None = None
    result: SlotCircle | None = None

    for line in lines:
        lower = line.lower()
        if "mixing_tray.png" in lower:
            match = _SIZE_RE.search(line)
            if match:
                img_w, img_h = int(match.group(1)), int(match.group(2))
        elif lower.startswith("input 1"):
            slots = _parse_slot_circles(line)
            if slots:
                input_1 = slots[0]
        elif lower.startswith("input 2"):
            slots = _parse_slot_circles(line)
            if slots:
                input_2 = slots[0]
        elif lower.startswith("result"):
            slots = _parse_slot_circles(line)
            if slots:
                result = slots[0]

    if input_1 is None or input_2 is None or result is None:
        raise ValueError(f"Failed to parse Input 1 / Input 2 / Result slots from {path}")

    return MixingTraySlotLayout(
        image_width=img_w,
        image_height=img_h,
        input_1=input_1,
        input_2=input_2,
        result=result,
    )


_UI_MODES: tuple[str, ...] = ("off", "hud", "note")
_LADY_EYE_STATES: tuple[str, ...] = ("closed", "watchful", "sees")

_PAINT_BLOB_PATHS: dict[Color, str] = {
    Color.YELLOW: "UI/paint_yellow.png",
    Color.RED: "UI/paint_red.png",
    Color.BLUE: "UI/paint_blue.png",
    Color.GREEN: "UI/paint_green.png",
    Color.ORANGE: "UI/paint_orange.png",
    Color.VIOLET: "UI/paint_violet.png",
}

_LADY_EYE_PATHS: dict[str, str] = {
    "closed": "UI/lady_eye_closed.png",
    "watchful": "UI/lady_eye_watchful.png",
    "sees": "UI/lady_eye_sees.png",
}


class MockUIOverlay:
    """F2 interactive UI verification overlay speaking solely through ``UI2DRenderer``."""

    PALETTE_SCALE: float = 0.72
    PALETTE_X: float = 28.0
    PALETTE_Y: float = float(VIRTUAL_HEIGHT) - 460.0 * 0.72 - 24.0

    TRAY_SCALE: float = 0.85
    TRAY_X: float = float(VIRTUAL_WIDTH) - 480.0 * 0.85 - 32.0
    TRAY_Y: float = float(VIRTUAL_HEIGHT) - 180.0 * 0.85 - 24.0

    PIPETTE_SIZE: float = 240.0
    PIPETTE_X: float = float(VIRTUAL_WIDTH) - 240.0 - 30.0
    PIPETTE_Y: float = TRAY_Y - 220.0

    EYE_W: float = 300.0 * 0.78
    EYE_H: float = 200.0 * 0.78
    EYE_X: float = (float(VIRTUAL_WIDTH) - 300.0 * 0.78) * 0.5
    EYE_Y: float = 18.0

    NOTE_W: float = 700.0
    NOTE_H: float = 900.0
    NOTE_X: float = (float(VIRTUAL_WIDTH) - 700.0) * 0.5
    NOTE_Y: float = 64.0

    def __init__(self) -> None:
        self.mode: str = "off"
        self.palette_layout = load_palette_slots()
        self.tray_layout = load_mixing_tray_slots()

        self.collected_slots: list[Color] = [Color.RED, Color.YELLOW, Color.NONE]
        self.permanent_slots: list[Color] = [Color.YELLOW, Color.BLUE, Color.NONE]
        self.tray_slots: list[Color] = [Color.YELLOW, Color.BLUE, Color.GREEN]
        self.pipette_color: Color = Color.RED
        self.lady_eye_index: int = 1  # watchful by default
        self.hovered_label: str = "-"

    @property
    def lady_eye_state(self) -> str:
        return _LADY_EYE_STATES[self.lady_eye_index]

    def cycle_mode(self) -> str:
        idx = (_UI_MODES.index(self.mode) + 1) % len(_UI_MODES)
        self.mode = _UI_MODES[idx]
        self.hovered_label = "-"
        return self.mode

    def update(self, inp: InputState, *, cursor_locked: bool) -> None:
        """Update hover state and interactive click actions in virtual 1920x1080 space."""
        self.hovered_label = "-"
        if self.mode == "off" or cursor_locked:
            return

        mx, my = inp.mouse_x, inp.mouse_y
        clicked = MOUSE_BUTTON_LEFT in inp.mouse_pressed

        if self.mode == "note":
            if self.NOTE_X <= mx <= self.NOTE_X + self.NOTE_W and self.NOTE_Y <= my <= self.NOTE_Y + self.NOTE_H:
                self.hovered_label = "note_F_rhyme"
            elif 760.0 <= mx <= 1160.0 and 975.0 <= my <= 1055.0:
                self.hovered_label = "click to close"
                if clicked:
                    self.mode = "off"
            elif clicked:
                self.mode = "off"
            return

        # --- HUD hit-testing ---
        for idx, slot in enumerate(self.palette_layout.collected):
            if slot.contains_point(mx, my, self.PALETTE_X, self.PALETTE_Y, self.PALETTE_SCALE):
                col = self.collected_slots[idx]
                self.hovered_label = f"palette.collected[{idx}] ({col.value})"
                if clicked:
                    self.pipette_color = col
                return

        for idx, slot in enumerate(self.palette_layout.permanent):
            if slot.contains_point(mx, my, self.PALETTE_X, self.PALETTE_Y, self.PALETTE_SCALE):
                col = self.permanent_slots[idx]
                self.hovered_label = f"palette.permanent[{idx}] ({col.value})"
                if clicked:
                    self.pipette_color = col
                return

        tray_circles = (
            ("tray.input_1", self.tray_layout.input_1, self.tray_slots[0]),
            ("tray.input_2", self.tray_layout.input_2, self.tray_slots[1]),
            ("tray.result", self.tray_layout.result, self.tray_slots[2]),
        )
        for label, slot, col in tray_circles:
            if slot.contains_point(mx, my, self.TRAY_X, self.TRAY_Y, self.TRAY_SCALE):
                self.hovered_label = f"{label} ({col.value})"
                if clicked:
                    self.pipette_color = col
                return

        if self.EYE_X <= mx <= self.EYE_X + self.EYE_W and self.EYE_Y <= my <= self.EYE_Y + self.EYE_H:
            self.hovered_label = f"lady_eye ({self.lady_eye_state})"
            if clicked:
                self.lady_eye_index = (self.lady_eye_index + 1) % len(_LADY_EYE_STATES)

    def render(
        self,
        ui: UI2DRenderer,
        inp: InputState,
        *,
        fb_size: tuple[int, int],
        cursor_locked: bool,
    ) -> None:
        if self.mode == "off":
            return

        if self.mode == "hud":
            self._render_hud(ui, inp, fb_size=fb_size)
        elif self.mode == "note":
            self._render_note(ui)

        self._render_safe_frame_border(ui)
        if not cursor_locked:
            self._render_virtual_crosshair(ui, inp.mouse_x, inp.mouse_y)

    def _render_hud(
        self,
        ui: UI2DRenderer,
        inp: InputState,
        *,
        fb_size: tuple[int, int],
    ) -> None:
        mx, my = inp.mouse_x, inp.mouse_y

        # 1. Palette + slots from UI/palette_slots.txt
        pal_w = self.palette_layout.image_width * self.PALETTE_SCALE
        pal_h = self.palette_layout.image_height * self.PALETTE_SCALE
        ui.draw_sprite("UI/palette.png", self.PALETTE_X, self.PALETTE_Y, pal_w, pal_h)

        for idx, slot in enumerate(self.palette_layout.collected):
            sx, sy, sw, sh = slot.to_virtual_rect(self.PALETTE_X, self.PALETTE_Y, self.PALETTE_SCALE)
            col = self.collected_slots[idx]
            if col in _PAINT_BLOB_PATHS:
                ui.draw_sprite(_PAINT_BLOB_PATHS[col], sx, sy, sw, sh)
            if slot.contains_point(mx, my, self.PALETTE_X, self.PALETTE_Y, self.PALETTE_SCALE):
                self._draw_slot_hover_ring(ui, sx, sy, sw, sh)

        for idx, slot in enumerate(self.palette_layout.permanent):
            sx, sy, sw, sh = slot.to_virtual_rect(self.PALETTE_X, self.PALETTE_Y, self.PALETTE_SCALE)
            col = self.permanent_slots[idx]
            if col in _PAINT_BLOB_PATHS:
                ui.draw_sprite(_PAINT_BLOB_PATHS[col], sx, sy, sw, sh)
            if slot.contains_point(mx, my, self.PALETTE_X, self.PALETTE_Y, self.PALETTE_SCALE):
                self._draw_slot_hover_ring(ui, sx, sy, sw, sh)

        # 2. Mixing tray + slots from UI/mixing_tray_slots.txt
        tray_w = self.tray_layout.image_width * self.TRAY_SCALE
        tray_h = self.tray_layout.image_height * self.TRAY_SCALE
        ui.draw_sprite("UI/mixing_tray.png", self.TRAY_X, self.TRAY_Y, tray_w, tray_h)

        tray_items = (
            (self.tray_layout.input_1, self.tray_slots[0]),
            (self.tray_layout.input_2, self.tray_slots[1]),
            (self.tray_layout.result, self.tray_slots[2]),
        )
        for slot, col in tray_items:
            sx, sy, sw, sh = slot.to_virtual_rect(self.TRAY_X, self.TRAY_Y, self.TRAY_SCALE)
            if col in _PAINT_BLOB_PATHS:
                ui.draw_sprite(_PAINT_BLOB_PATHS[col], sx, sy, sw, sh)
            if slot.contains_point(mx, my, self.TRAY_X, self.TRAY_Y, self.TRAY_SCALE):
                self._draw_slot_hover_ring(ui, sx, sy, sw, sh)

        # 3. Pipette with tinted liquid mask
        ui.draw_sprite(
            "UI/pipette_empty.png",
            self.PIPETTE_X,
            self.PIPETTE_Y,
            self.PIPETTE_SIZE,
            self.PIPETTE_SIZE,
        )
        if self.pipette_color is not Color.NONE:
            r, g, b = PALETTE_RGB[self.pipette_color]
            ui.draw_sprite(
                "UI/pipette_liquid_mask.png",
                self.PIPETTE_X,
                self.PIPETTE_Y,
                self.PIPETTE_SIZE,
                self.PIPETTE_SIZE,
                tint=(r, g, b, 0.92),
            )

        # 4. Lady eye indicator (top-center)
        eye_path = _LADY_EYE_PATHS[self.lady_eye_state]
        eye_hover = self.EYE_X <= mx <= self.EYE_X + self.EYE_W and self.EYE_Y <= my <= self.EYE_Y + self.EYE_H
        eye_tint = (1.0, 0.96, 0.85, 1.0) if eye_hover else (1.0, 1.0, 1.0, 0.96)
        ui.draw_sprite(eye_path, self.EYE_X, self.EYE_Y, self.EYE_W, self.EYE_H, tint=eye_tint)

        # 5. Telemetry card + font / alignment showcase
        ui.draw_rect(24.0, 24.0, 520.0, 174.0, (0.05, 0.05, 0.07, 0.72))
        ui.draw_text("Grisaille", 42.0, 34.0, 44, font="title", color=(0.95, 0.90, 0.78, 1.0))
        ui.draw_text(
            f"UI Test [F2: HUD]  |  Cursor ({round(mx)}, {round(my)})",
            42.0,
            92.0,
            24,
            font="body",
            color=(0.94, 0.92, 0.87, 1.0),
        )
        ui.draw_text(
            f"FB {fb_size[0]}x{fb_size[1]}  |  Pipette: {self.pipette_color.value}  |  Eye: {self.lady_eye_state}",
            42.0,
            126.0,
            23,
            font="italic",
            color=(0.84, 0.82, 0.76, 1.0),
        )
        ui.draw_text(
            f"Hover: {self.hovered_label}",
            42.0,
            158.0,
            23,
            font="body",
            color=(0.97, 0.85, 0.44, 1.0),
        )

        # Right-aligned controls hint
        ui.draw_rect(1410.0, 24.0, 486.0, 46.0, (0.05, 0.05, 0.07, 0.62))
        ui.draw_text(
            "LMB: slots / Lady eye   |   F2: Note & Fonts",
            1880.0,
            34.0,
            24,
            font="body",
            color=(0.93, 0.91, 0.85, 0.96),
            align="right",
        )

        # Bottom-center Lucienne bark subtitle
        ui.draw_rect(560.0, 998.0, 800.0, 54.0, (0.04, 0.04, 0.06, 0.64))
        ui.draw_text(
            "Colours are emotions — and they can be taken.",
            960.0,
            1009.0,
            29,
            font="italic",
            color=(0.96, 0.94, 0.88, 1.0),
            align="center",
        )

    def _render_note(self, ui: UI2DRenderer) -> None:
        # 65% black screen dim per UI/README.txt
        ui.draw_rect(0.0, 0.0, float(VIRTUAL_WIDTH), float(VIRTUAL_HEIGHT), (0.0, 0.0, 0.0, 0.65))

        # Centered readable note (700x900)
        ui.draw_sprite(
            "UI/notes/note_F_rhyme.png",
            self.NOTE_X,
            self.NOTE_Y,
            self.NOTE_W,
            self.NOTE_H,
        )

        # Engine-rendered bottom hint
        ui.draw_text(
            "click to close",
            960.0,
            994.0,
            32,
            font="italic",
            color=(0.95, 0.92, 0.85, 0.96),
            align="center",
        )

        # Left parchment panel demonstrating all 3 FontRoles + max_width word wrapping
        panel_x, panel_y, panel_w, panel_h = 52.0, 270.0, 510.0, 362.0
        ui.draw_sprite("UI/panel.png", panel_x, panel_y, panel_w, panel_h)
        cx = panel_x + panel_w * 0.5
        ui.draw_text(
            "The Starry Night",
            cx,
            panel_y + 48.0,
            38,
            font="title",
            color=(0.15, 0.11, 0.09, 0.96),
            align="center",
        )
        ui.draw_text(
            "Mixing — Tutorial T4",
            cx,
            panel_y + 104.0,
            26,
            font="body",
            color=(0.24, 0.17, 0.12, 0.96),
            align="center",
        )
        ui.draw_text(
            "Drag two colours into the mixing tray. Yellow and blue make green. "
            "Yellow and red make orange. Red and blue make violet. Mixing uses up both colours.",
            cx,
            panel_y + 148.0,
            24,
            font="italic",
            color=(0.18, 0.14, 0.11, 0.95),
            align="center",
            max_width=380.0,
        )

        # Right status hint
        ui.draw_text(
            "F2: Close UI Overlay",
            1880.0,
            34.0,
            24,
            font="body",
            color=(0.92, 0.90, 0.85, 0.90),
            align="right",
        )

    @staticmethod
    def _draw_slot_hover_ring(ui: UI2DRenderer, x: float, y: float, w: float, h: float) -> None:
        pad = w * 0.10
        ui.draw_sprite(
            "UI/highlight_ring.png",
            x - pad,
            y - pad,
            w + pad * 2.0,
            h + pad * 2.0,
            tint=(1.0, 0.93, 0.68, 0.95),
        )

    @staticmethod
    def _render_safe_frame_border(ui: UI2DRenderer) -> None:
        """Thin 2 px border around the virtual 1920x1080 rect to verify 16:9 letterboxing."""
        border = (0.95, 0.88, 0.68, 0.32)
        w = float(VIRTUAL_WIDTH)
        h = float(VIRTUAL_HEIGHT)
        ui.draw_rect(0.0, 0.0, w, 2.0, border)
        ui.draw_rect(0.0, h - 2.0, w, 2.0, border)
        ui.draw_rect(0.0, 2.0, 2.0, h - 4.0, border)
        ui.draw_rect(w - 2.0, 2.0, 2.0, h - 4.0, border)

    @staticmethod
    def _render_virtual_crosshair(ui: UI2DRenderer, mx: float, my: float) -> None:
        """Draw a crisp crosshair at virtual (mouse_x, mouse_y) to check cursor mapping."""
        accent = (1.0, 0.92, 0.45, 0.90)
        ui.draw_rect(mx - 12.0, my - 1.0, 24.0, 2.0, accent)
        ui.draw_rect(mx - 1.0, my - 12.0, 2.0, 24.0, accent)


class SandboxApp:
    """Standalone Track A test harness driving Window, FreeCamera, glb_loader, Renderer3D, and UIRenderer."""

    def __init__(
        self,
        *,
        width: int = 1280,
        height: int = 720,
        visible: bool = True,
        capture_dir: Path = DEFAULT_CAPTURE_DIR,
        initial_level: str = "L1",
    ) -> None:
        self.window = Window(
            width=width,
            height=height,
            title="Grisaille Sandbox",
            visible=visible,
        )
        self.capture_dir = capture_dir
        self.free_cam = FreeCamera.default()
        self.debug_overlay = DebugOverlayFlags(enabled=False)
        self.mock_ui = MockUIOverlay()

        self._renderer3d = Renderer3D(self.window.ctx)
        self._cal_renderer = CalibrationRenderer(self.window.ctx)
        self._ui_renderer = UIRenderer(self.window.ctx)
        self.resources: GPUResources | None = None
        self.scene: LevelScene = build_calibration_scene()

        # Load Lucienne's skeletal rig once so level switches (1-4) reuse her GPU buffers.
        self._character_rigs: dict[str, CharacterRigGPU] = {}
        lucienne_path = CHARACTER_GLB_PATHS["lucienne"]
        if lucienne_path.is_file():
            t0 = time.perf_counter()
            rig = load_character_glb(self.window.ctx, lucienne_path, name="lucienne")
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self._character_rigs["lucienne"] = rig
            print(
                f"[Character] Loaded lucienne in {dt_ms:.0f} ms | "
                f"joints={rig.skeleton.joint_count}, clips={len(rig.skeleton.clip_names)} "
                f"({', '.join(rig.skeleton.clip_names)})"
            )
        self._lucienne_clips: tuple[str, ...] = (
            self._character_rigs["lucienne"].skeleton.clip_names
            if "lucienne" in self._character_rigs
            else ()
        )
        self._lucienne_clip_index: int = (
            self._lucienne_clips.index("idle") if "idle" in self._lucienne_clips else 0
        )
        self._anim_paused: bool = False

        self._spawn_pose: tuple[glm.vec3, float, float] = (
            glm.vec3(self.free_cam.position),
            self.free_cam.yaw_deg,
            self.free_cam.pitch_deg,
        )
        self._selectable_names: list[str] = []
        self._selected_index: int = -1
        self._last_stats = RenderStats()
        self._last_ui_stats = UIRenderStats()

        self._persistent_cursor_lock = False
        self._elapsed_time = 0.0
        self._title_timer = 0.0
        self._last_mouse_virtual = (0.0, 0.0)

        self.load_level(initial_level)

    @property
    def selected_object_name(self) -> str | None:
        if 0 <= self._selected_index < len(self._selectable_names):
            return self._selectable_names[self._selected_index]
        return None

    def load_level(self, level_id: str) -> None:
        """Load `L1`, `L2`, `L3`, `F`, or `CAL`/`CALIBRATION` and release previous GPU data."""
        normalized = level_id.upper()
        if self.resources is not None:
            self.resources.release()
            self.resources = None

        if normalized in ("CAL", "CALIBRATION"):
            self.scene = build_calibration_scene()
            self._selectable_names = list(self.scene.objects.keys())
            self._selected_index = 0 if self._selectable_names else -1
        else:
            if normalized not in LEVEL_GLB_PATHS:
                raise ValueError(f"Unknown level id {level_id!r}; expected one of L1, L2, L3, F, CAL")
            glb_path = LEVEL_GLB_PATHS[normalized]
            t0 = time.perf_counter()
            self.scene, self.resources = load_level_glb(self.window.ctx, glb_path, level_id=normalized)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            interactive = sorted(
                name
                for name, obj in self.scene.objects.items()
                if obj.extras.get("interactive") or obj.extras.get("paintable") or obj.extras.get("color_source")
            )
            self._selectable_names = interactive if interactive else sorted(self.scene.objects.keys())
            self._selected_index = 0 if self._selectable_names else -1
            self._spawn_lucienne_in_scene()
            print(
                f"[Level] Loaded {normalized} in {dt_ms:.0f} ms | "
                f"objects={len(self.scene.objects)}, colliders={len(self.scene.colliders)}, "
                f"lights={len(self.scene.lights)}, triggers={len(self.scene.triggers)}, "
                f"markers={len(self.scene.markers)}, variants={len(self.resources.variants)}, "
                f"glows={len(self.resources.glow_meshes)}, chars={len(self.scene.characters)}"
            )

        self._renderer3d.invalidate_debug_cache()
        self._spawn_pose = camera_pose_for_level(self.scene)
        self.free_cam.set_pose(*self._spawn_pose)
        self.free_cam.sync_to_scene_camera(self.scene.camera)
        self.window.tick()

    def step_frame(self, dt: float | None = None) -> RenderStats:
        """Execute a single input -> update -> render -> swap frame."""
        frame_dt = self.window.tick() if dt is None else dt
        self._elapsed_time += frame_dt
        inp = self.window.poll_input()
        self._last_mouse_virtual = (inp.mouse_x, inp.mouse_y)

        self._handle_actions(inp)
        self._update_scene(inp, frame_dt)

        if not self.window.is_minimized:
            self.window.sync_viewport()
            if self.resources is not None:
                self._last_stats = self._renderer3d.render(
                    self.scene,
                    self.resources,
                    self.window.aspect_ratio,
                    elapsed_time=self._elapsed_time,
                    character_rigs=self._character_rigs,
                    debug_overlay=self.debug_overlay,
                    selected_object_name=self.selected_object_name,
                )
            else:
                self._last_stats = self._cal_renderer.render(self.scene, self.window.aspect_ratio)

            if self.mock_ui.mode != "off":
                fb_w, fb_h = self.window.framebuffer_size
                with self._ui_renderer.frame(fb_w, fb_h):
                    self.mock_ui.render(
                        self._ui_renderer,
                        inp,
                        fb_size=(fb_w, fb_h),
                        cursor_locked=self.window.cursor_locked,
                    )
                self._last_ui_stats = self._ui_renderer.last_stats
            else:
                self._last_ui_stats = UIRenderStats()

            if KEY_F12 in inp.keys_pressed:
                png_path, json_path = save_diagnostic_capture(
                    self.window,
                    self.scene,
                    self.free_cam,
                    capture_dir=self.capture_dir,
                    selected_object_name=self.selected_object_name,
                    debug_overlay=self.debug_overlay.enabled,
                    ui_overlay=self.mock_ui.mode,
                    render_stats=self._last_stats,
                )
                print(f"[F12] Saved capture: {png_path.name} + {json_path.name}")

            self.window.swap_buffers()

        self._update_title(frame_dt)
        return self._last_stats

    def run(self) -> None:
        self._print_controls()
        try:
            while not self.window.should_close:
                self.step_frame()
        finally:
            self.close()

    def close(self) -> None:
        if self.resources is not None:
            self.resources.release()
            self.resources = None
        for rig in self._character_rigs.values():
            rig.release()
        self._character_rigs.clear()
        self._ui_renderer.release()
        self._renderer3d.release()
        self._cal_renderer.release()
        self.window.close()

    def _handle_actions(self, inp: InputState) -> None:
        if KEY_ESCAPE in inp.keys_pressed:
            if self._persistent_cursor_lock:
                self._persistent_cursor_lock = False
                self.window.set_cursor_locked(False)
            else:
                self.window.request_close()
                return

        if KEY_F11 in inp.keys_pressed:
            self.window.toggle_fullscreen()

        if KEY_F1 in inp.keys_pressed:
            self.debug_overlay.enabled = not self.debug_overlay.enabled
            state_txt = "ON" if self.debug_overlay.enabled else "OFF"
            print(f"[F1] Debug overlay: {state_txt} (COL_*, TRIGGER_*, LIGHT_*, markers, selected AABB)")

        if KEY_F2 in inp.keys_pressed:
            new_mode = self.mock_ui.cycle_mode()
            if new_mode != "off" and self._persistent_cursor_lock:
                self._persistent_cursor_lock = False
            print(f"[F2] UI test overlay: {new_mode.upper()} (off -> hud -> note)")

        if KEY_1 in inp.keys_pressed:
            self.load_level("L1")
        elif KEY_2 in inp.keys_pressed:
            self.load_level("L2")
        elif KEY_3 in inp.keys_pressed:
            self.load_level("L3")
        elif KEY_4 in inp.keys_pressed:
            self.load_level("F")
        elif KEY_0 in inp.keys_pressed:
            self.load_level("CAL")

        if KEY_TAB in inp.keys_pressed and self._selectable_names:
            shift = KEY_LEFT_SHIFT in inp.keys_down or KEY_RIGHT_SHIFT in inp.keys_down
            step = -1 if shift else 1
            self._selected_index = (self._selected_index + step) % len(self._selectable_names)
            self._print_selected_object()

        if KEY_F in inp.keys_pressed and self.selected_object_name:
            obj = self.scene.objects.get(self.selected_object_name)
            if obj is not None:
                center = (
                    (obj.aabb.min_pt + obj.aabb.max_pt) * 0.5
                    if obj.aabb is not None
                    else obj.transform.position
                )
                self.free_cam.look_at_point(center, distance=5.5, elevation=2.0)

        if KEY_C in inp.keys_pressed and self.selected_object_name:
            obj = self.scene.objects.get(self.selected_object_name)
            if obj is not None:
                next_idx = (_STATE_CYCLE.index(obj.state) + 1) % len(_STATE_CYCLE)
                obj.state = _STATE_CYCLE[next_idx]
                self._print_selected_object()

        if KEY_X in inp.keys_pressed and self.selected_object_name:
            obj = self.scene.objects.get(self.selected_object_name)
            if obj is not None:
                next_idx = (_COLOR_CYCLE.index(obj.painted_color) + 1) % len(_COLOR_CYCLE)
                obj.painted_color = _COLOR_CYCLE[next_idx]
                obj.state = ObjectState.GREY if obj.painted_color is Color.NONE else ObjectState.PAINTED
                self._print_selected_object()

        if KEY_H in inp.keys_pressed and self.selected_object_name:
            obj = self.scene.objects.get(self.selected_object_name)
            if obj is not None:
                obj.highlighted = not obj.highlighted
                self._print_selected_object()

        if KEY_LEFT_BRACKET in inp.keys_pressed:
            self._cycle_lucienne_clip(-1)
        elif KEY_RIGHT_BRACKET in inp.keys_pressed:
            self._cycle_lucienne_clip(1)

        if KEY_SPACE in inp.keys_pressed and "lucienne" in self.scene.characters:
            self._anim_paused = not self._anim_paused
            self._print_lucienne_animation()

        if KEY_M in inp.keys_pressed:
            self._persistent_cursor_lock = not self._persistent_cursor_lock

        if KEY_R in inp.keys_pressed:
            self.free_cam.set_pose(*self._spawn_pose)

        rmb_held = MOUSE_BUTTON_RIGHT in inp.mouse_down
        want_lock = self._persistent_cursor_lock or rmb_held
        self.window.set_cursor_locked(want_lock)

        self.mock_ui.update(inp, cursor_locked=self.window.cursor_locked)

    def _update_scene(self, inp: InputState, dt: float) -> None:
        self.free_cam.update(inp, dt, look_active=self.window.cursor_locked)
        self.free_cam.sync_to_scene_camera(self.scene.camera)

        # Hold `-` / `=` to smoothly sweep global level_saturation between 0.0 (grisaille) and 1.0 (closure).
        sat_delta = 0.0
        if KEY_EQUAL in inp.keys_down:
            sat_delta += 0.65 * dt
        if KEY_MINUS in inp.keys_down:
            sat_delta -= 0.65 * dt
        if sat_delta != 0.0:
            self.scene.level_saturation = max(0.0, min(1.0, self.scene.level_saturation + sat_delta))

        # Gentle rotation on the calibration centre cube when in calibration mode.
        center = self.scene.objects.get("CAL_center_grey")
        if center is not None:
            angle = self._elapsed_time * 0.6
            center.transform.rotation = glm.angleAxis(angle, glm.vec3(0.0, 1.0, 0.0))

        # Advance Lucienne's skeletal animation playback unless paused with Space.
        lucienne = self.scene.characters.get("lucienne")
        rig = self._character_rigs.get("lucienne")
        if lucienne is not None and rig is not None and not self._anim_paused:
            lucienne.animation_time += dt
            duration = rig.skeleton.get_clip_duration(lucienne.animation)
            if duration > 1e-6:
                if lucienne.animation_loop:
                    lucienne.animation_time = math.fmod(lucienne.animation_time, duration)
                else:
                    lucienne.animation_time = min(lucienne.animation_time, duration)

    def _spawn_lucienne_in_scene(self) -> None:
        if "lucienne" not in self._character_rigs:
            return
        spawn = self.scene.markers.get("SPAWN")
        if spawn is not None:
            tf = Transform(
                position=glm.vec3(spawn.position),
                rotation=glm.quat(spawn.rotation),
                scale=glm.vec3(spawn.scale),
            )
        else:
            tf = Transform()
        clip_name = (
            self._lucienne_clips[self._lucienne_clip_index]
            if self._lucienne_clips
            else self._character_rigs["lucienne"].default_animation
        )
        self.scene.characters["lucienne"] = CharacterState(
            name="lucienne",
            transform=tf,
            visible=True,
            animation=clip_name,
            animation_time=0.0,
            animation_loop=True,
        )

    def _cycle_lucienne_clip(self, step: int) -> None:
        if not self._lucienne_clips:
            return
        lucienne = self.scene.characters.get("lucienne")
        if lucienne is None:
            return
        self._lucienne_clip_index = (self._lucienne_clip_index + step) % len(self._lucienne_clips)
        lucienne.animation = self._lucienne_clips[self._lucienne_clip_index]
        lucienne.animation_time = 0.0
        self._print_lucienne_animation()

    def _print_lucienne_animation(self) -> None:
        lucienne = self.scene.characters.get("lucienne")
        rig = self._character_rigs.get("lucienne")
        if lucienne is None or rig is None:
            return
        dur = rig.skeleton.get_clip_duration(lucienne.animation)
        status = "PAUSED" if self._anim_paused else "PLAY"
        print(
            f"[Anim] lucienne -> {lucienne.animation} "
            f"({self._lucienne_clip_index + 1}/{len(self._lucienne_clips)}, {dur:.2f}s) [{status}]"
        )

    def _print_selected_object(self) -> None:
        name = self.selected_object_name
        if not name or name not in self.scene.objects:
            return
        obj = self.scene.objects[name]
        variants = self.resources.variants_by_target.get(name, []) if self.resources else []
        paint_mode = obj.extras.get("paint_mode", "-")
        accepts = obj.extras.get("accepts", "-")
        print(
            f"[Select] {name} | visible={obj.visible} state={obj.state.value} "
            f"color={obj.painted_color.value} mode={paint_mode} accepts={accepts} "
            f"glow={obj.glow_visible} highlighted={obj.highlighted} "
            f"pos=({obj.transform.position.x:.1f}, {obj.transform.position.y:.1f}, {obj.transform.position.z:.1f}) "
            f"variants={variants}"
        )

    def _update_title(self, dt: float) -> None:
        self._title_timer += dt
        if self._title_timer < 0.25:
            return
        self._title_timer = 0.0
        pos = self.scene.camera.position
        lock_label = "LOCKED" if self.window.cursor_locked else "FREE"
        dbg_label = "F1:ON" if self.debug_overlay.enabled else "F1:OFF"
        ui_label = f"F2:{self.mock_ui.mode.upper()}"
        sel_label = self.selected_object_name or "-"
        lucienne = self.scene.characters.get("lucienne")
        if lucienne is not None:
            anim_label = f"{lucienne.animation}[P]" if self._anim_paused else lucienne.animation
        else:
            anim_label = "-"
        self.window.set_title(
            f"Grisaille Sandbox [{self.scene.level_id}] | "
            f"{self.window.fps:5.1f} FPS | "
            f"DC:{self._last_stats.draw_calls}+{self._last_ui_stats.draw_calls} | "
            f"Anim:{anim_label} | "
            f"Sat:{self.scene.level_saturation:.2f} {dbg_label} {ui_label} | "
            f"Sel:{sel_label} | Cam({pos.x:+.1f},{pos.y:+.1f},{pos.z:+.1f}) | {lock_label}"
        )

    @staticmethod
    def _print_controls() -> None:
        print("Grisaille Sandbox (Foundation — Grisaille states, highlight ring, Lucienne skinning, 2D UI)")
        print("  1 / 2 / 3 / 4      : Load level L1 / L2 / L3 / F")
        print("  0                  : Load Phase 1 calibration scene")
        print("  Tab / Shift+Tab    : Cycle selected interactive object (F to focus camera)")
        print("  C / X / H          : Cycle state / painted color / toggle highlight ring")
        print("  [ / ] / Space      : Cycle / pause Lucienne skeletal animation clip")
        print("  - / = (hold)       : Sweep global level_saturation (0.0 grisaille -> 1.0 closure)")
        print("  F1                 : Toggle debug wireframe (COL_*, TRIGGER_*, LIGHT_*, markers)")
        print("  F2                 : Cycle 2D UI test overlay (OFF -> HUD -> NOTE & Fonts)")
        print("  WASD / Q E / Shift : Free-Cam move / down-up / speed boost")
        print("  RMB (hold) or M    : Lock / unlock mouse look")
        print("  Scroll wheel       : Adjust Free-Cam speed")
        print("  R                  : Reset camera to level SPAWN")
        print("  F11                : Toggle fullscreen")
        print("  F12                : Save diagnostic capture (debug_captures/capture_XXXX.png+.json)")
        print("  Esc                : Unlock cursor / Exit")


def main() -> None:
    parser = argparse.ArgumentParser(description="Grisaille Track A Sandbox")
    parser.add_argument(
        "--level",
        default="L1",
        choices=["L1", "L2", "L3", "F", "CAL"],
        help="Initial level to load (default: L1)",
    )
    args = parser.parse_args()
    app = SandboxApp(initial_level=args.level)
    app.run()


if __name__ == "__main__":
    main()
