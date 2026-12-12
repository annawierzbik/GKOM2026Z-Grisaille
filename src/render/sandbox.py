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
from src.core.scene import CameraState, LevelScene, WorldObject
from src.core.types import Color, ObjectState, Transform
from src.render.glb_loader import LEVEL_GLB_PATHS, GPUResources, load_level_glb
from src.render.renderer3d import DebugOverlayFlags, Renderer3D, RenderStats
from src.render.window import Window

if TYPE_CHECKING:
    import moderngl

# Standard GLFW integer key / mouse-button codes (kept here so CPU tests need no GLFW import).
KEY_MINUS = 45
KEY_0 = 48
KEY_1 = 49
KEY_2 = 50
KEY_3 = 51
KEY_4 = 52
KEY_EQUAL = 61
KEY_A = 65
KEY_B = 66
KEY_C = 67
KEY_D = 68
KEY_E = 69
KEY_F = 70
KEY_G = 71
KEY_H = 72
KEY_K = 75
KEY_L = 76
KEY_M = 77
KEY_N = 78
KEY_Q = 81
KEY_R = 82
KEY_S = 83
KEY_W = 87
KEY_X = 88
KEY_ESCAPE = 256
KEY_TAB = 258
KEY_F1 = 290
KEY_F11 = 300
KEY_F12 = 301
KEY_LEFT_SHIFT = 340
KEY_RIGHT_SHIFT = 344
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

_LIGHT_MODES: tuple[str, ...] = ("DEFAULT", "ALL_ON", "ALL_OFF")
_SKY_FOG_MODES: tuple[tuple[str, bool, bool], ...] = (
    ("SKY+FOG", True, True),
    ("SKY_ONLY", True, False),
    ("OFF", False, False),
)
_DARKNESS_FOG_LEVELS: tuple[float, ...] = (0.0, 0.45, 0.85, 1.0)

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
    normal_mapping: bool = True,
    light_mode: str = "DEFAULT",
    skybox_enabled: bool = True,
    fog_enabled: bool = True,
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
        "normal_mapping": normal_mapping,
        "light_mode": light_mode,
        "skybox_enabled": skybox_enabled,
        "fog_enabled": fog_enabled,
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
    normal_mapping: bool = True,
    light_mode: str = "DEFAULT",
    skybox_enabled: bool = True,
    fog_enabled: bool = True,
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
        normal_mapping=normal_mapping,
        light_mode=light_mode,
        skybox_enabled=skybox_enabled,
        fog_enabled=fog_enabled,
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


class SandboxApp:
    """Standalone Track A test harness driving Window, FreeCamera, glb_loader, and Renderer3D."""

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

        self._renderer3d = Renderer3D(self.window.ctx)
        self._cal_renderer = CalibrationRenderer(self.window.ctx)
        self.resources: GPUResources | None = None
        self.scene: LevelScene = build_calibration_scene()

        self._spawn_pose: tuple[glm.vec3, float, float] = (
            glm.vec3(self.free_cam.position),
            self.free_cam.yaw_deg,
            self.free_cam.pitch_deg,
        )
        self._selectable_names: list[str] = []
        self._selected_index: int = -1
        self._last_stats = RenderStats()
        self._normal_mapping = True
        self._light_mode_index = 0
        self._sky_fog_mode_index = 0
        self._darkness_fog_index = 0
        self._initial_light_states: dict[str, bool] = {}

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
            print(
                f"[Level] Loaded {normalized} in {dt_ms:.0f} ms | "
                f"objects={len(self.scene.objects)}, colliders={len(self.scene.colliders)}, "
                f"lights={len(self.scene.lights)}, triggers={len(self.scene.triggers)}, "
                f"markers={len(self.scene.markers)}, variants={len(self.resources.variants)}, "
                f"glows={len(self.resources.glow_meshes)}, chars={len(self.scene.characters)}"
            )

        self._initial_light_states = {name: light.enabled for name, light in self.scene.lights.items()}
        self._light_mode_index = 0
        self._darkness_fog_index = 0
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
                _, skybox_on, fog_on = _SKY_FOG_MODES[self._sky_fog_mode_index]
                self._last_stats = self._renderer3d.render(
                    self.scene,
                    self.resources,
                    self.window.aspect_ratio,
                    elapsed_time=self._elapsed_time,
                    normal_mapping=self._normal_mapping,
                    skybox_enabled=skybox_on,
                    fog_enabled=fog_on,
                    debug_overlay=self.debug_overlay,
                    selected_object_name=self.selected_object_name,
                )
            else:
                self._last_stats = self._cal_renderer.render(self.scene, self.window.aspect_ratio)

            if KEY_F12 in inp.keys_pressed:
                _, skybox_on, fog_on = _SKY_FOG_MODES[self._sky_fog_mode_index]
                png_path, json_path = save_diagnostic_capture(
                    self.window,
                    self.scene,
                    self.free_cam,
                    capture_dir=self.capture_dir,
                    selected_object_name=self.selected_object_name,
                    debug_overlay=self.debug_overlay.enabled,
                    normal_mapping=self._normal_mapping,
                    light_mode=_LIGHT_MODES[self._light_mode_index],
                    skybox_enabled=skybox_on,
                    fog_enabled=fog_on,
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

        if KEY_G in inp.keys_pressed and self.selected_object_name:
            obj = self.scene.objects.get(self.selected_object_name)
            if obj is not None:
                obj.glow_visible = not obj.glow_visible
                self._print_selected_object()

        if KEY_H in inp.keys_pressed and self.selected_object_name:
            obj = self.scene.objects.get(self.selected_object_name)
            if obj is not None:
                obj.highlighted = not obj.highlighted
                self._print_selected_object()

        if KEY_L in inp.keys_pressed and self.scene.lights:
            self._light_mode_index = (self._light_mode_index + 1) % len(_LIGHT_MODES)
            mode = _LIGHT_MODES[self._light_mode_index]
            for name, light in self.scene.lights.items():
                if mode == "DEFAULT":
                    light.enabled = self._initial_light_states.get(name, True)
                elif mode == "ALL_ON":
                    light.enabled = True
                else:
                    light.enabled = False
            enabled_cnt = sum(1 for light in self.scene.lights.values() if light.enabled)
            print(f"[L] Light mode: {mode} ({enabled_cnt}/{len(self.scene.lights)} enabled)")

        if KEY_N in inp.keys_pressed:
            self._normal_mapping = not self._normal_mapping
            print(f"[N] Normal mapping: {'ON' if self._normal_mapping else 'OFF'}")

        if KEY_B in inp.keys_pressed:
            self._sky_fog_mode_index = (self._sky_fog_mode_index + 1) % len(_SKY_FOG_MODES)
            label, sky_on, fog_on = _SKY_FOG_MODES[self._sky_fog_mode_index]
            print(f"[B] Skybox/Edge fog: {label} (skybox={'ON' if sky_on else 'OFF'}, fog={'ON' if fog_on else 'OFF'})")

        if KEY_K in inp.keys_pressed:
            self._darkness_fog_index = (self._darkness_fog_index + 1) % len(_DARKNESS_FOG_LEVELS)
            self.scene.darkness_fog_density = _DARKNESS_FOG_LEVELS[self._darkness_fog_index]
            print(f"[K] Darkness-zone fog density: {self.scene.darkness_fog_density:.2f}")

        if KEY_M in inp.keys_pressed:
            self._persistent_cursor_lock = not self._persistent_cursor_lock

        if KEY_R in inp.keys_pressed:
            self.free_cam.set_pose(*self._spawn_pose)

        rmb_held = MOUSE_BUTTON_RIGHT in inp.mouse_down
        want_lock = self._persistent_cursor_lock or rmb_held
        self.window.set_cursor_locked(want_lock)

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
        nm_label = "NM:ON" if self._normal_mapping else "NM:OFF"
        sky_label = _SKY_FOG_MODES[self._sky_fog_mode_index][0]
        sel_label = self.selected_object_name or "-"
        self.window.set_title(
            f"Grisaille Sandbox [{self.scene.level_id}] | "
            f"{self.window.fps:5.1f} FPS | "
            f"DC:{self._last_stats.draw_calls} L:{self._last_stats.active_lights}/{len(self.scene.lights)} | "
            f"Sat:{self.scene.level_saturation:.2f} Dark:{self.scene.darkness_fog_density:.2f} "
            f"{sky_label} {nm_label} {dbg_label} | "
            f"Sel:{sel_label} | Cam({pos.x:+.1f},{pos.y:+.1f},{pos.z:+.1f}) | {lock_label}"
        )

    @staticmethod
    def _print_controls() -> None:
        print("Grisaille Sandbox (Phase 3 — Grisaille + Skybox + Fog + Glow + Highlight Billboard)")
        print("  1 / 2 / 3 / 4      : Load level L1 / L2 / L3 / F")
        print("  0                  : Load Phase 1 calibration scene")
        print("  Tab / Shift+Tab    : Cycle selected interactive object (F to focus camera)")
        print("  C / X / G / H      : Cycle state / painted color / toggle *_glow / toggle highlight ring")
        print("  - / = (hold)       : Sweep global level_saturation (0.0 grisaille -> 1.0 closure)")
        print("  L / N              : Cycle dynamic lights / toggle Normal Mapping ON-OFF")
        print("  B / K              : Cycle Skybox+Edge Fog mode / Darkness-zone black fog (0 -> 1)")
        print("  F1                 : Toggle debug wireframe (COL_*, TRIGGER_*, LIGHT_*, markers)")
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
