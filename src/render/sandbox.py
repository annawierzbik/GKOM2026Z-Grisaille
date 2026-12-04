"""Track A standalone sandbox: Free-Cam, calibration 3D scene, and F12 PNG+JSON capture.

Run with:
    python -m src.render.sandbox
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from pyglm import glm

from src.core.input_state import InputState
from src.core.scene import CameraState, LevelScene, WorldObject
from src.core.types import Color, ObjectState, Transform
from src.render.window import Window

if TYPE_CHECKING:
    import moderngl

# Standard GLFW integer key / mouse-button codes (kept here so CPU tests need no GLFW import).
KEY_W = 87
KEY_A = 65
KEY_S = 83
KEY_D = 68
KEY_Q = 81
KEY_E = 69
KEY_M = 77
KEY_R = 82
KEY_ESCAPE = 256
KEY_F11 = 300
KEY_F12 = 301
KEY_LEFT_SHIFT = 340
KEY_RIGHT_SHIFT = 344
MOUSE_BUTTON_RIGHT = 1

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

# Temporary Phase 1 flat-shaded calibration mesh shader (replaced by mesh_basic / grisaille in Ph 2-3).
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
    pitch_deg: float = -22.0
    move_speed: float = 6.0
    fast_multiplier: float = 3.0
    sensitivity: float = 0.14
    fov_deg: float = 60.0
    near: float = 0.1
    far: float = 250.0

    @classmethod
    def default(cls) -> FreeCamera:
        return cls(position=glm.vec3(0.0, 4.2, 10.5), yaw_deg=-90.0, pitch_deg=-20.0)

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
        self.move_speed = max(0.5, min(60.0, self.move_speed * factor))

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

    return {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "level_id": scene.level_id,
        "fps": round(float(fps), 2),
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
            "character_count": len(scene.characters),
        },
        "selected_object": selected_info,
        "animations": animations,
    }


def save_diagnostic_capture(
    window: Window,
    scene: LevelScene,
    free_cam: FreeCamera,
    *,
    capture_dir: Path = DEFAULT_CAPTURE_DIR,
    selected_object_name: str | None = None,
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
            # Draw negative half of X and Z axes in muted grey; positive halves are colored RGB axes.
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
        # +Z front
        ((0.0, 0.0, 1.0), ((-0.5, -0.5, 0.5), (0.5, -0.5, 0.5), (0.5, 0.5, 0.5), (-0.5, 0.5, 0.5))),
        # -Z back
        ((0.0, 0.0, -1.0), ((0.5, -0.5, -0.5), (-0.5, -0.5, -0.5), (-0.5, 0.5, -0.5), (0.5, 0.5, -0.5))),
        # +X right
        ((1.0, 0.0, 0.0), ((0.5, -0.5, 0.5), (0.5, -0.5, -0.5), (0.5, 0.5, -0.5), (0.5, 0.5, 0.5))),
        # -X left
        ((-1.0, 0.0, 0.0), ((-0.5, -0.5, -0.5), (-0.5, -0.5, 0.5), (-0.5, 0.5, 0.5), (-0.5, 0.5, -0.5))),
        # +Y top
        ((0.0, 1.0, 0.0), ((-0.5, 0.5, 0.5), (0.5, 0.5, 0.5), (0.5, 0.5, -0.5), (-0.5, 0.5, -0.5))),
        # -Y bottom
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

    # Central rotating reference plinth (neutral grisaille grey).
    scene.objects["CAL_center_grey"] = WorldObject(
        name="CAL_center_grey",
        transform=Transform(
            position=glm.vec3(0.0, 1.0, 0.0),
            scale=glm.vec3(1.2, 1.2, 1.2),
        ),
        state=ObjectState.GREY,
        painted_color=Color.NONE,
    )

    # Semicircle of the 6 game colours (primaries + mixes) at 4.5 m radius.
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
        angle_deg = -150.0 + idx * 24.0  # arc in front of default camera (along -Z)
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

    def render(self, scene: LevelScene, aspect_ratio: float) -> None:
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

        # 1. Ground grid + world axes (use .to_bytes() — PyGLM column-major OpenGL layout)
        self._line_prog["u_model"].write(identity.to_bytes())
        self._line_prog["u_view"].write(view.to_bytes())
        self._line_prog["u_proj"].write(proj.to_bytes())
        self._grid_vao.render(moderngl.LINES)

        # 2. Calibration cubes from LevelScene.objects
        self._mesh_prog["u_view"].write(view.to_bytes())
        self._mesh_prog["u_proj"].write(proj.to_bytes())
        self._mesh_prog["u_camera_pos"].write(cam.position.to_bytes())

        for obj in scene.objects.values():
            if not obj.visible:
                continue
            model = obj.transform.matrix()
            rgb = PALETTE_RGB.get(obj.painted_color, PALETTE_RGB[Color.NONE])
            self._mesh_prog["u_model"].write(model.to_bytes())
            self._mesh_prog["u_color"].value = rgb
            self._cube_vao.render(moderngl.TRIANGLES)

    def release(self) -> None:
        self._grid_vao.release()
        self._grid_vbo.release()
        self._cube_vao.release()
        self._cube_vbo.release()
        self._line_prog.release()
        self._mesh_prog.release()


class SandboxApp:
    """Standalone Track A test harness driving Window, FreeCamera, and LevelScene."""

    def __init__(
        self,
        *,
        width: int = 1280,
        height: int = 720,
        visible: bool = True,
        capture_dir: Path = DEFAULT_CAPTURE_DIR,
    ) -> None:
        self.window = Window(
            width=width,
            height=height,
            title="Grisaille Sandbox",
            visible=visible,
        )
        self.capture_dir = capture_dir
        self.scene = build_calibration_scene()
        self.free_cam = FreeCamera.default()
        self.free_cam.sync_to_scene_camera(self.scene.camera)
        self.renderer = CalibrationRenderer(self.window.ctx)

        self._persistent_cursor_lock = False
        self._elapsed_time = 0.0
        self._title_timer = 0.0
        self._last_mouse_virtual = (0.0, 0.0)

    def step_frame(self, dt: float | None = None) -> None:
        """Execute a single input -> update -> render -> swap frame."""
        frame_dt = self.window.tick() if dt is None else dt
        self._elapsed_time += frame_dt
        inp = self.window.poll_input()
        self._last_mouse_virtual = (inp.mouse_x, inp.mouse_y)

        self._handle_actions(inp)
        self._update_scene(inp, frame_dt)

        if not self.window.is_minimized:
            self.window.sync_viewport()
            self.renderer.render(self.scene, self.window.aspect_ratio)

            if KEY_F12 in inp.keys_pressed:
                png_path, json_path = save_diagnostic_capture(
                    self.window,
                    self.scene,
                    self.free_cam,
                    capture_dir=self.capture_dir,
                    selected_object_name="CAL_center_grey",
                )
                print(f"[F12] Saved capture: {png_path.name} + {json_path.name}")

            self.window.swap_buffers()

        self._update_title(frame_dt)

    def run(self) -> None:
        self._print_controls()
        try:
            while not self.window.should_close:
                self.step_frame()
        finally:
            self.close()

    def close(self) -> None:
        self.renderer.release()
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

        if KEY_M in inp.keys_pressed:
            self._persistent_cursor_lock = not self._persistent_cursor_lock

        if KEY_R in inp.keys_pressed:
            self.free_cam.reset()

        rmb_held = MOUSE_BUTTON_RIGHT in inp.mouse_down
        want_lock = self._persistent_cursor_lock or rmb_held
        self.window.set_cursor_locked(want_lock)

    def _update_scene(self, inp: InputState, dt: float) -> None:
        self.free_cam.update(inp, dt, look_active=self.window.cursor_locked)
        self.free_cam.sync_to_scene_camera(self.scene.camera)

        # Gentle rotation on the central grey cube to confirm frame pacing & lighting.
        center = self.scene.objects.get("CAL_center_grey")
        if center is not None:
            angle = self._elapsed_time * 0.6
            center.transform.rotation = glm.angleAxis(angle, glm.vec3(0.0, 1.0, 0.0))

    def _update_title(self, dt: float) -> None:
        self._title_timer += dt
        if self._title_timer < 0.25:
            return
        self._title_timer = 0.0
        pos = self.scene.camera.position
        mx, my = self._last_mouse_virtual
        lock_label = "LOCKED" if self.window.cursor_locked else "FREE"
        self.window.set_title(
            f"Grisaille Sandbox [{self.scene.level_id}] | "
            f"{self.window.fps:5.1f} FPS | "
            f"Cam ({pos.x:+.1f}, {pos.y:+.1f}, {pos.z:+.1f}) | "
            f"Mouse1080 ({mx:6.1f}, {my:6.1f}) | "
            f"Cursor: {lock_label}"
        )

    @staticmethod
    def _print_controls() -> None:
        print("Grisaille Sandbox (Phase 1 — Calibration)")
        print("  WASD / Q E / Shift : Free-Cam move / down-up / speed boost")
        print("  RMB (hold) or M    : Lock / unlock mouse look")
        print("  Scroll wheel       : Adjust Free-Cam speed")
        print("  R                  : Reset camera")
        print("  F11                : Toggle fullscreen")
        print("  F12                : Save diagnostic capture (debug_captures/capture_XXXX.png+.json)")
        print("  Esc                : Unlock cursor / Exit")


def main() -> None:
    app = SandboxApp()
    app.run()


if __name__ == "__main__":
    main()
