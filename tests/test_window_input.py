"""Unit tests for Phase 1 window/input mapping, FreeCamera, and capture metadata."""

from __future__ import annotations

from pathlib import Path

import pytest
from pyglm import glm

from src.core.input_state import InputState
from src.core.scene import CameraState, CharacterState
from src.render.sandbox import (
    KEY_D,
    KEY_E,
    KEY_LEFT_SHIFT,
    KEY_W,
    FreeCamera,
    build_calibration_scene,
    build_capture_metadata,
    next_capture_stem,
)
from src.render.window import (
    VIRTUAL_HEIGHT,
    VIRTUAL_WIDTH,
    InputTracker,
    compute_ui_viewport,
    window_to_virtual_coords,
)


class TestUIViewportAndMouseMapping:
    def test_exact_16_9_full_hd(self) -> None:
        vp = compute_ui_viewport(1920, 1080)
        assert vp.x == pytest.approx(0.0)
        assert vp.y == pytest.approx(0.0)
        assert vp.width == pytest.approx(1920.0)
        assert vp.height == pytest.approx(1080.0)
        assert vp.scale == pytest.approx(1.0)

        assert window_to_virtual_coords(0, 0, 1920, 1080) == pytest.approx((0.0, 0.0))
        assert window_to_virtual_coords(960, 540, 1920, 1080) == pytest.approx((960.0, 540.0))
        assert window_to_virtual_coords(1920, 1080, 1920, 1080) == pytest.approx((1920.0, 1080.0))

    def test_scaled_16_9_hd_window(self) -> None:
        vp = compute_ui_viewport(1280, 720)
        assert vp.x == pytest.approx(0.0)
        assert vp.y == pytest.approx(0.0)
        assert vp.scale == pytest.approx(1280.0 / 1920.0)

        assert window_to_virtual_coords(640, 360, 1280, 720) == pytest.approx((960.0, 540.0))
        assert window_to_virtual_coords(1280, 720, 1280, 720) == pytest.approx(
            (VIRTUAL_WIDTH, VIRTUAL_HEIGHT)
        )

    def test_ultrawide_pillarboxing(self) -> None:
        # 2560x1080 -> centered 1920x1080 area starts at x = 320, y = 0, scale = 1.0
        vp = compute_ui_viewport(2560, 1080)
        assert vp.x == pytest.approx(320.0)
        assert vp.y == pytest.approx(0.0)
        assert vp.width == pytest.approx(1920.0)
        assert vp.height == pytest.approx(1080.0)
        assert vp.scale == pytest.approx(1.0)

        # Left/right edges of centered 16:9 UI area
        assert window_to_virtual_coords(320, 0, 2560, 1080) == pytest.approx((0.0, 0.0))
        assert window_to_virtual_coords(2240, 1080, 2560, 1080) == pytest.approx((1920.0, 1080.0))
        # Center stays at (960, 540)
        assert window_to_virtual_coords(1280, 540, 2560, 1080) == pytest.approx((960.0, 540.0))
        # Left pillarbox margin maps to negative virtual X unless clamped
        assert window_to_virtual_coords(160, 540, 2560, 1080) == pytest.approx((-160.0, 540.0))
        assert window_to_virtual_coords(160, 540, 2560, 1080, clamp=True) == pytest.approx(
            (0.0, 540.0)
        )

    def test_tall_4_3_letterboxing(self) -> None:
        # 1600x1200 -> 16:9 area is 1600x900 centered vertically (y offset = 150)
        vp = compute_ui_viewport(1600, 1200)
        assert vp.x == pytest.approx(0.0)
        assert vp.y == pytest.approx(150.0)
        assert vp.width == pytest.approx(1600.0)
        assert vp.height == pytest.approx(900.0)
        assert vp.scale == pytest.approx(1600.0 / 1920.0)

        assert window_to_virtual_coords(0, 150, 1600, 1200) == pytest.approx((0.0, 0.0))
        assert window_to_virtual_coords(1600, 1050, 1600, 1200) == pytest.approx((1920.0, 1080.0))
        assert window_to_virtual_coords(800, 600, 1600, 1200) == pytest.approx((960.0, 540.0))
        # Top letterbox band has negative virtual Y
        vx, vy = window_to_virtual_coords(800, 75, 1600, 1200)
        assert vx == pytest.approx(960.0)
        assert vy < 0.0

    def test_minimized_zero_size_is_safe(self) -> None:
        vp = compute_ui_viewport(0, 0)
        assert vp.scale == 0.0
        assert window_to_virtual_coords(100, 100, 0, 0) == (0.0, 0.0)
        assert window_to_virtual_coords(100, 100, 1280, 0) == (0.0, 0.0)


class TestInputTracker:
    def test_key_press_edge_and_repeat_ignored(self) -> None:
        tracker = InputTracker()

        tracker.begin_poll()
        tracker.on_key(KEY_W, pressed=True, is_repeat=False)
        s1 = tracker.snapshot(640, 360, 1280, 720)
        assert KEY_W in s1.keys_down
        assert KEY_W in s1.keys_pressed

        # Next frame with OS key repeat: stays in keys_down, NOT in keys_pressed.
        tracker.begin_poll()
        tracker.on_key(KEY_W, pressed=True, is_repeat=True)
        s2 = tracker.snapshot(640, 360, 1280, 720)
        assert KEY_W in s2.keys_down
        assert KEY_W not in s2.keys_pressed

        # Release frame
        tracker.begin_poll()
        tracker.on_key(KEY_W, pressed=False)
        s3 = tracker.snapshot(640, 360, 1280, 720)
        assert KEY_W not in s3.keys_down
        assert KEY_W not in s3.keys_pressed

    def test_mouse_buttons_delta_scroll_and_reset(self) -> None:
        tracker = InputTracker()

        tracker.begin_poll()
        tracker.on_cursor_move(100.0, 200.0)
        tracker.on_cursor_move(115.0, 190.0)
        tracker.on_mouse_button(0, pressed=True)
        tracker.on_scroll(2.0)
        s1 = tracker.snapshot(115.0, 190.0, 1920, 1080)
        assert s1.mouse_dx == pytest.approx(15.0)
        assert s1.mouse_dy == pytest.approx(-10.0)
        assert s1.scroll_y == pytest.approx(2.0)
        assert 0 in s1.mouse_pressed
        assert 0 in s1.mouse_down
        assert 0 not in s1.mouse_released

        # Resetting reference prevents a jump on cursor lock toggle
        tracker.reset_cursor_reference()
        tracker.begin_poll()
        tracker.on_cursor_move(960.0, 540.0)
        tracker.on_mouse_button(0, pressed=False)
        s2 = tracker.snapshot(960.0, 540.0, 1920, 1080)
        assert s2.mouse_dx == pytest.approx(0.0)
        assert s2.mouse_dy == pytest.approx(0.0)
        assert 0 not in s2.mouse_down
        assert 0 in s2.mouse_released


class TestFreeCameraAndCapture:
    def test_free_camera_movement_and_pitch_clamp(self) -> None:
        cam = FreeCamera(position=glm.vec3(0.0, 0.0, 0.0), yaw_deg=-90.0, pitch_deg=0.0, move_speed=10.0)
        assert glm.all(glm.epsilonEqual(cam.forward, glm.vec3(0.0, 0.0, -1.0), 1e-5))
        assert glm.all(glm.epsilonEqual(cam.right, glm.vec3(1.0, 0.0, 0.0), 1e-5))

        # Move forward (+W) with Shift boost (3x) for 0.5 s => -15 m on Z
        inp = InputState(keys_down={KEY_W, KEY_LEFT_SHIFT})
        cam.update(inp, dt=0.5, look_active=False)
        assert cam.position.z == pytest.approx(-15.0, abs=1e-4)

        # Diagonal strafe + up should be normalized so speed stays constant
        cam.position = glm.vec3(0.0)
        inp_diag = InputState(keys_down={KEY_D, KEY_E})
        cam.update(inp_diag, dt=1.0, look_active=False)
        assert glm.length(cam.position) == pytest.approx(10.0, abs=1e-4)

        # Pitch clamping prevents gimbal flip
        cam.apply_look(dx=0.0, dy=-10000.0)
        assert cam.pitch_deg == pytest.approx(89.0)
        cam.apply_look(dx=0.0, dy=10000.0)
        assert cam.pitch_deg == pytest.approx(-89.0)

        # Sync writes position and look target into CameraState
        scene_cam = CameraState()
        cam.sync_to_scene_camera(scene_cam)
        assert glm.all(glm.epsilonEqual(scene_cam.position, cam.position, 1e-5))
        assert glm.length(scene_cam.target - scene_cam.position) == pytest.approx(1.0, abs=1e-5)

    def test_capture_stem_increments_and_metadata_schema(self, tmp_path: Path) -> None:
        assert next_capture_stem(tmp_path).name == "capture_0001"
        (tmp_path / "capture_0001.png").write_bytes(b"png")
        (tmp_path / "capture_0003.json").write_text("{}", encoding="utf-8")
        assert next_capture_stem(tmp_path).name == "capture_0004"

        scene = build_calibration_scene()
        scene.characters["lucienne"] = CharacterState(name="lucienne", animation="walk", animation_time=1.25)
        meta = build_capture_metadata(
            scene,
            fps=60.0,
            window_size=(1280, 720),
            framebuffer_size=(1280, 720),
            fullscreen=False,
            cursor_locked=True,
            ui_viewport=(0.0, 0.0, 1280.0, 720.0),
            camera_yaw_deg=-90.0,
            camera_pitch_deg=-20.0,
            selected_object_name="CAL_yellow",
        )
        assert meta["level_id"] == "CALIBRATION"
        assert meta["fps"] == 60.0
        assert meta["window"]["framebuffer_size"] == [1280, 720]
        assert meta["selected_object"]["name"] == "CAL_yellow"
        assert meta["selected_object"]["painted_color"] == "yellow"
        assert meta["animations"]["lucienne"]["animation"] == "walk"
        assert meta["scene"]["object_count"] == 7
