"""Unit and headless GPU tests for Phase 3.2 cubemap skybox, map-edge fog, and darkness fog."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from src.render.renderer3d import (
    SKYBOX_FACE_ORDER,
    build_skybox_cube_vertices,
    get_level_fog_preset,
    load_skybox_cubemap_cpu,
    skybox_face_paths,
)


class TestPureCPUSkyboxAndFog:
    def test_no_opengl_imported(self) -> None:
        assert "moderngl" not in sys.modules
        assert "glfw" not in sys.modules

    @pytest.mark.parametrize("level_id", ["L1", "L2", "L3", "F"])
    def test_skybox_face_paths_and_fog_presets_exist(self, level_id: str) -> None:
        paths = skybox_face_paths(level_id)
        assert paths is not None
        assert len(paths) == 6
        assert [p.stem for p in paths] == [f"sky_{face}" for face in SKYBOX_FACE_ORDER]
        assert all(p.is_file() for p in paths)

        fog = get_level_fog_preset(level_id)
        assert 0.0 < fog.start < fog.end
        assert 0.0 < fog.max_opacity <= 1.0
        assert all(0.0 <= c <= 1.0 for c in fog.color_srgb)

    def test_unknown_level_returns_none_skybox_and_default_fog(self) -> None:
        assert skybox_face_paths("CALIBRATION") is None
        assert load_skybox_cubemap_cpu("CALIBRATION") is None
        fog = get_level_fog_preset("CALIBRATION")
        assert fog.end > fog.start > 0.0

    def test_load_skybox_cubemap_cpu_dimensions_and_byte_size(self) -> None:
        loaded = load_skybox_cubemap_cpu("L1")
        assert loaded is not None
        face_size, raw_rgb = loaded
        assert face_size == 1024
        assert len(raw_rgb) == 6 * face_size * face_size * 3

    def test_skybox_cube_geometry_layout(self) -> None:
        verts = build_skybox_cube_vertices()
        assert verts.shape == (36, 3)
        assert verts.dtype == np.float32
        assert np.all(np.abs(verts) == 1.0)


class TestSkyboxAndFogGPU:
    def test_skybox_edge_fog_and_darkness_fog_headless_gpu(self) -> None:
        """Verify skybox.vert/.frag compile, render across L1 & F, and both fog modes act on pixels."""
        script = """
import numpy as np
from src.render.glb_loader import LEVEL_GLB_PATHS, load_level_glb
from src.render.renderer3d import Renderer3D
from src.render.sandbox import FreeCamera, camera_pose_for_level
from src.render.window import Window

def capture_rgb(win: Window) -> np.ndarray:
    arr = np.asarray(win.capture_framebuffer(), dtype=np.float32)
    _ = win.ctx.error
    return arr

def assert_no_gl_error(win: Window) -> None:
    err = win.ctx.error
    assert err == "GL_NO_ERROR", err

win = Window(width=320, height=180, visible=False)
try:
    renderer = Renderer3D(win.ctx)
    try:
        # --- L1: skybox vs no-skybox, edge fog vs no-fog, darkness fog 0 -> 1 ---
        scene, res = load_level_glb(win.ctx, LEVEL_GLB_PATHS["L1"])
        try:
            cam = FreeCamera.default()
            cam.set_pose(*camera_pose_for_level(scene))
            cam.pitch_deg = -4.0  # show both skybox + far trees/wall + foreground grass
            cam.sync_to_scene_camera(scene.camera)

            # 1. Skybox ON vs OFF: upper sky strip must be much brighter & detailed with L1 skybox.
            renderer.render(scene, res, win.aspect_ratio, skybox_enabled=True, fog_enabled=True)
            assert_no_gl_error(win)
            img_sky_fog = capture_rgb(win)

            renderer.render(scene, res, win.aspect_ratio, skybox_enabled=False, fog_enabled=True)
            assert_no_gl_error(win)
            img_no_sky = capture_rgb(win)

            top_sky = img_sky_fog[:40, :, :]
            top_clear = img_no_sky[:40, :, :]
            assert top_sky.mean() > top_clear.mean() + 60.0, (top_sky.mean(), top_clear.mean())

            # 2. Edge fog ON vs OFF: mid/far band (wall, trees, gazebo) must shift toward misty horizon.
            renderer.render(scene, res, win.aspect_ratio, skybox_enabled=True, fog_enabled=False)
            assert_no_gl_error(win)
            img_no_fog = capture_rgb(win)
            far_band_diff = np.abs(img_sky_fog[45:115, :, :] - img_no_fog[45:115, :, :]).mean()
            assert far_band_diff > 4.0, f"Edge fog had too little visual effect: {far_band_diff}"

            # 3. Darkness-zone black fog (0.0 -> 1.0): must strongly darken both scene AND skybox.
            scene.darkness_fog_density = 1.0
            renderer.render(scene, res, win.aspect_ratio, skybox_enabled=True, fog_enabled=True)
            assert_no_gl_error(win)
            img_dark = capture_rgb(win)
            assert img_dark.mean() < img_sky_fog.mean() * 0.25, (img_dark.mean(), img_sky_fog.mean())
            assert img_dark[:40, :, :].mean() < 25.0, f"Skybox was not darkened by darkness fog: {img_dark[:40].mean()}"
        finally:
            res.release()

        # --- Switch to Finale (F): verifies cubemap cache swap & release without GL errors ---
        scene_f, res_f = load_level_glb(win.ctx, LEVEL_GLB_PATHS["F"])
        try:
            cam_f = FreeCamera.default()
            cam_f.set_pose(*camera_pose_for_level(scene_f))
            cam_f.pitch_deg = 8.0
            cam_f.sync_to_scene_camera(scene_f.camera)

            renderer.render(scene_f, res_f, win.aspect_ratio, skybox_enabled=True, fog_enabled=True)
            assert_no_gl_error(win)
            img_f = capture_rgb(win)
            assert img_f.std() > 5.0
        finally:
            res_f.release()
    finally:
        renderer.release()
finally:
    win.close()
"""
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Skybox/Fog GPU test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
