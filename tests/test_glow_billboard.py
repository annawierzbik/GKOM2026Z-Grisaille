"""Unit and headless GPU tests for Phase 3.3 inverted-hull glow, highlight billboard, and all shaders."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest
from pyglm import glm

from src.core.scene import WorldObject
from src.core.types import AABB, Color, Transform
from src.render.renderer3d import (
    HIGHLIGHT_RING_PATH,
    SHADERS_DIR,
    build_billboard_quad_vertices,
    compute_glow_color_srgb,
    compute_highlight_billboard_placement,
    load_rgba_image_cpu,
)


class TestPureCPUGlowAndBillboard:
    def test_no_opengl_imported(self) -> None:
        assert "moderngl" not in sys.modules
        assert "glfw" not in sys.modules

    def test_billboard_quad_geometry_and_highlight_ring_asset(self) -> None:
        verts = build_billboard_quad_vertices()
        assert verts.shape == (6, 4)
        assert verts.dtype == np.float32
        assert verts[:, 0].min() == pytest.approx(-0.5)
        assert verts[:, 0].max() == pytest.approx(0.5)
        assert verts[:, 1].min() == pytest.approx(-0.5)
        assert verts[:, 1].max() == pytest.approx(0.5)
        assert verts[:, 2].min() == pytest.approx(0.0)
        assert verts[:, 2].max() == pytest.approx(1.0)

        assert HIGHLIGHT_RING_PATH.is_file()
        w, h, rgba = load_rgba_image_cpu(HIGHLIGHT_RING_PATH)
        assert (w, h) == (200, 200)
        assert len(rgba) == w * h * 4

    def test_glow_color_base_and_source_tint(self) -> None:
        neutral = WorldObject(name="L1_apple_1")
        base_rgb = compute_glow_color_srgb(neutral)
        assert base_rgb[0] > base_rgb[2]  # warm cream-gold

        blue_src = WorldObject(name="L3_tear", painted_color=Color.BLUE)
        blue_rgb = compute_glow_color_srgb(blue_src)
        assert blue_rgb[2] > base_rgb[2]  # shifted cooler by blue source

        extra_red = WorldObject(name="F_hearth", extras={"color": "red"})
        red_rgb = compute_glow_color_srgb(extra_red)
        assert red_rgb[0] > red_rgb[2]

    def test_highlight_billboard_placement_pulls_toward_camera_and_clamps_size(self) -> None:
        tiny = WorldObject(
            name="L3_tear",
            transform=Transform(position=glm.vec3(10.0, 1.0, -10.0)),
        )
        tiny_aabb = AABB(glm.vec3(-0.04, -0.05, -0.04), glm.vec3(0.04, 0.05, 0.04))
        cam = glm.vec3(10.0, 1.0, -7.0)  # 3 m in front (+Z)

        center, size = compute_highlight_billboard_placement(tiny, tiny.transform.matrix(), tiny_aabb, cam)
        assert size == pytest.approx(0.55)  # clamped min size for tiny objects
        assert center.z > -10.0 and center.z < -7.0  # pulled slightly toward camera

        huge = WorldObject(
            name="L1_footbridge_left",
            transform=Transform(position=glm.vec3(0.0, 0.0, 0.0)),
        )
        huge_aabb = AABB(glm.vec3(-5.0, -2.0, -5.0), glm.vec3(5.0, 2.0, 5.0))
        _, huge_size = compute_highlight_billboard_placement(huge, huge.transform.matrix(), huge_aabb, glm.vec3(0, 2, 12))
        assert huge_size == pytest.approx(2.40)  # clamped max size

    def test_all_expected_phase3_shader_files_exist(self) -> None:
        for stem in ("grisaille", "skybox", "glow", "billboard", "debug_line", "mesh_basic"):
            assert (SHADERS_DIR / f"{stem}.vert").is_file(), stem
            assert (SHADERS_DIR / f"{stem}.frag").is_file(), stem


class TestGlowBillboardAndAllShadersGPU:
    def test_all_shaders_compile_and_glow_billboard_render_headless_gpu(self) -> None:
        """Headless compile test for every shader pair in shaders/ + visual pixel checks for glow & ring."""
        script = """
import numpy as np
from pyglm import glm
from src.render.glb_loader import LEVEL_GLB_PATHS, load_level_glb
from src.render.renderer3d import SHADERS_DIR, Renderer3D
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
    # 1. Compile EVERY .vert/.frag pair in shaders/ cleanly under OpenGL 3.3 Core.
    stems = sorted(p.stem for p in SHADERS_DIR.glob("*.vert"))
    assert {"grisaille", "skybox", "glow", "billboard", "debug_line", "mesh_basic"}.issubset(set(stems))
    for stem in stems:
        vert_src = (SHADERS_DIR / f"{stem}.vert").read_text(encoding="utf-8")
        frag_src = (SHADERS_DIR / f"{stem}.frag").read_text(encoding="utf-8")
        prog = win.ctx.program(vertex_shader=vert_src, fragment_shader=frag_src)
        assert_no_gl_error(win)
        prog.release()

    # 2. Verify authored *_glow hull, fallback glow, and highlight_ring billboard on L1.
    scene, res = load_level_glb(win.ctx, LEVEL_GLB_PATHS["L1"])
    renderer = Renderer3D(win.ctx)
    try:
        apple = scene.objects["L1_apple_1"]
        ac = (apple.aabb.min_pt + apple.aabb.max_pt) * 0.5
        # L1_apple_1 hangs on the -X side of the apple tree canopy; view it from -X unobstructed.
        scene.camera.position = ac + glm.vec3(-0.95, 0.02, 0.05)
        scene.camera.target = ac

        # 2a. Authored *_glow ON vs OFF on L1_apple_1:
        # Center of apple must remain RED (front shell culled!), while glow pixels brighten the rim.
        apple.glow_visible = False
        apple.highlighted = False
        st_no_glow = renderer.render(scene, res, win.aspect_ratio, elapsed_time=0.5)
        assert_no_gl_error(win)
        assert st_no_glow.glow_draws == 1  # only L1_apple_2 still glowing
        assert st_no_glow.billboard_draws == 0
        img_no_glow = capture_rgb(win)

        apple.glow_visible = True
        st_glow = renderer.render(scene, res, win.aspect_ratio, elapsed_time=0.5)
        assert_no_gl_error(win)
        assert st_glow.glow_draws == 2  # L1_apple_1 + L1_apple_2
        img_glow = capture_rgb(win)

        glow_diff = np.abs(img_glow - img_no_glow)
        assert glow_diff.max() > 30.0, f"Authored *_glow hull produced no visible rim: {glow_diff.max()}"
        # Center pixel on the apple itself must STILL be red (not covered by inverted shell!).
        center_px = img_glow[90, 160]
        assert center_px[0] > center_px[1] + 25.0 and center_px[0] > center_px[2] + 25.0, (
            f"Apple center occluded by glow shell instead of rim-only: {center_px}"
        )

        # 2b. Highlight ring billboard ON vs OFF on L1_apple_1.
        apple.highlighted = True
        st_hl = renderer.render(scene, res, win.aspect_ratio, elapsed_time=0.5)
        assert_no_gl_error(win)
        assert st_hl.billboard_draws == 1
        img_hl = capture_rgb(win)
        hl_diff = np.abs(img_hl - img_glow)
        assert hl_diff.max() > 25.0, f"Highlight ring billboard produced no visible pixels: {hl_diff.max()}"

        # 2c. Fallback extruded inverted-hull glow on a thin colour source without *_glow mesh (L1_marigolds).
        apple.highlighted = False
        marigolds = scene.objects["L1_marigolds"]
        mc = (marigolds.aabb.min_pt + marigolds.aabb.max_pt) * 0.5
        scene.camera.position = mc + glm.vec3(0.0, 0.5, 1.8)
        scene.camera.target = mc

        marigolds.glow_visible = False
        renderer.render(scene, res, win.aspect_ratio, elapsed_time=0.5)
        assert_no_gl_error(win)
        img_m_off = capture_rgb(win)

        marigolds.glow_visible = True
        st_m_on = renderer.render(scene, res, win.aspect_ratio, elapsed_time=0.5)
        assert_no_gl_error(win)
        assert st_m_on.glow_draws >= 3
        img_m_on = capture_rgb(win)
        assert np.abs(img_m_on - img_m_off).max() > 15.0, "Fallback extruded glow produced no visible outline"
    finally:
        renderer.release()
        res.release()
finally:
    win.close()
"""
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Glow/Billboard GPU test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
