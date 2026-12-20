"""Unit and headless GPU tests for highlight ring billboard and shader compilation."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest
from pyglm import glm

from src.core.scene import WorldObject
from src.core.types import AABB, Transform
from src.render.renderer3d import (
    HIGHLIGHT_RING_PATH,
    SHADERS_DIR,
    build_billboard_quad_vertices,
    compute_highlight_billboard_placement,
    load_rgba_image_cpu,
)


class TestPureCPUBillboard:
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

    def test_all_expected_foundation_shader_files_exist(self) -> None:
        for stem in ("grisaille", "billboard", "debug_line", "ui"):
            assert (SHADERS_DIR / f"{stem}.vert").is_file(), stem
            assert (SHADERS_DIR / f"{stem}.frag").is_file(), stem
        # Phase 4a skinned.vert intentionally shares grisaille.frag.
        assert (SHADERS_DIR / "skinned.vert").is_file()


class TestBillboardAndShadersGPU:
    def test_all_shaders_compile_and_billboard_renders_headless_gpu(self) -> None:
        """Headless compile test for every shader pair in shaders/ + visual check for highlight ring."""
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
    # 1. Compile EVERY shader program in shaders/ cleanly under OpenGL 3.3 Core.
    stems = sorted(p.stem for p in SHADERS_DIR.glob("*.vert"))
    assert set(stems) == {"billboard", "debug_line", "grisaille", "skinned", "ui"}, stems
    frag_override = {"skinned": "grisaille"}
    for stem in stems:
        frag_stem = frag_override.get(stem, stem)
        vert_src = (SHADERS_DIR / f"{stem}.vert").read_text(encoding="utf-8")
        frag_src = (SHADERS_DIR / f"{frag_stem}.frag").read_text(encoding="utf-8")
        prog = win.ctx.program(vertex_shader=vert_src, fragment_shader=frag_src)
        assert_no_gl_error(win)
        prog.release()

    # 2. Verify highlight_ring billboard ON vs OFF on L1_apple_1.
    scene, res = load_level_glb(win.ctx, LEVEL_GLB_PATHS["L1"])
    renderer = Renderer3D(win.ctx)
    try:
        apple = scene.objects["L1_apple_1"]
        ac = (apple.aabb.min_pt + apple.aabb.max_pt) * 0.5
        scene.camera.position = ac + glm.vec3(-0.95, 0.02, 0.05)
        scene.camera.target = ac

        apple.highlighted = False
        st_off = renderer.render(scene, res, win.aspect_ratio, elapsed_time=0.5)
        assert_no_gl_error(win)
        assert st_off.billboard_draws == 0
        img_off = capture_rgb(win)

        apple.highlighted = True
        st_on = renderer.render(scene, res, win.aspect_ratio, elapsed_time=0.5)
        assert_no_gl_error(win)
        assert st_on.billboard_draws == 1
        img_on = capture_rgb(win)
        assert np.abs(img_on - img_off).max() > 25.0, "Highlight ring billboard produced no visible pixels"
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
        assert proc.returncode == 0, f"Billboard GPU test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
