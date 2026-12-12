"""Unit and headless GPU tests for Phase 3.1 Grisaille shader (lighting, normal map, states, UV anim)."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest
from pyglm import glm

from src.core.scene import LightObject, WorldObject
from src.core.types import Color, ObjectState
from src.render.glb_loader import LEVEL_GLB_PATHS, load_glb_cpu
from src.render.renderer3d import (
    MAX_LIGHTS,
    color_to_linear_rgb,
    compute_paint_emissive,
    compute_uv_offset,
    get_accepted_colors,
    get_level_lighting_preset,
    get_paint_mode,
    is_color_interactive_object,
    object_state_to_int,
    pack_scene_lights,
    should_apply_paint_tint,
    should_preserve_grey_color,
)


class TestPureCPUGrisailleHelpers:
    def test_no_opengl_imported_for_cpu_helpers(self) -> None:
        assert "moderngl" not in sys.modules
        assert "glfw" not in sys.modules

    def test_compute_uv_offset_scroll_and_frames(self) -> None:
        # L1_water: 'x, 0.05 per second'
        assert compute_uv_offset({"uv_scroll": "x, 0.05 per second"}, 0.0) == pytest.approx((0.0, 0.0))
        assert compute_uv_offset({"uv_scroll": "x, 0.05 per second"}, 10.0) == pytest.approx((0.5, 0.0))
        assert compute_uv_offset({"uv_scroll": "x, 0.05 per second"}, 25.0) == pytest.approx((0.25, 0.0))

        # Vertical scroll & sequence/dict variants
        assert compute_uv_offset({"uv_scroll": "y, 0.25 per second"}, 2.0) == pytest.approx((0.0, 0.5))
        assert compute_uv_offset({"uv_scroll": (0.1, 0.2)}, 2.0) == pytest.approx((0.2, 0.4))
        assert compute_uv_offset({"uv_scroll": {"u": 0.5, "v": 0.25}}, 1.0) == pytest.approx((0.5, 0.25))

        # L1_window_lady: 4 frames (default 1.2 fps -> frame steps at 0/4, 1/4, 2/4, 3/4)
        offsets = [compute_uv_offset({"frames": 4, "fps": 1.0}, float(t))[0] for t in range(5)]
        assert offsets == pytest.approx([0.0, 0.25, 0.50, 0.75, 0.0])

        # Empty extras -> no offset
        assert compute_uv_offset({}, 42.0) == (0.0, 0.0)

    def test_pack_scene_lights_filters_and_prioritizes(self) -> None:
        cam = glm.vec3(0.0, 0.0, 0.0)
        lights: dict[str, LightObject] = {
            "disabled": LightObject("disabled", glm.vec3(1.0, 0.0, 0.0), glm.vec3(1.0), 1.0, 10.0, enabled=False),
            "zero_i": LightObject("zero_i", glm.vec3(1.0, 0.0, 0.0), glm.vec3(1.0), 0.0, 10.0, enabled=True),
            "far_local": LightObject("far_local", glm.vec3(30.0, 0.0, 0.0), glm.vec3(1.0, 0.5, 0.0), 1.0, 12.0),
            "near_local": LightObject("near_local", glm.vec3(2.0, 1.0, 0.0), glm.vec3(1.0, 0.9, 0.4), 1.2, 14.0),
            "global_moon": LightObject("global_moon", glm.vec3(80.0, 30.0, -80.0), glm.vec3(0.9, 0.9, 0.7), 1.25, 140.0),
        }

        # With cap = 2, global moon (radius >= 50) + nearest local must win over far_local.
        count, pos_r, col_i = pack_scene_lights(lights, cam, max_lights=2)
        assert count == 2
        assert pos_r.shape == (2, 4) and pos_r.dtype == np.float32
        assert col_i.shape == (2, 4) and col_i.dtype == np.float32
        assert pos_r[0, 3] == pytest.approx(140.0)  # global moon first
        assert pos_r[1, 0] == pytest.approx(2.0)  # near_local second
        assert col_i[1, 3] == pytest.approx(1.2)

    def test_state_color_and_preset_mappings(self) -> None:
        assert object_state_to_int(ObjectState.SKETCH) == 0
        assert object_state_to_int(ObjectState.GREY) == 1
        assert object_state_to_int(ObjectState.PAINTED) == 2

        for c in Color:
            r, g, b = color_to_linear_rgb(c)
            assert 0.0 <= r <= 1.0 and 0.0 <= g <= 1.0 and 0.0 <= b <= 1.0

        for lid in ("L1", "L2", "L3", "F", "UNKNOWN"):
            preset = get_level_lighting_preset(lid)
            assert len(preset.ambient_sky) == 3
            assert len(preset.dir_light_color) == 3

    def test_paint_mode_accepts_and_preserve_rules_on_real_levels(self) -> None:
        l1 = load_glb_cpu(LEVEL_GLB_PATHS["L1"], decode_images=False)
        l2 = load_glb_cpu(LEVEL_GLB_PATHS["L2"], decode_images=False)
        l3 = load_glb_cpu(LEVEL_GLB_PATHS["L3"], decode_images=False)
        fin = load_glb_cpu(LEVEL_GLB_PATHS["F"], decode_images=False)

        # L1 flowerbed: node paint_mode='tint', accepts='yellow,red,blue'.
        flower = l1.scene.objects["L1_flowerbed_flower_1"]
        assert get_paint_mode(flower) == "tint"
        assert get_accepted_colors(flower) == [Color.YELLOW, Color.RED, Color.BLUE]
        flower.state = ObjectState.PAINTED
        flower.painted_color = Color.RED
        assert should_apply_paint_tint(flower) is True
        assert compute_paint_emissive(flower, apply_tint=True) == pytest.approx(0.10)

        # L1 gazebo lantern: node paint_mode='reveal', accepts='yellow' -> never tinted.
        gazebo_lantern = l1.scene.objects["L1_gazebo_lantern"]
        assert get_paint_mode(gazebo_lantern) == "reveal"
        assert get_accepted_colors(gazebo_lantern) == [Color.YELLOW]
        gazebo_lantern.state = ObjectState.PAINTED
        gazebo_lantern.painted_color = Color.YELLOW
        assert should_apply_paint_tint(gazebo_lantern) is False
        assert compute_paint_emissive(gazebo_lantern, apply_tint=False) == 0.0

        # L1 apple (color_source): initialized as PAINTED/RED directly from node extras['color'].
        apple = l1.scene.objects["L1_apple_1"]
        assert apple.state is ObjectState.PAINTED
        assert apple.painted_color is Color.RED
        assert is_color_interactive_object(apple) is True
        assert should_apply_paint_tint(apple) is False

        # L2 empty channel: now explicitly marked paintable + paint_mode='reveal' on the node.
        ch = l2.scene.objects["L2_channel_A_P1"]
        assert is_color_interactive_object(ch) is True
        assert get_paint_mode(ch) == "reveal"
        assert get_accepted_colors(ch) == [Color.RED]

        # L1 exit crack: keeps emissive color even while state == GREY.
        crack = l1.scene.objects["L1_crack"]
        crack_mat = l1.materials[l1.meshes[l1.object_meshes["L1_crack"]].primitives[0].material_index]
        assert should_preserve_grey_color(crack, crack_mat) is True

        # L3 complementary water reflection: MUST preserve color even while state == GREY.
        refl = l3.scene.objects["L3_reflection_lilies_1"]
        refl_mat = l3.materials[l3.meshes[l3.object_meshes["L3_reflection_lilies_1"]].primitives[0].material_index]
        assert refl_mat.is_reflection is True
        assert should_preserve_grey_color(refl, refl_mat) is True

        # L3 pond water: paint_mode='tint', accepts='blue,red', stays non-emissive.
        pond = l3.scene.objects["L3_water_A"]
        assert get_paint_mode(pond) == "tint"
        assert get_accepted_colors(pond) == [Color.BLUE, Color.RED]
        pond.state = ObjectState.PAINTED
        pond.painted_color = Color.BLUE
        assert should_apply_paint_tint(pond) is True
        assert compute_paint_emissive(pond, apply_tint=True) == 0.0

        # F house window: paint_mode='tint', accepts='green,violet,orange', glows softly when painted.
        win1 = fin.scene.objects["F_window_1"]
        assert get_paint_mode(win1) == "tint"
        assert get_accepted_colors(win1) == [Color.GREEN, Color.VIOLET, Color.ORANGE]
        win1.state = ObjectState.PAINTED
        win1.painted_color = Color.GREEN
        assert should_apply_paint_tint(win1) is True
        assert compute_paint_emissive(win1, apply_tint=True) >= 0.5

        # Every paintable object across all 4 levels has valid paint_mode and non-empty accepts.
        for loaded in (l1, l2, l3, fin):
            for name, obj in loaded.scene.objects.items():
                if obj.extras.get("paintable"):
                    assert get_paint_mode(obj) in ("tint", "reveal"), f"{loaded.level_id}/{name}"
                    assert len(get_accepted_colors(obj)) >= 1, f"{loaded.level_id}/{name}"

        # Synthetic non-paintable grey object stays untinted.
        dummy = WorldObject(name="DECOR_rock", state=ObjectState.GREY, painted_color=Color.BLUE)
        assert should_apply_paint_tint(dummy) is False

    def test_l2_fits_all_17_lights_within_shader_limit(self) -> None:
        l2 = load_glb_cpu(LEVEL_GLB_PATHS["L2"], decode_images=False)
        for light in l2.scene.lights.values():
            light.enabled = True
        count, _, _ = pack_scene_lights(l2.scene.lights, glm.vec3(25.0, 10.0, -35.0))
        assert count == len(l2.scene.lights) == 17
        assert count <= MAX_LIGHTS


class TestGrisailleShaderGPU:
    def test_grisaille_shader_features_headless_gpu(self) -> None:
        """Compile grisaille.* and verify saturation, lights, states/tinting, normal map, and UV anim."""
        script = """
import numpy as np
from pyglm import glm
from src.core.types import Color, ObjectState
from src.render.glb_loader import LEVEL_GLB_PATHS, load_level_glb
from src.render.renderer3d import Renderer3D
from src.render.sandbox import FreeCamera, camera_pose_for_level
from src.render.window import Window

def mean_saturation(rgb_u8: np.ndarray) -> float:
    rgb = rgb_u8.astype(np.float32) / 255.0
    mx = rgb.max(axis=-1)
    mn = rgb.min(axis=-1)
    mask = mx > 0.08
    if not np.any(mask):
        return 0.0
    return float(((mx[mask] - mn[mask]) / mx[mask]).mean())

def capture_rgb(win: Window) -> np.ndarray:
    arr = np.asarray(win.capture_framebuffer())
    # ModernGL's default framebuffer.read() sets GL_INVALID_OPERATION on glReadBuffer(COLOR_ATTACHMENT0);
    # drain it so subsequent render() calls are asserted cleanly against GL_NO_ERROR.
    _ = win.ctx.error
    return arr

def assert_no_gl_error(win: Window) -> None:
    err = win.ctx.error
    assert err == "GL_NO_ERROR", err

win = Window(width=320, height=180, visible=False)
try:
    scene, res = load_level_glb(win.ctx, LEVEL_GLB_PATHS["L1"])
    renderer = Renderer3D(win.ctx)
    try:
        cam = FreeCamera.default()
        cam.set_pose(*camera_pose_for_level(scene))
        cam.sync_to_scene_camera(scene.camera)

        # 1. level_saturation 0.0 -> 1.0 must measurably increase world color saturation.
        scene.level_saturation = 0.0
        st0 = renderer.render(scene, res, win.aspect_ratio, elapsed_time=0.0)
        assert_no_gl_error(win)
        assert st0.active_lights == 2  # LIGHT_moonlit_ambient + LIGHT_lantern_porch
        img_sat0 = capture_rgb(win)

        scene.level_saturation = 1.0
        renderer.render(scene, res, win.aspect_ratio, elapsed_time=0.0)
        assert_no_gl_error(win)
        img_sat1 = capture_rgb(win)
        assert mean_saturation(img_sat1) > mean_saturation(img_sat0) * 1.6, (
            mean_saturation(img_sat0),
            mean_saturation(img_sat1),
        )
        scene.level_saturation = 0.0

        # 2. Dynamic LevelScene.lights (ALL_ON vs ALL_OFF) must measurably change brightness.
        for l in scene.lights.values():
            l.enabled = True
        st_on = renderer.render(scene, res, win.aspect_ratio)
        assert_no_gl_error(win)
        assert st_on.active_lights == 4
        img_lit = capture_rgb(win).astype(np.float32)

        for l in scene.lights.values():
            l.enabled = False
        st_off = renderer.render(scene, res, win.aspect_ratio)
        assert_no_gl_error(win)
        assert st_off.active_lights == 0
        img_dark = capture_rgb(win).astype(np.float32)
        assert img_lit.mean() > img_dark.mean() + 8.0, (img_lit.mean(), img_dark.mean())

        # Restore default lights
        for k, l in scene.lights.items():
            l.enabled = k in ("LIGHT_moonlit_ambient", "LIGHT_lantern_porch")

        # 3. SKETCH vs GREY vs PAINTED (RED) on L1_flowerbed_flower_3.
        flower = scene.objects["L1_flowerbed_flower_3"]
        f_center = (flower.aabb.min_pt + flower.aabb.max_pt) * 0.5
        cam.position = f_center + glm.vec3(0.0, 0.35, 1.4)
        cam.sync_to_scene_camera(scene.camera)
        scene.camera.target = f_center

        flower.state = ObjectState.SKETCH
        flower.painted_color = Color.NONE
        renderer.render(scene, res, win.aspect_ratio)
        assert_no_gl_error(win)
        img_sketch = capture_rgb(win).astype(np.float32)

        flower.state = ObjectState.GREY
        renderer.render(scene, res, win.aspect_ratio)
        assert_no_gl_error(win)
        img_grey = capture_rgb(win).astype(np.float32)

        flower.state = ObjectState.PAINTED
        flower.painted_color = Color.RED
        renderer.render(scene, res, win.aspect_ratio)
        assert_no_gl_error(win)
        img_red = capture_rgb(win).astype(np.float32)

        # Center patch covering the flower must clearly distinguish SKETCH, GREY, and PAINTED (RED).
        patch_sketch = img_sketch[45:135, 110:210]
        patch_grey = img_grey[45:135, 110:210]
        patch_red = img_red[45:135, 110:210]
        assert np.abs(patch_sketch - patch_grey).max() > 15.0, "SKETCH and GREY look identical on flower"
        assert np.abs(patch_sketch - patch_grey).mean() > 0.5, "SKETCH and GREY mean diff too small on flower"
        flower_mask = np.abs(patch_red - patch_grey).max(axis=-1) > 5.0
        assert int(flower_mask.sum()) > 50, "Painted flower pixels not visible in crop"
        red_shift = (
            (patch_red[flower_mask, 0] - patch_red[flower_mask, 2]).mean()
            - (patch_grey[flower_mask, 0] - patch_grey[flower_mask, 2]).mean()
        )
        assert red_shift > 40.0, f"Expected strong red tint shift on flower pixels, got {red_shift}"

        # 4. Normal mapping ON vs OFF on L1_brick_wall_01 (uses T_UnevenBrick_Normal).
        wall = scene.objects["L1_brick_wall_01"]
        w_center = (wall.aabb.min_pt + wall.aabb.max_pt) * 0.5
        scene.camera.position = w_center + glm.vec3(0.0, 0.4, 3.2)
        scene.camera.target = w_center
        scene.lights["LIGHT_sun"].enabled = True

        renderer.render(scene, res, win.aspect_ratio, normal_mapping=True)
        assert_no_gl_error(win)
        img_nm_on = capture_rgb(win).astype(np.float32)
        renderer.render(scene, res, win.aspect_ratio, normal_mapping=False)
        assert_no_gl_error(win)
        img_nm_off = capture_rgb(win).astype(np.float32)
        assert np.abs(img_nm_on - img_nm_off).mean() > 0.5, "Normal mapping produced no visible relief"

        # 5. UV frame animation on L1_window_lady and UV scroll on L1_water.
        win_lady = scene.objects["L1_window_lady"]
        wl_c = (win_lady.aabb.min_pt + win_lady.aabb.max_pt) * 0.5
        scene.camera.position = wl_c + glm.vec3(2.2, 0.0, 2.2)
        scene.camera.target = wl_c
        renderer.render(scene, res, win.aspect_ratio, elapsed_time=0.0)
        assert_no_gl_error(win)
        img_f0 = capture_rgb(win).astype(np.float32)
        renderer.render(scene, res, win.aspect_ratio, elapsed_time=1.0)
        assert_no_gl_error(win)
        img_f1 = capture_rgb(win).astype(np.float32)
        assert np.abs(img_f0 - img_f1).max() > 2.0, "L1_window_lady frame animation did not change pixels"

        water = scene.objects["L1_water"]
        wt_c = (water.aabb.min_pt + water.aabb.max_pt) * 0.5
        scene.camera.position = wt_c + glm.vec3(0.0, 3.5, 4.0)
        scene.camera.target = wt_c
        renderer.render(scene, res, win.aspect_ratio, elapsed_time=0.0)
        assert_no_gl_error(win)
        img_w0 = capture_rgb(win).astype(np.float32)
        renderer.render(scene, res, win.aspect_ratio, elapsed_time=4.0)
        assert_no_gl_error(win)
        img_w1 = capture_rgb(win).astype(np.float32)
        assert np.abs(img_w0 - img_w1).mean() > 0.2, "L1_water uv_scroll did not move water texture"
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
        assert proc.returncode == 0, f"Grisaille GPU test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
