"""Unit & integration tests for Phase 2 glTF (.glb) loader and 3D renderer debug builders."""

from __future__ import annotations

import math
import subprocess
import sys

import numpy as np
import pytest
from pyglm import glm

from src.core.types import AABB, ObjectState, Transform
from src.render.glb_loader import (
    LEVEL_GLB_PATHS,
    LoadedLevelCPU,
    compute_flat_normals,
    compute_unit_cube_world_aabb,
    decompose_matrix,
    gltf_quat_to_glm,
    infer_level_id,
    load_glb_cpu,
    pack_primitive_vertices,
    transform_points,
)
from src.render.renderer3d import (
    DebugOverlayFlags,
    build_aabb_wireframe_vertices,
    build_collider_wireframe_vertices,
    build_debug_overlay_vertices,
    build_lights_wireframe_vertices,
    build_markers_wireframe_vertices,
    build_triggers_wireframe_vertices,
)


@pytest.fixture(scope="module")
def l1_cpu() -> LoadedLevelCPU:
    return load_glb_cpu(LEVEL_GLB_PATHS["L1"], decode_images=True)


@pytest.fixture(scope="module")
def l2_cpu() -> LoadedLevelCPU:
    return load_glb_cpu(LEVEL_GLB_PATHS["L2"], decode_images=False)


@pytest.fixture(scope="module")
def l3_cpu() -> LoadedLevelCPU:
    return load_glb_cpu(LEVEL_GLB_PATHS["L3"], decode_images=False)


@pytest.fixture(scope="module")
def f_cpu() -> LoadedLevelCPU:
    return load_glb_cpu(LEVEL_GLB_PATHS["F"], decode_images=False)


class TestPureCPULoaderMath:
    def test_cpu_loader_does_not_import_opengl(self) -> None:
        # Pure CPU imports must never pull moderngl or glfw into sys.modules.
        assert "moderngl" not in sys.modules
        assert "glfw" not in sys.modules

    def test_gltf_quaternion_xyzw_to_pyglm_wxyz(self) -> None:
        # 90 deg rotation around +Y in glTF is [0, sin(45), 0, cos(45)].
        s = math.sin(math.radians(45.0))
        c = math.cos(math.radians(45.0))
        q = gltf_quat_to_glm([0.0, s, 0.0, c])
        rotated = glm.mat3_cast(q) * glm.vec3(0.0, 0.0, 1.0)
        assert rotated.x == pytest.approx(1.0, abs=1e-5)
        assert rotated.y == pytest.approx(0.0, abs=1e-5)
        assert rotated.z == pytest.approx(0.0, abs=1e-5)

    def test_decompose_matrix_roundtrip(self) -> None:
        orig = Transform(
            position=glm.vec3(12.5, -3.25, 7.0),
            rotation=glm.angleAxis(math.radians(53.0), glm.normalize(glm.vec3(0.2, 1.0, -0.3))),
            scale=glm.vec3(1.5, 0.75, 2.25),
        )
        mat = orig.matrix()
        rebuilt = decompose_matrix(mat)
        assert np.allclose(np.array(mat), np.array(rebuilt.matrix()), atol=1e-5)

    def test_transform_points_matches_pyglm(self) -> None:
        tf = Transform(
            position=glm.vec3(5.0, 2.0, -8.0),
            rotation=glm.angleAxis(math.radians(90.0), glm.vec3(0.0, 1.0, 0.0)),
            scale=glm.vec3(2.0, 3.0, 4.0),
        )
        mat = tf.matrix()
        pts = np.array([[1.0, 0.5, 2.0], [-1.0, 2.0, 0.0]], dtype=np.float32)
        transformed = transform_points(pts, mat)
        for i, p in enumerate(pts):
            expected = glm.vec3(mat * glm.vec4(float(p[0]), float(p[1]), float(p[2]), 1.0))
            assert transformed[i, 0] == pytest.approx(expected.x, abs=1e-5)
            assert transformed[i, 1] == pytest.approx(expected.y, abs=1e-5)
            assert transformed[i, 2] == pytest.approx(expected.z, abs=1e-5)

    def test_compute_unit_cube_world_aabb(self) -> None:
        tf = Transform(position=glm.vec3(10.0, 1.5, -4.0), scale=glm.vec3(3.0, 1.5, 2.0))
        aabb = compute_unit_cube_world_aabb(tf.matrix())
        assert aabb.min_pt.x == pytest.approx(7.0, abs=1e-5)
        assert aabb.max_pt.x == pytest.approx(13.0, abs=1e-5)
        assert aabb.min_pt.y == pytest.approx(0.0, abs=1e-5)
        assert aabb.max_pt.y == pytest.approx(3.0, abs=1e-5)
        assert aabb.min_pt.z == pytest.approx(-6.0, abs=1e-5)
        assert aabb.max_pt.z == pytest.approx(-2.0, abs=1e-5)
        assert aabb.contains_point(tf.position)

    def test_compute_flat_normals_fallback_never_smooths(self) -> None:
        # Two perpendicular triangles sharing an edge must produce distinct per-face normals.
        pos = np.array([[0, 0, 0], [1, 0, 0], [0, 0, 1], [0, 1, 0]], dtype=np.float32)
        idx = np.array([0, 2, 1, 0, 1, 3], dtype=np.uint32)
        uvs = np.zeros((4, 2), dtype=np.float32)
        cols = np.ones((4, 3), dtype=np.float32)
        fpos, fnorm, _, _, fidx = compute_flat_normals(pos, idx, uvs, cols)
        assert len(fpos) == 6
        assert len(fidx) == 6
        # Triangle 0 lies on XZ plane (+Y normal), triangle 1 lies on XY plane (+Z normal).
        assert np.allclose(fnorm[0:3], [[0.0, 1.0, 0.0]] * 3, atol=1e-5)
        assert np.allclose(fnorm[3:6], [[0.0, 0.0, 1.0]] * 3, atol=1e-5)

    def test_infer_level_id(self) -> None:
        assert infer_level_id(LEVEL_GLB_PATHS["L1"]) == "L1"
        assert infer_level_id(LEVEL_GLB_PATHS["L2"]) == "L2"
        assert infer_level_id(LEVEL_GLB_PATHS["L3"]) == "L3"
        assert infer_level_id(LEVEL_GLB_PATHS["F"]) == "F"


class TestAllFourLevelRouting:
    @pytest.mark.parametrize(
        ("fixture_name", "expected_id", "col_count", "light_count", "trig_count", "var_count", "glow_count"),
        [
            ("l1_cpu", "L1", 55, 4, 3, 0, 2),
            ("l2_cpu", "L2", 30, 17, 2, 5, 5),
            ("l3_cpu", "L3", 21, 4, 4, 4, 1),
            ("f_cpu", "F", 19, 7, 3, 7, 2),
        ],
    )
    def test_level_counts_and_exclusions(
        self,
        request: pytest.FixtureRequest,
        fixture_name: str,
        expected_id: str,
        col_count: int,
        light_count: int,
        trig_count: int,
        var_count: int,
        glow_count: int,
    ) -> None:
        loaded: LoadedLevelCPU = request.getfixturevalue(fixture_name)
        scene = loaded.scene

        assert scene.level_id == expected_id
        assert len(scene.colliders) == col_count
        assert len(scene.lights) == light_count
        assert len(scene.triggers) == trig_count
        assert len(loaded.variants) == var_count
        assert len(loaded.glow_meshes) == glow_count
        assert len(scene.objects) > 0

        # COL_*, *_glow, and variant prefabs must NEVER leak into scene.objects.
        for obj_name, obj in scene.objects.items():
            assert not obj_name.startswith("COL_"), f"Collider leaked into objects: {obj_name}"
            assert not obj_name.endswith("_glow"), f"Glow leaked into objects: {obj_name}"
            assert not obj.extras.get("variant"), f"Variant leaked into objects: {obj_name}"
            assert "variant_of" not in obj.extras, f"Variant leaked into objects: {obj_name}"
            # No off-map variant parked at x ~= -200 should ever appear as a WorldObject.
            assert obj.transform.position.x > -150.0, f"Off-map object leaked: {obj_name}"
            assert obj_name in loaded.object_meshes

        # Every collider must carry valid world-space triangles and enclosing AABB.
        for col_name, col in scene.colliders.items():
            assert col.triangles.ndim == 3
            assert col.triangles.shape[1:] == (3, 3)
            assert col.triangles.dtype == np.float32
            assert len(col.triangles) > 0, f"Empty collider mesh: {col_name}"
            assert np.isfinite(col.triangles).all()
            pts = col.triangles.reshape(-1, 3)
            assert col.aabb.min_pt.x <= float(pts[:, 0].min()) + 1e-4
            assert col.aabb.max_pt.x >= float(pts[:, 0].max()) - 1e-4

        # Every trigger must have a non-degenerate world AABB containing its position.
        for trig_name, trig in scene.triggers.items():
            assert trig.aabb.max_pt.x > trig.aabb.min_pt.x, trig_name
            assert trig.aabb.max_pt.y > trig.aabb.min_pt.y, trig_name
            assert trig.aabb.max_pt.z > trig.aabb.min_pt.z, trig_name
            assert trig.aabb.contains_point(trig.position), trig_name

        # Core markers must exist and skeleton bone names must never pollute markers.
        assert "SPAWN" in scene.markers
        assert "CHECKPOINT_1" in scene.markers
        for m_name in scene.markers:
            assert not m_name.startswith("mixamorig:"), f"Bone leaked into markers: {m_name}"
            assert not m_name.startswith("Ear"), f"Horse bone leaked into markers: {m_name}"
            assert not m_name.startswith("Bone_"), f"Bone leaked into markers: {m_name}"

    def test_l1_specific_routing_normals_textures_and_hierarchy(self, l1_cpu: LoadedLevelCPU) -> None:
        scene = l1_cpu.scene

        # Darkness blocker flag
        assert scene.colliders["COL_darkness_gazebo"].is_darkness_blocker is True
        assert scene.colliders["COL_house"].is_darkness_blocker is False

        # visible_at_start handling
        assert scene.objects["L1_crack"].visible is False
        assert scene.objects["L1_gazebo_darkness"].visible is True

        # Initial object states
        assert scene.objects["L1_sun"].state is ObjectState.SKETCH
        assert scene.objects["L1_lantern"].state is ObjectState.PAINTED
        assert scene.objects["L1_apple_1"].glow_visible is True
        assert scene.objects["L1_apple_2"].glow_visible is True

        # Parent-child transform: L1_drawing is a child of L1_wicket (~(18, 0, -18)).
        drawing = scene.objects["L1_drawing"]
        wicket = scene.objects["L1_wicket"]
        assert abs(drawing.transform.position.x - wicket.transform.position.x) < 1.5
        assert drawing.transform.position.x == pytest.approx(18.7, abs=0.1)
        assert drawing.transform.position.z == pytest.approx(-18.01, abs=0.1)
        assert "L1_drawing" in l1_cpu.object_parents
        assert l1_cpu.object_parents["L1_drawing"].parent_name == "L1_wicket"

        # Lights initial enabled state
        assert scene.lights["LIGHT_lantern_porch"].enabled is True
        assert scene.lights["LIGHT_moonlit_ambient"].enabled is True
        assert scene.lights["LIGHT_gazebo"].enabled is False
        assert scene.lights["LIGHT_sun"].enabled is False

        # Materials: normal maps, KHR_materials_emissive_strength, alphaMode BLEND
        normal_mat_count = sum(1 for m in l1_cpu.materials if m.normal_texture is not None)
        assert normal_mat_count == 12
        glow_mats = [m for m in l1_cpu.materials if m.name == "glow_source"]
        assert len(glow_mats) == 1
        assert glow_mats[0].emissive_strength == pytest.approx(3.0)
        blend_mats = [m for m in l1_cpu.materials if m.alpha_mode == "BLEND"]
        assert len(blend_mats) == 5

        # Embedded Pillow-decoded RGBA8 textures
        assert len(l1_cpu.images) == 59
        for img in l1_cpu.images:
            assert img.width > 0 and img.height > 0
            assert img.rgba_bytes is not None
            assert len(img.rgba_bytes) == img.width * img.height * 4

        # Split normals & vertex packing integrity
        sample_mesh = l1_cpu.meshes[l1_cpu.object_meshes["L1_house"]]
        for prim in sample_mesh.primitives:
            assert prim.normals.shape == prim.positions.shape
            lengths = np.linalg.norm(prim.normals, axis=1)
            assert np.allclose(lengths, 1.0, atol=1e-2)
            packed = pack_primitive_vertices(prim)
            assert packed.shape == (len(prim.positions), 11)
            assert packed.dtype == np.float32

    def test_l2_l3_f_variants_characters_and_special_features(
        self,
        l2_cpu: LoadedLevelCPU,
        l3_cpu: LoadedLevelCPU,
        f_cpu: LoadedLevelCPU,
    ) -> None:
        # L2: embedded horse, vertex-colored grass, hidden crack, variants
        assert "L2_horse" in l2_cpu.scene.characters
        assert "L2_horse" in l2_cpu.character_meshes
        assert l2_cpu.scene.objects["L2_crack"].visible is False
        assert "L2_ivy_ladder" in l2_cpu.variants_by_target["L2_vine"]
        assert any(
            prim.has_vertex_colors for mesh in l2_cpu.meshes for prim in mesh.primitives
        )

        # L3: comma-separated variant_of on L3_lily_open -> all 5 lilies, Ophelia character, normal maps
        for i in range(1, 6):
            assert "L3_lily_open" in l3_cpu.variants_by_target[f"L3_lily_{i}"]
        assert set(l3_cpu.variants_by_target["L3_willow"]) == {
            "L3_willow_upright",
            "L3_willow_over_water",
        }
        assert "ophelia" in l3_cpu.scene.characters
        assert l3_cpu.scene.characters["ophelia"].animation == "lie"
        assert l3_cpu.scene.objects["L3_crack"].visible is False
        assert sum(1 for m in l3_cpu.materials if m.normal_texture is not None) == 8

        # F: patrol markers, Lady character, vortex->anchor hierarchy, normal maps, variants, hidden sketch
        for i in range(1, 7):
            assert f"LADY_PATROL_{i}" in f_cpu.scene.markers
        assert "LADY_LURE" in f_cpu.scene.markers
        assert "lady" in f_cpu.scene.characters
        assert f_cpu.scene.objects["F_figure_sketch"].visible is False
        assert f_cpu.scene.objects["F_anchor_1"].transform.position.x == pytest.approx(18.0, abs=0.1)
        assert f_cpu.scene.objects["F_anchor_2"].transform.position.x == pytest.approx(30.0, abs=0.1)
        assert f_cpu.scene.objects["F_anchor_3"].transform.position.x == pytest.approx(42.0, abs=0.1)
        assert f_cpu.object_parents["F_anchor_1"].parent_name == "F_vortex_1"
        assert "F_forge_shutters_open" in f_cpu.variants_by_target["F_forge_shutters"]
        assert sum(1 for m in f_cpu.materials if m.normal_texture is not None) == 31


class TestDebugWireframeBuilders:
    def test_debug_line_builders_produce_valid_line_pairs(
        self, l1_cpu: LoadedLevelCPU, f_cpu: LoadedLevelCPU
    ) -> None:
        aabb_verts = build_aabb_wireframe_vertices(
            AABB(glm.vec3(0.0, 0.0, 0.0), glm.vec3(1.0, 2.0, 3.0)), (1.0, 1.0, 0.0)
        )
        assert aabb_verts.shape == (24, 6)
        assert aabb_verts.dtype == np.float32

        col_verts = build_collider_wireframe_vertices(l1_cpu.scene.colliders)
        assert col_verts.ndim == 2 and col_verts.shape[1] == 6
        assert len(col_verts) > 0 and len(col_verts) % 2 == 0

        trig_verts = build_triggers_wireframe_vertices(l1_cpu.scene.triggers)
        assert len(trig_verts) == len(l1_cpu.scene.triggers) * (24 + 4)

        light_verts = build_lights_wireframe_vertices(l1_cpu.scene.lights)
        assert len(light_verts) == len(l1_cpu.scene.lights) * 24

        # Finale patrol path adds 6 connecting segments (12 verts) on top of marker crosses.
        marker_verts = build_markers_wireframe_vertices(f_cpu.scene.markers)
        assert len(marker_verts) > len(f_cpu.scene.markers) * 6
        assert len(marker_verts) % 2 == 0

        combined = build_debug_overlay_vertices(l1_cpu.scene, DebugOverlayFlags(enabled=True))
        assert combined.shape[1] == 6
        assert len(combined) == (
            len(col_verts)
            + len(trig_verts)
            + len(build_markers_wireframe_vertices(l1_cpu.scene.markers))
            + len(light_verts)
        )


class TestGPURenderSmoke:
    def test_headless_gpu_upload_and_render_l1_without_gl_errors(self) -> None:
        # Run in an isolated subprocess so moderngl/glfw stay out of the CPU-test process.
        script = """
import numpy as np
from src.render.glb_loader import LEVEL_GLB_PATHS, load_level_glb
from src.render.renderer3d import DebugOverlayFlags, Renderer3D
from src.render.sandbox import FreeCamera, camera_pose_for_level
from src.render.window import Window

win = Window(width=320, height=180, visible=False)
try:
    scene, res = load_level_glb(win.ctx, LEVEL_GLB_PATHS["L1"])
    renderer = Renderer3D(win.ctx)
    try:
        cam = FreeCamera.default()
        cam.set_pose(*camera_pose_for_level(scene))
        cam.sync_to_scene_camera(scene.camera)

        st_off = renderer.render(scene, res, win.aspect_ratio, debug_overlay=DebugOverlayFlags(enabled=False))
        assert win.ctx.error == "GL_NO_ERROR", win.ctx.error
        assert st_off.draw_calls > 100 and st_off.triangles > 10000 and st_off.debug_lines == 0

        img = win.capture_framebuffer()
        arr = np.asarray(img)
        assert arr.shape == (180, 320, 3)
        assert arr.std() > 5.0, "Rendered L1 frame appears uniform/blank"

        st_on = renderer.render(
            scene,
            res,
            win.aspect_ratio,
            debug_overlay=DebugOverlayFlags(enabled=True),
            selected_object_name="L1_lantern",
        )
        assert st_on.debug_lines > 500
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
        assert proc.returncode == 0, f"GPU smoke failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
