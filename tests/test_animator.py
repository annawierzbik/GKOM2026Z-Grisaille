"""Unit and headless GPU tests for Phase 4a skeletal animation (Lucienne)."""

from __future__ import annotations

import math
import subprocess
import sys

import numpy as np
import pytest
from pyglm import glm

from src.render.animator import (
    CHARACTER_GLB_PATHS,
    MAX_BONES,
    AnimationChannel,
    AnimationClip,
    CharacterRigCPU,
    Skeleton,
    SkeletonNode,
    cubic_spline_quat,
    cubic_spline_vec3,
    find_keyframe_segment,
    gltf_mat4_to_glm,
    lerp_vec3,
    load_character_cpu,
    pack_bone_matrices_bytes,
    slerp_quat,
    wrap_animation_time,
)
from src.render.glb_loader import pack_skin_vertices

EXPECTED_LUCIENNE_CLIPS = {
    "caught",
    "climb",
    "fail",
    "idle",
    "paint",
    "read",
    "run",
    "stop_dark",
    "take",
    "take_low",
    "walk",
}


@pytest.fixture(scope="module")
def lucienne_cpu() -> CharacterRigCPU:
    return load_character_cpu(CHARACTER_GLB_PATHS["lucienne"], name="lucienne", decode_images=False)


class TestPureCPUSkeletalMath:
    def test_slerp_endpoints_midpoint_and_shortest_arc(self) -> None:
        q0 = glm.quat(1.0, 0.0, 0.0, 0.0)
        q90 = glm.angleAxis(math.radians(90.0), glm.vec3(0.0, 1.0, 0.0))

        # Exact endpoints
        assert np.allclose(tuple(slerp_quat(q0, q90, 0.0)), tuple(q0), atol=1e-6)
        assert np.allclose(tuple(slerp_quat(q0, q90, 1.0)), tuple(q90), atol=1e-6)

        # Midpoint should be exact 45-degree rotation around +Y
        q_mid = slerp_quat(q0, q90, 0.5)
        expected_45 = glm.angleAxis(math.radians(45.0), glm.vec3(0.0, 1.0, 0.0))
        v = glm.vec3(0.0, 0.0, 1.0)
        assert np.allclose(tuple(q_mid * v), tuple(expected_45 * v), atol=1e-5)
        assert float(glm.length(q_mid)) == pytest.approx(1.0, abs=1e-6)

        # Shortest-arc check: negating q90 represents the exact same 3D orientation (antipodal).
        # SLERP MUST still rotate +45 deg, NOT spin -135 deg around the long arc.
        q_neg = -q90
        q_mid_anti = slerp_quat(q0, q_neg, 0.5)
        assert np.allclose(tuple(q_mid_anti * v), tuple(expected_45 * v), atol=1e-5)

        # Near-identical quaternions (NLERP fallback branch when dot > 0.9995)
        q_tiny = glm.angleAxis(math.radians(0.2), glm.vec3(1.0, 0.0, 0.0))
        q_half_tiny = slerp_quat(q0, q_tiny, 0.5)
        expected_tiny = glm.angleAxis(math.radians(0.1), glm.vec3(1.0, 0.0, 0.0))
        assert np.allclose(tuple(q_half_tiny * glm.vec3(0, 1, 0)), tuple(expected_tiny * glm.vec3(0, 1, 0)), atol=1e-5)

    def test_lerp_and_cubic_spline_interpolation(self) -> None:
        a = glm.vec3(1.0, 2.0, 3.0)
        b = glm.vec3(5.0, -2.0, 7.0)
        mid = lerp_vec3(a, b, 0.25)
        assert (mid.x, mid.y, mid.z) == pytest.approx((2.0, 1.0, 4.0))

        # Cubic spline with constant velocity tangent (b - a)/dt degenerates to exact linear ramp.
        dt = 2.0
        slope = (b - a) / dt
        c_mid = cubic_spline_vec3(a, slope, slope, b, dt, 0.5)
        assert (c_mid.x, c_mid.y, c_mid.z) == pytest.approx((3.0, 0.0, 5.0), abs=1e-5)

        # Cubic spline with non-zero vertical launch tangent bows above the straight line.
        bow = cubic_spline_vec3(
            glm.vec3(0.0, 0.0, 0.0),
            glm.vec3(0.0, 4.0, 0.0),
            glm.vec3(0.0, -4.0, 0.0),
            glm.vec3(0.0, 0.0, 0.0),
            1.0,
            0.5,
        )
        assert bow.y == pytest.approx(1.0, abs=1e-5)

        # Cubic spline quaternion stays unit length.
        q0 = glm.quat(1.0, 0.0, 0.0, 0.0)
        q1 = glm.angleAxis(math.radians(90.0), glm.vec3(0.0, 0.0, 1.0))
        zero_q = glm.quat(0.0, 0.0, 0.0, 0.0)
        cq = cubic_spline_quat(q0, zero_q, zero_q, q1, 1.0, 0.5)
        assert float(glm.length(cq)) == pytest.approx(1.0, abs=1e-6)

    def test_wrap_animation_time_and_keyframe_segment_lookup(self) -> None:
        assert wrap_animation_time(0.0, 2.0, loop=True) == pytest.approx(0.0)
        assert wrap_animation_time(2.5, 2.0, loop=True) == pytest.approx(0.5)
        assert wrap_animation_time(-0.25, 2.0, loop=True) == pytest.approx(1.75)
        assert wrap_animation_time(5.0, 2.0, loop=False) == pytest.approx(2.0)
        assert wrap_animation_time(-1.0, 2.0, loop=False) == pytest.approx(0.0)
        assert wrap_animation_time(1.5, 0.0, loop=True) == pytest.approx(0.0)

        times = (0.0, 0.5, 1.5, 2.0)
        assert find_keyframe_segment(times, -0.1) == (0, 0, 0.0)
        assert find_keyframe_segment(times, 0.0) == (0, 0, 0.0)
        assert find_keyframe_segment(times, 2.5) == (3, 3, 0.0)

        i0, i1, alpha = find_keyframe_segment(times, 1.0)
        assert (i0, i1) == (1, 2)
        assert alpha == pytest.approx(0.5)

        i0, i1, alpha = find_keyframe_segment((1.0,), 0.5)
        assert (i0, i1, alpha) == (0, 0, 0.0)

    def test_synthetic_two_bone_hierarchy_skinning_matrices(self) -> None:
        """Analytically verify parent-child bone propagation and IBM skinning math."""
        # Bind pose:
        #   Joint 0 (root)  at (0, 0, 0), rest identity -> IBM_0 = I
        #   Joint 1 (child) at (0, 2, 0), rest identity -> IBM_1 = translate(0, -2, 0)
        root_node = SkeletonNode(
            gltf_node_index=10,
            name="root",
            parent_index=None,
            rest_translation=glm.vec3(0.0, 0.0, 0.0),
            rest_rotation=glm.quat(1.0, 0.0, 0.0, 0.0),
            rest_scale=glm.vec3(1.0, 1.0, 1.0),
        )
        child_node = SkeletonNode(
            gltf_node_index=11,
            name="child",
            parent_index=0,
            rest_translation=glm.vec3(0.0, 2.0, 0.0),
            rest_rotation=glm.quat(1.0, 0.0, 0.0, 0.0),
            rest_scale=glm.vec3(1.0, 1.0, 1.0),
        )
        ibm0 = glm.mat4(1.0)
        ibm1 = glm.translate(glm.mat4(1.0), glm.vec3(0.0, -2.0, 0.0))

        # Animation at t=1.0:
        #   root rotates +90 deg around +Z (so local +Y points along -X; child joint moves to (-2, 0, 0))
        #   child rotates +90 deg around +Z (total +180 deg around +Z; local +Y now points along -Y)
        #   Therefore a vertex at bind position (0, 3, 0) [1 m along child's +Y] MUST land at (-2, -1, 0)!
        q_id = glm.quat(1.0, 0.0, 0.0, 0.0)
        q_z90 = glm.angleAxis(math.radians(90.0), glm.vec3(0.0, 0.0, 1.0))

        clip = AnimationClip(
            name="bend",
            duration=1.0,
            channels=(
                AnimationChannel(
                    node_slot=0,
                    path="rotation",
                    interpolation="LINEAR",
                    times=(0.0, 1.0),
                    values=(q_id, q_z90),
                ),
                AnimationChannel(
                    node_slot=1,
                    path="rotation",
                    interpolation="LINEAR",
                    times=(0.0, 1.0),
                    values=(q_id, q_z90),
                ),
                AnimationChannel(
                    node_slot=0,
                    path="scale",
                    interpolation="STEP",
                    times=(0.0, 0.5, 1.0),
                    values=(glm.vec3(1.0), glm.vec3(2.0), glm.vec3(1.0)),
                ),
            ),
        )

        skel = Skeleton(
            name="two_bone",
            nodes=(root_node, child_node),
            joint_node_indices=(0, 1),
            inverse_bind_matrices=(ibm0, ibm1),
            node_index_map={10: 0, 11: 1},
            clips={"bend": clip},
        )

        # 1. Bind pose produces exact identity matrices.
        bind_mats = skel.evaluate_bind_pose()
        assert len(bind_mats) == 2
        for m in bind_mats:
            assert np.allclose(np.array(m), np.eye(4), atol=1e-6)

        # 2. At t=1.0 (non-looping clamped), vertex (0, 3, 0) weighted 100% to child lands at (-2, -1, 0).
        mats_end = skel.evaluate_bone_matrices("bend", 1.0, loop=False)
        skinned_tip = glm.vec3(mats_end[1] * glm.vec4(0.0, 3.0, 0.0, 1.0))
        assert (skinned_tip.x, skinned_tip.y, skinned_tip.z) == pytest.approx((-2.0, -1.0, 0.0), abs=1e-5)

        # 3. At t=0.5, STEP scale channel jumps to 2.0 (holding until t=1.0).
        mats_mid = skel.evaluate_bone_matrices("bend", 0.5, loop=False)
        # Child origin (0, 2, 0) transformed by root scale=2 + rot=45deg around +Z -> (-2*sqrt(2), 2*sqrt(2), 0).
        child_origin = glm.vec3(mats_mid[1] * glm.vec4(0.0, 2.0, 0.0, 1.0))
        expected = 2.0 * math.sqrt(2.0)
        assert (child_origin.x, child_origin.y, child_origin.z) == pytest.approx((-expected, expected, 0.0), abs=1e-5)

    def test_pack_bone_matrices_column_major_and_overflow_guard(self) -> None:
        m_tr = glm.translate(glm.mat4(1.0), glm.vec3(3.0, -4.0, 5.0))
        raw = pack_bone_matrices_bytes([m_tr], max_bones=MAX_BONES)
        assert len(raw) == MAX_BONES * 64

        # Verify column-major OpenGL layout: translation sits in floats [12, 13, 14] of matrix 0.
        floats = np.frombuffer(raw, dtype=np.float32).reshape(MAX_BONES, 16)
        assert floats[0, 12:16] == pytest.approx([3.0, -4.0, 5.0, 1.0])
        assert gltf_mat4_to_glm(floats[0]) == m_tr
        # Unused bone slots are padded with exact identity matrices.
        for slot in (1, 50, MAX_BONES - 1):
            assert floats[slot] == pytest.approx(np.eye(4, dtype=np.float32).reshape(16))

        # Exceeding MAX_BONES must raise ValueError immediately.
        with pytest.raises(ValueError, match="MAX_BONES"):
            pack_bone_matrices_bytes([glm.mat4(1.0)] * (MAX_BONES + 1), max_bones=MAX_BONES)

    def test_pack_skin_vertices_layout(self) -> None:
        joints = np.array([[0, 5, 12, 67], [1, 2, 3, 4]], dtype=np.uint16)
        weights = np.array([[0.7, 0.2, 0.1, 0.0], [0.25, 0.25, 0.25, 0.25]], dtype=np.float32)
        packed = pack_skin_vertices(joints, weights)
        assert packed.dtype.itemsize == 32
        assert len(packed.tobytes()) == 64
        assert np.array_equal(packed["joints"], joints.astype(np.int32))
        assert np.allclose(packed["weights"], weights)


class TestLucienneRigCPU:
    def test_lucienne_glb_skeleton_mesh_and_clips(self, lucienne_cpu: CharacterRigCPU) -> None:
        assert lucienne_cpu.name == "lucienne"
        assert lucienne_cpu.default_animation == "idle"
        assert lucienne_cpu.skeleton.joint_count == 68
        assert lucienne_cpu.skeleton.joint_count <= MAX_BONES
        assert set(lucienne_cpu.skeleton.clip_names) == EXPECTED_LUCIENNE_CLIPS

        # Topological order invariant: every node's parent index is strictly smaller than its own slot.
        for slot, node in enumerate(lucienne_cpu.skeleton.nodes):
            if node.parent_index is not None:
                assert node.parent_index < slot

        # Mesh primitive has valid skinning attributes.
        assert len(lucienne_cpu.mesh.primitives) == 1
        prim = lucienne_cpu.mesh.primitives[0]
        assert prim.is_skinned is True
        assert prim.joints is not None and prim.weights is not None
        assert prim.joints.shape == (len(prim.positions), 4)
        assert prim.weights.shape == (len(prim.positions), 4)
        assert int(prim.joints.max()) < lucienne_cpu.skeleton.joint_count
        weight_sums = prim.weights.sum(axis=1)
        assert np.allclose(weight_sums, 1.0, atol=1e-4)

        # Bind pose matches identity across all 68 joints.
        bind_mats = lucienne_cpu.skeleton.evaluate_bind_pose()
        assert len(bind_mats) == 68
        max_bind_err = max(float(np.abs(np.array(m) - np.eye(4)).max()) for m in bind_mats)
        assert max_bind_err < 1e-4

    def test_all_eleven_lucienne_clips_evaluate_cleanly(self, lucienne_cpu: CharacterRigCPU) -> None:
        skel = lucienne_cpu.skeleton
        poses_at_mid: dict[str, np.ndarray] = {}

        for clip_name in skel.clip_names:
            dur = skel.get_clip_duration(clip_name)
            assert dur > 0.1, f"Clip {clip_name!r} has unexpectedly short duration {dur}"

            for t in (0.0, dur * 0.5, dur):
                mats = skel.evaluate_bone_matrices(clip_name, t, loop=True)
                assert len(mats) == 68
                stacked = np.stack([np.array(m, dtype=np.float32) for m in mats], axis=0)
                assert np.all(np.isfinite(stacked)), f"Non-finite bone matrix in {clip_name} at t={t}"
                # Check upper-3x3 determinants are positive (no inverted/collapsed limbs).
                dets = np.linalg.det(stacked[:, :3, :3])
                assert np.all((dets > 0.5) & (dets < 2.0)), f"Bad bone det in {clip_name}: [{dets.min()}, {dets.max()}]"
                if t == dur * 0.5:
                    poses_at_mid[clip_name] = stacked

            raw = skel.evaluate_bone_bytes(clip_name, dur * 0.25, loop=True)
            assert len(raw) == MAX_BONES * 64

        # Distinct clips must produce meaningfully different joint poses.
        assert np.abs(poses_at_mid["idle"] - poses_at_mid["walk"]).max() > 0.1
        assert np.abs(poses_at_mid["idle"] - poses_at_mid["paint"]).max() > 0.1
        assert np.abs(poses_at_mid["idle"] - poses_at_mid["caught"]).max() > 0.1

        # Case-insensitive lookup and unknown-clip graceful bind-pose fallback.
        assert skel.get_clip("IDLE") is skel.get_clip("idle")
        fallback = skel.evaluate_bone_matrices("nonexistent_clip", 1.0)
        assert len(fallback) == 68
        assert np.allclose(np.array(fallback[0]), np.eye(4), atol=1e-4)


class TestLucienneSkinnedGPU:
    def test_lucienne_renders_and_animates_on_l1_spawn_headless_gpu(self) -> None:
        """Headless GPU test: render Lucienne at L1 SPAWN across clips + SandboxApp controls."""
        script = """
import numpy as np
from pyglm import glm
from src.core.input_state import InputState
from src.core.scene import CharacterState
from src.core.types import Transform
from src.render.animator import CHARACTER_GLB_PATHS, load_character_glb
from src.render.glb_loader import LEVEL_GLB_PATHS, load_level_glb
from src.render.renderer3d import Renderer3D
from src.render.sandbox import KEY_LEFT_BRACKET, KEY_RIGHT_BRACKET, KEY_SPACE, SandboxApp
from src.render.window import Window

def capture_rgb(win: Window) -> np.ndarray:
    arr = np.asarray(win.capture_framebuffer(), dtype=np.float32)
    _ = win.ctx.error
    return arr

def assert_no_gl_error(win: Window) -> None:
    err = win.ctx.error
    assert err == "GL_NO_ERROR", err

# Part 1: Direct Renderer3D + CharacterRigGPU verification on L1 SPAWN.
win = Window(width=320, height=180, visible=False)
try:
    scene, res = load_level_glb(win.ctx, LEVEL_GLB_PATHS["L1"])
    rig = load_character_glb(win.ctx, CHARACTER_GLB_PATHS["lucienne"], name="lucienne")
    renderer = Renderer3D(win.ctx)
    try:
        spawn = scene.markers["SPAWN"]
        scene.camera.position = spawn.position + glm.vec3(0.0, 1.35, 2.8)
        scene.camera.target = spawn.position + glm.vec3(0.0, 0.95, 0.0)

        lucienne = CharacterState(
            name="lucienne",
            transform=Transform(position=glm.vec3(spawn.position)),
            visible=False,
            animation="idle",
            animation_time=0.0,
            animation_loop=True,
        )
        scene.characters["lucienne"] = lucienne

        # Baseline without Lucienne visible
        st_hidden = renderer.render(scene, res, win.aspect_ratio, character_rigs={"lucienne": rig})
        assert_no_gl_error(win)
        assert st_hidden.skinned_draws == 0
        img_hidden = capture_rgb(win)

        # Lucienne visible in idle pose
        lucienne.visible = True
        st_idle = renderer.render(scene, res, win.aspect_ratio, character_rigs={"lucienne": rig})
        assert_no_gl_error(win)
        assert st_idle.skinned_draws == 1
        img_idle = capture_rgb(win)
        diff_vis = float(np.abs(img_idle - img_hidden).max())
        changed_px = int((np.abs(img_idle - img_hidden).max(axis=2) > 5.0).sum())
        assert diff_vis > 20.0 and changed_px > 400, f"Lucienne barely visible: diff={diff_vis}, px={changed_px}"

        # Switch to 'paint' mid-clip -> visibly different limb silhouette
        lucienne.animation = "paint"
        lucienne.animation_time = rig.skeleton.get_clip_duration("paint") * 0.5
        st_paint = renderer.render(scene, res, win.aspect_ratio, character_rigs={"lucienne": rig})
        assert_no_gl_error(win)
        assert st_paint.skinned_draws == 1
        img_paint = capture_rgb(win)
        assert float(np.abs(img_paint - img_idle).max()) > 20.0, "Switching clip idle -> paint did not deform mesh"

        # Verify walk advances cleanly across two frames
        lucienne.animation = "walk"
        lucienne.animation_time = 0.0
        renderer.render(scene, res, win.aspect_ratio, character_rigs={"lucienne": rig})
        img_w0 = capture_rgb(win)
        lucienne.animation_time = 0.35
        renderer.render(scene, res, win.aspect_ratio, character_rigs={"lucienne": rig})
        assert_no_gl_error(win)
        img_w1 = capture_rgb(win)
        assert float(np.abs(img_w1 - img_w0).max()) > 20.0, "Advancing walk animation_time did not move Lucienne"
    finally:
        renderer.release()
        rig.release()
        res.release()
finally:
    win.close()

# Part 2: SandboxApp integration check ([ / ] / Space + SPAWN placement + level switch).
app = SandboxApp(width=320, height=180, visible=False, initial_level="L1")
try:
    assert "lucienne" in app.scene.characters
    luc = app.scene.characters["lucienne"]
    assert luc.animation == "idle"
    assert luc.transform.position == app.scene.markers["SPAWN"].position

    st = app.step_frame(dt=0.1)
    assert st.skinned_draws == 1
    assert luc.animation_time > 0.0
    assert app.window.ctx.error == "GL_NO_ERROR"

    # Press ']' to cycle to next clip (resets animation_time to 0)
    app._handle_actions(InputState(keys_pressed={KEY_RIGHT_BRACKET}))
    next_clip = app.scene.characters["lucienne"].animation
    assert next_clip != "idle"
    assert app.scene.characters["lucienne"].animation_time == 0.0

    # Press '[' to cycle back to 'idle'
    app._handle_actions(InputState(keys_pressed={KEY_LEFT_BRACKET}))
    assert app.scene.characters["lucienne"].animation == "idle"

    # Press Space to pause animation -> _update_scene must hold animation_time constant
    app._handle_actions(InputState(keys_pressed={KEY_SPACE}))
    t_before = app.scene.characters["lucienne"].animation_time
    app._update_scene(InputState(), 0.25)
    assert app.scene.characters["lucienne"].animation_time == t_before

    # Switch to L2 -> Lucienne automatically spawns at L2 SPAWN
    app.load_level("L2")
    assert "lucienne" in app.scene.characters
    assert app.scene.characters["lucienne"].transform.position == app.scene.markers["SPAWN"].position
    st_l2 = app.step_frame(dt=0.05)
    assert st_l2.skinned_draws == 1
    assert app.window.ctx.error == "GL_NO_ERROR"
finally:
    app.close()
"""
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
