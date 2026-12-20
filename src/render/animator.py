"""glTF 2.0 skeletal animation evaluator and standalone character rig loader.

Architecture:
- CPU layer (`Skeleton`, `AnimationClip`, `load_character_cpu`): pure Python + `pygltflib` +
  `numpy` + `PyGLM` (zero OpenGL/GLFW imports). Fully unit-testable headless in `pytest`.
- GPU layer (`CharacterRigGPU`, `upload_character_to_gpu`, `load_character_glb`): uploads the
  character's skinned mesh (`skin_vbo` with `4i 4f`) and embedded textures via `glb_loader`.
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
import pygltflib
from pyglm import glm

from src.render.glb_loader import (
    CPUImage,
    CPUMaterial,
    CPUMesh,
    CPUSampler,
    GPUMaterial,
    GPUMesh,
    _load_images,
    _load_materials,
    _load_meshes,
    _load_samplers,
    _read_accessor,
    gltf_node_local_transform,
    gltf_quat_to_glm,
    upload_cpu_mesh_to_gpu,
    upload_materials_and_textures,
)

if TYPE_CHECKING:
    import moderngl

REPO_ROOT = Path(__file__).resolve().parents[2]
CHARACTERS_DIR = REPO_ROOT / "characters"

CHARACTER_GLB_PATHS: dict[str, Path] = {
    "lucienne": CHARACTERS_DIR / "lucienne.glb",
    "lady": CHARACTERS_DIR / "lady.glb",
    "ophelia": CHARACTERS_DIR / "ophelia.glb",
}

# Must match `const int MAX_BONES = 100;` in `shaders/skinned.vert`.
MAX_BONES = 100

ChannelPath = Literal["translation", "rotation", "scale"]
InterpolationMode = Literal["LINEAR", "STEP", "CUBICSPLINE"]

_IDENTITY_MAT4 = glm.mat4(1.0)
_IDENTITY_MAT4_BYTES = _IDENTITY_MAT4.to_bytes()


# ---------------------------------------------------------------------------
# Pure CPU interpolation & matrix math helpers (OpenGL-free)
# ---------------------------------------------------------------------------


def lerp_vec3(a: glm.vec3, b: glm.vec3, t: float) -> glm.vec3:
    """Linearly interpolate two 3D vectors."""
    return a + (b - a) * t


def normalize_quat(q: glm.quat) -> glm.quat:
    """Safely normalize a quaternion, falling back to identity on near-zero length."""
    norm = float(glm.length(q))
    if norm > 1e-8:
        return q / norm
    return glm.quat(1.0, 0.0, 0.0, 0.0)


def slerp_quat(q0: glm.quat, q1: glm.quat, t: float) -> glm.quat:
    """Shortest-arc Spherical Linear Interpolation (SLERP) between two quaternions."""
    a = normalize_quat(q0)
    b = normalize_quat(q1)

    if t <= 0.0:
        return a
    if t >= 1.0:
        return b

    dot = float(glm.dot(a, b))
    # Flip sign to guarantee shortest-arc path (prevents 360-degree limb twisting).
    if dot < 0.0:
        b = -b
        dot = -dot

    # Use normalized LERP when quaternions are nearly identical to avoid sin(theta) -> 0.
    if dot > 0.9995:
        return normalize_quat(a * (1.0 - t) + b * t)

    theta = math.acos(min(1.0, dot))
    sin_theta = math.sin(theta)
    w0 = math.sin((1.0 - t) * theta) / sin_theta
    w1 = math.sin(t * theta) / sin_theta
    return normalize_quat(a * w0 + b * w1)


def cubic_spline_vec3(
    v0: glm.vec3,
    out_tangent0: glm.vec3,
    in_tangent1: glm.vec3,
    v1: glm.vec3,
    dt: float,
    t: float,
) -> glm.vec3:
    """Evaluate a glTF 2.0 Hermite cubic spline segment for a 3D vector."""
    t2 = t * t
    t3 = t2 * t
    h00 = 2.0 * t3 - 3.0 * t2 + 1.0
    h10 = t3 - 2.0 * t2 + t
    h01 = -2.0 * t3 + 3.0 * t2
    h11 = t3 - t2
    return v0 * h00 + out_tangent0 * (h10 * dt) + v1 * h01 + in_tangent1 * (h11 * dt)


def cubic_spline_quat(
    v0: glm.quat,
    out_tangent0: glm.quat,
    in_tangent1: glm.quat,
    v1: glm.quat,
    dt: float,
    t: float,
) -> glm.quat:
    """Evaluate a glTF 2.0 Hermite cubic spline segment for a unit quaternion."""
    t2 = t * t
    t3 = t2 * t
    h00 = 2.0 * t3 - 3.0 * t2 + 1.0
    h10 = t3 - 2.0 * t2 + t
    h01 = -2.0 * t3 + 3.0 * t2
    h11 = t3 - t2
    raw = v0 * h00 + out_tangent0 * (h10 * dt) + v1 * h01 + in_tangent1 * (h11 * dt)
    return normalize_quat(raw)


def wrap_animation_time(time_s: float, duration: float, *, loop: bool = True) -> float:
    """Map an unbounded playback timestamp into `[0, duration]` (looping or clamped)."""
    if duration <= 1e-8:
        return 0.0
    if loop:
        wrapped = math.fmod(time_s, duration)
        return wrapped + duration if wrapped < 0.0 else wrapped
    return max(0.0, min(duration, time_s))


def find_keyframe_segment(times: Sequence[float] | np.ndarray, t: float) -> tuple[int, int, float]:
    """Find keyframe indices `(i0, i1)` and normalized factor `alpha` in `[0, 1]` for time `t`."""
    count = len(times)
    if count <= 1 or t <= float(times[0]):
        return (0, 0, 0.0)
    if t >= float(times[count - 1]):
        return (count - 1, count - 1, 0.0)

    idx = bisect.bisect_right(times, t) - 1
    idx = max(0, min(idx, count - 2))
    t0 = float(times[idx])
    t1 = float(times[idx + 1])
    span = t1 - t0
    alpha = (t - t0) / span if span > 1e-8 else 0.0
    return (idx, idx + 1, alpha)


def gltf_mat4_to_glm(raw16: Sequence[float] | np.ndarray) -> glm.mat4:
    """Decode a glTF 2.0 column-major 16-float matrix into a PyGLM `glm.mat4`."""
    return glm.mat4(
        glm.vec4(float(raw16[0]), float(raw16[1]), float(raw16[2]), float(raw16[3])),
        glm.vec4(float(raw16[4]), float(raw16[5]), float(raw16[6]), float(raw16[7])),
        glm.vec4(float(raw16[8]), float(raw16[9]), float(raw16[10]), float(raw16[11])),
        glm.vec4(float(raw16[12]), float(raw16[13]), float(raw16[14]), float(raw16[15])),
    )


def compose_trs_matrix(translation: glm.vec3, rotation: glm.quat, scale: glm.vec3) -> glm.mat4:
    """Compose `T * R * S` affine transform matrix."""
    m = glm.translate(_IDENTITY_MAT4, translation) * glm.mat4_cast(rotation)
    if scale.x != 1.0 or scale.y != 1.0 or scale.z != 1.0:
        return glm.scale(m, scale)
    return m


def pack_bone_matrices_bytes(
    matrices: Sequence[glm.mat4],
    *,
    max_bones: int = MAX_BONES,
) -> bytes:
    """Pack up to `max_bones` bone matrices into contiguous OpenGL column-major float32 bytes."""
    count = len(matrices)
    if count > max_bones:
        raise ValueError(f"Skeleton has {count} joints, exceeding shader limit MAX_BONES={max_bones}")
    chunks = [m.to_bytes() for m in matrices]
    if count < max_bones:
        chunks.append(_IDENTITY_MAT4_BYTES * (max_bones - count))
    return b"".join(chunks)


# ---------------------------------------------------------------------------
# CPU Skeleton & AnimationClip dataclasses (OpenGL-free)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SkeletonNode:
    """Single node in a topologically sorted skeleton hierarchy."""

    gltf_node_index: int
    name: str
    parent_index: int | None  # Index into Skeleton.nodes (< own index), or None for roots
    rest_translation: glm.vec3
    rest_rotation: glm.quat
    rest_scale: glm.vec3


@dataclass
class AnimationChannel:
    """Single keyframed TRS track targeting one node slot in `Skeleton.nodes`."""

    node_slot: int
    path: ChannelPath
    interpolation: InterpolationMode
    times: tuple[float, ...]
    # For STEP/LINEAR: tuple of glm.vec3 (translation/scale) or glm.quat (rotation).
    # For CUBICSPLINE: tuple of (in_tangent, value, out_tangent) 3-tuples.
    values: tuple[object, ...]

    def sample_vec3(self, t: float) -> glm.vec3:
        i0, i1, alpha = find_keyframe_segment(self.times, t)
        if self.interpolation == "CUBICSPLINE":
            if i0 == i1:
                return self.values[i0][1]  # type: ignore[index,return-value]
            _a0, v0, b0 = self.values[i0]  # type: ignore[misc]
            a1, v1, _b1 = self.values[i1]  # type: ignore[misc]
            dt = self.times[i1] - self.times[i0]
            return cubic_spline_vec3(v0, b0, a1, v1, dt, alpha)

        v0 = self.values[i0]
        if i0 == i1 or self.interpolation == "STEP":
            return v0  # type: ignore[return-value]
        v1 = self.values[i1]
        return lerp_vec3(v0, v1, alpha)  # type: ignore[arg-type]

    def sample_quat(self, t: float) -> glm.quat:
        i0, i1, alpha = find_keyframe_segment(self.times, t)
        if self.interpolation == "CUBICSPLINE":
            if i0 == i1:
                return normalize_quat(self.values[i0][1])  # type: ignore[index,arg-type]
            _a0, v0, b0 = self.values[i0]  # type: ignore[misc]
            a1, v1, _b1 = self.values[i1]  # type: ignore[misc]
            dt = self.times[i1] - self.times[i0]
            return cubic_spline_quat(v0, b0, a1, v1, dt, alpha)

        q0 = self.values[i0]
        if i0 == i1 or self.interpolation == "STEP":
            return q0  # type: ignore[return-value]
        q1 = self.values[i1]
        return slerp_quat(q0, q1, alpha)  # type: ignore[arg-type]


@dataclass(frozen=True)
class AnimationClip:
    """Named glTF animation clip with its duration and node channels."""

    name: str
    duration: float
    channels: tuple[AnimationChannel, ...]


@dataclass
class Skeleton:
    """CPU-side glTF skin + hierarchy + animation clips evaluator."""

    name: str
    nodes: tuple[SkeletonNode, ...]
    joint_node_indices: tuple[int, ...]  # Skin joint j -> dense slot in self.nodes
    inverse_bind_matrices: tuple[glm.mat4, ...]
    node_index_map: dict[int, int]  # Raw glTF node index -> dense slot in self.nodes
    clips: dict[str, AnimationClip] = field(default_factory=dict)
    initial_root_matrix: glm.mat4 = field(default_factory=lambda: glm.mat4(1.0))
    _clip_lookup_lower: dict[str, str] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if len(self.joint_node_indices) != len(self.inverse_bind_matrices):
            raise ValueError(
                f"Joint count ({len(self.joint_node_indices)}) does not match "
                f"inverseBindMatrices count ({len(self.inverse_bind_matrices)})"
            )
        self._clip_lookup_lower = {name.lower(): name for name in self.clips}

    @property
    def joint_count(self) -> int:
        return len(self.joint_node_indices)

    @property
    def clip_names(self) -> tuple[str, ...]:
        return tuple(self.clips.keys())

    def has_clip(self, name: str) -> bool:
        return self.get_clip(name) is not None

    def get_clip(self, name: str) -> AnimationClip | None:
        clip = self.clips.get(name)
        if clip is not None:
            return clip
        canonical = self._clip_lookup_lower.get(name.lower())
        return self.clips.get(canonical) if canonical is not None else None

    def get_clip_duration(self, name: str) -> float:
        clip = self.get_clip(name)
        return clip.duration if clip is not None else 0.0

    def evaluate_bind_pose(self) -> list[glm.mat4]:
        """Compute skinning matrices at the skeleton's rest/bind pose (expected ~= Identity)."""
        return self._compute_skin_matrices(
            [n.rest_translation for n in self.nodes],
            [n.rest_rotation for n in self.nodes],
            [n.rest_scale for n in self.nodes],
        )

    def evaluate_bone_matrices(
        self,
        animation: str | None,
        time_s: float,
        *,
        loop: bool = True,
    ) -> list[glm.mat4]:
        """Evaluate joint skinning matrices `G_joint(t) * IBM_joint` for `animation` at `time_s`."""
        clip = self.get_clip(animation) if animation else None
        if clip is None:
            return self.evaluate_bind_pose()

        sample_t = wrap_animation_time(time_s, clip.duration, loop=loop)
        translations = [n.rest_translation for n in self.nodes]
        rotations = [n.rest_rotation for n in self.nodes]
        scales = [n.rest_scale for n in self.nodes]

        for ch in clip.channels:
            if ch.path == "translation":
                translations[ch.node_slot] = ch.sample_vec3(sample_t)
            elif ch.path == "rotation":
                rotations[ch.node_slot] = ch.sample_quat(sample_t)
            elif ch.path == "scale":
                scales[ch.node_slot] = ch.sample_vec3(sample_t)

        return self._compute_skin_matrices(translations, rotations, scales)

    def evaluate_bone_bytes(
        self,
        animation: str | None,
        time_s: float,
        *,
        loop: bool = True,
        max_bones: int = MAX_BONES,
    ) -> bytes:
        """Evaluate skinning matrices and pack into column-major `mat4[max_bones]` bytes."""
        mats = self.evaluate_bone_matrices(animation, time_s, loop=loop)
        return pack_bone_matrices_bytes(mats, max_bones=max_bones)

    def _compute_skin_matrices(
        self,
        translations: list[glm.vec3],
        rotations: list[glm.quat],
        scales: list[glm.vec3],
    ) -> list[glm.mat4]:
        global_mats: list[glm.mat4] = [_IDENTITY_MAT4] * len(self.nodes)
        for slot, node in enumerate(self.nodes):
            local_mat = compose_trs_matrix(translations[slot], rotations[slot], scales[slot])
            if node.parent_index is not None:
                global_mats[slot] = global_mats[node.parent_index] * local_mat
            else:
                global_mats[slot] = local_mat

        return [
            global_mats[joint_slot] * ibm
            for joint_slot, ibm in zip(self.joint_node_indices, self.inverse_bind_matrices, strict=True)
        ]


@dataclass
class CharacterRigCPU:
    """OpenGL-free standalone character rig (mesh + materials + textures + skeleton)."""

    name: str
    source_path: Path
    mesh: CPUMesh
    materials: list[CPUMaterial]
    images: list[CPUImage]
    samplers: list[CPUSampler]
    skeleton: Skeleton
    default_animation: str


@dataclass
class CharacterRigGPU:
    """VRAM-uploaded character mesh, textures, and CPU skeleton evaluator."""

    name: str
    mesh: GPUMesh
    materials: list[GPUMaterial]
    default_material: GPUMaterial
    textures: list[moderngl.Texture]
    skeleton: Skeleton
    default_animation: str
    _released: bool = field(default=False, init=False, repr=False)

    def get_material(self, material_index: int | None) -> GPUMaterial:
        if material_index is None or material_index < 0 or material_index >= len(self.materials):
            return self.default_material
        return self.materials[material_index]

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        self.mesh.release()
        for tex in self.textures:
            tex.release()


# ---------------------------------------------------------------------------
# glTF Skeleton & Animation Extraction (CPU)
# ---------------------------------------------------------------------------


def _build_parent_map(gltf: pygltflib.GLTF2) -> dict[int, int]:
    parent_map: dict[int, int] = {}
    for p_idx, node in enumerate(gltf.nodes or []):
        for c_idx in node.children or []:
            parent_map[c_idx] = p_idx
    return parent_map


def _topological_sort_nodes(relevant: set[int], parent_map: dict[int, int]) -> list[int]:
    """Order node indices so every parent strictly precedes its children."""
    ordered: list[int] = []
    visited: set[int] = set()

    def visit(idx: int) -> None:
        if idx in visited:
            return
        parent = parent_map.get(idx)
        if parent is not None and parent in relevant:
            visit(parent)
        visited.add(idx)
        ordered.append(idx)

    for idx in sorted(relevant):
        visit(idx)
    return ordered


def _decode_channel_values(
    raw_output: np.ndarray,
    path: ChannelPath,
    interpolation: InterpolationMode,
    key_count: int,
) -> tuple[object, ...]:
    arr = np.asarray(raw_output, dtype=np.float32)

    if interpolation == "CUBICSPLINE":
        comps = 4 if path == "rotation" else 3
        triplets = arr.reshape((key_count, 3, comps))
        if path == "rotation":
            return tuple(
                (
                    glm.quat(float(t[0, 3]), float(t[0, 0]), float(t[0, 1]), float(t[0, 2])),
                    gltf_quat_to_glm(t[1]),
                    glm.quat(float(t[2, 3]), float(t[2, 0]), float(t[2, 1]), float(t[2, 2])),
                )
                for t in triplets
            )
        return tuple(
            (
                glm.vec3(float(t[0, 0]), float(t[0, 1]), float(t[0, 2])),
                glm.vec3(float(t[1, 0]), float(t[1, 1]), float(t[1, 2])),
                glm.vec3(float(t[2, 0]), float(t[2, 1]), float(t[2, 2])),
            )
            for t in triplets
        )

    if path == "rotation":
        return tuple(gltf_quat_to_glm(q) for q in arr)
    return tuple(glm.vec3(float(v[0]), float(v[1]), float(v[2])) for v in arr)


def extract_skeleton_from_gltf(
    gltf: pygltflib.GLTF2,
    blob: bytes,
    *,
    skin_index: int = 0,
    mesh_node_index: int | None = None,
    name_override: str | None = None,
) -> Skeleton:
    """Extract a `Skeleton` (joints, hierarchy, IBMs, and clips) from a parsed `GLTF2`."""
    skins = gltf.skins or []
    if skin_index < 0 or skin_index >= len(skins):
        raise ValueError(f"Invalid skin_index={skin_index}; glTF contains {len(skins)} skin(s)")

    skin = skins[skin_index]
    joints = list(skin.joints or [])
    if not joints:
        raise ValueError(f"glTF skin[{skin_index}] has no joints")
    if len(joints) > MAX_BONES:
        raise ValueError(f"Skin {skin.name!r} has {len(joints)} joints, exceeding MAX_BONES={MAX_BONES}")

    nodes = gltf.nodes or []
    parent_map = _build_parent_map(gltf)

    # Collect all skin joints plus every ancestor up to scene root so global transforms match bind pose.
    relevant: set[int] = set()
    for j_idx in joints:
        cur: int | None = j_idx
        while cur is not None and cur not in relevant:
            relevant.add(cur)
            cur = parent_map.get(cur)
    if skin.skeleton is not None:
        cur = skin.skeleton
        while cur is not None and cur not in relevant:
            relevant.add(cur)
            cur = parent_map.get(cur)

    topo = _topological_sort_nodes(relevant, parent_map)
    node_index_map = {gltf_idx: slot for slot, gltf_idx in enumerate(topo)}

    skel_nodes: list[SkeletonNode] = []
    for gltf_idx in topo:
        node = nodes[gltf_idx]
        tr, _ = gltf_node_local_transform(node)
        raw_parent = parent_map.get(gltf_idx)
        parent_slot = node_index_map.get(raw_parent) if raw_parent is not None else None
        skel_nodes.append(
            SkeletonNode(
                gltf_node_index=gltf_idx,
                name=node.name or f"node_{gltf_idx}",
                parent_index=parent_slot,
                rest_translation=tr.position,
                rest_rotation=tr.rotation,
                rest_scale=tr.scale,
            )
        )

    joint_slots = tuple(node_index_map[j_idx] for j_idx in joints)

    if skin.inverseBindMatrices is not None:
        ibm_raw = _read_accessor(gltf, blob, skin.inverseBindMatrices)
        ibms = tuple(gltf_mat4_to_glm(ibm_raw[i]) for i in range(len(joints)))
    else:
        ibms = tuple(glm.mat4(1.0) for _ in joints)

    # Determine initial armature root world matrix (identity for standalone characters like lucienne.glb).
    initial_root_matrix = glm.mat4(1.0)
    if mesh_node_index is not None:
        root_idx = parent_map.get(mesh_node_index, mesh_node_index)
        chain: list[int] = []
        cur = root_idx
        while cur is not None:
            chain.append(cur)
            cur = parent_map.get(cur)
        for idx in reversed(chain):
            _, lm = gltf_node_local_transform(nodes[idx])
            initial_root_matrix = initial_root_matrix * lm

    # Extract animation clips whose channels target nodes in this skeleton.
    clips: dict[str, AnimationClip] = {}
    for anim_idx, anim in enumerate(gltf.animations or []):
        clip_name = anim.name or f"clip_{anim_idx}"
        channels: list[AnimationChannel] = []
        duration = 0.0

        for ch in anim.channels or []:
            if ch.target is None or ch.target.node is None:
                continue
            node_slot = node_index_map.get(ch.target.node)
            if node_slot is None:
                continue
            path = ch.target.path
            if path not in ("translation", "rotation", "scale"):
                continue

            sampler = anim.samplers[ch.sampler]
            raw_interp = (sampler.interpolation or "LINEAR").upper()
            if raw_interp not in ("LINEAR", "STEP", "CUBICSPLINE"):
                raw_interp = "LINEAR"
            interp: InterpolationMode = raw_interp  # type: ignore[assignment]

            times_arr = _read_accessor(gltf, blob, sampler.input).astype(np.float32, copy=False).reshape(-1)
            if len(times_arr) == 0:
                continue
            raw_out = _read_accessor(gltf, blob, sampler.output)
            times_tuple = tuple(float(t) for t in times_arr)
            duration = max(duration, times_tuple[-1])

            decoded_vals = _decode_channel_values(raw_out, path, interp, len(times_tuple))
            channels.append(
                AnimationChannel(
                    node_slot=node_slot,
                    path=path,  # type: ignore[arg-type]
                    interpolation=interp,
                    times=times_tuple,
                    values=decoded_vals,
                )
            )

        if channels:
            clips[clip_name] = AnimationClip(
                name=clip_name,
                duration=duration,
                channels=tuple(channels),
            )

    return Skeleton(
        name=name_override or skin.name or f"skin_{skin_index}",
        nodes=tuple(skel_nodes),
        joint_node_indices=joint_slots,
        inverse_bind_matrices=ibms,
        node_index_map=node_index_map,
        clips=clips,
        initial_root_matrix=initial_root_matrix,
    )


def load_character_cpu(
    path: str | Path,
    *,
    name: str | None = None,
    decode_images: bool = True,
) -> CharacterRigCPU:
    """Load a standalone rigged character `.glb` (e.g. `characters/lucienne.glb`) on CPU."""
    glb_path = Path(path)
    if not glb_path.exists():
        raise FileNotFoundError(f"Character glTF file not found: {glb_path}")

    gltf = pygltflib.GLTF2().load(str(glb_path))
    blob = gltf.binary_blob() or b""

    images = _load_images(gltf, blob, glb_path.parent, decode_images=decode_images)
    samplers = _load_samplers(gltf)
    materials = _load_materials(gltf)
    meshes = _load_meshes(gltf, blob)

    skinned_node_idx: int | None = None
    mesh_index: int | None = None
    skin_index: int | None = None
    for idx, node in enumerate(gltf.nodes or []):
        if node.skin is not None and node.mesh is not None:
            skinned_node_idx = idx
            mesh_index = node.mesh
            skin_index = node.skin
            break

    if skinned_node_idx is None or mesh_index is None or skin_index is None:
        raise ValueError(f"No skinned mesh node found in character glTF: {glb_path}")

    char_name = name or glb_path.stem.lower()
    skeleton = extract_skeleton_from_gltf(
        gltf,
        blob,
        skin_index=skin_index,
        mesh_node_index=skinned_node_idx,
        name_override=char_name,
    )

    idle_clip = skeleton.get_clip("idle")
    if idle_clip is not None:
        default_animation = idle_clip.name
    elif skeleton.clip_names:
        default_animation = skeleton.clip_names[0]
    else:
        default_animation = ""

    return CharacterRigCPU(
        name=char_name,
        source_path=glb_path,
        mesh=meshes[mesh_index],
        materials=materials,
        images=images,
        samplers=samplers,
        skeleton=skeleton,
        default_animation=default_animation,
    )


def upload_character_to_gpu(ctx: moderngl.Context, rig: CharacterRigCPU) -> CharacterRigGPU:
    """Upload a `CharacterRigCPU` mesh (including `skin_vbo`) and textures to ModernGL VRAM."""
    gpu_textures, gpu_materials, default_material = upload_materials_and_textures(
        ctx,
        rig.images,
        rig.materials,
        rig.samplers,
    )
    gpu_mesh = upload_cpu_mesh_to_gpu(ctx, rig.mesh)
    return CharacterRigGPU(
        name=rig.name,
        mesh=gpu_mesh,
        materials=gpu_materials,
        default_material=default_material,
        textures=gpu_textures,
        skeleton=rig.skeleton,
        default_animation=rig.default_animation,
    )


def load_character_glb(
    ctx: moderngl.Context,
    path: str | Path,
    *,
    name: str | None = None,
) -> CharacterRigGPU:
    """Convenience helper: load a character `.glb` on CPU and upload it to ModernGL VRAM."""
    rig_cpu = load_character_cpu(path, name=name, decode_images=True)
    return upload_character_to_gpu(ctx, rig_cpu)
