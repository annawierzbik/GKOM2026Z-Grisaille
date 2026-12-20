"""glTF 2.0 (.glb) level loader split into OpenGL-free CPU extraction and ModernGL GPU upload.

Architecture:
- CPU layer (`load_glb_cpu`): uses only `pygltflib`, `numpy`, `Pillow`, `PyGLM`, and `src.core`.
  Fully testable in headless pytest without an OpenGL context.
- GPU layer (`upload_level_to_gpu` / `load_level_glb`): lazily imports `moderngl`, uploads
  deduplicated meshes and embedded textures to VRAM, and provides deterministic `.release()`.
"""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pygltflib
from PIL import Image
from pyglm import glm

from src.core.scene import (
    CharacterState,
    LevelScene,
    LightObject,
    TriggerZone,
    WorldObject,
)
from src.core.types import AABB, CollisionMesh, Color, ObjectState, Transform

if TYPE_CHECKING:
    import moderngl

REPO_ROOT = Path(__file__).resolve().parents[2]

LEVEL_GLB_PATHS: dict[str, Path] = {
    "L1": REPO_ROOT / "levels" / "L1" / "L1_level.glb",
    "L2": REPO_ROOT / "levels" / "L2" / "L2_level.glb",
    "L3": REPO_ROOT / "levels" / "L3" / "L3_level.glb",
    "F": REPO_ROOT / "levels" / "F" / "F_level.glb",
}

# glTF 2.0 accessor componentType -> NumPy dtype
_COMPONENT_DTYPES: dict[int, np.dtype[Any]] = {
    5120: np.dtype("<i1"),  # BYTE
    5121: np.dtype("<u1"),  # UNSIGNED_BYTE
    5122: np.dtype("<i2"),  # SHORT
    5123: np.dtype("<u2"),  # UNSIGNED_SHORT
    5125: np.dtype("<u4"),  # UNSIGNED_INT
    5126: np.dtype("<f4"),  # FLOAT
}

_ACCESSOR_TYPE_COUNTS: dict[str, int] = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT2": 4,
    "MAT3": 9,
    "MAT4": 16,
}

# glTF sampler wrap / filter constants
GL_NEAREST = 9728
GL_LINEAR = 9729
GL_NEAREST_MIPMAP_NEAREST = 9984
GL_LINEAR_MIPMAP_NEAREST = 9985
GL_NEAREST_MIPMAP_LINEAR = 9986
GL_LINEAR_MIPMAP_LINEAR = 9987
GL_REPEAT = 10497
GL_CLAMP_TO_EDGE = 33071
GL_MIRRORED_REPEAT = 33648
GL_TRIANGLES = 4

# RGB hints for LIGHT_* extras["color"] strings (linear-ish RGB)
_LIGHT_COLOR_MAP: dict[str, tuple[float, float, float]] = {
    "yellow": (1.0, 0.88, 0.45),
    "red": (1.0, 0.30, 0.20),
    "blue": (0.30, 0.58, 1.0),
    "green": (0.35, 0.90, 0.48),
    "orange": (1.0, 0.55, 0.20),
    "violet": (0.68, 0.40, 0.95),
    "cool bluish": (0.58, 0.72, 0.95),
    "cool blue-green": (0.48, 0.78, 0.82),
}

_GAME_COLORS: dict[str, Color] = {
    "yellow": Color.YELLOW,
    "red": Color.RED,
    "blue": Color.BLUE,
    "green": Color.GREEN,
    "orange": Color.ORANGE,
    "violet": Color.VIOLET,
}


# ---------------------------------------------------------------------------
# CPU-side dataclasses (OpenGL-free)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CPUSampler:
    wrap_s: int = GL_REPEAT
    wrap_t: int = GL_REPEAT
    mag_filter: int = GL_LINEAR
    min_filter: int = GL_LINEAR_MIPMAP_LINEAR


@dataclass
class CPUImage:
    index: int
    name: str
    mime_type: str
    width: int
    height: int
    # Top-down tightly packed RGBA bytes (None if loaded with decode_images=False)
    rgba_bytes: bytes | None = None


@dataclass
class CPUMaterial:
    index: int
    name: str
    base_color_factor: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    base_color_texture: int | None = None  # index into LoadedLevelCPU.images
    base_color_sampler: int | None = None  # index into LoadedLevelCPU.samplers
    metallic_factor: float = 0.0
    roughness_factor: float = 0.85
    normal_texture: int | None = None
    normal_sampler: int | None = None
    normal_scale: float = 1.0
    emissive_factor: tuple[float, float, float] = (0.0, 0.0, 0.0)
    emissive_strength: float = 1.0
    emissive_texture: int | None = None
    emissive_sampler: int | None = None
    alpha_mode: str = "OPAQUE"  # "OPAQUE" | "MASK" | "BLEND"
    alpha_cutoff: float = 0.5
    double_sided: bool = False
    extras: dict[str, Any] = field(default_factory=dict)

    @property
    def effective_emissive(self) -> tuple[float, float, float]:
        s = self.emissive_strength
        return (
            self.emissive_factor[0] * s,
            self.emissive_factor[1] * s,
            self.emissive_factor[2] * s,
        )

    @property
    def is_reflection(self) -> bool:
        return self.name.startswith("reflection_")


@dataclass
class CPUPrimitive:
    positions: np.ndarray  # (N, 3) float32
    normals: np.ndarray  # (N, 3) float32 (split flat normals preserved)
    uvs: np.ndarray  # (N, 2) float32
    colors: np.ndarray  # (N, 3) float32 (default ones if COLOR_0 absent)
    indices: np.ndarray  # (M,) uint32
    material_index: int | None = None
    has_uvs: bool = False
    has_vertex_colors: bool = False
    is_skinned: bool = False
    joints: np.ndarray | None = None  # (N, 4) uint16 joint indices into skin.joints
    weights: np.ndarray | None = None  # (N, 4) float32 normalized bone weights


@dataclass
class CPUMesh:
    index: int
    name: str
    primitives: list[CPUPrimitive]
    local_aabb: AABB


@dataclass
class GlowMeshRef:
    owner_name: str
    glow_node_name: str
    mesh_index: int
    local_transform: Transform


@dataclass
class VariantMeshRef:
    name: str
    mesh_index: int
    targets: list[str]
    local_aabb: AABB
    local_transform: Transform
    extras: dict[str, Any] = field(default_factory=dict)


@dataclass
class ObjectParentLink:
    parent_name: str
    initial_parent_matrix: glm.mat4


@dataclass
class EmbeddedCharacterRef:
    name: str
    mesh_node_name: str
    mesh_index: int
    initial_world_matrix: glm.mat4
    extras: dict[str, Any] = field(default_factory=dict)


@dataclass
class LoadedLevelCPU:
    """Complete OpenGL-free representation of a loaded level `.glb`."""

    level_id: str
    source_path: Path
    scene: LevelScene
    meshes: list[CPUMesh]
    materials: list[CPUMaterial]
    images: list[CPUImage]
    samplers: list[CPUSampler]
    object_meshes: dict[str, int] = field(default_factory=dict)
    object_parents: dict[str, ObjectParentLink] = field(default_factory=dict)
    glow_meshes: dict[str, GlowMeshRef] = field(default_factory=dict)
    variants: dict[str, VariantMeshRef] = field(default_factory=dict)
    variants_by_target: dict[str, list[str]] = field(default_factory=dict)
    character_meshes: dict[str, EmbeddedCharacterRef] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# GPU-side dataclasses (ModernGL resources)
# ---------------------------------------------------------------------------


@dataclass
class GPUMaterial:
    cpu: CPUMaterial
    base_color_tex: moderngl.Texture | None = None
    normal_tex: moderngl.Texture | None = None
    emissive_tex: moderngl.Texture | None = None


@dataclass
class GPUPrimitive:
    vbo: moderngl.Buffer
    ibo: moderngl.Buffer
    material_index: int | None
    vertex_count: int
    index_count: int
    skin_vbo: moderngl.Buffer | None = None
    _vaos: dict[int, moderngl.VertexArray] = field(default_factory=dict, repr=False)

    def get_vao(
        self,
        ctx: moderngl.Context,
        program: moderngl.Program,
    ) -> moderngl.VertexArray:
        """Lazily create and cache a VAO matching the given shader program's active attributes."""
        key = id(program)
        vao = self._vaos.get(key)
        if vao is not None:
            return vao

        # Primary vertex buffer layout: 3f pos (loc 0), 3f normal (loc 1), 2f uv (loc 2), 3f color (loc 3).
        # Skip unused attributes cleanly with ModernGL padding ('12x', '8x') if a shader omits them.
        slots: list[tuple[str, str, str]] = [
            ("in_position", "3f", "12x"),
            ("in_normal", "3f", "12x"),
            ("in_uv", "2f", "8x"),
            ("in_color", "3f", "12x"),
        ]
        fmt_parts: list[str] = []
        attr_names: list[str] = []
        for attr_name, fmt, pad in slots:
            if attr_name in program:
                fmt_parts.append(fmt)
                attr_names.append(attr_name)
            else:
                fmt_parts.append(pad)

        content: list[tuple[Any, ...]] = [(self.vbo, " ".join(fmt_parts), *attr_names)]

        # Optional skeletal skinning buffer layout: 4i joints (loc 4), 4f weights (loc 5).
        needs_joints = "in_joints" in program
        needs_weights = "in_weights" in program
        if needs_joints or needs_weights:
            if self.skin_vbo is None:
                raise ValueError(
                    "Shader requires skinning attributes (in_joints/in_weights), but primitive has no skin_vbo."
                )
            skin_fmt: list[str] = []
            skin_attrs: list[str] = []
            if needs_joints:
                skin_fmt.append("4i")
                skin_attrs.append("in_joints")
            else:
                skin_fmt.append("16x")
            if needs_weights:
                skin_fmt.append("4f")
                skin_attrs.append("in_weights")
            else:
                skin_fmt.append("16x")
            content.append((self.skin_vbo, " ".join(skin_fmt), *skin_attrs))

        vao = ctx.vertex_array(
            program,
            content,
            index_buffer=self.ibo,
            index_element_size=4,
        )
        self._vaos[key] = vao
        return vao

    def release(self) -> None:
        for vao in self._vaos.values():
            vao.release()
        self._vaos.clear()
        if self.skin_vbo is not None:
            self.skin_vbo.release()
        self.ibo.release()
        self.vbo.release()


@dataclass
class GPUMesh:
    index: int
    name: str
    primitives: list[GPUPrimitive]
    local_aabb: AABB

    def release(self) -> None:
        for prim in self.primitives:
            prim.release()


@dataclass
class GPUResources:
    """VRAM meshes, textures, and routing tables paired with a `LevelScene`."""

    level_id: str
    meshes: list[GPUMesh]
    materials: list[GPUMaterial]
    default_material: GPUMaterial
    textures: list[moderngl.Texture]
    object_meshes: dict[str, int]
    object_parents: dict[str, ObjectParentLink]
    glow_meshes: dict[str, GlowMeshRef]
    variants: dict[str, VariantMeshRef]
    variants_by_target: dict[str, list[str]]
    character_meshes: dict[str, EmbeddedCharacterRef]
    _released: bool = field(default=False, init=False, repr=False)

    def get_material(self, material_index: int | None) -> GPUMaterial:
        if material_index is None or material_index < 0 or material_index >= len(self.materials):
            return self.default_material
        return self.materials[material_index]

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        for mesh in self.meshes:
            mesh.release()
        for tex in self.textures:
            tex.release()


# ---------------------------------------------------------------------------
# Pure math & glTF decoding helpers (CPU)
# ---------------------------------------------------------------------------


def infer_level_id(path: Path) -> str:
    """Infer canonical level ID ('L1', 'L2', 'L3', 'F') from a `.glb` path."""
    stem_prefix = path.stem.split("_")[0].upper()
    if stem_prefix in ("L1", "L2", "L3", "F"):
        return stem_prefix
    parent_name = path.parent.name.upper()
    if parent_name in ("L1", "L2", "L3", "F"):
        return parent_name
    return path.stem


def gltf_quat_to_glm(xyzw: list[float] | tuple[float, float, float, float]) -> glm.quat:
    """Convert a glTF quaternion ``[x, y, z, w]`` to PyGLM ``glm.quat(w, x, y, z)``."""
    q = glm.quat(float(xyzw[3]), float(xyzw[0]), float(xyzw[1]), float(xyzw[2]))
    norm = glm.length(q)
    if norm > 1e-8:
        return q / norm
    return glm.quat(1.0, 0.0, 0.0, 0.0)


def decompose_matrix(mat: glm.mat4) -> Transform:
    """Decompose an affine 4x4 TRS matrix into a `Transform`."""
    scale = glm.vec3(1.0)
    rot = glm.quat(1.0, 0.0, 0.0, 0.0)
    pos = glm.vec3(0.0)
    skew = glm.vec3(0.0)
    persp = glm.vec4(0.0)
    if glm.decompose(mat, scale, rot, pos, skew, persp):
        norm = glm.length(rot)
        rot = (rot / norm) if norm > 1e-8 else glm.quat(1.0, 0.0, 0.0, 0.0)
        return Transform(position=pos, rotation=rot, scale=scale)
    return Transform(position=glm.vec3(mat[3].x, mat[3].y, mat[3].z))


def gltf_node_local_transform(node: pygltflib.Node) -> tuple[Transform, glm.mat4]:
    """Compute a glTF node's local `Transform` and column-major `glm.mat4`."""
    if node.matrix is not None and len(node.matrix) == 16:
        m = node.matrix
        mat = glm.mat4(
            glm.vec4(float(m[0]), float(m[1]), float(m[2]), float(m[3])),
            glm.vec4(float(m[4]), float(m[5]), float(m[6]), float(m[7])),
            glm.vec4(float(m[8]), float(m[9]), float(m[10]), float(m[11])),
            glm.vec4(float(m[12]), float(m[13]), float(m[14]), float(m[15])),
        )
        return decompose_matrix(mat), mat

    pos = (
        glm.vec3(float(node.translation[0]), float(node.translation[1]), float(node.translation[2]))
        if node.translation is not None
        else glm.vec3(0.0)
    )
    rot = gltf_quat_to_glm(node.rotation) if node.rotation is not None else glm.quat(1.0, 0.0, 0.0, 0.0)
    scale = (
        glm.vec3(float(node.scale[0]), float(node.scale[1]), float(node.scale[2]))
        if node.scale is not None
        else glm.vec3(1.0)
    )
    transform = Transform(position=pos, rotation=rot, scale=scale)
    return transform, transform.matrix()


def transform_points(points: np.ndarray, matrix: glm.mat4) -> np.ndarray:
    """Transform `(N, 3)` float32 points by a `glm.mat4` in vectorized NumPy."""
    if points.size == 0:
        return np.zeros((0, 3), dtype=np.float32)
    # np.array(glm.mat4) yields the mathematical row-major 4x4 matrix (translation in col 3).
    m = np.array(matrix, dtype=np.float32)
    rot_scale_t = m[:3, :3].T
    translation = m[:3, 3]
    return np.ascontiguousarray(points @ rot_scale_t + translation, dtype=np.float32)


def compute_aabb_from_points(points: np.ndarray) -> AABB:
    """Compute a tight `AABB` from `(N, 3)` points."""
    if points.size == 0:
        return AABB(min_pt=glm.vec3(0.0), max_pt=glm.vec3(0.0))
    mn = points.min(axis=0)
    mx = points.max(axis=0)
    return AABB(
        min_pt=glm.vec3(float(mn[0]), float(mn[1]), float(mn[2])),
        max_pt=glm.vec3(float(mx[0]), float(mx[1]), float(mx[2])),
    )


def compute_mesh_world_aabb(mesh: CPUMesh, world_matrix: glm.mat4) -> AABB:
    """Compute a tight world-space `AABB` by transforming all primitive vertices."""
    if not mesh.primitives:
        pos = glm.vec3(world_matrix[3].x, world_matrix[3].y, world_matrix[3].z)
        return AABB(min_pt=glm.vec3(pos), max_pt=glm.vec3(pos))

    all_world = [transform_points(prim.positions, world_matrix) for prim in mesh.primitives if prim.positions.size > 0]
    if not all_world:
        pos = glm.vec3(world_matrix[3].x, world_matrix[3].y, world_matrix[3].z)
        return AABB(min_pt=glm.vec3(pos), max_pt=glm.vec3(pos))
    return compute_aabb_from_points(np.vstack(all_world))


def compute_unit_cube_world_aabb(world_matrix: glm.mat4) -> AABB:
    """Compute world-space `AABB` of a Blender empty cube (`[-1, +1]^3` in local space)."""
    corners = np.array(
        [
            [-1.0, -1.0, -1.0],
            [1.0, -1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
            [1.0, -1.0, 1.0],
            [-1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0],
        ],
        dtype=np.float32,
    )
    return compute_aabb_from_points(transform_points(corners, world_matrix))


def compute_flat_normals(
    positions: np.ndarray,
    indices: np.ndarray,
    uvs: np.ndarray,
    colors: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Expand indexed triangles into split vertices with flat per-face normals (fallback)."""
    tri_idx = indices.reshape(-1, 3)
    expanded_pos = positions[tri_idx]  # (T, 3, 3)
    v0 = expanded_pos[:, 0, :]
    v1 = expanded_pos[:, 1, :]
    v2 = expanded_pos[:, 2, :]
    face_normals = np.cross(v1 - v0, v2 - v0)
    lengths = np.linalg.norm(face_normals, axis=1, keepdims=True)
    safe_lengths = np.where(lengths > 1e-8, lengths, 1.0)
    face_normals = np.where(lengths > 1e-8, face_normals / safe_lengths, np.array([[0.0, 1.0, 0.0]], dtype=np.float32))
    expanded_normals = np.repeat(face_normals[:, np.newaxis, :], 3, axis=1).reshape(-1, 3)
    flat_pos = expanded_pos.reshape(-1, 3).astype(np.float32, copy=False)
    flat_uvs = uvs[tri_idx].reshape(-1, 2).astype(np.float32, copy=False)
    flat_colors = colors[tri_idx].reshape(-1, 3).astype(np.float32, copy=False)
    flat_indices = np.arange(len(flat_pos), dtype=np.uint32)
    return flat_pos, expanded_normals.astype(np.float32, copy=False), flat_uvs, flat_colors, flat_indices


def pack_primitive_vertices(prim: CPUPrimitive) -> np.ndarray:
    """Pack a `CPUPrimitive` into interleaved `(N, 11)` float32: pos3 + norm3 + uv2 + col3."""
    n = len(prim.positions)
    packed = np.empty((n, 11), dtype=np.float32)
    packed[:, 0:3] = prim.positions
    packed[:, 3:6] = prim.normals
    packed[:, 6:8] = prim.uvs
    packed[:, 8:11] = prim.colors
    return np.ascontiguousarray(packed, dtype=np.float32)


_SKIN_VERTEX_DTYPE = np.dtype([("joints", "<i4", 4), ("weights", "<f4", 4)])


def pack_skin_vertices(joints: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Pack `(N, 4)` joints and `(N, 4)` weights into a contiguous 32-byte/vertex buffer (`4i 4f`)."""
    n = len(joints)
    if len(weights) != n:
        raise ValueError(f"Mismatched skin vertex counts: joints={n}, weights={len(weights)}")
    packed = np.empty(n, dtype=_SKIN_VERTEX_DTYPE)
    packed["joints"] = np.asarray(joints, dtype=np.int32)
    packed["weights"] = np.asarray(weights, dtype=np.float32)
    return np.ascontiguousarray(packed)


def _read_accessor(gltf: pygltflib.GLTF2, blob: bytes, accessor_index: int) -> np.ndarray:
    """Decode a glTF accessor into a contiguous NumPy array (supports byteStride & normalization)."""
    acc = gltf.accessors[accessor_index]
    dtype = _COMPONENT_DTYPES[acc.componentType]
    ncomp = _ACCESSOR_TYPE_COUNTS[acc.type]
    count = acc.count

    if acc.bufferView is None:
        shape = (count,) if ncomp == 1 else (count, ncomp)
        return np.zeros(shape, dtype=dtype)

    bv = gltf.bufferViews[acc.bufferView]
    offset = (bv.byteOffset or 0) + (acc.byteOffset or 0)
    elem_bytes = dtype.itemsize * ncomp
    stride = bv.byteStride or elem_bytes

    if stride == elem_bytes:
        raw = np.frombuffer(blob, dtype=dtype, count=count * ncomp, offset=offset)
        arr = raw.reshape((count, ncomp)) if ncomp > 1 else raw
        arr = np.array(arr, copy=True)
    else:
        view = np.frombuffer(blob, dtype=np.uint8, count=stride * max(count - 1, 0) + elem_bytes, offset=offset)
        out = np.empty((count, elem_bytes), dtype=np.uint8)
        for i in range(count):
            start = i * stride
            out[i] = view[start : start + elem_bytes]
        arr = out.view(dtype).reshape((count, ncomp) if ncomp > 1 else (count,))
        arr = np.ascontiguousarray(arr)

    if acc.normalized and acc.componentType != 5126:
        if acc.componentType == 5121:  # uint8
            arr = arr.astype(np.float32) / 255.0
        elif acc.componentType == 5123:  # uint16
            arr = arr.astype(np.float32) / 65535.0
        elif acc.componentType == 5120:  # int8
            arr = np.maximum(arr.astype(np.float32) / 127.0, -1.0)
        elif acc.componentType == 5122:  # int16
            arr = np.maximum(arr.astype(np.float32) / 32767.0, -1.0)

    return arr


def _extract_image_bytes(gltf: pygltflib.GLTF2, blob: bytes, img: pygltflib.Image, base_dir: Path) -> bytes:
    if img.bufferView is not None:
        bv = gltf.bufferViews[img.bufferView]
        off = bv.byteOffset or 0
        return blob[off : off + bv.byteLength]
    if img.uri:
        if img.uri.startswith("data:"):
            _, encoded = img.uri.split(",", 1)
            return base64.b64decode(encoded)
        return (base_dir / img.uri).read_bytes()
    raise ValueError(f"glTF image {img.name!r} has neither bufferView nor uri")


def _load_images(
    gltf: pygltflib.GLTF2,
    blob: bytes,
    base_dir: Path,
    *,
    decode_images: bool,
) -> list[CPUImage]:
    result: list[CPUImage] = []
    for idx, img in enumerate(gltf.images or []):
        raw = _extract_image_bytes(gltf, blob, img, base_dir)
        with Image.open(io.BytesIO(raw)) as pil_img:
            width, height = pil_img.size
            rgba_bytes: bytes | None = None
            if decode_images:
                # Keep top-down Pillow layout (no vertical flip): glTF UV (0, 0) is top-left,
                # which aligns with OpenGL texel row 0 at v = 0.0.
                rgba_bytes = pil_img.convert("RGBA").tobytes()
        result.append(
            CPUImage(
                index=idx,
                name=img.name or f"image_{idx}",
                mime_type=img.mimeType or "image/png",
                width=width,
                height=height,
                rgba_bytes=rgba_bytes,
            )
        )
    return result


def _load_samplers(gltf: pygltflib.GLTF2) -> list[CPUSampler]:
    samplers: list[CPUSampler] = []
    for s in gltf.samplers or []:
        samplers.append(
            CPUSampler(
                wrap_s=s.wrapS if s.wrapS is not None else GL_REPEAT,
                wrap_t=s.wrapT if s.wrapT is not None else GL_REPEAT,
                mag_filter=s.magFilter if s.magFilter is not None else GL_LINEAR,
                min_filter=s.minFilter if s.minFilter is not None else GL_LINEAR_MIPMAP_LINEAR,
            )
        )
    return samplers


def _resolve_texture_ref(gltf: pygltflib.GLTF2, tex_info: Any) -> tuple[int | None, int | None]:
    if tex_info is None or tex_info.index is None:
        return (None, None)
    tex_idx = int(tex_info.index)
    if tex_idx < 0 or tex_idx >= len(gltf.textures or []):
        return (None, None)
    tex = gltf.textures[tex_idx]
    return (tex.source, tex.sampler)


def _load_materials(gltf: pygltflib.GLTF2) -> list[CPUMaterial]:
    materials: list[CPUMaterial] = []
    for idx, mat in enumerate(gltf.materials or []):
        pbr = mat.pbrMetallicRoughness
        base_factor_raw = pbr.baseColorFactor if (pbr and pbr.baseColorFactor) else [1.0, 1.0, 1.0, 1.0]
        base_factor = (
            float(base_factor_raw[0]),
            float(base_factor_raw[1]),
            float(base_factor_raw[2]),
            float(base_factor_raw[3]),
        )
        base_tex, base_samp = _resolve_texture_ref(gltf, pbr.baseColorTexture if pbr else None)
        norm_tex, norm_samp = _resolve_texture_ref(gltf, mat.normalTexture)
        emis_tex, emis_samp = _resolve_texture_ref(gltf, mat.emissiveTexture)

        emissive_raw = mat.emissiveFactor or [0.0, 0.0, 0.0]
        emissive_factor = (float(emissive_raw[0]), float(emissive_raw[1]), float(emissive_raw[2]))

        emissive_strength = 1.0
        if isinstance(mat.extensions, dict):
            ext = mat.extensions.get("KHR_materials_emissive_strength")
            if isinstance(ext, dict) and "emissiveStrength" in ext:
                emissive_strength = float(ext["emissiveStrength"])

        normal_scale = 1.0
        if mat.normalTexture is not None and mat.normalTexture.scale is not None:
            normal_scale = float(mat.normalTexture.scale)

        metallic = float(pbr.metallicFactor) if (pbr and pbr.metallicFactor is not None) else 0.0
        roughness = float(pbr.roughnessFactor) if (pbr and pbr.roughnessFactor is not None) else 0.85

        materials.append(
            CPUMaterial(
                index=idx,
                name=mat.name or f"material_{idx}",
                base_color_factor=base_factor,
                base_color_texture=base_tex,
                base_color_sampler=base_samp,
                metallic_factor=metallic,
                roughness_factor=roughness,
                normal_texture=norm_tex,
                normal_sampler=norm_samp,
                normal_scale=normal_scale,
                emissive_factor=emissive_factor,
                emissive_strength=emissive_strength,
                emissive_texture=emis_tex,
                emissive_sampler=emis_samp,
                alpha_mode=mat.alphaMode or "OPAQUE",
                alpha_cutoff=float(mat.alphaCutoff) if mat.alphaCutoff is not None else 0.5,
                double_sided=bool(mat.doubleSided),
                extras=dict(mat.extras) if isinstance(mat.extras, dict) else {},
            )
        )
    return materials


def _load_meshes(gltf: pygltflib.GLTF2, blob: bytes) -> list[CPUMesh]:
    meshes: list[CPUMesh] = []
    for idx, mesh in enumerate(gltf.meshes or []):
        cpu_prims: list[CPUPrimitive] = []
        all_positions: list[np.ndarray] = []

        for prim in mesh.primitives or []:
            mode = prim.mode if prim.mode is not None else GL_TRIANGLES
            if mode != GL_TRIANGLES:
                continue
            attrs = prim.attributes
            if attrs.POSITION is None:
                continue

            positions = _read_accessor(gltf, blob, attrs.POSITION).astype(np.float32, copy=False)
            num_verts = len(positions)

            if prim.indices is not None:
                indices = _read_accessor(gltf, blob, prim.indices).astype(np.uint32, copy=False).reshape(-1)
            else:
                indices = np.arange(num_verts, dtype=np.uint32)

            has_uvs = attrs.TEXCOORD_0 is not None
            if has_uvs:
                uvs = _read_accessor(gltf, blob, attrs.TEXCOORD_0).astype(np.float32, copy=False)
            else:
                uvs = np.zeros((num_verts, 2), dtype=np.float32)

            has_vertex_colors = attrs.COLOR_0 is not None
            if has_vertex_colors:
                raw_col = _read_accessor(gltf, blob, attrs.COLOR_0).astype(np.float32, copy=False)
                colors = np.ascontiguousarray(raw_col[:, :3], dtype=np.float32)
            else:
                colors = np.ones((num_verts, 3), dtype=np.float32)

            joints: np.ndarray | None = None
            weights: np.ndarray | None = None
            if attrs.JOINTS_0 is not None and attrs.WEIGHTS_0 is not None:
                joints = _read_accessor(gltf, blob, attrs.JOINTS_0).astype(np.uint16, copy=False)
                weights = _read_accessor(gltf, blob, attrs.WEIGHTS_0).astype(np.float32, copy=False)
                weight_sums = weights.sum(axis=1, keepdims=True)
                # Guard against 0/0 RuntimeWarning in np.where if any vertex has zero total weight.
                safe_sums = np.where(weight_sums > 1e-5, weight_sums, 1.0)
                weights = np.where(weight_sums > 1e-5, weights / safe_sums, weights)
            is_skinned = joints is not None

            if attrs.NORMAL is not None:
                # Preserve exact split normals from glTF without welding or smoothing.
                normals = _read_accessor(gltf, blob, attrs.NORMAL).astype(np.float32, copy=False)
            else:
                if joints is not None and weights is not None:
                    tri_idx = indices.reshape(-1, 3)
                    joints = joints[tri_idx].reshape(-1, 4)
                    weights = weights[tri_idx].reshape(-1, 4)
                positions, normals, uvs, colors, indices = compute_flat_normals(positions, indices, uvs, colors)

            cpu_prims.append(
                CPUPrimitive(
                    positions=np.ascontiguousarray(positions, dtype=np.float32),
                    normals=np.ascontiguousarray(normals, dtype=np.float32),
                    uvs=np.ascontiguousarray(uvs, dtype=np.float32),
                    colors=np.ascontiguousarray(colors, dtype=np.float32),
                    indices=np.ascontiguousarray(indices, dtype=np.uint32),
                    material_index=prim.material,
                    has_uvs=has_uvs,
                    has_vertex_colors=has_vertex_colors,
                    is_skinned=is_skinned,
                    joints=np.ascontiguousarray(joints, dtype=np.uint16) if joints is not None else None,
                    weights=np.ascontiguousarray(weights, dtype=np.float32) if weights is not None else None,
                )
            )
            all_positions.append(positions)

        local_aabb = (
            compute_aabb_from_points(np.vstack(all_positions))
            if all_positions
            else AABB(min_pt=glm.vec3(0.0), max_pt=glm.vec3(0.0))
        )
        meshes.append(CPUMesh(index=idx, name=mesh.name or f"mesh_{idx}", primitives=cpu_prims, local_aabb=local_aabb))
    return meshes


# ---------------------------------------------------------------------------
# Node classification & LevelScene population
# ---------------------------------------------------------------------------


def _parse_light_object(name: str, position: glm.vec3, extras: dict[str, Any], level_id: str) -> LightObject:
    lower_name = name.lower()
    raw_color = str(extras.get("color", "")).strip().lower()
    start_state = str(extras.get("start_state", "")).strip().lower()

    # Determine light RGB color from extras or sensible name-based defaults (e.g. F_level.glb).
    rgb = _LIGHT_COLOR_MAP.get(raw_color)
    if rgb is None:
        if "well" in lower_name or "tear" in lower_name or "cold_flame" in lower_name:
            rgb = _LIGHT_COLOR_MAP["blue"]
        elif "forge" in lower_name or "ember" in lower_name or "stone" in lower_name:
            rgb = _LIGHT_COLOR_MAP["orange"]
        elif "ambient" in lower_name:
            rgb = _LIGHT_COLOR_MAP["cool bluish"]
        elif "moon" in lower_name:
            rgb = (0.92, 0.90, 0.72)
        else:
            rgb = _LIGHT_COLOR_MAP["yellow"]

    # Determine initial enabled state: check 'unlit'/'sketch' BEFORE 'lit' ("lit" is in "unlit"!).
    if start_state:
        if "unlit" in start_state or "sketch" in start_state or "off" in start_state:
            enabled = False
        else:
            enabled = True
    elif level_id == "F" and ("window" in lower_name or "moon" in lower_name):
        # Finale houses' windows and moon start unlit until painted (per docs/level_design.md).
        enabled = False
    else:
        enabled = True

    # Sensible radius & intensity defaults by light role (refined in Phase 3 lighting pass).
    if "ambient" in lower_name or "ambient" in start_state:
        intensity, radius = 0.45, 140.0
    elif "moon" in lower_name or "sun" in lower_name:
        intensity, radius = 1.25, 140.0
    elif "faint" in start_state:
        intensity, radius = 0.55, 7.0
    else:
        intensity, radius = 1.0, 14.0

    return LightObject(
        name=name,
        position=glm.vec3(position),
        color=glm.vec3(*rgb),
        intensity=intensity,
        radius=radius,
        enabled=enabled,
        extras=extras,
    )


def _infer_initial_object_state(extras: dict[str, Any]) -> tuple[ObjectState, Color]:
    raw_state = str(extras.get("state", "")).strip().lower()
    raw_color = str(extras.get("color", extras.get("source", ""))).strip().lower()
    painted_color = _GAME_COLORS.get(raw_color, Color.NONE)

    if raw_state == "sketch":
        return (ObjectState.SKETCH, Color.NONE)
    if bool(extras.get("color_source")) or raw_state in ("lit", "full", "glowing", "watching"):
        return (ObjectState.PAINTED, painted_color)
    return (ObjectState.GREY, painted_color)


def _canonical_character_name(node_name: str, parent_name: str | None) -> str:
    combined = f"{parent_name or ''} {node_name}".lower()
    if "horse" in combined:
        return "L2_horse"
    if "ophelia" in combined:
        return "ophelia"
    if "lady" in combined:
        return "lady"
    if "lucienne" in combined:
        return "lucienne"
    return parent_name or node_name


def _extract_collision_triangles(mesh: CPUMesh, world_matrix: glm.mat4) -> tuple[np.ndarray, AABB]:
    tri_chunks: list[np.ndarray] = []
    for prim in mesh.primitives:
        if prim.positions.size == 0 or prim.indices.size == 0:
            continue
        world_verts = transform_points(prim.positions, world_matrix)
        tri_count = len(prim.indices) // 3
        if tri_count == 0:
            continue
        tri_idx = prim.indices[: tri_count * 3].reshape(tri_count, 3)
        tri_chunks.append(world_verts[tri_idx])

    if not tri_chunks:
        empty = np.zeros((0, 3, 3), dtype=np.float32)
        pos = glm.vec3(world_matrix[3].x, world_matrix[3].y, world_matrix[3].z)
        return empty, AABB(min_pt=glm.vec3(pos), max_pt=glm.vec3(pos))

    triangles = np.ascontiguousarray(np.vstack(tri_chunks), dtype=np.float32)
    aabb = compute_aabb_from_points(triangles.reshape(-1, 3))
    return triangles, aabb


def load_glb_cpu(
    path: str | Path,
    *,
    level_id: str | None = None,
    decode_images: bool = True,
) -> LoadedLevelCPU:
    """Load a level `.glb` file into OpenGL-free CPU structures and a populated `LevelScene`."""
    glb_path = Path(path)
    if not glb_path.exists():
        raise FileNotFoundError(f"Level glTF file not found: {glb_path}")

    resolved_level_id = level_id or infer_level_id(glb_path)
    gltf = pygltflib.GLTF2().load(str(glb_path))
    blob = gltf.binary_blob() or b""

    images = _load_images(gltf, blob, glb_path.parent, decode_images=decode_images)
    samplers = _load_samplers(gltf)
    materials = _load_materials(gltf)
    meshes = _load_meshes(gltf, blob)

    # Identify skeleton joint nodes and their armature roots so bones are never routed as markers.
    skin_joint_indices: set[int] = set()
    for skin in gltf.skins or []:
        skin_joint_indices.update(skin.joints or [])
        if skin.skeleton is not None:
            skin_joint_indices.add(skin.skeleton)

    nodes = gltf.nodes or []
    parent_map: dict[int, int] = {}
    for p_idx, node in enumerate(nodes):
        for c_idx in node.children or []:
            parent_map[c_idx] = p_idx

    armature_root_indices: set[int] = set()
    for n_idx, node in enumerate(nodes):
        if node.skin is not None and n_idx in parent_map:
            armature_root_indices.add(parent_map[n_idx])

    # Determine scene root traversal list.
    scene_index = gltf.scene if gltf.scene is not None else 0
    if gltf.scenes and 0 <= scene_index < len(gltf.scenes):
        root_indices = list(gltf.scenes[scene_index].nodes or [])
    else:
        root_indices = [i for i in range(len(nodes)) if i not in parent_map]

    scene = LevelScene(level_id=resolved_level_id)
    loaded = LoadedLevelCPU(
        level_id=resolved_level_id,
        source_path=glb_path,
        scene=scene,
        meshes=meshes,
        materials=materials,
        images=images,
        samplers=samplers,
    )

    world_matrices: dict[int, glm.mat4] = {}
    world_transforms: dict[int, Transform] = {}
    world_object_node_indices: set[int] = set()

    def visit_node(node_idx: int, parent_world: glm.mat4, parent_idx: int | None) -> None:
        node = nodes[node_idx]
        name = node.name or f"node_{node_idx}"
        extras: dict[str, Any] = dict(node.extras) if isinstance(node.extras, dict) else {}

        local_transform, local_mat = gltf_node_local_transform(node)
        world_mat = parent_world * local_mat
        world_transform = local_transform if parent_idx is None else decompose_matrix(world_mat)
        world_matrices[node_idx] = world_mat
        world_transforms[node_idx] = world_transform

        # Skip skeleton bones completely (consumed by skeletal animation in Phase 4).
        if node_idx in skin_joint_indices:
            for c_idx in node.children or []:
                visit_node(c_idx, world_mat, node_idx)
            return

        # 1. Collision meshes (COL_* or extras['collision']) — never rendered.
        if name.startswith("COL_") or extras.get("collision") is True:
            if node.mesh is not None:
                tris, aabb = _extract_collision_triangles(meshes[node.mesh], world_mat)
            else:
                tris = np.zeros((0, 3, 3), dtype=np.float32)
                aabb = compute_unit_cube_world_aabb(world_mat)
            scene.colliders[name] = CollisionMesh(
                name=name,
                aabb=aabb,
                triangles=tris,
                enabled=bool(extras.get("enabled", True)),
                is_darkness_blocker="darkness" in name.lower(),
                extras=extras,
            )

        # 2. Lights (LIGHT_* or extras['light']) — never rendered as mesh.
        elif name.startswith("LIGHT_") or extras.get("light") is True:
            scene.lights[name] = _parse_light_object(name, world_transform.position, extras, resolved_level_id)

        # 3. Trigger zones (TRIGGER_*) — never rendered as mesh.
        elif name.startswith("TRIGGER_"):
            if node.mesh is not None:
                aabb = compute_mesh_world_aabb(meshes[node.mesh], world_mat)
            else:
                aabb = compute_unit_cube_world_aabb(world_mat)
            scene.triggers[name] = TriggerZone(
                name=name,
                position=glm.vec3(world_transform.position),
                aabb=aabb,
                triggered=False,
                extras=extras,
            )

        # 4. Variant prefabs sitting off-map at x ~= -200 — routed to variant registry.
        elif extras.get("variant") is True or "variant_of" in extras:
            if node.mesh is not None:
                raw_targets = extras.get("variant_of", "")
                targets = [t.strip() for t in str(raw_targets).split(",") if t.strip()]
                loaded.variants[name] = VariantMeshRef(
                    name=name,
                    mesh_index=node.mesh,
                    targets=targets,
                    local_aabb=meshes[node.mesh].local_aabb,
                    local_transform=local_transform,
                    extras=extras,
                )
                for target in targets:
                    loaded.variants_by_target.setdefault(target, []).append(name)

        # 5. Inverted-hull glows (*_glow or extras['glow']) — routed to glow registry.
        elif name.endswith("_glow") or extras.get("glow") is True:
            if node.mesh is not None:
                if parent_idx is not None and nodes[parent_idx].mesh is not None and nodes[parent_idx].name:
                    owner_name = nodes[parent_idx].name
                elif name.endswith("_glow"):
                    owner_name = name[: -len("_glow")]
                else:
                    owner_name = name
                loaded.glow_meshes[owner_name] = GlowMeshRef(
                    owner_name=owner_name,
                    glow_node_name=name,
                    mesh_index=node.mesh,
                    local_transform=local_transform,
                )

        # 6. Embedded skinned character mesh (L2_horse, Ophelia, Lady) -> CharacterState + bind-pose ref.
        elif node.skin is not None and node.mesh is not None:
            parent_node = nodes[parent_idx] if parent_idx is not None else None
            parent_name = parent_node.name if parent_node is not None else None
            parent_extras = (
                dict(parent_node.extras)
                if (parent_node is not None and isinstance(parent_node.extras, dict))
                else {}
            )
            char_name = _canonical_character_name(name, parent_name)
            char_transform = world_transforms[parent_idx] if parent_idx is not None else world_transform
            char_world_mat = world_matrices[parent_idx] if parent_idx is not None else world_mat

            default_anim = str(parent_extras.get("start_animation", "Idle" if char_name == "L2_horse" else "idle"))
            scene.characters[char_name] = CharacterState(
                name=char_name,
                transform=Transform(
                    position=glm.vec3(char_transform.position),
                    rotation=glm.quat(char_transform.rotation),
                    scale=glm.vec3(char_transform.scale),
                ),
                visible=bool(parent_extras.get("visible_at_start", True)),
                animation=default_anim,
            )
            loaded.character_meshes[char_name] = EmbeddedCharacterRef(
                name=char_name,
                mesh_node_name=name,
                mesh_index=node.mesh,
                initial_world_matrix=glm.mat4(char_world_mat),
                extras=parent_extras,
            )

        # 7. Armature root empty (L2_horse, L3_ophelia, LADY) — represented via CharacterState above.
        elif node.mesh is None and node_idx in armature_root_indices:
            pass

        # 8. Regular renderable WorldObject.
        elif node.mesh is not None:
            cpu_mesh = meshes[node.mesh]
            world_aabb = compute_mesh_world_aabb(cpu_mesh, world_mat)
            init_state, init_color = _infer_initial_object_state(extras)
            visible = bool(extras.get("visible_at_start", True))

            scene.objects[name] = WorldObject(
                name=name,
                transform=world_transform,
                aabb=world_aabb,
                visible=visible,
                state=init_state,
                painted_color=init_color,
                active_variant=None,
                glow_visible=False,
                highlighted=False,
                extras=extras,
            )
            loaded.object_meshes[name] = node.mesh
            world_object_node_indices.add(node_idx)

            if parent_idx is not None and parent_idx in world_object_node_indices:
                parent_obj_name = nodes[parent_idx].name or f"node_{parent_idx}"
                loaded.object_parents[name] = ObjectParentLink(
                    parent_name=parent_obj_name,
                    initial_parent_matrix=glm.mat4(world_matrices[parent_idx]),
                )

        # 9. Empty markers (SPAWN, CHECKPOINT_*, LADY_PATROL_*, LADY_LURE, PATH_*, NODE_*, RAFT_*, LIFT_*).
        else:
            scene.markers[name] = world_transform

        for c_idx in node.children or []:
            visit_node(c_idx, world_mat, node_idx)

    identity = glm.mat4(1.0)
    for root_idx in root_indices:
        visit_node(root_idx, identity, None)

    # Enable glow_visible on base WorldObjects that own a *_glow hull and start visible.
    for owner_name in loaded.glow_meshes:
        owner_obj = scene.objects.get(owner_name)
        if owner_obj is not None and owner_obj.visible:
            owner_obj.glow_visible = True

    return loaded


# ---------------------------------------------------------------------------
# GPU upload layer (ModernGL)
# ---------------------------------------------------------------------------


def _apply_sampler_settings(
    ctx: moderngl.Context,
    tex: moderngl.Texture,
    sampler: CPUSampler | None,
) -> None:
    import moderngl

    samp = sampler or CPUSampler()
    tex.repeat_x = samp.wrap_s != GL_CLAMP_TO_EDGE
    tex.repeat_y = samp.wrap_t != GL_CLAMP_TO_EDGE

    mag = moderngl.NEAREST if samp.mag_filter == GL_NEAREST else moderngl.LINEAR
    use_mipmaps = samp.min_filter in (
        GL_NEAREST_MIPMAP_NEAREST,
        GL_LINEAR_MIPMAP_NEAREST,
        GL_NEAREST_MIPMAP_LINEAR,
        GL_LINEAR_MIPMAP_LINEAR,
    )
    if use_mipmaps:
        tex.build_mipmaps()
        if samp.min_filter == GL_NEAREST_MIPMAP_NEAREST:
            min_f = moderngl.NEAREST_MIPMAP_NEAREST
        elif samp.min_filter == GL_LINEAR_MIPMAP_NEAREST:
            min_f = moderngl.LINEAR_MIPMAP_NEAREST
        elif samp.min_filter == GL_NEAREST_MIPMAP_LINEAR:
            min_f = moderngl.NEAREST_MIPMAP_LINEAR
        else:
            min_f = moderngl.LINEAR_MIPMAP_LINEAR
        tex.filter = (min_f, mag)
        max_aniso = float(getattr(ctx, "max_anisotropy", 1.0))
        if max_aniso > 1.0:
            tex.anisotropy = min(8.0, max_aniso)
    else:
        min_f = moderngl.NEAREST if samp.min_filter == GL_NEAREST else moderngl.LINEAR
        tex.filter = (min_f, mag)


def upload_materials_and_textures(
    ctx: moderngl.Context,
    images: list[CPUImage],
    materials: list[CPUMaterial],
    samplers: list[CPUSampler],
) -> tuple[list[moderngl.Texture], list[GPUMaterial], GPUMaterial]:
    """Upload decoded `CPUImage`s once and build linked `GPUMaterial`s plus a default fallback."""
    image_samplers: dict[int, CPUSampler] = {}
    for mat in materials:
        for img_idx, samp_idx in (
            (mat.base_color_texture, mat.base_color_sampler),
            (mat.normal_texture, mat.normal_sampler),
            (mat.emissive_texture, mat.emissive_sampler),
        ):
            if (
                img_idx is not None
                and img_idx not in image_samplers
                and samp_idx is not None
                and 0 <= samp_idx < len(samplers)
            ):
                image_samplers[img_idx] = samplers[samp_idx]

    gpu_textures: list[moderngl.Texture] = []
    tex_by_image: dict[int, moderngl.Texture] = {}
    for img in images:
        if img.rgba_bytes is None:
            raise ValueError(
                f"Image {img.name!r} has no decoded RGBA bytes — load with decode_images=True before GPU upload."
            )
        tex = ctx.texture((img.width, img.height), 4, img.rgba_bytes)
        _apply_sampler_settings(ctx, tex, image_samplers.get(img.index))
        gpu_textures.append(tex)
        tex_by_image[img.index] = tex

    gpu_materials: list[GPUMaterial] = []
    for mat in materials:
        gpu_materials.append(
            GPUMaterial(
                cpu=mat,
                base_color_tex=tex_by_image.get(mat.base_color_texture)
                if mat.base_color_texture is not None
                else None,
                normal_tex=tex_by_image.get(mat.normal_texture)
                if mat.normal_texture is not None
                else None,
                emissive_tex=tex_by_image.get(mat.emissive_texture)
                if mat.emissive_texture is not None
                else None,
            )
        )
    default_material = GPUMaterial(
        cpu=CPUMaterial(
            index=-1,
            name="__default__",
            base_color_factor=(0.65, 0.65, 0.65, 1.0),
            double_sided=True,
        )
    )
    return gpu_textures, gpu_materials, default_material


def upload_cpu_mesh_to_gpu(ctx: moderngl.Context, cpu_mesh: CPUMesh) -> GPUMesh:
    """Upload a single `CPUMesh` (including optional skinning `skin_vbo`) to ModernGL VRAM."""
    gpu_prims: list[GPUPrimitive] = []
    for prim in cpu_mesh.primitives:
        if prim.positions.size == 0 or prim.indices.size == 0:
            continue
        packed = pack_primitive_vertices(prim)
        vbo = ctx.buffer(packed.tobytes())
        ibo = ctx.buffer(np.ascontiguousarray(prim.indices, dtype=np.uint32).tobytes())
        skin_vbo: moderngl.Buffer | None = None
        if prim.joints is not None and prim.weights is not None:
            skin_packed = pack_skin_vertices(prim.joints, prim.weights)
            skin_vbo = ctx.buffer(skin_packed.tobytes())
        gpu_prims.append(
            GPUPrimitive(
                vbo=vbo,
                ibo=ibo,
                material_index=prim.material_index,
                vertex_count=len(prim.positions),
                index_count=len(prim.indices),
                skin_vbo=skin_vbo,
            )
        )
    return GPUMesh(
        index=cpu_mesh.index,
        name=cpu_mesh.name,
        primitives=gpu_prims,
        local_aabb=cpu_mesh.local_aabb,
    )


def upload_level_to_gpu(ctx: moderngl.Context, loaded: LoadedLevelCPU) -> GPUResources:
    """Upload deduplicated CPU meshes and embedded textures to ModernGL VRAM buffers."""
    gpu_textures, gpu_materials, default_material = upload_materials_and_textures(
        ctx,
        loaded.images,
        loaded.materials,
        loaded.samplers,
    )

    # Upload unique referenced meshes once (skipping COL_* geometry never drawn as triangles).
    referenced_meshes: set[int] = set(loaded.object_meshes.values())
    referenced_meshes.update(g.mesh_index for g in loaded.glow_meshes.values())
    referenced_meshes.update(v.mesh_index for v in loaded.variants.values())
    referenced_meshes.update(c.mesh_index for c in loaded.character_meshes.values())

    gpu_meshes: list[GPUMesh] = []
    for cpu_mesh in loaded.meshes:
        if cpu_mesh.index in referenced_meshes:
            gpu_meshes.append(upload_cpu_mesh_to_gpu(ctx, cpu_mesh))
        else:
            gpu_meshes.append(
                GPUMesh(
                    index=cpu_mesh.index,
                    name=cpu_mesh.name,
                    primitives=[],
                    local_aabb=cpu_mesh.local_aabb,
                )
            )

    return GPUResources(
        level_id=loaded.level_id,
        meshes=gpu_meshes,
        materials=gpu_materials,
        default_material=default_material,
        textures=gpu_textures,
        object_meshes=dict(loaded.object_meshes),
        object_parents=dict(loaded.object_parents),
        glow_meshes=dict(loaded.glow_meshes),
        variants=dict(loaded.variants),
        variants_by_target={k: list(v) for k, v in loaded.variants_by_target.items()},
        character_meshes=dict(loaded.character_meshes),
    )


def load_level_glb(
    ctx: moderngl.Context,
    path: str | Path,
    *,
    level_id: str | None = None,
) -> tuple[LevelScene, GPUResources]:
    """Convenience helper: load a `.glb` on CPU and upload its meshes & textures to GPU."""
    loaded = load_glb_cpu(path, level_id=level_id, decode_images=True)
    resources = upload_level_to_gpu(ctx, loaded)
    return loaded.scene, resources
