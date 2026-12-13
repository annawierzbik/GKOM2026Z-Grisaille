"""Shared glue: loads a level through Track A's loader and adds what gameplay needs on top."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from src.core.scene import LevelScene
from src.core.types import CollisionMesh
from src.render.glb_loader import (
    LEVEL_GLB_PATHS,
    GPUResources,
    LoadedLevelCPU,
    compute_aabb_from_points,
    load_glb_cpu,
    transform_points,
    upload_level_to_gpu,
)

if TYPE_CHECKING:
    import moderngl

# Render meshes that double as walkable ground, because the levels have no floor colliders.
# Supports that move or need a flat deck (bridges, lift, raft, lilies) are handled by gameplay.
GROUND_MESH_NAMES: dict[str, tuple[str, ...]] = {
    "L1": ("L1_ground_down", "L1_ground_bank", "L1_platform", "L1_terrain_stream"),
    "L2": ("L2_island_A", "L2_field_B", "L2_edge_C2", "L2_plateau_D", "L2_rock_crack"),
    "L3": ("L3_terrain", "L3_pier", "L3_jetty"),
    "F": ("F_terrain_village", "F_plateau", "F_hill"),
}

# Largest difference between RGB channels (0-255) that still counts as a grey texture.
_GREY_CHROMA = 25


def load_level_cpu(level_id: str, *, decode_images: bool = True) -> LoadedLevelCPU:
    """Load a level without OpenGL, with `scene.ground` and character extras filled in."""
    loaded = load_glb_cpu(LEVEL_GLB_PATHS[level_id], level_id=level_id, decode_images=decode_images)
    for name in GROUND_MESH_NAMES[level_id]:
        loaded.scene.ground[name] = _ground_mesh(loaded, name)
    for name, ref in loaded.character_meshes.items():
        loaded.scene.characters[name].extras = ref.extras
    if decode_images:
        _tint_grey_reveal_objects(loaded)
    return loaded


def load_level(ctx: moderngl.Context, level_id: str) -> tuple[LevelScene, GPUResources]:
    """Load a level and upload its meshes and textures to the GPU."""
    loaded = load_level_cpu(level_id)
    return loaded.scene, upload_level_to_gpu(ctx, loaded)


def _ground_mesh(loaded: LoadedLevelCPU, name: str) -> CollisionMesh:
    matrix = loaded.scene.objects[name].transform.matrix()
    mesh = loaded.meshes[loaded.object_meshes[name]]
    triangles = np.concatenate(
        [transform_points(p.positions, matrix)[p.indices.reshape(-1, 3)] for p in mesh.primitives]
    ).astype(np.float32)
    return CollisionMesh(name, compute_aabb_from_points(triangles.reshape(-1, 3)), triangles)


def _tint_grey_reveal_objects(loaded: LoadedLevelCPU) -> None:
    """WORKAROUND: draw `reveal` objects as `tint` while their textures are still grey.

    `reveal` shows an object's own texture once painted, but most of them were exported grey, so
    painting changed nothing on screen. An object with a coloured texture is left alone, so this
    stops applying by itself once the art is updated.
    """
    for name, obj in loaded.scene.objects.items():
        if obj.extras.get("paint_mode") == "reveal" and _is_grey(loaded, name):
            obj.extras["paint_mode"] = "tint"


def _is_grey(loaded: LoadedLevelCPU, name: str) -> bool:
    """True when the texture has no visible colour at any of the mesh's vertices."""
    for prim in loaded.meshes[loaded.object_meshes[name]].primitives:
        if prim.material_index is None:
            continue
        material = loaded.materials[prim.material_index]
        colors = np.full((1, 3), 255.0)
        if material.base_color_texture is not None:
            image = loaded.images[material.base_color_texture]
            pixels = np.frombuffer(image.rgba_bytes, np.uint8).reshape(image.height, image.width, 4)
            uv = prim.uvs % 1.0
            x = np.minimum((uv[:, 0] * image.width).astype(int), image.width - 1)
            y = np.minimum((uv[:, 1] * image.height).astype(int), image.height - 1)
            colors = pixels[y, x, :3].astype(np.float64)
        colors = colors * material.base_color_factor[:3]
        chroma = colors.max(axis=1) - colors.min(axis=1)
        # A percentile, so that a few stray pixels don't make an object count as coloured.
        if np.percentile(chroma, 90) >= _GREY_CHROMA:
            return False
    return True
