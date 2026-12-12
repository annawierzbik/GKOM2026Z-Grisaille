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
    "L2": ("L2_island_A", "L2_field_B", "L2_edge_C2", "L2_plateau_D"),
    "L3": ("L3_terrain", "L3_pier", "L3_jetty"),
    "F": ("F_terrain_village", "F_plateau", "F_hill"),
}


def load_level_cpu(level_id: str, *, decode_images: bool = True) -> LoadedLevelCPU:
    """Load a level without OpenGL, with `scene.ground` and character extras filled in."""
    loaded = load_glb_cpu(LEVEL_GLB_PATHS[level_id], level_id=level_id, decode_images=decode_images)
    for name in GROUND_MESH_NAMES[level_id]:
        loaded.scene.ground[name] = _ground_mesh(loaded, name)
    for name, ref in loaded.character_meshes.items():
        loaded.scene.characters[name].extras = ref.extras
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
