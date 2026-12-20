"""Unit tests verifying the shared src/core data contract."""

import subprocess
import sys

import numpy as np
from pyglm import glm

from src.core import (
    AABB,
    CharacterState,
    CollisionMesh,
    Color,
    InputState,
    LevelScene,
    LightObject,
    ObjectState,
    Transform,
    TriggerZone,
    WorldObject,
)


def test_core_has_no_opengl_dependencies() -> None:
    # Importing src.core in a fresh interpreter must never pull moderngl or glfw.
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, src.core; assert 'moderngl' not in sys.modules; assert 'glfw' not in sys.modules",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_color_classification() -> None:
    for c in (Color.YELLOW, Color.RED, Color.BLUE):
        assert c.is_primary
        assert not c.is_mixed

    for c in (Color.GREEN, Color.ORANGE, Color.VIOLET):
        assert c.is_mixed
        assert not c.is_primary

    assert not Color.NONE.is_primary
    assert not Color.NONE.is_mixed


def test_transform_matrix_translation() -> None:
    t = Transform(position=glm.vec3(1.0, 2.0, 3.0))
    m = t.matrix()
    world_origin = m * glm.vec4(0.0, 0.0, 0.0, 1.0)
    assert glm.all(glm.epsilonEqual(glm.vec3(world_origin), glm.vec3(1.0, 2.0, 3.0), 1e-5))


def test_aabb_contains_point() -> None:
    box = AABB(min_pt=glm.vec3(-1.0, 0.0, -1.0), max_pt=glm.vec3(1.0, 2.0, 1.0))
    assert box.contains_point(glm.vec3(0.0, 1.0, 0.0))
    assert not box.contains_point(glm.vec3(2.0, 1.0, 0.0))


def test_level_scene_contract_defaults() -> None:
    scene = LevelScene(level_id="L1")
    lantern = WorldObject(name="L1_lantern", state=ObjectState.PAINTED, painted_color=Color.YELLOW)
    scene.objects[lantern.name] = lantern

    tris = np.zeros((2, 3, 3), dtype=np.float32)
    scene.colliders["COL_ground"] = CollisionMesh(
        name="COL_ground",
        aabb=AABB(glm.vec3(-10.0, 0.0, -10.0), glm.vec3(10.0, 0.1, 10.0)),
        triangles=tris,
    )
    scene.lights["LIGHT_porch"] = LightObject(
        name="LIGHT_porch",
        position=glm.vec3(0.0, 3.0, 0.0),
        color=glm.vec3(1.0, 0.9, 0.5),
    )
    scene.triggers["TRIGGER_intro"] = TriggerZone(
        name="TRIGGER_intro",
        position=glm.vec3(0.0, 0.0, 0.0),
        aabb=AABB(glm.vec3(-1.0), glm.vec3(1.0)),
    )
    scene.characters["lucienne"] = CharacterState(name="lucienne")

    inp = InputState()
    assert scene.level_saturation == 0.0
    assert scene.objects["L1_lantern"].painted_color is Color.YELLOW
    assert inp.keys_down == set()
