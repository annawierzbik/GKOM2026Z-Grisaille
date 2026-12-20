"""Movement, camera, targeting and controls, on synthetic scenes and the real level files."""

from __future__ import annotations

import math
import subprocess
import sys

import numpy as np
import pytest
from pyglm import glm

from src.core import AABB, CameraState, Color, InputState, LevelScene, Transform, WorldObject
from src.gameplay.camera import DISTANCE, FollowCamera
from src.gameplay.painting import PaintResult, TakeResult, linked_light_name
from src.gameplay.palette import PourResult
from src.gameplay.physics import CharacterBody, CollisionWorld, box_collider
from src.gameplay.session import PlayerCommand, Session
from src.gameplay.targeting import Targeting
from src.level_loading import load_level_cpu
from src.ui import controls

DT = 1 / 60


def flat_scene(*walls) -> LevelScene:
    scene = LevelScene("L1", markers={"SPAWN": Transform()})
    scene.ground["floor"] = box_collider("floor", glm.vec3(-10, -1, -10), glm.vec3(10, 0, 10))
    scene.colliders.update({w.name: w for w in walls})
    return scene


def walk(body: CharacterBody, world: CollisionWorld, vx: float, vz: float, seconds: float) -> None:
    for _ in range(round(seconds / DT)):
        body.move(world, glm.vec2(vx, vz), DT)


def settled(world: CollisionWorld, pos: glm.vec3) -> CharacterBody:
    body = CharacterBody(glm.vec3(pos))
    body.move(world, glm.vec2(0), DT)
    assert body.grounded
    return body


# --- Physics ---


def test_wall_stops_and_slides() -> None:
    world = CollisionWorld(
        flat_scene(box_collider("COL_w", glm.vec3(-9, 0, -3), glm.vec3(9, 3, -2.9)))
    )
    body = settled(world, glm.vec3(0))
    walk(body, world, 2.0, -4.0, 2.0)
    assert body.position.z == pytest.approx(-2.9 + body.radius, abs=0.01)
    assert body.position.x == pytest.approx(4.0, abs=0.1)
    assert body.touched == {"COL_w"}


def test_thin_wall_is_not_tunnelled_at_low_fps() -> None:
    world = CollisionWorld(
        flat_scene(box_collider("COL_w", glm.vec3(-9, 0, -3), glm.vec3(9, 3, -2.99)))
    )
    body = settled(world, glm.vec3(0))
    for _ in range(20):
        body.move(world, glm.vec2(0, -10), 0.1)
    assert body.position.z > -2.99


def test_corner_does_not_let_the_player_through() -> None:
    walls = (
        box_collider("COL_a", glm.vec3(-9, 0, -3), glm.vec3(3, 3, -2.8)),
        box_collider("COL_b", glm.vec3(2.8, 0, -9), glm.vec3(3, 3, 9)),
    )
    world = CollisionWorld(flat_scene(*walls))
    body = settled(world, glm.vec3(0))
    walk(body, world, 4.0, -4.0, 3.0)
    assert body.position.x < 2.8 and body.position.z > -2.8


def test_low_step_is_climbed_high_one_blocks() -> None:
    world = CollisionWorld(
        flat_scene(box_collider("COL_low", glm.vec3(1, 0, -9), glm.vec3(9, 0.4, 9)))
    )
    body = settled(world, glm.vec3(0))
    walk(body, world, 2.0, 0.0, 2.0)
    assert body.position.y == pytest.approx(0.4)

    world = CollisionWorld(
        flat_scene(box_collider("COL_high", glm.vec3(1, 0, -9), glm.vec3(9, 0.6, 9)))
    )
    body = settled(world, glm.vec3(0))
    walk(body, world, 2.0, 0.0, 2.0)
    assert body.position.y == 0.0 and body.position.x < 1.0


def test_ledge_stops_the_player_until_a_pad_bridges_it() -> None:
    world = CollisionWorld(flat_scene())
    body = settled(world, glm.vec3(9, 0, 0))
    walk(body, world, 4.0, 0.0, 1.0)
    assert body.position.x <= 10.0 and body.grounded

    world.pads["deck"] = box_collider("deck", glm.vec3(9.5, -0.1, -1), glm.vec3(14, 0, 1))
    walk(body, world, 4.0, 0.0, 0.5)
    assert body.position.x > 11.0 and body.grounded


@pytest.mark.parametrize(("gap", "crossed"), [(0.2, True), (0.5, False)])
def test_thin_gap_in_the_ground_is_stepped_over(gap: float, crossed: bool) -> None:
    scene = flat_scene()
    scene.ground["more"] = box_collider("more", glm.vec3(10 + gap, -1, -10), glm.vec3(14, 0, 10))
    world = CollisionWorld(scene)
    body = settled(world, glm.vec3(9, 0, 0))
    walk(body, world, 2.2, 0.0, 1.5)
    assert (body.position.x > 11.0) is crossed and body.grounded


def test_disabled_collider_lets_the_player_pass() -> None:
    wall = box_collider("COL_darkness", glm.vec3(-9, 0, -3), glm.vec3(9, 3, -2.8))
    world = CollisionWorld(flat_scene(wall))
    body = settled(world, glm.vec3(0))
    wall.enabled = False
    walk(body, world, 0.0, -4.0, 1.5)
    assert body.position.z < -4.0


def test_body_falls_and_lands() -> None:
    world = CollisionWorld(flat_scene())
    body = CharacterBody(glm.vec3(0, 3, 0))
    walk(body, world, 0.0, 0.0, 1.5)
    assert body.grounded and body.position.y == pytest.approx(0.0)


# --- Camera ---


def test_camera_pulls_in_at_a_wall() -> None:
    camera, state = FollowCamera(pitch=0.0), CameraState()
    world = CollisionWorld(flat_scene())
    camera.update(state, world, glm.vec3(0), DT)
    assert state.position.z == pytest.approx(DISTANCE)
    world = CollisionWorld(flat_scene(box_collider("COL_w", glm.vec3(-9, 0, 2), glm.vec3(9, 4, 3))))
    camera.update(state, world, glm.vec3(0), DT)
    assert 1.0 < state.position.z < 2.0


def test_mouse_right_turns_right_and_pitch_is_limited() -> None:
    camera = FollowCamera(pitch=0.0)
    camera.look(100, 0)
    assert camera.forward.x > 0 and camera.forward.z < 0
    camera.look(0, -1e6)
    assert camera.forward.y < 1.0


# --- Targeting ---


def interactive(name: str, center: glm.vec3, half: float = 0.2) -> WorldObject:
    h = glm.vec3(half)
    return WorldObject(name, aabb=AABB(center - h, center + h), extras={"interactive": True})


def find(objects: list[WorldObject], camera: CameraState | None = None, **kwargs) -> str | None:
    scene = LevelScene("L1", objects={o.name: o for o in objects})
    return Targeting(**kwargs).find(
        scene, glm.vec3(0), glm.vec2(0, -1), camera or CameraState(), lambda *_: True
    )


def test_nearest_object_in_front_is_targeted() -> None:
    near, beyond = (
        interactive("near", glm.vec3(0, 1, -1)),
        interactive("beyond", glm.vec3(0, 1, -2)),
    )
    behind, distant = (
        interactive("behind", glm.vec3(0, 1, 1)),
        interactive("far", glm.vec3(0, 1, -5)),
    )
    assert find([beyond, near, behind, distant]) == "near"
    assert find([behind, distant]) is None
    assert find([distant], reach_overrides={"far": 6.0}) == "far"
    near.visible = False
    assert find([near, beyond]) == "beyond"


def test_sky_object_is_targeted_only_when_looked_at() -> None:
    sun = interactive("L1_sun", glm.vec3(0, 30, -40), half=2.0)
    flower = interactive("flower", glm.vec3(0, 1, -1))
    ahead = CameraState(glm.vec3(0, 1.5, 3), glm.vec3(0, 1.5, 2))
    up = CameraState(glm.vec3(0, 1.5, 3), glm.vec3(0, 30, -40))
    assert find([sun, flower], ahead) == "flower"
    assert find([sun, flower], up) == "L1_sun"


# --- Controls ---


def test_free_cursor_keeps_clicks_and_mouse_look_for_the_hud() -> None:
    inp = InputState(keys_down={87}, mouse_pressed={0}, mouse_dx=5.0)
    cmd = controls.player_command(inp)
    assert cmd.take and cmd.look_dx == 5.0 and cmd.move_forward == 1.0
    inp.keys_down.add(258)
    cmd = controls.player_command(inp)
    assert not cmd.take and cmd.look_dx == 0.0 and cmd.move_forward == 1.0


def test_number_keys_select_slots_then_permanent_colours() -> None:
    assert controls.player_command(InputState(keys_pressed={49})).select == 0
    assert controls.player_command(InputState(keys_pressed={52})).select is Color.YELLOW


# --- Real levels ---


@pytest.fixture(scope="module", params=["L1", "L2", "L3", "F"])
def level(request) -> LevelScene:
    return load_level_cpu(request.param, decode_images=False).scene


def fresh_l1() -> Session:
    return Session(load_level_cpu("L1", decode_images=False).scene)


def test_spawn_and_checkpoints_stand_on_ground(level: LevelScene) -> None:
    world = CollisionWorld(level)
    for name, marker in level.markers.items():
        # The L3 jetty deck lies lower than its marker, so allow some height difference.
        if name == "SPAWN" or name.startswith("CHECKPOINT_"):
            pos = marker.position
            ground = world.ground_height(pos.x, pos.z, pos.y + 0.45)
            assert ground is not None and abs(ground - pos.y) < 0.7, f"{level.level_id}/{name}"


def test_player_can_walk_away_from_spawn(level: LevelScene) -> None:
    world = CollisionWorld(level)
    start = level.markers["SPAWN"].position
    reached = []
    for angle in np.linspace(0, math.tau, 8, endpoint=False):
        body = settled(world, start)
        walk(body, world, 2.2 * math.cos(angle), 2.2 * math.sin(angle), 1.0)
        assert body.grounded
        reached.append(glm.distance(body.position, start))
    assert sum(d > 1.5 for d in reached) >= 3


def test_character_extras_and_light_links(level: LevelScene) -> None:
    if level.level_id == "L2":
        assert level.characters["L2_horse"].extras["accepts"] == "red"
    for name, obj in level.objects.items():
        if "lantern" in name and obj.extras.get("paintable"):
            assert linked_light_name(name) in level.lights


def test_l1_fence_and_gate_stop_the_player() -> None:
    session = fresh_l1()
    for _ in range(round(8 / DT)):
        session.update(DT, PlayerCommand(move_forward=1.0, run=True))
    assert -17.8 < session.body.position.z < -17.0
    assert session.player.animation == "run"


def test_l1_take_pour_and_paint_a_flower() -> None:
    session = fresh_l1()

    def stand_at(x: float, z: float) -> None:
        session.body.position = glm.vec3(x, 0, z)
        session.facing = glm.vec2(0, -1)
        session.update(DT, PlayerCommand())

    stand_at(12.9, -3.0)
    assert session.target == "L1_marigolds"
    session.update(DT, PlayerCommand(take=True))
    assert session.results == [TakeResult.TAKEN]
    session.update(DT, PlayerCommand(pour=True))
    assert session.results == [PourResult.POURED]

    stand_at(22.5, -15.2)
    assert session.target == "L1_flowerbed_flower_1"
    assert session.scene.objects["L1_flowerbed_flower_1"].highlighted
    session.update(DT, PlayerCommand(select=0, paint=True))
    assert session.results == [PaintResult.PAINTED]
    assert session.scene.objects["L1_flowerbed_flower_1"].painted_color is Color.YELLOW


def test_gameplay_and_ui_never_import_opengl() -> None:
    code = (
        "import sys, src.gameplay.session, src.ui.controls;"
        "assert not {'moderngl', 'glfw'} & set(sys.modules);"
        "assert not any(m.startswith('src.render') for m in sys.modules)"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
