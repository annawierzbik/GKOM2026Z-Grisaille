"""One playthrough of one level: ties player, camera, targeting and colours to a LevelScene."""

from __future__ import annotations

import math
from dataclasses import dataclass

from pyglm import glm

from src.core.scene import CharacterState, LevelScene, WorldObject
from src.core.types import Color, Transform

from .camera import FollowCamera
from .painting import PaintResult, PaintSystem, TakeResult
from .palette import Palette, PourResult
from .physics import CharacterBody, CollisionWorld
from .targeting import Targeting

PLAYER = "lucienne"
WALK_SPEED = 2.2
RUN_SPEED = 4.8
TURN_RATE = 12.0  # how quickly the player turns towards the walking direction

PERMANENT_AT_START: dict[str, frozenset[Color]] = {
    "L1": frozenset(),
    "L2": frozenset({Color.YELLOW}),
    "L3": frozenset({Color.YELLOW, Color.RED}),
    "F": frozenset({Color.YELLOW, Color.RED, Color.BLUE}),
}


@dataclass
class PlayerCommand:
    """What the player wants to do this frame, independent of keys and buttons."""

    move_forward: float = 0.0  # -1..1, relative to the camera
    move_right: float = 0.0
    run: bool = False
    look_dx: float = 0.0
    look_dy: float = 0.0
    take: bool = False
    paint: bool = False
    pour: bool = False
    let_go: bool = False
    select: int | Color | None = None  # slot index or permanent colour


ActionResult = TakeResult | PaintResult | PourResult


def set_animation(char: CharacterState, name: str, loop: bool = True) -> None:
    """Start a clip from the beginning; does nothing when it is already playing."""
    if char.animation != name:
        char.animation = name
        char.animation_time = 0.0
    char.animation_loop = loop


def yaw_rotation(direction_xz: glm.vec2) -> glm.quat:
    """Rotation for a character model, which faces +Z in its own space."""
    return glm.angleAxis(math.atan2(direction_xz.x, direction_xz.y), glm.vec3(0.0, 1.0, 0.0))


class Session:
    def __init__(self, scene: LevelScene) -> None:
        self.scene = scene
        self.palette = Palette(set(PERMANENT_AT_START.get(scene.level_id, ())))
        self.paint = PaintSystem(scene, self.palette)
        self.world = CollisionWorld(scene)
        self.targeting = Targeting()
        self.target: str | None = None
        self.results: list[ActionResult] = []  # outcomes of this frame, for messages and sounds

        spawn = scene.markers.get("SPAWN", Transform()).position
        self.body = CharacterBody(glm.vec3(spawn))
        self.facing = glm.vec2(0.0, -1.0)  # every level starts at the south edge
        self.camera = FollowCamera()
        self.player = CharacterState(PLAYER, Transform(position=glm.vec3(spawn)))
        scene.characters[PLAYER] = self.player
        self.camera.update(scene.camera, self.world, self.body.position, 0.0)

    def update(self, dt: float, cmd: PlayerCommand) -> None:
        self.results.clear()
        self.camera.look(cmd.look_dx, cmd.look_dy)
        self._move(dt, cmd)
        self.camera.update(self.scene.camera, self.world, self.body.position, dt)
        self._apply_colour_actions(cmd)
        # After the actions, so the highlight already reflects what they changed.
        self._update_target()
        for char in self.scene.characters.values():
            char.animation_time += dt

    def _move(self, dt: float, cmd: PlayerCommand) -> None:
        forward = self.camera.forward_xz
        right = glm.vec2(-forward.y, forward.x)
        wish = forward * cmd.move_forward + right * cmd.move_right
        moving = glm.length(wish) > 1e-3
        velocity = glm.vec2(0.0)
        if moving:
            direction = glm.normalize(wish)
            velocity = direction * (RUN_SPEED if cmd.run else WALK_SPEED)
            self._turn_towards(direction, dt)
        self.body.move(self.world, velocity, dt)

        self.player.transform.position = glm.vec3(self.body.position)
        self.player.transform.rotation = yaw_rotation(self.facing)
        set_animation(self.player, ("run" if cmd.run else "walk") if moving else "idle")

    def _turn_towards(self, direction: glm.vec2, dt: float) -> None:
        current = math.atan2(self.facing.x, self.facing.y)
        wanted = math.atan2(direction.x, direction.y)
        blend = 1.0 - math.exp(-TURN_RATE * dt)
        angle = current + math.remainder(wanted - current, math.tau) * blend
        self.facing = glm.vec2(math.sin(angle), math.cos(angle))

    def _update_target(self) -> None:
        previous = self.scene.objects.get(self.target) if self.target else None
        if previous is not None:
            previous.highlighted = False
        self.target = self.targeting.find(
            self.scene, self.body.position, self.facing, self.scene.camera, self._is_usable
        )
        if self.target is not None:
            self.scene.objects[self.target].highlighted = True

    def _is_usable(self, name: str, obj: WorldObject) -> bool:
        return (
            self.paint.is_source(name)
            or self.paint.is_paintable(name)
            or "note_screen" in obj.extras
        )

    def _apply_colour_actions(self, cmd: PlayerCommand) -> None:
        if isinstance(cmd.select, Color):
            self.palette.select_permanent(cmd.select)
        elif cmd.select is not None:
            self.palette.select_slot(cmd.select)
        if cmd.let_go:
            self.paint.let_go_selected()
        if cmd.pour:
            self.results.append(self.palette.pour())
        if self.target is None:
            return
        if cmd.take:
            self.results.append(self.paint.take(self.target))
        elif cmd.paint:
            self.results.append(self.paint.paint(self.target))
