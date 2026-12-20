"""One playthrough of one level: ties player, camera, targeting and colours to a LevelScene."""

from __future__ import annotations

import math
from dataclasses import dataclass

from pyglm import glm

from src.core.scene import CharacterState, LevelScene, WorldObject
from src.core.types import Color, Transform

from .camera import FollowCamera
from .cutscene import Cutscene
from .events import Bark, Card, Event, Note
from .levels import LEVEL_SCRIPTS, LevelScript
from .painting import PaintResult, PaintSystem, TakeResult
from .palette import Palette, PourResult
from .physics import CharacterBody, CollisionWorld, PathMover
from .targeting import Targeting

PLAYER = "lucienne"
WALK_SPEED = 2.2
RUN_SPEED = 4.8
TURN_RATE = 12.0  # how quickly the player turns towards the walking direction

# Length of one-shot clips in lucienne.glb. Walking away cuts them short.
_ACTION_SECONDS = {"take": 2.17, "paint": 2.25, "read": 9.33}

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
    interact: bool = False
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
    def __init__(self, scene: LevelScene, seen_cards: set[Card] | None = None) -> None:
        """`seen_cards` is shared between levels, so that no card is shown twice in a game."""
        self.scene = scene
        self.palette = Palette(set(PERMANENT_AT_START.get(scene.level_id, ())))
        self.paint = PaintSystem(scene, self.palette)
        self.world = CollisionWorld(scene)
        self.targeting = Targeting()
        self.target: str | None = None
        self.results: list[ActionResult] = []  # outcomes of this frame, for messages and sounds
        self.events: list[Event] = []  # what the UI should show, also for this frame only
        self._seen_cards = seen_cards if seen_cards is not None else set()
        self._took_any = False
        self._path: PathMover | None = None
        self._path_animation = "climb"
        self._cutscene: Cutscene | None = None
        self._action_left = 0.0

        spawn = scene.markers.get("SPAWN", Transform()).position
        self.body = CharacterBody(glm.vec3(spawn))
        self.facing = glm.vec2(0.0, -1.0)  # every level starts at the south edge
        self.camera = FollowCamera()
        self.player = CharacterState(PLAYER, Transform(position=glm.vec3(spawn)))
        scene.characters[PLAYER] = self.player
        self.camera.update(scene.camera, self.world, self.body.position, 0.0)
        self.script = LEVEL_SCRIPTS.get(scene.level_id, LevelScript)(self)

    # --- For level scripts ---

    def emit(self, event: Event) -> None:
        self.events.append(event)

    def show_card(self, card: Card) -> None:
        if card not in self._seen_cards:
            self._seen_cards.add(card)
            self.emit(card)

    def inside(self, trigger: str) -> bool:
        waist = self.body.position + glm.vec3(0.0, 1.0, 0.0)
        return self.scene.triggers[trigger].aabb.contains_point(waist)

    def follow_path(
        self, points: list[glm.vec3], speed: float, animation: str, facing: glm.vec2
    ) -> None:
        """Take control away and move the player along a path, e.g. to climb."""
        self._path = PathMover([self.body.position, *points], speed)
        self._path_animation = animation
        self.facing = glm.vec2(facing)

    def play(self, cutscene: Cutscene) -> None:
        """Run a cutscene; the player can only look around until it ends."""
        next(cutscene)
        self._cutscene = cutscene
        set_animation(self.player, "idle")

    @property
    def busy(self) -> bool:
        """True while a path or a cutscene moves the player."""
        return self._path is not None or self._cutscene is not None

    def place(self, position: glm.vec3) -> None:
        """Put the player somewhere, e.g. on a moving platform or at a checkpoint."""
        self.body.position = glm.vec3(position)
        self.body.vertical_speed = 0.0
        self.body.grounded = True

    # --- Frame ---

    def update(self, dt: float, cmd: PlayerCommand) -> None:
        self.results.clear()
        self.events.clear()
        self.camera.look(cmd.look_dx, cmd.look_dy)
        if self._cutscene is not None:
            self._advance_cutscene(dt)
        elif self._path is not None:
            self._move_on_path(dt)
        else:
            self._move(dt, cmd)
        self.player.transform.position = glm.vec3(self.body.position)
        self.player.transform.rotation = yaw_rotation(self.facing)
        self.camera.update(self.scene.camera, self.world, self.body.position, dt)
        self._apply_actions(cmd)  # while busy there is no target, only the palette works
        self._check_triggers()
        self.script.update(dt)
        # Last, so the highlight already reflects what this frame changed.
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
            speed = RUN_SPEED if cmd.run else WALK_SPEED
            velocity = direction * speed * min(1.0, glm.length(wish))
            self._turn_towards(direction, dt)
        self.body.move(self.world, velocity, dt)
        if any(self.scene.colliders[name].is_darkness_blocker for name in self.body.touched):
            self.emit(Bark.TOO_DARK)

        self._action_left = 0.0 if moving else self._action_left - dt
        if moving:
            set_animation(self.player, "run" if cmd.run else "walk")
        elif self._action_left <= 0.0:
            set_animation(self.player, "idle")

    def _move_on_path(self, dt: float) -> None:
        self._path.update(dt)
        self.body.position = glm.vec3(self._path.position)
        self.body.vertical_speed = 0.0
        self.body.grounded = True
        self.body.touched.clear()
        set_animation(self.player, self._path_animation)
        if self._path.done:
            self._path = None

    def _advance_cutscene(self, dt: float) -> None:
        self.body.touched.clear()
        try:
            self._cutscene.send(dt)
        except StopIteration:
            self._cutscene = None

    def _play_action(self, name: str) -> None:
        set_animation(self.player, name, loop=False)
        self.player.animation_time = 0.0
        self._action_left = _ACTION_SECONDS[name]

    def _check_triggers(self) -> None:
        for name, trigger in self.scene.triggers.items():
            if not trigger.triggered and self.inside(name):
                trigger.triggered = True
                self.script.on_trigger(name)

    def _turn_towards(self, direction: glm.vec2, dt: float) -> None:
        current = math.atan2(self.facing.x, self.facing.y)
        wanted = math.atan2(direction.x, direction.y)
        blend = 1.0 - math.exp(-TURN_RATE * dt)
        angle = current + math.remainder(wanted - current, math.tau) * blend
        self.facing = glm.vec2(math.sin(angle), math.cos(angle))

    def _update_target(self) -> None:
        previous = self.target
        if previous is not None:
            self.scene.objects[previous].highlighted = False
        self.target = None
        if not self.busy:
            self.target = self.targeting.find(
                self.scene, self.body.position, self.facing, self.scene.camera, self._is_usable
            )
        if self.target is not None:
            self.scene.objects[self.target].highlighted = True
            if self.target != previous:
                self.script.on_targeted(self.target)

    def _is_usable(self, name: str, obj: WorldObject) -> bool:
        return self.script.can_target(name) and (
            (self.paint.is_source(name) and self.script.can_take(name))
            or self.paint.is_paintable(name)
            or "note_screen" in obj.extras
            or self.script.can_interact(name)
        )

    def _apply_actions(self, cmd: PlayerCommand) -> None:
        if isinstance(cmd.select, Color):
            self.palette.select_permanent(cmd.select)
        elif cmd.select is not None:
            self.palette.select_slot(cmd.select)
        if cmd.let_go and self.script.can_let_go():
            self.paint.let_go_selected()
        if cmd.pour:
            poured = self.palette.pour()
            self.results.append(poured)
            if poured is PourResult.NO_ROOM:
                self.emit(Bark.NO_ROOM)
        if self.target is None:
            return
        if cmd.take:
            self._take(self.target)
        elif cmd.paint:
            self._paint(self.target)
        elif cmd.interact:
            self._interact(self.target)

    def _take(self, name: str) -> None:
        if not self.script.can_take(name):
            return
        result = self.paint.take(name)
        self.results.append(result)
        if result is TakeResult.PIPETTE_FULL:
            self.emit(Bark.PIPETTE_FULL)
        elif result is TakeResult.TAKEN:
            self._play_action("take")
            if not self._took_any and self.scene.level_id == "L1":
                self.emit(Bark.FIRST_COLOR)
            self._took_any = True
            self.script.on_taken(name)

    def _paint(self, name: str) -> None:
        pigment = self.palette.selected_pigment
        if pigment is not None and not self.script.can_paint(name, pigment.color):
            return
        result = self.paint.paint(name)
        self.results.append(result)
        if result is PaintResult.REJECTED:
            self.emit(Bark.WRONG_COLOR)
        elif result is PaintResult.PAINTED:
            self._play_action("paint")
            self.script.on_painted(name)

    def _interact(self, name: str) -> None:
        note = self.scene.objects[name].extras.get("note_screen")
        if note:
            self._play_action("read")
            self.emit(Note(image=note))
        elif self.script.can_interact(name):
            self.script.on_interact(name)
