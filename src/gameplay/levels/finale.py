"""The finale, The Starry Night: stolen colours, three windows, cypress, vortices, the Lady."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING

from pyglm import glm

from src.core.extras import parse_color
from src.core.types import AABB, Color
from src.gameplay.cutscene import Cutscene, glide, tween, wait
from src.gameplay.events import Bark, Card, LevelFinished
from src.gameplay.lady_ai import ColorSpot, Lady, LadyEye, LadyState, in_sight
from src.gameplay.physics import box_collider

from .base import LevelScript, approach, brightest

if TYPE_CHECKING:
    from src.gameplay.session import Session

WELL, LANTERN, HEARTH = "F_well_water", "F_lantern", "F_hearth"
CAT, CART, IVY, SHUTTERS = "F_cat", "F_cart", "F_forge_ivy", "F_forge_shutters"
WINDOWS = ("F_window_1", "F_window_2", "F_window_3")
MOON, CYPRESS = "F_moon", "F_cypress"
STARS = tuple(f"F_star_{i}" for i in range(1, 9))
VORTICES = ("F_vortex_1", "F_vortex_2", "F_vortex_3")
ANCHORS = ("F_anchor_1", "F_anchor_2", "F_anchor_3")
RIP, FIGURE = "F_rip", "F_figure_sketch"

# The cypress grows towards the first of these that shines; only the moon is above it.
LIGHT_ORDER = (LANTERN, HEARTH, WINDOWS[2], MOON)

UP, RIGHT, DOWN, LEFT = range(4)  # clockwise
_DIRECTIONS = {"up": UP, "right": RIGHT, "down": DOWN, "left": LEFT}

DOOR_ANGLE = math.radians(95.0)
DOOR_SPEED = 0.8
VORTEX_SPEED = 1.2  # quarter turns per second
CLIMB_SPEED = 2.0
CAT_SIGHT = 12.0

_PLATEAU_Y = 6.0  # higher than this is above the cliff
_CYPRESS_PATH = (
    glm.vec3(30.0, 0.0, -36.5),
    glm.vec3(30.0, 8.2, -36.9),
    glm.vec3(30.0, 8.2, -40.5),
)
_HOUSE_WALL = 0.3
_CEILING_Y = 3.1
_DOOR_HEIGHT = 2.4
# Colliders around things the Lady looks at, or low enough to look over.
_SEEN_OVER = ("COL_cart", "COL_low_wall", "COL_well")


def rotate(
    directions: Sequence[int], index: int, locked: Iterable[int] = ()
) -> tuple[int, ...] | None:
    """Turn a vortex clockwise and its neighbours the other way; None when the gears are jammed."""
    turns = {index: 1, index - 1: -1, index + 1: -1}
    turns = {i: t for i, t in turns.items() if 0 <= i < len(directions)}
    if not turns.keys().isdisjoint(locked):
        return None
    return tuple((d + turns.get(i, 0)) % 4 for i, d in enumerate(directions))


class Finale(LevelScript):
    def __init__(self, session: Session) -> None:
        super().__init__(session)
        scene = self.scene
        scene.objects[LANTERN].extras.update(paintable=True, accepts="yellow")
        session.targeting.reach_overrides |= {HEARTH: 3.6, CYPRESS: 3.0}

        self._correct = {n: parse_color(scene.objects[n].extras["correct_color"]) for n in WINDOWS}
        self.houses_open: set[int] = set()
        self._doors = dict.fromkeys(range(1, 4), 0.0)  # 0 closed .. 1 open
        self._door_rotation = {
            name: glm.quat(scene.objects[name].transform.rotation)
            for i in self._doors
            for name in (f"F_door_{i}", f"F_door_back_{i}")
        }
        self.shutters_open = False
        self._cypress_box = scene.objects[CYPRESS].aabb

        starts = [scene.objects[v].extras["start_direction"] for v in VORTICES]
        self.directions = tuple(_DIRECTIONS[d] for d in starts)
        self._turns = [0, 0, 0]  # quarter turns made by each vortex, clockwise
        self._shown_turns = [0.0, 0.0, 0.0]
        self._vortex_rotation = [glm.quat(scene.objects[v].transform.rotation) for v in VORTICES]
        self._anchor_boxes = [scene.objects[a].aabb for a in ANCHORS]
        self.sky_whole = False

        self.lady_model = scene.characters["lady"]
        self._lady_y = self.lady_model.transform.position.y
        patrol = [scene.markers[f"LADY_PATROL_{i}"].position for i in range(1, 7)]
        self.lady = Lady(patrol, self._is_clear)
        self._last_primary: str | None = None  # what turns grey when the player is caught
        self._checkpoint = "SPAWN"
        self._show_lady()

    def _is_clear(self, start: glm.vec3, end: glm.vec3) -> bool:
        return self.session.world.segment_hit(start, end, _SEEN_OVER) >= 1.0

    @property
    def lady_eye(self) -> LadyEye:
        """For the HUD."""
        return self.lady.eye

    @property
    def cat_awake(self) -> bool:
        return self.paint.is_source(CAT)

    @property
    def _on_plateau(self) -> bool:
        return self.session.body.position.y > _PLATEAU_Y

    def _stitched(self) -> set[int]:
        return {i for i, anchor in enumerate(ANCHORS) if self.paint.is_source(anchor)}

    # --- What the player may do ---

    def can_target(self, name: str) -> bool:
        if name in STARS:
            return self._on_plateau
        if name in VORTICES or name in ANCHORS:
            # The hill is dark until a star shines.
            return (
                self._on_plateau
                and not self.sky_whole
                and any(self.paint.is_source(s) for s in STARS)
            )
        if name == IVY:
            # The open window behind it must not be hidden by the nearer ivy.
            return not (self.shutters_open and self.paint.is_source(HEARTH))
        return True

    def can_take(self, name: str) -> bool:
        pos = self.session.body.position
        if name == CAT:
            return pos.z > self.scene.objects[CAT].transform.position.z  # only from behind
        if name == HEARTH:
            return self.shutters_open
        if name == CYPRESS:
            return not self._on_plateau
        return name != FIGURE

    def can_paint(self, name: str, color: Color) -> bool:
        refused = False
        if name in WINDOWS and color in self._correct.values():
            refused = color is not self._correct[name]
            if refused:
                self.lady.investigate(self.session.body.position)  # the shutter bangs
        elif name in VORTICES and color is Color.ORANGE:
            moved = rotate(self.directions, VORTICES.index(name), self._stitched())
            refused = moved is None or self._turning
        elif name in ANCHORS and color is Color.VIOLET:
            refused = self.directions[ANCHORS.index(name)] != DOWN or self._turning
        if refused:
            self.session.emit(Bark.WRONG_COLOR)
        return not refused

    def can_interact(self, name: str) -> bool:
        grown = self.scene.objects[CYPRESS].active_variant
        return name == CYPRESS and grown == "F_cypress_upright"

    # --- What happens then ---

    def on_trigger(self, name: str) -> None:
        if name == "TRIGGER_lady_takes_palette":
            self.session.play(self._lady_takes_palette())

    def on_interact(self, name: str) -> None:
        self.climb(list(_CYPRESS_PATH), CLIMB_SPEED, glm.vec2(0.0, -1.0))

    def on_taken(self, name: str) -> None:
        self._cat_notices()
        if name in (WELL, LANTERN, HEARTH):
            # Recovered for good: pouring it now needs no slot.
            self.session.palette.permanent.add(self.session.palette.pipette.color)
        elif name == CYPRESS:
            self._grow_cypress(None)

    def on_painted(self, name: str) -> None:
        self._cat_notices()
        if self.paint.pigments[name].color.is_primary:
            self._last_primary = name
        if name in WINDOWS:
            self._open_house(WINDOWS.index(name) + 1)
        elif name == IVY:
            self.shutters_open = True
            self.scene.objects[SHUTTERS].active_variant = "F_forge_shutters_open"
        elif name == CYPRESS:
            light = brightest(filter(self.paint.is_source, LIGHT_ORDER), LIGHT_ORDER)
            self._grow_cypress("F_cypress_upright" if light == MOON else "F_cypress_sideways")
        elif name in VORTICES:
            self._turn_vortex(VORTICES.index(name))
        elif name in ANCHORS and len(self._stitched()) == 3:
            self.sky_whole = True
            self.scene.objects[RIP].visible = False
            self.scene.objects[FIGURE].visible = True
        elif name == FIGURE:
            self.closed = True
            self.session.play(self._last_brushstroke())

    def _cat_notices(self) -> None:
        """While the cat is awake, working with colour in front of it brings the Lady."""
        cat = self.scene.objects[CAT]
        eyes = cat.transform.position + glm.vec3(0.0, 0.4, 0.0)
        player = self.session.body.position
        chest = player + glm.vec3(0.0, 1.2, 0.0)
        if self.cat_awake and in_sight(eyes, glm.vec2(0.0, -1.0), chest, self._is_clear, CAT_SIGHT):
            self.lady.investigate(player)

    def _grow_cypress(self, variant: str | None) -> None:
        cypress = self.scene.objects[CYPRESS]
        cypress.active_variant = variant
        cypress.aabb = self._cypress_box
        if variant == "F_cypress_upright":  # tall enough to be targeted from the cliff as well
            lo, hi = self._cypress_box.min_pt, self._cypress_box.max_pt
            cypress.aabb = AABB(
                lo - glm.vec3(0.6, 0.0, 0.6), glm.vec3(hi.x + 0.6, 12.0, hi.z + 0.6)
            )

    # --- Houses ---

    def _open_house(self, number: int) -> None:
        """Doors stay open for good. The solid house collider is replaced by walls."""
        if number in self.houses_open:
            return
        self.houses_open.add(number)
        name = f"COL_house_{number}"
        solid = self.scene.colliders[name]
        solid.enabled = False
        lo, hi = solid.aabb.min_pt, solid.aabb.max_pt
        front = self.scene.objects[f"F_door_{number}"].aabb
        back = self.scene.objects[f"F_door_back_{number}"].aabb
        w = _HOUSE_WALL
        walls = [
            (lo.x, lo.y, lo.z, lo.x + w, hi.y, hi.z),
            (hi.x - w, lo.y, lo.z, hi.x, hi.y, hi.z),
            (lo.x, _CEILING_Y, lo.z, hi.x, _CEILING_Y + 0.2, hi.z),
        ]
        for door, z0, z1 in ((front, hi.z - w, hi.z), (back, lo.z, lo.z + w)):
            walls += [
                (lo.x, lo.y, z0, door.min_pt.x, hi.y, z1),
                (door.max_pt.x, lo.y, z0, hi.x, hi.y, z1),
                (door.min_pt.x, _DOOR_HEIGHT, z0, door.max_pt.x, hi.y, z1),
            ]
        for i, (x0, y0, z0, x1, y1, z1) in enumerate(walls):
            wall = box_collider(f"{name}_{i}", glm.vec3(x0, y0, z0), glm.vec3(x1, y1, z1))
            self.scene.colliders[wall.name] = wall

    def _update_doors(self, dt: float) -> None:
        for number in self.houses_open:
            opened = self._doors[number] = approach(self._doors[number], 1.0, DOOR_SPEED * dt)
            turn = glm.angleAxis(opened * DOOR_ANGLE, glm.vec3(0.0, 1.0, 0.0))
            for name in (f"F_door_{number}", f"F_door_back_{number}"):
                door = self.scene.objects[name].transform
                door.rotation = turn * self._door_rotation[name]

    # --- The sky ---

    @property
    def _turning(self) -> bool:
        return any(s != t for s, t in zip(self._shown_turns, self._turns, strict=True))

    def _turn_vortex(self, index: int) -> None:
        self.paint.wash(VORTICES[index])  # the orange is spent on the movement
        before = self.directions
        self.directions = rotate(before, index, self._stitched())
        for i, (old, new) in enumerate(zip(before, self.directions, strict=True)):
            self._turns[i] += (new - old + 1) % 4 - 1  # +1, 0 or -1
            self.scene.objects[ANCHORS[i]].aabb = self._turned_box(i)

    def _turned_box(self, index: int) -> AABB:
        """Box of an anchor after its vortex has turned around its centre."""
        center = self.scene.objects[VORTICES[index]].transform.position
        box, turns = self._anchor_boxes[index], self._turns[index] % 4
        corners = [box.min_pt - center, box.max_pt - center]
        for _ in range(turns):
            corners = [glm.vec3(c.y, -c.x, c.z) for c in corners]  # clockwise as the player sees
        return AABB(center + glm.min(*corners), center + glm.max(*corners))

    def _update_sky(self, dt: float) -> None:
        for i, name in enumerate(VORTICES):
            self._shown_turns[i] = approach(self._shown_turns[i], self._turns[i], VORTEX_SPEED * dt)
            angle = -self._shown_turns[i] * math.pi / 2
            turn = glm.angleAxis(angle, glm.vec3(0.0, 0.0, 1.0))
            self.scene.objects[name].transform.rotation = turn * self._vortex_rotation[i]

    # --- The Lady ---

    def _painted_primaries(self) -> dict[str, ColorSpot]:
        """Only what the player painted: the sources in the village belong to her world."""
        spots = {}
        for name, pigment in self.paint.pigments.items():
            if not pigment.color.is_primary or pigment.origins == (name,):
                continue
            box = self.scene.objects[name].aabb
            center = (box.min_pt + box.max_pt) * 0.5
            if center.y > _PLATEAU_Y:
                continue
            stand = {
                CART: self.scene.markers["LADY_LURE"].position,
                IVY: center - glm.vec3(1.2, 0.0, 0.0),
            }.get(name, center + glm.vec3(0.0, 0.0, 1.2))
            spots[name] = ColorSpot(center, stand)
        return spots

    def _update_lady(self, dt: float) -> None:
        player, before = self.session.body.position, self.lady.eye
        previous = self.lady.target
        done = self.lady.update(dt, player, self._painted_primaries())
        if previous is not None:
            self.scene.objects[previous].lady_grey_progress = 0.0
        if self.lady.target is not None:
            target = self.scene.objects[self.lady.target]
            target.lady_grey_progress = self.lady.painting
            target.lady_grey_origin = self.lady.position + glm.vec3(0.0, 1.2, 0.0)
        if done is not None:
            self.paint.wash(done)
        if self.lady.eye is LadyEye.SEES and before is not LadyEye.SEES:
            self.session.emit(Bark.LADY_SEES)
        if self.lady.catches(player):
            self.session.play(self._caught())

    def _show_lady(self) -> None:
        model = self.lady_model
        pos = self.lady.position
        model.transform.position = glm.vec3(pos.x, self._lady_y, pos.z)
        angle = math.atan2(self.lady.facing.x, self.lady.facing.y)
        model.transform.rotation = glm.angleAxis(angle, glm.vec3(0.0, 1.0, 0.0))

    def _animate_lady(self, name: str) -> None:
        if self.lady_model.animation != name:
            self.lady_model.animation, self.lady_model.animation_time = name, 0.0

    def _caught(self) -> Cutscene:
        """No death: back to the checkpoint, and the last primary colour is painted over."""
        session, scene = self.session, self.scene
        session.emit(Bark.CAUGHT)
        yield from wait(0.8)
        scene.fade_color = glm.vec3(0.0)
        yield from tween(0.7, self._fade)
        if self._last_primary is not None:
            self.paint.wash(self._last_primary)
            self._last_primary = None
        self.lady.reset()
        self._show_lady()
        session.place(scene.markers[self._checkpoint].position)
        session.camera.snap()
        yield from tween(0.7, lambda t: self._fade(1.0 - t))
        if self._checkpoint != "SPAWN":
            session.emit(Bark.RESPAWN)

    def _fade(self, alpha: float) -> None:
        self.scene.fade_alpha = alpha

    def _lady_takes_palette(self) -> Cutscene:
        session, lady = self.session, self.lady
        player = glm.vec3(session.body.position)
        start = glm.vec3(lady.position)
        towards = glm.normalize(player.xz - start.xz)
        lady.facing = towards
        session.facing = -towards
        end = player - glm.vec3(towards.x, 0.0, towards.y) * 1.3

        def move(position: glm.vec3) -> None:
            lady.position = glm.vec3(position)
            self._show_lady()

        yield from glide(start, end, 2.5, move)
        self._animate_lady("take_palette")
        yield from wait(2.0)
        session.palette.permanent.clear()
        yield from wait(1.0)
        self._animate_lady("idle")
        lady.facing = -towards
        yield from glide(end, start, 2.5, move)
        lady.reset()
        session.show_card(Card.LADY)

    def _last_brushstroke(self) -> Cutscene:
        scene = self.scene

        def color_world(progress: float) -> None:
            scene.level_saturation = progress

        yield from tween(3.0, color_world)
        scene.fade_color = glm.vec3(1.0)
        yield from tween(3.0, self._fade)
        self.session.emit(LevelFinished("F"))

    # --- Per frame ---

    def update(self, dt: float) -> None:
        objects, paint = self.scene.objects, self.paint
        objects[CAT].active_variant = None if self.cat_awake else "F_cat_sleeping"
        objects[LANTERN].active_variant = None if paint.is_source(LANTERN) else "F_lantern_unlit"
        self._update_doors(dt)
        self._update_sky(dt)
        if (
            glm.distance(self.session.body.position, self.scene.markers["CHECKPOINT_1"].position)
            < 4
        ):
            self._checkpoint = "CHECKPOINT_1"
        if not self.session.busy and not self.closed:
            self._update_lady(dt)
            self._show_lady()
            states = {LadyState.PAINT_OVER: "paint", LadyState.SEARCH: "look_around"}
            self._animate_lady(states.get(self.lady.state, "idle"))
