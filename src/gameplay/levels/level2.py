"""Level 2, Frenzy of Exultations: lift, crack network, cold flames, island and horse."""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import TYPE_CHECKING

from pyglm import glm

from src.core.scene import WorldObject
from src.core.types import AABB, Color, ObjectState
from src.gameplay.cutscene import Cutscene, glide, wait
from src.gameplay.events import Bark, Card
from src.gameplay.physics import box_collider

from .base import LevelScript, approach, move_object

if TYPE_CHECKING:
    from src.gameplay.session import Session

Edge = tuple[str, str]

LIFT = "L2_lift"
EMBERS = "L2_ember_band"
ANCHOR, ISLAND, VINE = "L2_anchor", "L2_island", "L2_vine"
HORSE, LANTERN, CLIFF_CHANNEL = "L2_horse", "L2_lantern_L4", "L2_channel_L3_K"
FLAMES = ("L2_cold_flame_1", "L2_cold_flame_2")
PATH_TORCHES = ("L2_torch_C1", "L2_torch_C2")
FIELD_TORCHES = tuple(f"L2_torch_B{i}" for i in range(1, 7))
SEALS = ("P1", "P2", "P3")

CHANNELS: dict[str, Edge] = {
    f"L2_channel_{a}_{b}": (a, b)
    for a, b in (
        ("S", "A"), ("S", "B"), ("A", "P1"), ("A", "C"), ("B", "D"),
        ("C", "P2"), ("C", "D"), ("D", "P2"), ("D", "P3"),
    )
}  # fmt: skip

BRIDGE_BURNS_FOR = 5.0
LIFT_SPEED = 2.0
ISLAND_SPEED = 3.0
CLIMB_SPEED = 2.0
HORSE_SPEED = 6.0

_FIELD_Y, _PLATEAU_Y = 8.0, 18.0
_LIFT_HALF = 2.0
_ISLAND_EDGE_Z = -65.4  # the anchor may only be undone from the near side
_VINE_PATH = (
    glm.vec3(24.0, 8.0, -70.9),
    glm.vec3(24.0, 18.0, -70.9),
    glm.vec3(24.0, 18.0, -73.5),
)
_LANDING = glm.vec3(21.8, 18.0, -105.5)  # beside the crack, beyond the cliff
_SADDLE = glm.vec3(0.0, 1.1, 0.0)


def heated_nodes(filled: Iterable[Edge]) -> set[str]:
    """Nodes the embers reach from S through filled channels."""
    edges, hot = list(filled), {"S"}
    while True:
        reached = {n for a, b in edges if (a in hot) != (b in hot) for n in (a, b)}
        if reached <= hot:
            return hot
        hot |= reached


def seals_melt(hot: set[str]) -> bool:
    """All three seals at once, and not through C: there the bridge catches fire instead."""
    return hot.issuperset(SEALS) and "C" not in hot


def next_horse_node(previous: str, at: str, lantern_lit: bool, cliff_filled: bool) -> str:
    """Where the horse runs next. It prefers the loop and never enters a lit L4."""
    if at == "S2":
        return "L2"
    if at == "L2":
        return "S2" if previous == "L3" else "L3"
    if at == "L4":
        return "S2"
    if at == "K":
        return "K" if lantern_lit and cliff_filled else "L3"
    if not lantern_lit:
        return "L4"
    return "K" if cliff_filled else "L2"


class Level2(LevelScript):
    def __init__(self, session: Session) -> None:
        super().__init__(session)
        scene = self.scene
        # Missing in the level file: blue puts the embers out (and gives them back when taken).
        scene.objects[EMBERS].extras.update(paintable=True, accepts="red,blue")
        self.paint.allow_coats(EMBERS)
        # The rock has a gap behind the lift that leads out of the map.
        scene.colliders["COL_shaft"] = box_collider(
            "COL_shaft", glm.vec3(23.0, 0.0, -19.3), glm.vec3(27.0, 7.9, -18.9)
        )
        session.world.pads["bridge"] = box_collider(
            "bridge", glm.vec3(23.5, 7.9, -57.3), glm.vec3(26.5, 8.0, -44.7)
        )

        self._nodes = {
            n.removeprefix("NODE_"): m.position
            for n, m in scene.markers.items()
            if n.startswith("NODE_")
        }
        segments = session.targeting.segments
        for name, (a, b) in CHANNELS.items():
            segments[name] = (self._nodes[a], self._nodes[b])
        segments[EMBERS] = (glm.vec3(12.0, 8.0, -59.75), glm.vec3(38.0, 8.0, -59.75))
        self._torch_of = {name: self._nearest_torch(name) for name in CHANNELS}

        lift = scene.objects[LIFT]
        self._lift_bottom = lift.transform.position.y
        self._lift_top = float(lift.extras["z_top"])
        self._lift_moving = False
        self._place_lift_pad()

        self.gate_open = False
        self._burning: float | None = None  # seconds until the burning bridge resets the cracks
        self._was_dark = False

        self._island_start = glm.vec3(scene.objects[ISLAND].transform.position)
        target = scene.markers["ISLAND_target"].position
        self._island_goal = glm.vec3(target.x, self._island_start.y, target.z)
        self._island = 0.0  # 0 drifting .. 1 joined to the edge

        self._horse = scene.characters[HORSE]
        # Targeting and painting only know objects, so the horse gets an invisible stand-in.
        self._horse_object = WorldObject(HORSE, extras=dict(self._horse.extras))
        scene.objects[HORSE] = self._horse_object
        self._horse_from, self._horse_to = "S2", "L2"
        self._place_horse(self._nodes["S2"])
        self._update_visibility()

    def _nearest_torch(self, channel: str) -> str:
        a, b = (self._nodes[n] for n in CHANNELS[channel])
        middle = (a + b) * 0.5
        objects = self.scene.objects
        return min(FIELD_TORCHES, key=lambda t: glm.distance(objects[t].transform.position, middle))

    # --- What the player may do ---

    def can_target(self, name: str) -> bool:
        if name in CHANNELS:
            return self.scene.objects[name].visible
        if name in (ANCHOR, VINE):
            return self._path_lit()
        if name == HORSE:
            return self.horse_waiting and not self.closed
        return True

    def can_take(self, name: str) -> bool:
        pos = self.session.body.position
        if name == LIFT:
            return self._on_lift()  # it goes down, and must not leave the player behind
        if name == ANCHOR:
            return pos.z > _ISLAND_EDGE_Z
        if name == VINE:
            return pos.y < _PLATEAU_Y - 2.0
        return name != HORSE

    def can_paint(self, name: str, color: Color) -> bool:
        if name == EMBERS and color is self._ember_color():
            self.session.emit(Bark.WRONG_COLOR)
            return False
        return True

    def can_interact(self, name: str) -> bool:
        return name == VINE and self.paint.is_source(VINE)

    # --- What happens then ---

    def on_painted(self, name: str) -> None:
        if name == HORSE:
            self.closed = True
            self._horse.state = ObjectState.PAINTED
            self._horse.painted_color = Color.RED
            self.session.play(self._ride())

    def on_interact(self, name: str) -> None:
        self.climb(list(_VINE_PATH), CLIMB_SPEED, glm.vec2(0.0, -1.0))

    # --- Per frame ---

    def update(self, dt: float) -> None:
        self._update_lift(dt)
        if not self.gate_open:
            self._update_cracks(dt)
        self._update_visibility()
        self._update_darkness()
        self._update_embers()
        self._update_island(dt)
        lantern_lit = self.paint.is_source(LANTERN)
        self.scene.objects[LANTERN].active_variant = "L2_lantern_lit" if lantern_lit else None
        grown = self.paint.is_source(VINE)
        self.scene.objects[VINE].active_variant = "L2_ivy_ladder" if grown else None
        if not self.closed:
            self._update_horse(dt)
        elif not self.session.busy:
            self.update_closure(dt, Color.RED, Card.ANGER, "L2_crack")

    def _on_lift(self) -> bool:
        lift, pos = self.scene.objects[LIFT].transform.position, self.session.body.position
        return (
            abs(pos.x - lift.x) < _LIFT_HALF
            and abs(pos.z - lift.z) < _LIFT_HALF
            and abs(pos.y - lift.y) < 0.3
        )

    def _place_lift_pad(self) -> None:
        top = self.scene.objects[LIFT].transform.position
        half = glm.vec3(_LIFT_HALF, 0.0, _LIFT_HALF)
        self.session.world.pads["lift"] = box_collider(
            "lift", top - half - glm.vec3(0.0, 0.2, 0.0), top + half
        )

    def _update_lift(self, dt: float) -> None:
        """The lift moves only with the player aboard, so it is always where they need it."""
        lift = self.scene.objects[LIFT]
        pos = lift.transform.position
        goal = self._lift_top if self.paint.is_source(LIFT) else self._lift_bottom
        if pos.y == goal or self.session.busy or not self._on_lift():
            return
        self.session.play(self._ride_lift(goal))

    def _ride_lift(self, goal: float) -> Cutscene:
        lift, player = self.scene.objects[LIFT], self.session.body
        start = glm.vec3(lift.transform.position)
        offset = player.position - start

        def apply(position: glm.vec3) -> None:
            move_object(lift, position)
            self._place_lift_pad()
            self.session.place(position + glm.vec3(offset.x, 0.0, offset.z))

        end = glm.vec3(start.x, goal, start.z)
        yield from glide(start, end, abs(goal - start.y) / LIFT_SPEED, apply)

    # --- The crack field ---

    def _filled(self) -> list[Edge]:
        return [edge for name, edge in CHANNELS.items() if self.paint.is_source(name)]

    def _update_cracks(self, dt: float) -> None:
        hot = heated_nodes(self._filled())
        if seals_melt(hot):
            self.gate_open = True
            for name in ("L2_gate", *(f"L2_seal_{p}" for p in SEALS)):
                self.scene.objects[name].visible = False
            self.scene.colliders["COL_gate"].enabled = False
        if "C" not in hot:
            self._burning = None
        elif self._burning is None:
            self._burning = BRIDGE_BURNS_FOR
        else:
            self._burning -= dt
            if self._burning <= 0.0:
                self._burning = None
                for name in CHANNELS:
                    self.paint.wash(name)
        self.scene.particles_active["bridge_fire"] = self._burning is not None

    def _update_visibility(self) -> None:
        """In the dark only channels filled with red can be seen."""
        for name, torch in self._torch_of.items():
            visible = self.paint.is_source(name) or self.paint.is_source(torch)
            self.scene.objects[name].visible = visible
            self.scene.objects[name.replace("channel", "groove")].visible = visible

    def _path_lit(self) -> bool:
        return any(self.paint.is_source(name) for name in (*FLAMES, *PATH_TORCHES))

    def _update_darkness(self) -> None:
        z = self.session.body.position.z
        on_level = abs(self.session.body.position.y - _FIELD_Y) < 1.0
        in_field = -45.0 < z < -19.0 and not any(map(self.paint.is_source, FIELD_TORCHES))
        on_path = -72.0 < z < -57.0 and not self._path_lit()
        dark = on_level and (in_field or on_path)
        if dark and not self._was_dark:
            self.session.emit(Bark.TOO_DARK)
        self._was_dark = dark
        self.scene.darkness_fog_density = 1.0 if dark else 0.0

    # --- Beyond the bridge ---

    def _ember_color(self) -> Color | None:
        pigment = self.paint.pigments.get(EMBERS)
        return pigment.color if pigment else None

    def _update_embers(self) -> None:
        glowing = self._ember_color() is Color.RED
        self.set_barrier("COL_ember_band", closed=glowing)
        self.scene.lights["LIGHT_ember_band"].enabled = glowing

    def _update_island(self, dt: float) -> None:
        joined = self.paint.is_source(ANCHOR)
        distance = glm.distance(self._island_start, self._island_goal)
        step = ISLAND_SPEED / distance * dt
        self._island = approach(self._island, float(joined), step)
        position = glm.mix(self._island_start, self._island_goal, self._island)
        move_object(self.scene.objects[ISLAND], position)
        arrived = self._island == 1.0
        pads = self.session.world.pads
        if arrived and "island" not in pads:
            pads["island"] = box_collider(
                "island", glm.vec3(21.0, 7.8, -71.8), glm.vec3(27.0, 8.0, -64.5)
            )
        elif not arrived:
            pads.pop("island", None)
        self.scene.colliders["COL_chasm"].enabled = not arrived

    # --- The horse ---

    @property
    def horse_waiting(self) -> bool:
        """True while the horse stands at the cliff edge."""
        return self._horse_from == self._horse_to == "K"

    def _place_horse(self, position: glm.vec3) -> None:
        self._horse.transform.position = glm.vec3(position)
        half = glm.vec3(0.8, 0.0, 0.8)
        self._horse_object.transform.position = glm.vec3(position)
        self._horse_object.aabb = AABB(position - half, position + half + glm.vec3(0, 2.0, 0))

    def _turn_horse(self, towards: glm.vec3) -> None:
        to = towards - self._horse.transform.position
        if math.hypot(to.x, to.z) > 1e-3:
            angle = math.atan2(to.x, to.z)
            self._horse.transform.rotation = glm.angleAxis(angle, glm.vec3(0.0, 1.0, 0.0))

    def _animate_horse(self, name: str) -> None:
        if self._horse.animation != name:
            self._horse.animation, self._horse.animation_time = name, 0.0

    def _update_horse(self, dt: float) -> None:
        lit, filled = self.paint.is_source(LANTERN), self.paint.is_source(CLIFF_CHANNEL)
        if self._horse_to == "L4" and lit:
            self._horse_from, self._horse_to = "L4", "L3"  # shies away from the light
        elif self._horse_to == "K" and not (lit and filled):
            self._horse_from, self._horse_to = "K", "L3"
        goal = self._nodes[self._horse_to]
        position = self._horse.transform.position
        distance, step = glm.distance(position, goal), HORSE_SPEED * dt
        if distance > step:
            self._turn_horse(goal)
            self._place_horse(position + (goal - position) * (step / distance))
        else:
            self._place_horse(goal)
            following = next_horse_node(self._horse_from, self._horse_to, lit, filled)
            self._horse_from, self._horse_to = self._horse_to, following
        self._animate_horse("Idle" if self.horse_waiting else "Gallop")

    def _ride(self) -> Cutscene:
        """The horse calms down, lets the player mount and jumps over the cliff."""
        session = self.session
        self._animate_horse("Idle_Headlow")
        yield from wait(2.5)
        start = glm.vec3(self._horse.transform.position)
        mounting_from = glm.vec3(session.body.position)
        yield from glide(mounting_from, start + _SADDLE, 1.0, session.place)
        self._turn_horse(_LANDING)
        facing = _LANDING - start
        session.facing = glm.normalize(facing.xz)
        self._animate_horse("Gallop_Jump")

        def jump(position: glm.vec3) -> None:
            t = glm.distance(position.xz, start.xz) / glm.length(facing.xz)
            position = position + glm.vec3(0.0, 4.0 * t * (1.0 - t) * 2.5, 0.0)
            self._place_horse(position)
            session.place(position + _SADDLE)

        yield from glide(start, _LANDING, 2.5, jump)
        self._animate_horse("Idle")
        yield from glide(
            _LANDING + _SADDLE, _LANDING + glm.vec3(-1.2, 0.0, 0.0), 1.0, session.place
        )
