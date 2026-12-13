"""Level 3, Ophelia: ponds and raft, lily bridge, willow growing towards the light."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pyglm import glm

from src.core.extras import parse_color
from src.core.scene import WorldObject
from src.core.types import AABB, Color
from src.gameplay.cutscene import Cutscene, glide, tween, wait
from src.gameplay.events import Bark, Card
from src.gameplay.physics import box_collider

from .base import LevelScript, approach, brightest, move_object

if TYPE_CHECKING:
    from src.gameplay.session import Session

PONDS = {"L3_water_A": "A", "L3_water_B": "B", "L3_water_C": "C"}
SLUICES = {"L3_sluice_AB_lock_gates": ("A", "B"), "L3_sluice_BC_lock_gates": ("B", "C")}
RAFT, PIER, JETTY, OPHELIA = "L3_raft", "L3_pier", "L3_jetty", "L3_ophelia"
TEAR, KINGFISHER = "L3_tear", "L3_kingfisher"
LILIES = tuple(f"L3_lily_{i}" for i in range(1, 6))
MOON, PAPER_LANTERN, WILLOW = "L3_moon", "L3_paper_lantern", "L3_willow"

MAX_LEVEL = 2
WATER_SPEED = 0.6
RAFT_SPEED = 3.0
POND_REACH = 16.0  # pond B has to be emptied from the jetty
LILY_REACH = 12.0  # as far as lily 4 from the raft, so no blue can get lost there

# Everything that floats on pond A and follows its level.
_FLOATING = (TEAR, PAPER_LANTERN, "L3_reflection_tear", "L3_reflection_poppies")

# Raft stops: the pond and the place. RAFT_A is too far from Ophelia, hence the extra one.
_STOPS: dict[str, tuple[str, glm.vec2]] = {
    "pier": ("A", glm.vec2(23.5, -10.6)),
    "ophelia": ("A", glm.vec2(16.8, -13.2)),
    "B": ("B", glm.vec2(38.5, -17.0)),
    "jetty": ("C", glm.vec2(32.6, -35.0)),
}
_STOP_AFTER_SLUICE = {"A": "pier", "B": "B", "C": "jetty"}
_SLUICE_ROUTE = {
    ("A", "B"): (glm.vec2(26.5, -15.0), glm.vec2(29.0, -16.0), glm.vec2(33.0, -16.0)),
    ("B", "C"): (glm.vec2(38.0, -22.0), glm.vec2(38.0, -30.0)),
}
_LANDINGS = {"pier": glm.vec3(23.5, 0.4, -7.9), "jetty": glm.vec3(29.8, -0.2, -35.0)}
_DECK = 0.27  # height of the raft's deck above the water

# The lilies cross the river along z = -35, between the bank at x = 17 and the jetty.
_BRIDGE_X = (17.2, 27.9)
_BRIDGE_Z = (-35.8, -34.2)
_LEAF_Y = -0.35
_BANK_STEPS = ((17.9, 18.3, 0.05), (16.9, 17.9, 0.45))

_BANK_E = glm.vec3(14.8, 1.0, -28.0)
_OPHELIA_ON_BANK = glm.vec3(12.0, 1.0, -28.5)


def can_sail(level_from: int, level_to: int) -> bool:
    return level_from == level_to


class Level3(LevelScript):
    def __init__(self, session: Session) -> None:
        super().__init__(session)
        scene, targeting = self.scene, session.targeting
        session.world.min_ground_y = -1.5  # the bottom of the ponds is not walkable
        # Without this the player can walk round pond A straight to the exit.
        scene.colliders["COL_edge_west_path"] = box_collider(
            "COL_edge_west_path", glm.vec3(0.0, 0.0, -21.0), glm.vec3(6.0, 4.0, -20.0)
        )
        # Where the lily bridge meets the bank, the river must not be walled off.
        river = scene.colliders["COL_river"]
        middle = river.triangles.mean(axis=1)
        river.triangles = river.triangles[
            (middle[:, 0] > 19.0) | (middle[:, 2] < _BRIDGE_Z[0]) | (middle[:, 2] > _BRIDGE_Z[1])
        ]

        self._base: dict[str, int] = {}
        self._height: dict[str, float] = {}  # water height, animated
        for water, pond in PONDS.items():
            self._base[pond] = int(scene.objects[water].extras["level"])
            self._height[pond] = scene.objects[water].transform.position.y
            self.paint.allow_coats(water)
            targeting.surfaces[water] = POND_REACH
        heights = str(scene.objects["L3_water_A"].extras["z_by_level"]).split(",")
        self._level_height = [float(h.partition(":")[2]) for h in heights]

        self._correct = {n: parse_color(scene.objects[n].extras["correct_color"]) for n in LILIES}

        self.ophelia = scene.characters["ophelia"]
        center = glm.vec3(self.ophelia.transform.position)
        scene.objects[OPHELIA] = WorldObject(
            OPHELIA, aabb=AABB(center - glm.vec3(0.6, 0.1, 0.6), center + glm.vec3(0.6, 0.3, 0.6))
        )
        for name in (OPHELIA, PIER, JETTY, *SLUICES):
            scene.objects[name].extras["interactive"] = True
        targeting.aimed |= {OPHELIA, PIER, JETTY, PAPER_LANTERN, *SLUICES, *LILIES}
        targeting.reach_overrides |= {TEAR: 4.0, KINGFISHER: 3.0}

        self._float_start = {n: glm.vec3(scene.objects[n].transform.position) for n in _FLOATING}
        self._ophelia_start = center
        self.raft_stop = "pier"
        self.aboard = False
        self._past_the_raft = False  # on the jetty, the lily bridge or bank E
        self._place_raft()

    # --- State ---

    def level(self, pond: str) -> int:
        """Water level: the pond's own, plus one for every blue painted on it."""
        water = next(name for name, p in PONDS.items() if p == pond)
        return self._base[pond] + len(self.paint.coats(water))

    @property
    def raft_pond(self) -> str:
        return _STOPS[self.raft_stop][0]

    @property
    def _on_bridge(self) -> bool:
        pos = self.session.body.position
        return _BRIDGE_X[0] < pos.x < _BRIDGE_X[1] and _BRIDGE_Z[0] - 1 < pos.z < _BRIDGE_Z[1] + 1

    # --- What the player may do ---

    def can_target(self, name: str) -> bool:
        if name in LILIES:
            pos = self.scene.objects[name].transform.position
            return glm.distance(pos.xz, self.session.body.position.xz) < LILY_REACH
        return True

    def can_take(self, name: str) -> bool:
        if name == TEAR:
            return self.aboard and self.raft_stop == "ophelia"
        if name == KINGFISHER:
            return self.aboard and self.raft_pond == "B" and self.level("B") == MAX_LEVEL
        if name in LILIES:
            return not self._on_bridge  # it would sink under the player
        return not (self.closed and name in (WILLOW, PAPER_LANTERN))

    def can_let_go(self) -> bool:
        """Past the raft, the blue sources are out of reach; aboard, the way back is open."""
        return not self._past_the_raft

    def can_paint(self, name: str, color: Color) -> bool:
        refused = False
        if name in PONDS:
            level = self.level(PONDS[name])
            refused = (color is Color.BLUE and level == MAX_LEVEL) or (
                color is Color.RED and level == 0
            )
        elif name in LILIES:
            refused = color is not self._correct[name]
        if refused:
            self.session.emit(Bark.WRONG_COLOR)
        return not refused

    def can_interact(self, name: str) -> bool:
        if name == WILLOW:
            return self.scene.objects[name].active_variant == "L3_willow_over_water"
        if not self.aboard:
            return name == RAFT  # getting down to the raft works at any level
        if name == OPHELIA:
            return self.raft_stop == "pier"
        if name == PIER:
            return self.raft_pond == "A"
        if name == JETTY:
            return self.raft_stop == "jetty" and self.level("C") == MAX_LEVEL
        if name in SLUICES:
            a, b = SLUICES[name]
            return self.raft_pond in (a, b) and can_sail(self.level(a), self.level(b))
        return False

    def interact_label(self, name: str) -> str:
        if name == RAFT:
            return "Board"
        if name == JETTY or (name == PIER and self.raft_stop == "pier"):
            return "Step ashore"
        return super().interact_label(name) if name == WILLOW else "Sail"

    # --- What happens then ---

    def on_painted(self, name: str) -> None:
        if name in PONDS and self.paint.pigments[name].color is Color.RED:
            self._evaporate(name)
        elif name == WILLOW:
            lit = [n for n in (MOON, PAPER_LANTERN) if self.paint.is_source(n)]
            over_water = brightest(lit, (MOON, PAPER_LANTERN)) == PAPER_LANTERN
            variant = "L3_willow_over_water" if over_water else "L3_willow_upright"
            self.scene.objects[name].active_variant = variant

    def _evaporate(self, water: str) -> None:
        """Red lowers the level. Painted blue goes first, and returns to where it came from."""
        self.paint.wash(water)  # the red itself
        if self.paint.is_source(water):
            self.paint.wash(water)
        else:
            self._base[PONDS[water]] -= 1

    def on_taken(self, name: str) -> None:
        if name == WILLOW:
            self.scene.objects[name].active_variant = None

    def on_interact(self, name: str) -> None:
        session = self.session
        if name == WILLOW:
            self.closed = True
            session.play(self._reach_ophelia())
        elif name == RAFT:
            self.aboard = True
            self._past_the_raft = False
            deck = self.scene.objects[RAFT].transform.position + glm.vec3(0.0, _DECK, 0.0)
            session.follow_path([deck], 1.5, "walk", session.facing)
        elif name == OPHELIA:
            session.play(self._sail("ophelia"))
        elif name in (PIER, JETTY):
            if self.raft_stop == "ophelia":
                session.play(self._sail("pier"))
            else:
                self.aboard = False
                self._past_the_raft = self.raft_stop == "jetty"
                session.follow_path([_LANDINGS[self.raft_stop]], 1.5, "walk", session.facing)
        else:
            a, b = SLUICES[name]
            session.play(self._sail(_STOP_AFTER_SLUICE[b if self.raft_pond == a else a], name))

    def _sail(self, stop: str, sluice: str | None = None) -> Cutscene:
        raft, session = self.scene.objects[RAFT], self.session
        route = [_STOPS[stop][1]]
        if sluice is not None:
            a, b = SLUICES[sluice]
            through = _SLUICE_ROUTE[a, b]
            route = [*(through if self.raft_pond == a else through[::-1]), *route]
            gates = self.scene.objects[sluice]
            shut = glm.vec3(gates.transform.position)
            opened = shut - glm.vec3(0.0, 3.0, 0.0)
            yield from glide(shut, opened, 1.0, lambda p: move_object(gates, p))

        def apply(position: glm.vec3) -> None:
            offset = session.body.position - raft.transform.position
            move_object(raft, position)
            self._place_raft_pad()
            session.place(position + offset)

        for point in route:
            start = raft.transform.position
            end = glm.vec3(point.x, start.y, point.y)
            session.facing = glm.normalize((end - start).xz)
            yield from glide(start, end, glm.distance(start, end) / RAFT_SPEED, apply)
        self.raft_stop = stop
        if sluice is not None:
            yield from glide(opened, shut, 1.0, lambda p: move_object(gates, p))

    # --- Per frame ---

    def update(self, dt: float) -> None:
        self._update_water(dt)
        self._update_lilies()
        lantern = self.paint.is_source(PAPER_LANTERN)
        self.scene.objects[PAPER_LANTERN].active_variant = (
            "L3_paper_lantern_lit" if lantern else None
        )
        if self.closed and not self.session.busy:
            self.update_closure(dt, Color.BLUE, Card.SADNESS, "L3_crack")

    def _update_water(self, dt: float) -> None:
        objects = self.scene.objects
        for water, pond in PONDS.items():
            goal = self._level_height[self.level(pond)]
            self._height[pond] = approach(self._height[pond], goal, WATER_SPEED * dt)
            self._set_height(water, self._height[pond])
        for a, b in SLUICES.values():
            self._set_height(f"L3_water_sluice_{a}{b}", min(self._height[a], self._height[b]))
        drop = glm.vec3(0.0, self._height["A"], 0.0)  # pond A starts at height 0
        for name, start in self._float_start.items():
            move_object(objects[name], start + drop)
        if not self.closed:
            self.ophelia.transform.position = self._ophelia_start + drop
        if not self.session.busy:
            self._place_raft()

    def _set_height(self, name: str, y: float) -> None:
        obj = self.scene.objects[name]
        pos = obj.transform.position
        move_object(obj, glm.vec3(pos.x, y, pos.z))

    def _place_raft(self) -> None:
        pond, place = _STOPS[self.raft_stop]
        position = glm.vec3(place.x, self._height[pond], place.y)
        move_object(self.scene.objects[RAFT], position)
        self._place_raft_pad()

    def _place_raft_pad(self) -> None:
        pos = self.scene.objects[RAFT].transform.position
        self.session.world.pads["raft"] = box_collider(
            "raft", pos + glm.vec3(-0.8, 0.0, -1.2), pos + glm.vec3(0.8, _DECK, 1.2)
        )

    def _update_lilies(self) -> None:
        pads = self.session.world.pads
        for name in LILIES:
            obj = self.scene.objects[name]
            is_open = self.paint.is_source(name)
            obj.active_variant = "L3_lily_open" if is_open else None
            if is_open and name not in pads:
                x = obj.transform.position.x
                right = _BRIDGE_X[1] + 0.2 if name == LILIES[0] else x + 0.95
                pads[name] = _leaf(name, x - 0.95, right, _LEAF_Y)
            elif not is_open:
                pads.pop(name, None)
        for i, (x0, x1, y) in enumerate(_BANK_STEPS):
            if LILIES[-1] in pads:
                pads.setdefault(f"bank_{i}", _leaf(f"bank_{i}", x0, x1, y))
            else:
                pads.pop(f"bank_{i}", None)

    def _reach_ophelia(self) -> Cutscene:
        """Along the bough to Ophelia; she wakes up and both return to the bank."""
        session, scene = self.session, self.scene
        player = session.player
        trunk = self.scene.objects[WILLOW].transform.position
        route = (
            (trunk + glm.vec3(0.0, 0.0, 1.0), "walk"),
            (trunk + glm.vec3(0.0, 4.2, 1.0), "climb"),
            (trunk + glm.vec3(0.3, 4.4, 4.2), "walk"),
        )
        session.facing = glm.vec2(0.0, 1.0)
        for point, animation in route:
            start = glm.vec3(session.body.position)
            player.animation, player.animation_time = animation, 0.0
            yield from glide(start, point, glm.distance(start, point) / 1.5, session.place)
        player.animation, player.animation_time = "idle", 0.0

        self.ophelia.animation, self.ophelia.animation_time = "stand_up", 0.0
        self.ophelia.animation_loop = False
        yield from wait(4.0)

        def fade(alpha: float) -> None:
            scene.fade_alpha = alpha

        yield from tween(1.0, fade)
        session.place(_BANK_E)
        session.facing = glm.vec2(-1.0, 0.0)
        session.camera.snap()
        self.ophelia.transform.position = glm.vec3(_OPHELIA_ON_BANK)
        yield from tween(1.0, lambda t: fade(1.0 - t))


def _leaf(name: str, x0: float, x1: float, y: float):
    return box_collider(name, glm.vec3(x0, y - 0.1, _BRIDGE_Z[0]), glm.vec3(x1, y, _BRIDGE_Z[1]))
