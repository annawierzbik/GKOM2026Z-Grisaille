"""Character movement against `COL_*` walls and walkable ground (NumPy, no OpenGL)."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
from pyglm import glm

from src.core.scene import LevelScene
from src.core.types import AABB, CollisionMesh

GRAVITY = 18.0
STEP_HEIGHT = 0.45
MAX_DROP = 0.6  # a deeper drop counts as a ledge, and the player refuses to walk off it
MIN_GROUND_NORMAL_Y = 0.5  # steeper than 60 degrees is not walkable
_STEP_OVER = (0.1, 0.2, 0.25)  # stays below the body radius, so it can't cross a wall
_CELL = 2.0
_CONTACT_SLOP = 1e-4

_BOX_FACES = np.array(
    [
        (0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5),
        (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6),
        (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3),
    ]
)  # fmt: skip


def box_collider(name: str, min_pt: glm.vec3, max_pt: glm.vec3) -> CollisionMesh:
    """Build an axis-aligned box, for blockers and walkable pads the level files lack."""
    xs, ys, zs = (min_pt.x, max_pt.x), (min_pt.y, max_pt.y), (min_pt.z, max_pt.z)
    corners = np.array([(x, y, z) for x in xs for y in ys for z in zs], dtype=np.float32)
    return CollisionMesh(name, AABB(glm.vec3(min_pt), glm.vec3(max_pt)), corners[_BOX_FACES])


def closest_points_on_triangles(p: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Closest point to `p` on each of N triangles; shape (N, 3)."""
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]

    def on_segment(s: np.ndarray, e: np.ndarray) -> np.ndarray:
        d = e - s
        t = np.einsum("ij,ij->i", p - s, d) / np.maximum(np.einsum("ij,ij->i", d, d), 1e-12)
        return s + np.clip(t, 0.0, 1.0)[:, None] * d

    candidates = np.stack([on_segment(a, b), on_segment(b, c), on_segment(c, a)])

    # The projection onto the plane wins wherever it falls inside the triangle.
    n = np.cross(b - a, c - a)
    nn = np.maximum(np.einsum("ij,ij->i", n, n), 1e-12)
    proj = p - (np.einsum("ij,ij->i", p - a, n) / nn)[:, None] * n
    inside = np.ones(len(tris), dtype=bool)
    for s, e in ((a, b), (b, c), (c, a)):
        inside &= np.einsum("ij,ij->i", np.cross(e - s, proj - s), n) >= 0.0

    best = np.argmin(((candidates - p) ** 2).sum(axis=2), axis=0)
    result = candidates[best, np.arange(len(tris))]
    result[inside] = proj[inside]
    return result


def surface_heights(tris: np.ndarray, x: float, z: float) -> np.ndarray:
    """Heights at which the vertical line through (x, z) crosses walkable triangles."""
    if len(tris) == 0:
        return np.empty(0)
    tris = tris.astype(np.float64)
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    n = np.cross(b - a, c - a)
    walkable = np.abs(n[:, 1]) > MIN_GROUND_NORMAL_Y * np.maximum(np.linalg.norm(n, axis=1), 1e-12)
    a, b, c, n = a[walkable], b[walkable], c[walkable], n[walkable]

    def edge(s: np.ndarray, e: np.ndarray) -> np.ndarray:
        return (e[:, 0] - s[:, 0]) * (z - s[:, 2]) - (e[:, 2] - s[:, 2]) * (x - s[:, 0])

    e0, e1, e2 = edge(a, b), edge(b, c), edge(c, a)
    eps = 1e-9
    hit = ((e0 >= -eps) & (e1 >= -eps) & (e2 >= -eps)) | ((e0 <= eps) & (e1 <= eps) & (e2 <= eps))
    a, n = a[hit], n[hit]
    return a[:, 1] - (n[:, 0] * (x - a[:, 0]) + n[:, 2] * (z - a[:, 2])) / n[:, 1]


def ray_triangles(origin: np.ndarray, direction: np.ndarray, tris: np.ndarray) -> float:
    """Smallest t in [0, 1] where origin + t * direction hits a triangle, or inf."""
    if len(tris) == 0:
        return math.inf
    tris = tris.astype(np.float64)
    e1, e2 = tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]
    h = np.cross(direction, e2)
    det = np.einsum("ij,ij->i", e1, h)
    ok = np.abs(det) > 1e-12
    inv = np.zeros_like(det)
    inv[ok] = 1.0 / det[ok]
    s = origin - tris[:, 0]
    u = np.einsum("ij,ij->i", s, h) * inv
    q = np.cross(s, e1)
    v = (q @ direction) * inv
    t = np.einsum("ij,ij->i", e2, q) * inv
    hit = ok & (u >= 0.0) & (v >= 0.0) & (u + v <= 1.0) & (t >= 0.0) & (t <= 1.0)
    return float(t[hit].min()) if hit.any() else math.inf


class CollisionWorld:
    """Collision queries over a scene's colliders, static ground and script-made pads."""

    def __init__(self, scene: LevelScene) -> None:
        self._colliders = scene.colliders  # live: scripts enable, disable, add and remove
        self.pads: dict[str, CollisionMesh] = {}  # movable or helper surfaces to stand on
        self.min_ground_y = -math.inf  # lower ground is not walkable (under water)

        meshes = [m.triangles for m in scene.ground.values()]
        self._ground = np.concatenate(meshes) if meshes else np.zeros((0, 3, 3), np.float32)
        self._grid = self._build_grid(self._ground)

    @staticmethod
    def _build_grid(tris: np.ndarray) -> dict[tuple[int, int], np.ndarray]:
        cells: dict[tuple[int, int], list[int]] = defaultdict(list)
        if len(tris):
            lo = np.floor(tris.min(axis=1)[:, [0, 2]] / _CELL).astype(int).tolist()
            hi = np.floor(tris.max(axis=1)[:, [0, 2]] / _CELL).astype(int).tolist()
            for i, ((x0, z0), (x1, z1)) in enumerate(zip(lo, hi, strict=True)):
                for cx in range(x0, x1 + 1):
                    for cz in range(z0, z1 + 1):
                        cells[cx, cz].append(i)
        return {key: np.array(ids) for key, ids in cells.items()}

    def ground_triangles(self, x0: float, z0: float, x1: float, z1: float) -> np.ndarray:
        """Static ground triangles in the grid cells touched by an XZ rectangle."""
        found = [
            ids
            for cx in range(math.floor(x0 / _CELL), math.floor(x1 / _CELL) + 1)
            for cz in range(math.floor(z0 / _CELL), math.floor(z1 / _CELL) + 1)
            if (ids := self._grid.get((cx, cz))) is not None
        ]
        if not found:
            return self._ground[:0]
        return self._ground[np.unique(np.concatenate(found))]

    def ground_height(self, x: float, z: float, max_y: float) -> float | None:
        """Highest walkable surface at (x, z) that is not above `max_y`."""
        chunks = [self.ground_triangles(x, z, x, z)]
        for mesh in (*self._colliders.values(), *self.pads.values()):
            lo, hi = mesh.aabb.min_pt, mesh.aabb.max_pt
            if (
                mesh.enabled
                and not mesh.is_darkness_blocker
                and lo.x <= x <= hi.x
                and lo.z <= z <= hi.z
                and lo.y <= max_y
            ):
                chunks.append(mesh.triangles)
        heights = surface_heights(np.concatenate(chunks), x, z)
        heights = heights[(heights <= max_y) & (heights >= self.min_ground_y)]
        return float(heights.max()) if len(heights) else None

    def walls_near(self, lo: glm.vec3, hi: glm.vec3) -> list[CollisionMesh]:
        return [
            c
            for c in self._colliders.values()
            if c.enabled
            and len(c.triangles)
            and c.aabb.min_pt.x <= hi.x
            and c.aabb.max_pt.x >= lo.x
            and c.aabb.min_pt.y <= hi.y
            and c.aabb.max_pt.y >= lo.y
            and c.aabb.min_pt.z <= hi.z
            and c.aabb.max_pt.z >= lo.z
        ]

    def segment_hit(self, start: glm.vec3, end: glm.vec3, ignore: tuple[str, ...] = ()) -> float:
        """Fraction (0..1) of a segment that is free; colliders starting with `ignore` are skipped."""
        lo, hi = glm.min(start, end), glm.max(start, end)
        chunks = [self.ground_triangles(lo.x, lo.z, hi.x, hi.z)]
        chunks += [c.triangles for c in self.walls_near(lo, hi) if not c.name.startswith(ignore)]
        origin = np.array(start.to_tuple(), dtype=np.float64)
        direction = np.array((end - start).to_tuple(), dtype=np.float64)
        return min(1.0, ray_triangles(origin, direction, np.concatenate(chunks)))


class PathMover:
    """Moves a point along a polyline at constant speed, ignoring collisions."""

    def __init__(self, points: list[glm.vec3], speed: float) -> None:
        self.position = glm.vec3(points[0])
        self._points = points[1:]
        self._speed = speed

    @property
    def done(self) -> bool:
        return not self._points

    def update(self, dt: float) -> None:
        budget = self._speed * dt
        while self._points and budget > 0.0:
            to_next = self._points[0] - self.position
            distance = glm.length(to_next)
            if distance > budget:
                self.position = self.position + to_next * (budget / distance)
                return
            self.position = glm.vec3(self._points.pop(0))
            budget -= distance


@dataclass
class CharacterBody:
    """Upright capsule; `position` is the point between the feet."""

    position: glm.vec3
    radius: float = 0.3
    height: float = 1.7
    vertical_speed: float = 0.0
    grounded: bool = False
    touched: set[str] = field(default_factory=set)  # colliders pushed against in the last move

    def move(self, world: CollisionWorld, velocity_xz: glm.vec2, dt: float) -> None:
        """Walk with sliding along walls, stepping up, and stopping at ledges."""
        self.touched.clear()
        delta = velocity_xz * dt
        # Short sub-steps keep the body from tunnelling through thin walls.
        steps = max(1, math.ceil(glm.length(delta) / (self.radius * 0.4)))
        for _ in range(steps):
            self._step(world, delta.x / steps, delta.y / steps)
        self._fall(world, dt)

    def _step(self, world: CollisionWorld, dx: float, dz: float) -> None:
        if dx == 0.0 and dz == 0.0:
            return
        # At a ledge, try to slide along either axis before giving up.
        for mx, mz in ((dx, dz), (dx, 0.0), (0.0, dz)):
            if mx == 0.0 and mz == 0.0:
                continue
            moved = self._push_out(world, self.position + glm.vec3(mx, 0.0, mz))
            if moved is None:
                continue
            if not self.grounded:
                self.position = moved
                return
            if self._stand_at(world, moved) or self._step_over(world, glm.vec2(mx, mz)):
                return

    def _stand_at(self, world: CollisionWorld, pos: glm.vec3) -> bool:
        ground = world.ground_height(pos.x, pos.z, self.position.y + STEP_HEIGHT)
        if ground is None or ground < self.position.y - MAX_DROP:
            return False
        self.position = glm.vec3(pos.x, ground, pos.z)
        return True

    def _step_over(self, world: CollisionWorld, direction: glm.vec2) -> bool:
        """Cross a strip of ground that is too steep to stand on but thinner than the body."""
        direction = glm.normalize(direction)
        for reach in _STEP_OVER:
            offset = direction * reach
            moved = self._push_out(world, self.position + glm.vec3(offset.x, 0.0, offset.y))
            if moved is not None and self._stand_at(world, moved):
                return True
        return False

    def _push_out(self, world: CollisionWorld, pos: glm.vec3) -> glm.vec3 | None:
        """Resolve wall overlaps horizontally; None when the spot is too tight to fit."""
        r = self.radius
        reach = glm.vec3(2.0 * r, 0.0, 2.0 * r)
        walls = world.walls_near(
            pos - reach + glm.vec3(0.0, STEP_HEIGHT, 0.0),
            pos + reach + glm.vec3(0.0, self.height, 0.0),
        )
        if not walls:
            return pos
        tris = np.concatenate([w.triangles for w in walls]).astype(np.float64)
        owners = np.repeat(np.arange(len(walls)), [len(w.triangles) for w in walls])
        # Spheres stacked above step height, so low obstacles are stepped onto instead.
        offsets = np.linspace(STEP_HEIGHT + r, self.height - r, 3)

        for _ in range(6):
            worst, push, owner = _CONTACT_SLOP, None, -1
            for offset in offsets:
                center = np.array((pos.x, pos.y + offset, pos.z))
                diff = center - closest_points_on_triangles(center, tris)
                flat = np.hypot(diff[:, 0], diff[:, 2])
                need = np.sqrt(np.maximum(r * r - diff[:, 1] ** 2, 0.0)) - flat
                need[flat < 1e-6] = 0.0
                i = int(np.argmax(need))
                if need[i] > worst:
                    worst, owner = float(need[i]), int(owners[i])
                    push = diff[i, [0, 2]] / flat[i] * need[i]
            if push is None:
                return pos
            self.touched.add(walls[owner].name)
            pos = pos + glm.vec3(float(push[0]), 0.0, float(push[1]))
        return None

    def _fall(self, world: CollisionWorld, dt: float) -> None:
        pos = self.position
        ground = world.ground_height(pos.x, pos.z, pos.y + STEP_HEIGHT)
        self.vertical_speed -= GRAVITY * dt
        y = pos.y + self.vertical_speed * dt
        snap = MAX_DROP if self.grounded else 0.0
        if ground is not None and y <= ground + snap:
            y = ground
            self.vertical_speed = 0.0
            self.grounded = True
        else:
            self.grounded = False
        self.position = glm.vec3(pos.x, y, pos.z)
