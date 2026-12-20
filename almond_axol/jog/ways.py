"""Finding a clear way for the arms, within a time budget.

:class:`~almond_axol.jog.planner.JogPlanner` asks two things here:

- :class:`MoveSpace`: which configurations a move may pass through. It keeps
  everything a finished plan is checked for (the scene's margin at every arm
  part, nothing taken under a surface, the body and the other arm), for many
  configurations at once, so a way it accepts is one the last check accepts.
- :func:`roadmap_way`: a way through that space when the straight line and
  the ways up and over don't go through. It spreads configurations over the
  space, joins each to its neighbours and walks the shortest chain to any of
  the goals, checking only the joins it would use. The spread is from a
  fixed seed: the same question gets the same answer.

Every search takes a :class:`Budget`. A planner that runs out of time says
so; it never holds a caller for minutes.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..kinematics.arm_batch import FarField
from ..kinematics.arm_ik import Obstacles, capsule_gaps

# Points along a join of two configurations are checked this far apart (rad
# of the joint that moves most).
EDGE_STEP_RAD = 0.03
# A join is looked at this coarsely first: most that don't go through fail
# there.
EDGE_LOOK_RAD = 0.15
# Going up over obstacles: the tip passes this high above the highest one
# within CORRIDOR_M of the line from it to its target, seen from above (each
# height), rising first where it is or this share of the way along, and
# crossing at that height through this many waypoints.
RISES_M = (0.08, 0.12, 0.2)
CORNER_RISES_M = (0.08, 0.2)
CORRIDOR_M = 0.15
RISE_SHARES = (0.0, 0.25)
CROSS_STEPS = 4
# How many of the goals, the likeliest first, get such corners.
CORNER_GOALS = 6
# How many of the goals, the likeliest first, a way is also looked for from
# (at the first height).
BACK_FROM_GOALS = 2
# A corner of such a way may be this far from where it was meant to be (m).
CORNER_OFF_M = 0.03
# The roadmap: how many configurations it adds to those corners (in turn),
# the share of them around the straight lines from the start to the goals
# (each joint that far off them, rad, as a normal spread: some close, some
# wide), how many neighbours each is joined to, how far (rad) the start and
# the goals are joined, and how many chains are walked.
ROADMAP_NODES = (400, 1200)
ROADMAP_NEAR = 0.8
ROADMAP_NEAR_RAD = (0.2, 0.4, 0.7)
ROADMAP_NEIGHBOURS = 12
ROADMAP_REACH_RAD = (2.6, 1.2)
ROADMAP_WALKS = 60
# What a metre the gripper travels costs a way, as joint travel (rad): of two
# ways about as long for the joints, the one that keeps the gripper close in
# is taken, not the one that swings it out to the side.
TIP_COST = 3.0
# A way along which the gripper travels this much further (m) than straight
# to its end swings wide: a closer one is looked for while there is time.
SWING_M = 0.75
# The gripper turns at most this far (rad) from the way it points at the
# start or at the goal, on a way through the roadmap.
ROADMAP_TURN_RAD = math.radians(75.0)
# An arm part is under a surface when scene points lie over its axis, within
# this of it seen from above (so a wall beside the part doesn't count) and
# up to its radius plus UNDER_Z_M higher. The cameras see a table's top, not
# its edge or the frame below it, so a move may not take a part under a
# surface it didn't start under, except near its target.
UNDER_XY_M = 0.03
UNDER_Z_M = 0.15


# A few scene cells floating free of everything else where an arm hangs at
# rest are that arm's own trace, left as it moved away: a real thing there
# would rest on something or hang from something the scene shows too. At most
# STRAY_CELLS of them joined (within STRAY_LINK_M of each other), with nothing
# else within STRAY_ALONE_M.
STRAY_CELLS = 6
STRAY_LINK_M = 0.036
STRAY_ALONE_M = 0.06


class Budget:
    """How long a search may take (s), by the wall clock."""

    def __init__(
        self,
        seconds: float = math.inf,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._clock = clock
        self._start = clock()
        self.end = self._start + float(seconds)

    @property
    def left(self) -> float:
        return max(0.0, self.end - self._clock())

    @property
    def over(self) -> bool:
        return self._clock() >= self.end

    @property
    def spent(self) -> float:
        return self._clock() - self._start

    def part(self, seconds: float) -> Budget:
        """A budget of at most ``seconds`` that ends no later than this one."""
        return Budget(min(float(seconds), self.left), clock=self._clock)


NO_LIMIT = Budget()


@dataclass(frozen=True)
class Fault:
    """Where a move would come too close to something, or go under it."""

    kind: str
    """``"close"`` or ``"under"``."""
    arm: str
    part: str
    """The arm part: ``"gripper"``, ``"forearm"`` or ``"upper arm"``."""
    point: tuple[float, float, float]
    """The scene point in the way (m, torso frame)."""
    gap: float
    """How close the part comes to it (m; negative: into it)."""
    step: int = 0
    """Which of the configurations checked it was."""

    def where(self) -> str:
        """The point, for an operator: ``(40, -12, 38) cm``."""
        x, y, z = (round(v * 100.0) for v in self.point)
        return f"({x}, {y}, {z}) cm"


def part_name(joint: int) -> str:
    """What an operator calls the arm part that rides on ``joint`` (0-6)."""
    return "gripper" if joint >= 5 else "forearm" if joint >= 3 else "upper arm"


def under_surface(
    flat: Any,
    points: np.ndarray,
    cap_a: np.ndarray,
    cap_b: np.ndarray,
    radius: np.ndarray,
    which: np.ndarray | None = None,
) -> np.ndarray:
    """Which capsules have scene points over them (see :data:`UNDER_XY_M`),
    ``(n, c)`` for the capsules' ends ``(n, c, 3)``. ``flat`` is a k-d tree
    of ``points`` seen from above; only the capsules in ``which`` are looked
    at."""
    n, caps = cap_a.shape[:2]
    out = np.zeros((n, caps), dtype=bool)
    row, cap = np.nonzero(np.ones((n, caps), bool) if which is None else which)
    if not len(row) or not len(points):
        return out
    share = np.array([0.0, 0.5, 1.0])
    a, b = cap_a[row, cap], cap_b[row, cap]
    samples = (a[:, None] + (b - a)[:, None] * share[None, :, None]).reshape(-1, 3)
    hits = flat.query_ball_point(samples[:, :2], UNDER_XY_M)
    counts = np.fromiter((len(h) for h in hits), dtype=np.intp, count=len(hits))
    if not counts.sum():
        return out
    idx = np.fromiter((i for h in hits for i in h), np.intp, count=int(counts.sum()))
    at = np.repeat(np.arange(len(samples)), counts)
    dz = points[idx, 2] - samples[at, 2]
    which_cap = at // len(share)
    over = (dz > 0.0) & (dz <= radius[cap[which_cap]] + UNDER_Z_M)
    found = np.unique(which_cap[over])
    out[row[found], cap[found]] = True
    return out


class _Columns:
    """Where scene points lie over a spot, in a grid: a quick
    :func:`under_surface` for a search. It errs on the side of saying so
    (by up to the cell size); the finished plan is checked exactly."""

    CELL_M = 0.01

    def __init__(self, points: np.ndarray) -> None:
        cell = self.CELL_M
        reach = UNDER_XY_M + cell * math.sqrt(0.5)
        pad = math.ceil(reach / cell)
        self._low = points.min(axis=0) - (pad + 1) * cell
        size = np.ceil((points.max(axis=0) - self._low) / cell).astype(int) + pad + 2
        at = np.floor((points - self._low) / cell).astype(np.intp)
        held = np.zeros(size, dtype=np.int32)
        for dx in range(-pad, pad + 1):
            for dy in range(-pad, pad + 1):
                if math.hypot(dx, dy) * cell <= reach:
                    held[at[:, 0] + dx, at[:, 1] + dy, at[:, 2]] = 1
        # How many of a column's cells hold a point, up to each height.
        self._count = np.cumsum(held, axis=2, dtype=np.int32)

    def over(self, p: np.ndarray, height: np.ndarray) -> np.ndarray:
        """Whether a point lies up to ``height`` above each of ``p``."""
        size = self._count.shape
        at = np.floor((p - self._low) / self.CELL_M).astype(np.intp)
        top = np.floor((p[:, 2] + height - self._low[2]) / self.CELL_M).astype(np.intp)
        inside = (
            (at[:, 0] >= 0)
            & (at[:, 0] < size[0])
            & (at[:, 1] >= 0)
            & (at[:, 1] < size[1])
            & (top >= 0)
        )
        x = np.clip(at[:, 0], 0, size[0] - 1)
        y = np.clip(at[:, 1], 0, size[1] - 1)
        below = np.where(
            at[:, 2] > 0,
            self._count[x, y, np.clip(at[:, 2] - 1, 0, size[2] - 1)],
            0,
        )
        return inside & (self._count[x, y, np.clip(top, 0, size[2] - 1)] > below)


class MoveSpace:
    """What a move of ``arms`` from ``start`` may pass through.

    Args:
        kinematics: The arm kinematics, its lift and fingers placed.
        start:      ``(14,)`` where the move starts.
        arms:       The arms that move. The other holds still at ``start``.
        scene:      The obstacles every part keeps clear of, prepared for
                    the move (``ArmKinematics.scene_obstacles``), or None.
        near_end:   For a move to a target: ``(target, zone, obstacles)``
                    per arm. The parts within ``zone`` of ``target`` keep
                    clear of ``obstacles`` (the scene less what is around
                    the target) instead, the others of all of ``scene``.
        under:      Whether going under a surface counts (see
                    :data:`UNDER_XY_M`).
    """

    def __init__(
        self,
        kinematics: Any,
        start: np.ndarray,
        arms: Sequence[str],
        scene: Obstacles | None,
        *,
        near_end: dict[str, tuple[np.ndarray, float, Obstacles | None]] | None = None,
        under: bool = False,
    ) -> None:
        self.kin = kinematics
        self.start = np.asarray(start, dtype=np.float64).copy()
        self.arms = list(arms)
        self.scene = scene if scene is not None and len(scene) else None
        self.near_end = near_end or {}
        self.under = bool(under) and self.scene is not None
        kin = kinematics
        self.batch = kin.batch
        self._field: FarField | None = None
        self._pairs = np.zeros(kin.num_pairs, dtype=bool)
        for arm in self.arms:
            self._pairs[kin._moving[arm].pairs] = True
        self._pair_floors = np.minimum(kin.floors, kin._distances(self.start))
        self._columns = None
        if self.under:
            assert self.scene is not None
            self._columns = _Columns(self.scene.points)
        # Each arm part's floor: the margin, or its gap at the start when
        # that is closer; and which parts start under something.
        self._floors: dict[str, np.ndarray] = {}
        self._under0: dict[str, np.ndarray] = {}
        for arm in self.arms:
            if self.scene is None:
                continue
            frames = self.batch.frames(self.start[None, kin.indices(arm)], arm)
            gaps, _zone = self._gaps(arm, frames)
            gaps = np.minimum(gaps, self.batch.obstacle_gaps(arm, frames, self.scene))
            self._floors[arm] = np.minimum(self.scene.margin, gaps[0])
            if self.under:
                self._under0[arm] = self._is_under(arm, frames)[0]

    def hurry(self) -> None:
        """Get ready to be asked about thousands of configurations."""
        if self.scene is None or self._field is not None:
            return
        shoulders = np.array([self.kin._reach[arm][0] for arm in self.arms])
        reach = max(self.kin._reach[arm][1] for arm in self.arms)
        # What is around a target is left out near it only, so a field of
        # the whole scene is never further than the truth.
        self._field = FarField(
            self.scene.points,
            np.maximum(
                shoulders.min(axis=0) - reach, self.scene.points.min(axis=0) - 0.3
            ),
            np.minimum(
                shoulders.max(axis=0) + reach, self.scene.points.max(axis=0) + 0.3
            ),
        )

    def _gaps(self, arm: str, frames: Any) -> tuple[np.ndarray, np.ndarray]:
        """Each part's gap to what it must keep clear of, and which parts
        are in the target's zone, ``(n, c)`` each."""
        assert self.scene is not None
        enough = self.scene.margin
        gaps = self.batch.obstacle_gaps(
            arm, frames, self.scene, enough=enough, field=self._field
        )
        zone = np.zeros(gaps.shape, dtype=bool)
        near = self.near_end.get(arm)
        if near is not None:
            target, reach, rest = near
            zone = segment_distances(target, frames.cap_a, frames.cap_b) <= reach
            rows = np.flatnonzero(zone.any(axis=1))
            if len(rows):
                around = np.full((len(rows), gaps.shape[1]), math.inf)
                if rest is not None and len(rest):
                    around = self.batch.obstacle_gaps(
                        arm, frames[rows], rest, enough=enough, field=self._field
                    )
                gaps[rows] = np.where(zone[rows], around, gaps[rows])
        return gaps, zone

    def _is_under(
        self, arm: str, frames: Any, which: np.ndarray | None = None
    ) -> np.ndarray:
        assert self._columns is not None
        n, caps = frames.cap_a.shape[:2]
        row, cap = np.nonzero(np.ones((n, caps), bool) if which is None else which)
        out = np.zeros((n, caps), dtype=bool)
        if len(row):
            a, b = frames.cap_a[row, cap], frames.cap_b[row, cap]
            height = self.kin._cap_radius[arm][cap] + UNDER_Z_M
            for share in (0.0, 0.5, 1.0):
                out[row, cap] |= self._columns.over(a + (b - a) * share, height)
        return out

    def clear(self, q: np.ndarray, *, slack: float = 5e-4) -> np.ndarray:
        """Whether the move may pass through each configuration in ``q``
        (``(n, 14)``): each part as far from things as the margin, or as
        where the move starts when that is closer."""
        q = np.asarray(q, dtype=np.float64).reshape(-1, 14)
        return self._clear(q, None, slack)

    def _clear(
        self, q: np.ndarray, first: np.ndarray | None, slack: float
    ) -> np.ndarray:
        """:meth:`clear`. With ``first`` (for each row, the row its join
        starts at), a part that has got clear of something stays clear of
        it: its floor is its gap where the join starts, up to the margin."""
        ok = np.ones(len(q), dtype=bool)
        if not len(q):
            return ok
        kin = self.kin
        if self.scene is not None:
            for arm in self.arms:
                frames = self.batch.frames(q[:, kin.indices(arm)], arm)
                gaps, zone = self._gaps(arm, frames)
                floors = self._floors[arm]
                if first is not None:
                    floors = np.minimum(
                        self.scene.margin, np.maximum(gaps[first], floors)
                    )
                good = np.all(gaps >= floors - slack, axis=1) & ok
                if self.under and good.any():
                    look = ~zone & ~self._under0[arm][None, :] & good[:, None]
                    good &= ~(self._is_under(arm, frames, look) & look).any(axis=1)
                ok &= good
        rows = np.flatnonzero(ok)
        if len(rows) and self._pairs.any():
            ok[rows] = self.batch.clear(q[rows], self._pair_floors, None, self._pairs)
        return ok

    def joins(self, ends: Sequence[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
        """Whether each straight join from ``a`` to ``b`` goes through. All
        are looked at coarsely together first."""
        good = np.ones(len(ends), dtype=bool)
        for step in (EDGE_LOOK_RAD, EDGE_STEP_RAD):
            which = np.flatnonzero(good)
            if not len(which):
                break
            parts = [
                np.vstack([ends[k][0], between(ends[k][0], ends[k][1], step)])
                for k in which
            ]
            sizes = np.array([len(p) for p in parts])
            starts = np.cumsum(sizes) - sizes
            ok = self._clear(np.concatenate(parts), np.repeat(starts, sizes), 5e-4)
            # Where a join starts was checked as the end of the one before.
            ok[starts] = True
            good[which] = np.logical_and.reduceat(ok, starts)
        return good

    def goes_through(self, points: Sequence[np.ndarray]) -> bool:
        """Whether a way through ``points`` (the first is the start) does."""
        return bool(self.joins(list(zip(points, points[1:]))).all())

    def fault(self, q: np.ndarray, *, slack: float = 5e-4) -> Fault | None:
        """What is in the way at the first of ``q`` (``(n, 14)``) the move
        may not pass through because of the scene, or None."""
        if self.scene is None:
            return None
        q = np.asarray(q, dtype=np.float64).reshape(-1, 14)
        first: Fault | None = None
        for arm in self.arms:
            frames = self.batch.frames(q[:, self.kin.indices(arm)], arm)
            gaps, zone = self._gaps(arm, frames)
            bad = gaps < self._floors[arm] - slack
            kind = "close"
            rows = np.flatnonzero(bad.any(axis=1))
            at = int(rows[0]) if len(rows) else len(q)
            if self.under:
                look = ~zone & ~self._under0[arm][None, :]
                below = self._is_under(arm, frames, look) & look
                rows = np.flatnonzero(below.any(axis=1))
                if len(rows) and int(rows[0]) < at:
                    at, bad, kind = int(rows[0]), below, "under"
            if at == len(q) or (first is not None and first.step <= at):
                continue
            caps = np.flatnonzero(bad[at])
            cap = int(caps[np.argmin(gaps[at][caps])])
            first = self._describe(arm, frames, at, cap, kind)
        return first

    def _describe(self, arm: str, frames: Any, at: int, cap: int, kind: str) -> Fault:
        assert self.scene is not None
        a, b = frames.cap_a[at, cap], frames.cap_b[at, cap]
        radius = self.kin._cap_radius[arm][cap : cap + 1]
        points = self.scene.points
        if kind == "under":
            mid = (a + b) / 2.0
            over = points[points[:, 2] > mid[2]]
            near = over if len(over) else points
            off = np.linalg.norm(near[:, :2] - mid[:2], axis=1)
            point = near[int(np.argmin(off))]
            gap = float(capsule_gaps(point[None], a[None], b[None], radius)[0])
        else:
            all_gaps = capsule_gaps(points, a[None], b[None], radius)
            k = int(np.argmin(all_gaps))
            point, gap = points[k], float(all_gaps[k])
        return Fault(
            kind=kind,
            arm=arm,
            part=part_name(int(self.kin._arms[arm].cap_joint[cap])),
            point=tuple(float(v) for v in point),  # type: ignore[arg-type]
            gap=gap - self.scene.radius,
            step=at,
        )


def strays(scene: Obstacles, near: np.ndarray) -> np.ndarray:
    """Which of the points ``near`` (a mask) float free of everything else
    in ``scene`` (a mask, see :data:`STRAY_CELLS`)."""
    out = np.zeros(len(scene), dtype=bool)
    seen = np.zeros(len(scene), dtype=bool)
    for first in np.flatnonzero(near):
        if seen[first]:
            continue
        group, edge = {int(first)}, [int(first)]
        while edge and len(group) <= STRAY_CELLS:
            found = scene.tree.query_ball_point(scene.points[edge.pop()], STRAY_LINK_M)
            edge += [i for i in found if i not in group]
            group.update(found)
        members = list(group)
        seen[members] = True
        if len(group) > STRAY_CELLS:
            continue
        around = scene.tree.query_ball_point(scene.points[members], STRAY_ALONE_M)
        out[members] = all(set(found) <= group for found in around)
    return out


def segment_distances(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The distance from point ``p`` to each segment ``a``-``b`` (``(..., 3)``)."""
    ab = b - a
    t = ((p - a) * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-12)
    return np.linalg.norm(a + np.clip(t, 0.0, 1.0)[..., None] * ab - p, axis=-1)


def between(a: np.ndarray, b: np.ndarray, step: float) -> np.ndarray:
    """Configurations along the line from ``a`` (left out) to ``b``, at most
    ``step`` apart (rad of the joint that moves most)."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    count = max(1, math.ceil(float(np.max(np.abs(b - a))) / step))
    share = np.arange(1, count + 1)[:, None] / count
    return a + (b - a) * share


def travel(points: Sequence[np.ndarray]) -> float:
    """How far the joint that moves most turns along ``points`` (rad)."""
    return float(
        sum(np.max(np.abs(np.asarray(b) - a)) for a, b in zip(points, points[1:]))
    )


def corners(
    space: MoveSpace,
    goals: Sequence[np.ndarray],
    *,
    heights: Sequence[float] = CORNER_RISES_M,
) -> np.ndarray:
    """Configurations on the ways up and over to ``goals`` (one arm), clear
    ones, ``(n, 14)``: above each end, the gripper turned as at the other
    end already, and across from there at that height, from the start and
    back from the goals. ``heights`` are how far above the highest obstacle
    on the way the tip passes (m)."""
    (arm,) = space.arms
    own = np.asarray(space.kin.indices(arm))
    start = space.start
    ends = np.asarray([np.asarray(g, np.float64)[own] for g in goals])
    tips = space.batch.frames(np.vstack([start[own], ends]), arm, capsules=False)
    here = (start[own], tips.tip_p[0], tips.tip_r[0])
    there = list(zip(ends, tips.tip_p[1:], tips.tip_r[1:], strict=True))
    # Each way up, once: goals that differ only in posture share it.
    above: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    rise: dict[tuple, tuple[np.ndarray, ...]] = {}

    def add(a: tuple, b: tuple, height: float, name: Any) -> None:
        for share in RISE_SHARES:
            xy = a[1][:2] + share * (b[1][:2] - a[1][:2])
            turn = np.round(b[2][:, 0::2], 2).ravel()
            rise.setdefault(
                (name, share, round(height, 3), *turn),
                (a[0], np.array([*xy, height]), np.array([*b[1][:2], height]), b[2]),
            )

    for k, end in enumerate(there):
        top = -math.inf
        if space.scene is not None:
            top = corridor_top(space.scene.points, here[1], end[1])
        for extra in heights:
            height = max(here[1][2], end[1][2], top + extra)
            above.append((end[0], np.array([*end[1][:2], height]), end[2]))
            add(here, end, height, "out")
            if k < BACK_FROM_GOALS and extra == heights[0]:
                add(end, here, height, k)
    found = []

    def solve(q: np.ndarray, at: np.ndarray, turn: np.ndarray) -> np.ndarray:
        ik = space.batch.solve(q, arm, at, turn)
        # A corner a little off where it was meant to be is as good a one.
        found.append(ik.q[ik.position_error <= CORNER_OFF_M])
        return ik.q

    solve(*(np.asarray(part) for part in zip(*above, strict=True)))
    q, low, far, turn = (np.asarray(part) for part in zip(*rise.values(), strict=True))
    q = solve(q, low, turn)
    # Across at that height, each solved from the one before so the arm
    # keeps its shape.
    for k in range(1, CROSS_STEPS + 1):
        q = solve(q, low + (far - low) * (k / (CROSS_STEPS + 1)), turn)
    corner = np.concatenate(found)
    full = np.tile(start, (len(corner), 1))
    full[:, own] = corner
    return full[space.clear(full)]


def swing(space: MoveSpace, points: Sequence[np.ndarray], arm: str) -> float:
    """How much further (m) ``arm``'s gripper travels along the way through
    ``points`` than straight from its start to its end."""
    own = space.kin.indices(arm)
    q = [np.asarray(points[0], np.float64)[None]]
    q += [between(a, b, EDGE_LOOK_RAD) for a, b in zip(points, points[1:])]
    tips = space.batch.frames(np.concatenate(q)[:, own], arm, capsules=False).tip_p
    went = float(np.linalg.norm(np.diff(tips, axis=0), axis=1).sum())
    return went - float(np.linalg.norm(tips[-1] - tips[0]))


def roadmap_way(
    space: MoveSpace,
    goals: Sequence[np.ndarray],
    *,
    budget: Budget = NO_LIMIT,
    costs: Sequence[float] | None = None,
) -> tuple[list[np.ndarray], int] | None:
    """The shortest way found from the start of ``space`` (one arm) to any
    of ``goals`` (``(14,)`` each, clear), and which goal, or None. ``costs``
    adds to a goal's distance (rad). See the module docs."""
    if not len(goals) or budget.over:
        return None
    (arm,) = space.arms
    own = np.asarray(space.kin.indices(arm))
    ends = np.vstack(
        [space.start[own], *(np.asarray(g, np.float64)[own] for g in goals)]
    )
    space.hurry()
    over = corners(space, goals[:CORNER_GOALS])[:, own]
    best: tuple[list[np.ndarray], int] | None = None
    least = math.inf
    for count in (0, *ROADMAP_NODES):
        if budget.over:
            break
        nodes = np.vstack([ends, over, _spread(space, ends, count)])
        found = _walk(space, nodes, len(ends), costs, budget)
        if found is None:
            continue
        wide = swing(space, found[0], arm)
        if wide < least:
            best, least = found, wide
        if least <= SWING_M:
            break
    return best


def _spread(space: MoveSpace, ends: np.ndarray, count: int) -> np.ndarray:
    """Up to ``count`` clear configurations of the arm, most of them around
    the straight lines from its start (the first of ``ends``) to its goals."""
    if not count:
        return np.zeros((0, 7))
    (arm,) = space.arms
    kin = space.kin
    own = np.asarray(kin.indices(arm))
    lower, upper = np.asarray(kin.lower)[own], np.asarray(kin.upper)[own]
    rng = np.random.default_rng(11)
    near = int(count * ROADMAP_NEAR)
    share = rng.random((near, 1))
    toward = ends[1 + rng.integers(0, len(ends) - 1, near)]
    wide = np.asarray(ROADMAP_NEAR_RAD)[rng.integers(0, len(ROADMAP_NEAR_RAD), near)]
    about = ends[0] + (toward - ends[0]) * share
    about += rng.normal(size=(near, 7)) * wide[:, None]
    out = np.vstack(
        [
            np.clip(about, lower, upper),
            lower + rng.random((count - near, 7)) * (upper - lower),
        ]
    )
    # The gripper stays turned about as it is at one end or the other.
    points = space.batch.frames(ends, arm, capsules=False).tip_r[:, :, 2]
    turned = space.batch.frames(out, arm, capsules=False).tip_r[:, :, 2]
    out = out[(turned @ points.T).max(axis=1) >= math.cos(ROADMAP_TURN_RAD)]
    full = np.tile(space.start, (len(out), 1))
    full[:, own] = out
    return out[space.clear(full)]


def _walk(
    space: MoveSpace,
    nodes: np.ndarray,
    n_ends: int,
    costs: Sequence[float] | None,
    budget: Budget,
) -> tuple[list[np.ndarray], int] | None:
    """The shortest chain over ``nodes`` (``(n, 7)``: the start, the goals,
    the rest) from the start to a goal whose every join goes through."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    from scipy.spatial import cKDTree

    (arm,) = space.arms
    own = np.asarray(space.kin.indices(arm))
    _, idx = cKDTree(nodes).query(
        nodes, k=min(ROADMAP_NEIGHBOURS + 1, len(nodes)), p=math.inf
    )
    idx = np.asarray(idx).reshape(len(nodes), -1)
    a = np.repeat(np.arange(len(nodes)), idx.shape[1])
    b = idx.ravel()
    # The start and the goals are tried to more than their neighbours (but
    # not to each other: that is the straight way, tried already).
    for k in range(n_ends):
        far = np.abs(nodes - nodes[k]).max(axis=1)
        far[:n_ends] = math.inf
        mine = np.flatnonzero(far <= ROADMAP_REACH_RAD[k > 0])
        a, b = np.r_[a, np.full(len(mine), k)], np.r_[b, mine]
    key = np.unique(np.minimum(a, b) * len(nodes) + np.maximum(a, b))
    a, b = key // len(nodes), key % len(nodes)
    a, b = a[a != b], b[a != b]
    full = np.tile(space.start, (len(nodes), 1))
    full[:, own] = nodes
    # One look at the middle of every join drops most that don't go through.
    usable = space.clear((full[a] + full[b]) / 2.0)
    a, b = a[usable], b[usable]
    usable = np.ones(len(a), dtype=bool)
    tips = space.batch.frames(nodes, arm, capsules=False).tip_p
    cost = np.abs(nodes[a] - nodes[b]).max(axis=1) + 1e-6
    cost += TIP_COST * np.linalg.norm(tips[a] - tips[b], axis=1)
    proven = np.zeros(len(a), dtype=bool)
    join = {(int(i), int(j)): k for k, (i, j) in enumerate(zip(a, b))}
    extra = np.zeros(n_ends - 1) if costs is None else np.asarray(costs, np.float64)
    for _ in range(ROADMAP_WALKS):
        if budget.over:
            return None
        graph = coo_matrix(
            (cost[usable], (a[usable], b[usable])), shape=(len(nodes), len(nodes))
        )
        dist, before = dijkstra(
            graph, directed=False, indices=0, return_predecessors=True
        )
        total = dist[1:n_ends] + extra
        goal = int(np.argmin(total))
        if not math.isfinite(total[goal]):
            return None
        chain = [goal + 1]
        while chain[-1] != 0:
            chain.append(int(before[chain[-1]]))
        chain.reverse()
        links = [join[(min(i, j), max(i, j))] for i, j in zip(chain, chain[1:])]
        todo = [k for k, link in enumerate(links) if not proven[link]]
        good = space.joins([(full[chain[k]], full[chain[k + 1]]) for k in todo])
        for k, ok in zip(todo, good, strict=True):
            proven[links[k]] = usable[links[k]] = ok
        if good.all():
            return shorten(space, [full[k] for k in chain], budget=budget), goal
    return None


def corridor_top(points: np.ndarray, start: np.ndarray, end: np.ndarray) -> float:
    """The highest of ``points`` within :data:`CORRIDOR_M` (across) of the
    line from ``start`` to ``end`` seen from above (-inf for none)."""
    a = np.asarray(start, dtype=np.float64)[:2]
    ab = np.asarray(end, dtype=np.float64)[:2] - a
    rel = points[:, :2] - a
    t = np.clip((rel * ab).sum(1) / max(float((ab * ab).sum()), 1e-12), 0.0, 1.0)
    off = rel - t[:, None] * ab
    near = (off * off).sum(1) <= CORRIDOR_M**2
    return float(points[near, 2].max()) if near.any() else -math.inf


def shorten(
    space: MoveSpace, points: list[np.ndarray], *, budget: Budget = NO_LIMIT
) -> list[np.ndarray]:
    """``points`` (a way that goes through) with its needless corners cut:
    the shortest chain of joins between them and the middles between them."""
    for _ in range(2):
        if len(points) <= 2 or budget.over:
            return points
        fine = [points[0]]
        for a, b in zip(points, points[1:]):
            if float(np.max(np.abs(b - a))) > 0.3:
                fine.append((a + b) / 2.0)
            fine.append(b)
        n = len(fine)
        (arm,) = space.arms
        own = space.kin.indices(arm)
        tips = space.batch.frames(np.asarray(fine)[:, own], arm, capsules=False).tip_p
        pairs = [(i, j) for i in range(n) for j in range(i + 2, n)]
        good = space.joins([(fine[i], fine[j]) for i, j in pairs])
        through = {p for p, ok in zip(pairs, good, strict=True) if ok}
        through |= {(i, i + 1) for i in range(n - 1)}
        best = [0.0] + [math.inf] * (n - 1)
        came = [0] * n
        for j in range(1, n):
            for i in range(j):
                if (i, j) not in through:
                    continue
                cost = best[i] + float(np.max(np.abs(fine[j] - fine[i]))) + 1e-3
                cost += TIP_COST * float(np.linalg.norm(tips[j] - tips[i]))
                if cost < best[j]:
                    best[j], came[j] = cost, i
        chain = [n - 1]
        while chain[-1] != 0:
            chain.append(came[chain[-1]])
        shorter = [fine[k] for k in reversed(chain)]
        if travel(shorter) >= travel(points) - 1e-3:
            return shorter if len(shorter) < len(points) else points
        points = shorter
    return points
