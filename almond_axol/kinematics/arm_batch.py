"""Many arm configurations at once: kinematics, clearances and IK.

:class:`~almond_axol.kinematics.arm_ik.ArmKinematics` answers for one
configuration at a time, which suits a control tick. A planner asks the same
question of hundreds (every point along a path, every lift height and base
move that might bring a target in reach), and one at a time the Python
between the NumPy calls costs far more than the sums. :class:`ArmBatch` asks
them in one go. Its answers are the same numbers:

- :meth:`ArmBatch.frames`, :meth:`ArmBatch.obstacle_gaps` and
  :meth:`ArmBatch.pair_distances` are ``ArmKinematics.frames``,
  ``_obstacle_min`` and ``_distances`` with a first axis for the
  configuration (``tests/test_arm_batch.py`` holds them to that).
- :meth:`ArmBatch.solve` is a screening IK: damped least squares inside the
  joint limits, with no clearances, from many starts. What it finds is
  solved again by ``ArmKinematics.solve``, which keeps the clearances. It
  answers "can the arm get there at all, and which way round" quickly.
- :meth:`ArmBatch.seeds` gives it starts: configurations, from a fixed
  table, whose tip is already near the target. From one start IK finds the
  solution on that start's side of the wrist limits or none at all.

The lift height and the finger openings are those of the kinematics it was
made from, as they are at each call.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from .arm_ik import ArmKinematics, Obstacles

# The table of starts for IK (ArmBatch.seeds): how many configurations each
# arm's holds.
_SEED_TABLE = 6000
# A radian of orientation weighs like this many metres, as in the solver.
_ROTATION_WEIGHT_M = 0.3
_EYE7 = np.eye(7)
# Capsules are looked at in pieces this long (m) before point by point.
_PIECE_M = 0.10


class FarField:
    """How far from every obstacle each spot is at least, in a grid: one
    look up instead of a tree query, for a search that asks of thousands of
    configurations. It takes about 100 ms to make."""

    CELL_M = 0.02

    def __init__(self, points: np.ndarray, low: np.ndarray, high: np.ndarray) -> None:
        from scipy.ndimage import distance_transform_edt

        cell = self.CELL_M
        self._low = np.asarray(low, dtype=np.float64)
        size = np.ceil((np.asarray(high) - self._low) / cell).astype(int)
        at = np.floor((points - self._low) / cell).astype(np.intp)
        at = at[np.all((at >= 0) & (at < size), axis=1)]
        free = np.ones(size, dtype=bool)
        free[tuple(at.T)] = False
        # Measured between cell centres. The obstacle and the spot may each
        # be half a cell's diagonal off theirs, and an obstacle outside the
        # grid is no closer than its edge.
        far = (
            distance_transform_edt(free) * cell if len(at) else np.full(size, math.inf)
        )
        far = far - math.sqrt(3.0) * cell
        for axis in range(3):
            n = size[axis]
            edge = np.minimum(np.arange(n), np.arange(n)[::-1]) * cell
            shape = [1, 1, 1]
            shape[axis] = n
            far = np.minimum(far, edge.reshape(shape))
        self._far = far.astype(np.float32)

    def __call__(self, p: np.ndarray) -> np.ndarray:
        """The least distance from each of ``p`` (``(..., 3)``) to an
        obstacle (0 or less: not known)."""
        size = self._far.shape
        at = np.floor((p - self._low) / self.CELL_M).astype(np.intp)
        inside = np.all((at >= 0) & (at < size), axis=-1)
        at = np.where(inside[..., None], at, 0)
        return np.where(inside, self._far[at[..., 0], at[..., 1], at[..., 2]], 0.0)


@dataclass
class BatchFrames:
    """One arm's forward kinematics at ``n`` configurations (torso frame)."""

    origins: np.ndarray  # (n, 7, 3)
    axes: np.ndarray  # (n, 7, 3)
    tip_p: np.ndarray  # (n, 3)
    tip_r: np.ndarray  # (n, 3, 3)
    cap_a: np.ndarray  # (n, c, 3)
    cap_b: np.ndarray  # (n, c, 3)

    def __getitem__(self, rows: Any) -> BatchFrames:
        return BatchFrames(
            self.origins[rows],
            self.axes[rows],
            self.tip_p[rows],
            self.tip_r[rows],
            self.cap_a[rows],
            self.cap_b[rows],
        )


@dataclass
class BatchIk:
    """What :meth:`ArmBatch.solve` found, a row per start."""

    q: np.ndarray  # (n, 7)
    position_error: np.ndarray  # (n,) m
    orientation_error: np.ndarray  # (n,) rad


def _rotation_vectors(r: np.ndarray) -> np.ndarray:
    """The axis-angle vectors of rotation matrices ``(n, 3, 3)``."""
    cos = np.clip((np.trace(r, axis1=1, axis2=2) - 1.0) * 0.5, -1.0, 1.0)
    angle = np.arccos(cos)
    v = np.stack(
        [r[:, 2, 1] - r[:, 1, 2], r[:, 0, 2] - r[:, 2, 0], r[:, 1, 0] - r[:, 0, 1]], 1
    )
    sin = np.linalg.norm(v, axis=1) * 0.5
    scale = np.where(sin > 1e-6, angle / np.maximum(2.0 * sin, 1e-12), 0.5)
    out = v * scale[:, None]
    # Half a turn: the axis is in the matrix's diagonal, not its skew part.
    flat = (sin <= 1e-6) & (cos < 0.0)
    for k in np.flatnonzero(flat):
        m = (r[k] + np.eye(3)) * 0.5
        i = int(np.argmax(np.diag(m)))
        out[k] = m[:, i] / math.sqrt(max(m[i, i], 1e-12)) * angle[k]
    return out


class ArmBatch:
    """Batched questions about one :class:`ArmKinematics` (see the module
    docs). Holds no state of its own but the table of IK starts."""

    def __init__(self, kinematics: ArmKinematics) -> None:
        self._kin = kinematics
        self._table: dict[str, tuple[np.ndarray, Any]] = {}
        self._cuts: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def limits(self, side: Any) -> tuple[np.ndarray, np.ndarray]:
        """``side``'s lowest and highest joint positions (rad, ``(7,)``)."""
        arm = self._kin._arms[side]
        return np.asarray(arm.lower, np.float64), np.asarray(arm.upper, np.float64)

    # -- kinematics ----------------------------------------------------------

    def frames(
        self,
        q: np.ndarray,
        side: Any,
        *,
        capsules: bool = True,
        open_fingers: bool = False,
    ) -> BatchFrames:
        """Forward kinematics of ``side``'s seven joints, ``(n, 7)``.
        Without ``capsules`` their ends are left empty. ``open_fingers``:
        with the gripper wide open, whatever it is now."""
        kin = self._kin
        arm = kin._arms[side]
        q = np.asarray(q, dtype=np.float64).reshape(-1, 7)
        n = len(q)
        c = np.cos(q)[:, :, None, None]
        s = np.sin(q)[:, :, None, None]
        spins = c * np.eye(3) + s * arm.skew + (1.0 - c) * arm.outer
        local = arm.fixed_r @ spins
        rotations = np.empty((n, 7, 3, 3))
        origins = np.empty((n, 7, 3))
        r = np.broadcast_to(np.eye(3), (n, 3, 3))
        p = np.zeros((n, 3))
        for k in range(7):
            p = p + r @ arm.fixed_p[k]
            r = r @ local[:, k]
            rotations[:, k] = r
            origins[:, k] = p
        axes = (rotations @ arm.axes[None, :, :, None])[..., 0]
        tip_r = r @ arm.mount_r
        tip_p = p + r @ arm.mount_p + tip_r @ kin._offset
        if not capsules:
            none = np.zeros((n, 0, 3))
            return BatchFrames(origins, axes, tip_p, tip_r, none, none)
        slide = kin._slide.get(side)
        if open_fingers:
            joint = kin._finger_closed + kin._finger_stroke
            slide = arm.cap_slide * (joint * arm.cap_finger)[:, None]
        a = arm.cap_a if slide is None else arm.cap_a + slide
        b = arm.cap_b if slide is None else arm.cap_b + slide
        jr = rotations[:, arm.cap_joint]
        jo = origins[:, arm.cap_joint]
        cap_a = (jr @ a[None, :, :, None])[..., 0] + jo
        cap_b = (jr @ b[None, :, :, None])[..., 0] + jo
        return BatchFrames(origins, axes, tip_p, tip_r, cap_a, cap_b)

    # -- clearances ------------------------------------------------------------

    def _pieces(self, side: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``side``'s capsules cut into pieces at most :data:`_PIECE_M` long,
        for a first look at what is near: each point along the axes' piece
        (``ArmKinematics._samples``), each piece's first and last point."""
        held = self._cuts.get(side)
        if held is None:
            kin = self._kin
            cap, t = kin._samples[side]
            arm = kin._arms[side]
            length = np.linalg.norm(arm.cap_b - arm.cap_a, axis=1)
            count = np.maximum(1, np.ceil(length / _PIECE_M).astype(np.intp))
            part = np.minimum((t * count[cap]).astype(np.intp), count[cap] - 1)
            _, piece = np.unique(cap * 1000 + part, return_inverse=True)
            first = np.flatnonzero(np.r_[True, np.diff(piece) > 0])
            last = np.r_[first[1:], len(piece)] - 1
            held = self._cuts[side] = (piece, first, last)
        return held

    def obstacle_gaps(
        self,
        side: Any,
        frames: BatchFrames,
        obstacles: Obstacles,
        *,
        enough: float | None = None,
        field: FarField | None = None,
    ) -> np.ndarray:
        """Each configuration's capsules' smallest gap to an obstacle,
        ``(n, c)`` (inf when none is near), as
        ``ArmKinematics.capsule_clearances``. With ``enough`` (m) a capsule
        at least that far from everything may get inf instead of its gap,
        which is all a check needs, and is quicker. ``field`` (of all of
        ``obstacles``) makes it quicker still."""
        from .arm_ik import _INFLUENCE_M, _OBSTACLE_K, _OBSTACLE_SPACING_M

        kin = self._kin
        cap, t = kin._samples[side]
        radius = kin._cap_radius[side]
        n, caps = frames.cap_a.shape[:2]
        out = np.full(n * caps, math.inf)
        if not n or not len(obstacles):
            return out.reshape(n, caps)
        groups: list[tuple[np.ndarray, Obstacles]] = [
            (np.ones(len(cap), dtype=bool), obstacles)
        ]
        if obstacles.hand is not None:
            hand = kin._hand[side][cap]
            groups = [(~hand, obstacles), (hand, obstacles.hand)]
        axis = frames.cap_b - frames.cap_a
        samples = frames.cap_a[:, cap] + axis[:, cap] * t[None, :, None]
        for which, points in groups:
            if not len(points) or not which.any():
                continue
            mask = np.broadcast_to(which, samples.shape[:2])
            if enough is not None:
                # A look at each piece's middle first: one whose nearest
                # point is further than its own size away is clear.
                piece, first, last = self._pieces(side)
                mine = which[first]
                a, b = samples[:, first[mine]], samples[:, last[mine]]
                size = np.linalg.norm(b - a, axis=-1) * 0.5
                size += radius[cap[first[mine]]] + points.radius + enough
                size += _OBSTACLE_SPACING_M * 0.5
                middle = (a + b) * 0.5
                if field is not None:
                    closer = field(middle) < size
                else:
                    seen, _ = points.tree.query(
                        middle.reshape(-1, 3), distance_upper_bound=float(size.max())
                    )
                    closer = seen.reshape(size.shape) < size
                near = np.zeros((n, len(first)), dtype=bool)
                near[:, mine] = closer
                mask = near[:, piece] & which
            row, sample = np.nonzero(mask)
            if not len(row):
                continue
            bound = (
                float(radius.max())
                + points.radius
                + (points.margin + _INFLUENCE_M if enough is None else enough)
                + _OBSTACLE_SPACING_M
            )
            _, idx = points.tree.query(
                samples[row, sample], k=_OBSTACLE_K, distance_upper_bound=bound
            )
            at, col = np.nonzero(np.asarray(idx) < len(points))
            if not len(at):
                continue
            row, which_cap = row[at], cap[sample[at]]
            p = points.points[idx[at, col]]
            a = frames.cap_a[row, which_cap]
            d = axis[row, which_cap]
            s = ((p - a) * d).sum(1) / np.maximum((d * d).sum(1), 1e-12)
            gap = a + d * np.clip(s, 0.0, 1.0)[:, None] - p
            dist = np.sqrt((gap * gap).sum(1)) - radius[which_cap] - points.radius
            np.minimum.at(out, row * caps + which_cap, dist)
        return out.reshape(n, caps)

    def pair_distances(
        self,
        left: BatchFrames,
        right: BatchFrames,
        pairs: np.ndarray,
        limit: np.ndarray | None = None,
    ) -> np.ndarray:
        """Signed distances of ``pairs`` (indices), ``(n, len(pairs))``, as
        ``ArmKinematics._distances``. With ``limit`` (one per pair) a pair
        already that far apart by its shapes' bounding spheres gets that
        bound instead of the exact distance, which is all a check needs."""
        from .arm_ik import _capsule_box, _segment_points

        kin = self._kin
        n = len(left.cap_a)
        body_a, body_b, box_c = kin._body
        a = np.concatenate(
            [left.cap_a, right.cap_a, np.broadcast_to(body_a, (n, *body_a.shape))], 1
        )
        b = np.concatenate(
            [left.cap_b, right.cap_b, np.broadcast_to(body_b, (n, *body_b.shape))], 1
        )
        out = np.empty((n, len(pairs)))
        i, j, box = kin._pair_i[pairs], kin._pair_j[pairs], kin._pair_box[pairs]
        radius = kin._radius
        cap = np.flatnonzero(~box)
        if len(cap):
            ci, cj = i[cap], j[cap]
            both = radius[ci] + radius[cj]
            todo = np.ones((n, len(cap)), dtype=bool)
            if limit is not None:
                mid, half = (a + b) * 0.5, np.linalg.norm(b - a, axis=-1) * 0.5
                bound = np.linalg.norm(mid[:, ci] - mid[:, cj], axis=-1) - (
                    half[:, ci] + half[:, cj] + both
                )
                todo = bound < limit[cap]
                out[:, cap] = bound
            row, col = np.nonzero(todo)
            if len(row):
                q1, q2 = _segment_points(
                    a[row, ci[col]], b[row, ci[col]], a[row, cj[col]], b[row, cj[col]]
                )
                gap = q2 - q1 + 1e-6
                out[row, cap[col]] = np.sqrt((gap * gap).sum(1)) - both[col]
        boxes = np.flatnonzero(box)
        if len(boxes):
            bi, bj = i[boxes], j[boxes]
            pa, pb = a[:, bi], b[:, bi]
            centre = box_c[bj]
            todo = np.ones((n, len(boxes)), dtype=bool)
            if limit is not None:
                axis = pb - pa
                s = ((centre - pa) * axis).sum(-1) / np.maximum(
                    (axis * axis).sum(-1), 1e-12
                )
                near = pa + axis * np.clip(s, 0.0, 1.0)[..., None]
                bound = (
                    np.linalg.norm(near - centre, axis=-1)
                    - kin._box_reach[bj]
                    - radius[bi]
                )
                todo = bound < limit[boxes]
                out[:, boxes] = bound
            row, col = np.nonzero(todo)
            if len(row):
                sdf, _, _ = _capsule_box(
                    pa[row, col],
                    pb[row, col],
                    centre[col],
                    kin._box_r[bj[col]],
                    kin._box_half[bj[col]],
                    distance_only=True,
                )
                out[row, boxes[col]] = sdf - radius[bi[col]]
        return out

    def arm_gaps(
        self, left: BatchFrames, right: BatchFrames, enough: float
    ) -> np.ndarray:
        """How close the two arms come with the left at each of ``left`` and
        the right at each of ``right``, ``(n, m)`` (m). Pairs further apart
        than ``enough`` may get that instead."""
        from .arm_ik import _segment_points

        kin = self._kin
        r1, r2 = kin._cap_radius["left"], kin._cap_radius["right"]
        out = np.full((len(left.cap_a), len(right.cap_a)), float(enough))

        def boxes(f: BatchFrames, r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            low = np.minimum(f.cap_a, f.cap_b) - r[None, :, None]
            high = np.maximum(f.cap_a, f.cap_b) + r[None, :, None]
            return low, high

        # Whole arms by the boxes around them, then their parts by theirs.
        (low1, high1), (low2, high2) = boxes(left, r1), boxes(right, r2)
        apart = np.maximum(
            low1.min(1)[:, None] - high2.max(1)[None],
            low2.min(1)[None] - high1.max(1)[:, None],
        )
        near = np.linalg.norm(np.maximum(apart, 0.0), axis=-1) < enough
        row, col = np.nonzero(near)
        for k in range(0, len(row), 4000):
            i, j = row[k : k + 4000], col[k : k + 4000]
            apart = np.maximum(
                low1[i][:, :, None] - high2[j][:, None],
                low2[j][:, None] - high1[i][:, :, None],
            )
            gap = np.linalg.norm(np.maximum(apart, 0.0), axis=-1)
            pair, c1, c2 = np.nonzero(gap < enough)
            if not len(pair):
                continue
            p1, p2 = _segment_points(
                left.cap_a[i[pair], c1],
                left.cap_b[i[pair], c1],
                right.cap_a[j[pair], c2],
                right.cap_b[j[pair], c2],
            )
            d = np.linalg.norm(p1 - p2, axis=1) - r1[c1] - r2[c2]
            np.minimum.at(out, (i[pair], j[pair]), d)
        return out

    def clear(
        self,
        q: np.ndarray,
        floors: np.ndarray,
        scene: Any = None,
        pairs: np.ndarray | None = None,
    ) -> np.ndarray:
        """Whether each configuration in ``q`` (``(n, 14)``) keeps the
        floors, as ``ArmKinematics._clear`` answers for one: every pair
        (``pairs``: a mask of those to check) above ``floors``, and each
        arm in ``scene`` (its obstacle floors) as far from the obstacles."""
        from .arm_ik import _FLOOR_SLACK_M

        kin = self._kin
        q = np.asarray(q, dtype=np.float64).reshape(-1, 14)
        ok = np.ones(len(q), dtype=bool)
        if not len(q):
            return ok
        index = np.arange(kin.num_pairs) if pairs is None else np.flatnonzero(pairs)
        left = self.frames(q[:, :7], "left")
        right = self.frames(q[:, 7:], "right")
        if scene is not None:
            for side, floor in scene.floors.items():
                frames = left if side == "left" else right
                gaps = self.obstacle_gaps(
                    side, frames, scene.obstacles, enough=float(floor.max())
                )
                ok &= np.all(gaps >= floor - _FLOOR_SLACK_M, axis=1)
        rows = np.flatnonzero(ok)
        if len(index) and len(rows):
            limit = floors[index] - _FLOOR_SLACK_M
            d = self.pair_distances(left[rows], right[rows], index, limit)
            ok[rows] = np.all(d >= limit, axis=1)
        return ok

    # -- inverse kinematics ------------------------------------------------------

    def seeds(
        self, side: Any, position: np.ndarray, rotation: np.ndarray, count: int
    ) -> np.ndarray:
        """``count`` configurations of ``side`` whose tip is near the pose
        ``(position, rotation)``, ``(count, 7)``, nearest first: starts for
        :meth:`solve`, on whichever side of the wrist limits they are. With
        ``(n, 3)`` positions, ``(n, count, 7)``."""
        table = self._table.get(side)
        if table is None:
            from scipy.spatial import cKDTree

            arm = self._kin._arms[side]
            rng = np.random.default_rng(7)
            q = arm.lower + rng.random((_SEED_TABLE, 7)) * (arm.upper - arm.lower)
            tips = self.frames(q, side, capsules=False)
            table = (q, cKDTree(_pose_key(tips.tip_p, tips.tip_r)))
            self._table[side] = table
        q, tree = table
        position = np.asarray(position, np.float64)
        points = position.reshape(-1, 3)
        turns = np.broadcast_to(np.asarray(rotation, np.float64), (len(points), 3, 3))
        _, idx = tree.query(_pose_key(points, turns), k=count)
        out = q[np.asarray(idx).reshape(len(points), count)]
        return out[0] if position.ndim == 1 else out

    def solve(
        self,
        q: np.ndarray,
        side: Any,
        position: np.ndarray,
        rotation: np.ndarray,
        *,
        iterations: int = 30,
        max_step: float = 0.5,
        tolerance: float = 5e-4,
    ) -> BatchIk:
        """IK from each start in ``q`` (``(n, 7)``) to its tip pose
        (``position`` ``(n, 3)``, ``rotation`` ``(n, 3, 3)``; one pose for
        all is fine), inside the joint limits. No clearances: see the
        module docs. A start that stops getting closer is left there."""
        arm = self._kin._arms[side]
        q = np.clip(np.asarray(q, np.float64).reshape(-1, 7), arm.lower, arm.upper)
        n = len(q)
        position = np.broadcast_to(np.asarray(position, np.float64), (n, 3))
        rotation = np.broadcast_to(np.asarray(rotation, np.float64), (n, 3, 3))
        weights = np.array([1.0, 1.0, 1.0, *([_ROTATION_WEIGHT_M**2] * 3)])
        pos_err = np.full(n, math.inf)
        ori_err = np.full(n, math.inf)
        damping = np.full(n, 1.0)
        best = np.full(n, math.inf)
        held = q.copy()  # each row's best configuration so far
        slow = np.zeros(n, dtype=np.intp)
        live = np.arange(n)
        trial = q.copy()
        jac = np.zeros((n, 6, 7))
        err = np.zeros((n, 6))
        for k in range(iterations + 1):
            if not len(live):
                break
            frames = self.frames(trial[live], side, capsules=False)
            dp = position[live] - frames.tip_p
            dr = _rotation_vectors(rotation[live] @ frames.tip_r.transpose(0, 2, 1))
            e = np.concatenate([dp, dr], 1)
            cost = 0.5 * (e * e * weights).sum(1)
            better = cost < best[live]
            gain = np.where(better, best[live] - cost, 0.0)
            slow[live] = np.where(
                better & (gain > 0.02 * np.maximum(cost, 1e-12)), 0, slow[live] + 1
            )
            rows = live[better]
            held[rows] = trial[rows]
            best[rows] = cost[better]
            pos_err[rows] = np.linalg.norm(dp[better], axis=1)
            ori_err[rows] = np.linalg.norm(dr[better], axis=1)
            err[rows] = e[better]
            lever = frames.tip_p[better][:, None] - frames.origins[better]
            axes = frames.axes[better]
            jac[rows, :3] = np.cross(axes, lever).transpose(0, 2, 1)
            jac[rows, 3:] = axes.transpose(0, 2, 1)
            damping[live] = np.where(
                better, np.maximum(damping[live] * 0.3, 1e-3), damping[live] * 8.0
            )
            done = (
                (pos_err[live] <= tolerance) & (ori_err[live] <= 2.0 * tolerance)
            ) | (slow[live] >= 4)
            live = live[~done]
            if k == iterations or not len(live):
                break
            # One damped step, with the joints that would leave their range
            # held at its end and the rest solved again without them.
            jw = jac[live].transpose(0, 2, 1) * weights
            hessian = jw @ jac[live] + (
                (damping[live] * best[live] + 1e-6)[:, None, None] * _EYE7
            )
            gradient = (jw @ err[live][:, :, None])[:, :, 0]
            at = held[live]
            step = np.linalg.solve(hessian, gradient[:, :, None])[:, :, 0]
            for _ in range(2):
                out = (at + step < arm.lower) | (at + step > arm.upper)
                if not out.any():
                    break
                fixed = np.clip(at + step, arm.lower, arm.upper) - at
                rhs = (
                    gradient
                    - (hessian @ np.where(out, fixed, 0.0)[:, :, None])[:, :, 0]
                )
                masked = hessian * (~out[:, :, None] & ~out[:, None, :])
                masked[:, np.arange(7), np.arange(7)] += out
                rhs = np.where(out, fixed, rhs)
                step = np.linalg.solve(masked, rhs[:, :, None])[:, :, 0]
            worst = np.abs(step).max(1)
            step *= np.minimum(1.0, max_step / np.maximum(worst, 1e-12))[:, None]
            trial[live] = np.clip(at + step, arm.lower, arm.upper)
        return BatchIk(held, pos_err, ori_err)


def _pose_key(position: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    """Poses as points whose distance grows with both the distance and the
    turn between them, for a nearest-pose query."""
    return np.concatenate(
        [position, rotation.reshape(-1, 9) * (_ROTATION_WEIGHT_M / math.sqrt(2.0))], 1
    )
