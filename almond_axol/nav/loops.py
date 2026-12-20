"""Close loops in a mapping drive so the saved map doesn't drift.

Lidar odometry chains scan to scan, so its error grows with distance: after
a long loop the walls seen on the way back land beside the ones seen on the
way out, doubled or bent. When the drive passes a place it saw earlier,
:func:`close_loops` registers the later keyframe against the earlier ones
(a *loop*), then spreads the difference along the whole drive with a 2D pose
graph: every keyframe moves a little so the odometry steps and the loops
agree as well as they can.

The graph is planar (x, y, heading). The odometry frame is levelled from the
lidar's accelerometer and the floor is flat, so height, roll and pitch don't
drift enough to matter, and each keyframe keeps them.

A loop is kept only when the registration lines the scans up well
(:attr:`LoopConfig.min_score`), the correction is plausible, and it still
agrees with the rest after the graph is solved. A wrong loop would bend the
whole map, so when in doubt it is left out.

When a saved map is updated, its keyframes come first and are *fixed*: the
new drive is tied to them by loops and moves to fit them, and they stay
where they are, so the map's frame and its waypoints don't move.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial import cKDTree

from .geometry import inverse, pose2d, transform_points
from .odometry import _gicp

if TYPE_CHECKING:
    from .mapping import Keyframe

_logger = logging.getLogger(__name__)


@dataclass
class LoopConfig:
    """Tuning for :func:`close_loops`.

    Attributes:
        radius:       Keyframes closer than this are loop candidates (m).
        min_travel:   ...when the drive covered at least this much between
                      them (m), so a loop isn't just the next few steps.
        stride:       Try a loop from every this many keyframes.
        neighbours:   Keyframes on each side merged into the earlier scan.
        min_score:    Share of the later scan's wall-height points that must
                      land within ``score_distance`` of the earlier scans.
        score_distance: How close a point must land to count (m).
        max_shift:    Largest correction a loop may make to the odometry (m).
        max_turn:     ...and to its heading (deg).
        odom_sigma:   Expected odometry error per keyframe step (m, deg).
        loop_sigma:   Expected error of a loop registration (m, deg).
        threads:      Worker threads for registration.
    """

    radius: float = 2.0
    min_travel: float = 5.0
    stride: int = 3
    neighbours: int = 3
    min_score: float = 0.7
    score_distance: float = 0.1
    max_shift: float = 1.5
    max_turn: float = 25.0
    odom_sigma: tuple[float, float] = (0.03, 0.5)
    loop_sigma: tuple[float, float] = (0.05, 1.0)
    threads: int = 4


@dataclass
class Loop:
    """The later keyframe ``j`` seen from the earlier keyframe ``i``."""

    i: int
    j: int
    rel: np.ndarray  # T_i_j, measured
    score: float


def _se2(t: np.ndarray) -> np.ndarray:
    p = pose2d(t)
    return np.array([p.x, p.y, p.yaw])


def _rel2(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``b`` seen from ``a``, both ``(x, y, yaw)``."""
    c, s = math.cos(a[2]), math.sin(a[2])
    dx, dy = b[0] - a[0], b[1] - a[1]
    return np.array(
        [c * dx + s * dy, -s * dx + c * dy, math.remainder(b[2] - a[2], 2 * math.pi)]
    )


def find_loops(
    keyframes: list[Keyframe],
    config: LoopConfig | None = None,
    fixed: int = 0,
    fixed_neighbours: int | None = None,
) -> list[Loop]:
    """Register later keyframes against earlier ones the drive passed nearby.

    With ``fixed``, the first ``fixed`` keyframes are a saved map's: only
    the drive after them is registered, against them (wherever the drive
    passes them) or against its own earlier keyframes. ``fixed_neighbours``
    overrides :attr:`LoopConfig.neighbours` for the saved map's keyframes.
    """
    cfg = config or LoopConfig()
    n = len(keyframes)
    if n - fixed < 1 or (fixed == 0 and n < 2 * cfg.neighbours + 2):
        return []
    poses = [kf.pose for kf in keyframes]
    xy = np.array([p[:2, 3] for p in poses])
    travel = np.full(n, -np.inf)
    new = xy[fixed:]
    travel[fixed:] = np.concatenate(
        [[0.0], np.cumsum(np.hypot(*np.diff(new, axis=0).T))]
    )
    tree = cKDTree(xy)
    sg = _gicp()
    loops: list[Loop] = []
    for j in range(fixed, n, max(cfg.stride, 1)):
        near = [
            i
            for i in tree.query_ball_point(xy[j], cfg.radius)
            if i != j and travel[j] - travel[i] >= cfg.min_travel
        ]
        if not near:
            continue
        i = min(near, key=lambda k: float(np.hypot(*(xy[k] - xy[j]))))
        span = cfg.neighbours
        if i < fixed and fixed_neighbours is not None:
            span = fixed_neighbours
        segment = (0, fixed) if i < fixed else (fixed, n)
        loop = _register(sg, keyframes, i, j, cfg, span, segment)
        if loop is not None:
            loops.append(loop)
    return loops


def _register(
    sg,  # noqa: ANN001
    keyframes: list[Keyframe],
    i: int,
    j: int,
    cfg: LoopConfig,
    span: int | None = None,
    segment: tuple[int, int] | None = None,
) -> Loop | None:
    to_i = inverse(keyframes[i].pose)
    span = cfg.neighbours if span is None else span
    first, end = segment or (0, len(keyframes))
    lo, hi = max(first, i - span), min(end, i + span + 1)
    target_pts = np.concatenate(
        [
            transform_points(
                to_i @ keyframes[k].pose, keyframes[k].points.astype(np.float64)
            )
            for k in range(lo, hi)
        ]
    )
    source_pts = keyframes[j].points.astype(np.float64)
    if len(target_pts) < 500 or len(source_pts) < 300:
        return None
    target, tree = sg.preprocess_points(
        target_pts,
        downsampling_resolution=0.1,
        num_neighbors=10,
        num_threads=cfg.threads,
    )
    source, _ = sg.preprocess_points(
        source_pts,
        downsampling_resolution=0.1,
        num_neighbors=10,
        num_threads=cfg.threads,
    )
    guess = to_i @ keyframes[j].pose
    t = guess
    for corr, iters in ((1.0, 30), (0.3, 30)):
        res = sg.align(
            target,
            source,
            tree,
            t,
            registration_type="GICP",
            max_correspondence_distance=corr,
            num_threads=cfg.threads,
            max_iterations=iters,
        )
        if not res.converged:
            return None
        t = res.T_target_source
    change = inverse(guess) @ t
    if np.linalg.norm(change[:2, 3]) > cfg.max_shift:
        return None
    if abs(math.degrees(pose2d(change).yaw)) > cfg.max_turn:
        return None
    # Score on wall-height points only: the floor lines up anywhere.
    z = source_pts[:, 2]
    walls = source_pts[(z > 0.3) & (z < 2.0)]
    if len(walls) < 100:
        return None
    d, _ = cKDTree(target_pts).query(
        transform_points(t, walls), distance_upper_bound=cfg.score_distance
    )
    score = float(np.isfinite(d).mean())
    if score < cfg.min_score:
        return None
    return Loop(i, j, t, score)


def _solve(
    poses: np.ndarray,
    loops: list[Loop],
    cfg: LoopConfig,
    robust: bool,
    fixed: int = 0,
) -> np.ndarray:
    """Optimize keyframe ``(x, y, yaw)`` against odometry steps and loops.

    The first ``fixed`` keyframes don't move. Without any, the first
    keyframe is held where mapping started; with some, the first free one
    is held loosely where it was found on the saved map.
    """
    n = len(poses)
    start = fixed
    odom = [(k, k + 1, _rel2(poses[k], poses[k + 1])) for k in range(start, n - 1)]
    meas = [(lp.i, lp.j, _se2(lp.rel)) for lp in loops]
    edges = odom + meas
    w_odom = np.array(
        [1 / cfg.odom_sigma[0]] * 2 + [1 / math.radians(cfg.odom_sigma[1])]
    )
    w_loop = np.array(
        [1 / cfg.loop_sigma[0]] * 2 + [1 / math.radians(cfg.loop_sigma[1])]
    )
    weights = [w_odom] * len(odom) + [w_loop] * len(meas)
    anchor = poses[start].copy()
    anchor_weight = 1e3 if fixed == 0 else w_loop
    free = n - start

    def residuals(v: np.ndarray) -> np.ndarray:
        p = poses.copy()
        p[start:] = v.reshape(free, 3)
        out = np.empty(3 * len(edges) + 3)
        for k, ((a, b, z), w) in enumerate(zip(edges, weights, strict=True)):
            r = _rel2(p[a], p[b]) - z
            r[2] = math.remainder(r[2], 2 * math.pi)
            out[3 * k : 3 * k + 3] = r * w
        # Keep the first free keyframe where it started.
        first = p[start] - anchor
        first[2] = math.remainder(first[2], 2 * math.pi)
        out[-3:] = first * anchor_weight
        return out

    sparsity = lil_matrix((3 * len(edges) + 3, 3 * free), dtype=int)
    for k, (a, b, _) in enumerate(edges):
        for idx in (a, b):
            if idx >= start:
                c = 3 * (idx - start)
                sparsity[3 * k : 3 * k + 3, c : c + 3] = 1
    sparsity[-3:, 0:3] = 1
    result = least_squares(
        residuals,
        poses[start:].ravel(),
        jac_sparsity=sparsity,
        loss="soft_l1" if robust else "linear",
        f_scale=3.0,
        x_scale="jac",
        max_nfev=200,
    )
    out = poses.copy()
    out[start:] = result.x.reshape(free, 3)
    return out


def close_loops(
    keyframes: list[Keyframe],
    config: LoopConfig | None = None,
    fixed: int = 0,
    fixed_neighbours: int | None = None,
) -> tuple[list[np.ndarray], list[Loop]] | None:
    """Corrected keyframe poses and the loops used, or None when no loop held.

    The keyframes themselves aren't changed. The first ``fixed`` keyframes
    (a saved map's) keep their poses; see :func:`find_loops`.
    """
    cfg = config or LoopConfig()
    loops = find_loops(keyframes, cfg, fixed, fixed_neighbours)
    if not loops:
        return None
    poses = np.array([_se2(kf.pose) for kf in keyframes])
    solved = _solve(poses, loops, cfg, robust=True, fixed=fixed)
    # Drop loops the solved graph disagrees with, then solve without them.
    w = np.array([cfg.loop_sigma[0]] * 2 + [math.radians(cfg.loop_sigma[1])])
    kept = []
    for lp in loops:
        r = _rel2(solved[lp.i], solved[lp.j]) - _se2(lp.rel)
        r[2] = math.remainder(r[2], 2 * math.pi)
        if np.all(np.abs(r) <= 3 * w):
            kept.append(lp)
    if not kept:
        return None
    if len(kept) < len(loops):
        solved = _solve(poses, kept, cfg, robust=False, fixed=fixed)
    _logger.info(
        "closed %d loops (%d rejected) over %d keyframes",
        len(kept),
        len(loops) - len(kept),
        len(keyframes),
    )
    out = []
    for kf, old, new in zip(keyframes, poses, solved, strict=True):
        dyaw = new[2] - old[2]
        c, s = math.cos(dyaw), math.sin(dyaw)
        t = kf.pose.copy()
        t[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ t[:3, :3]
        t[0, 3], t[1, 3] = new[0], new[1]
        out.append(t)
    return out, kept
