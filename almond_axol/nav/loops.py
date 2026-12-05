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
    keyframes: list[Keyframe], config: LoopConfig | None = None
) -> list[Loop]:
    """Register later keyframes against earlier ones the drive passed nearby."""
    cfg = config or LoopConfig()
    n = len(keyframes)
    if n < 2 * cfg.neighbours + 2:
        return []
    poses = [kf.pose for kf in keyframes]
    xy = np.array([p[:2, 3] for p in poses])
    travel = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])
    tree = cKDTree(xy)
    sg = _gicp()
    loops: list[Loop] = []
    for j in range(0, n, max(cfg.stride, 1)):
        near = [
            i
            for i in tree.query_ball_point(xy[j], cfg.radius)
            if travel[j] - travel[i] >= cfg.min_travel
        ]
        if not near:
            continue
        i = min(near, key=lambda k: float(np.hypot(*(xy[k] - xy[j]))))
        loop = _register(sg, keyframes, i, j, cfg)
        if loop is not None:
            loops.append(loop)
    return loops


def _register(
    sg, keyframes: list[Keyframe], i: int, j: int, cfg: LoopConfig
) -> Loop | None:  # noqa: ANN001
    to_i = inverse(keyframes[i].pose)
    lo, hi = max(0, i - cfg.neighbours), min(len(keyframes), i + cfg.neighbours + 1)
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
    poses: np.ndarray, loops: list[Loop], cfg: LoopConfig, robust: bool
) -> np.ndarray:
    """Optimize keyframe ``(x, y, yaw)`` against odometry steps and loops."""
    n = len(poses)
    odom = [(k, k + 1, _rel2(poses[k], poses[k + 1])) for k in range(n - 1)]
    meas = [(lp.i, lp.j, _se2(lp.rel)) for lp in loops]
    edges = odom + meas
    w_odom = np.array(
        [1 / cfg.odom_sigma[0]] * 2 + [1 / math.radians(cfg.odom_sigma[1])]
    )
    w_loop = np.array(
        [1 / cfg.loop_sigma[0]] * 2 + [1 / math.radians(cfg.loop_sigma[1])]
    )
    weights = [w_odom] * len(odom) + [w_loop] * len(meas)
    anchor = poses[0].copy()

    def residuals(v: np.ndarray) -> np.ndarray:
        p = v.reshape(n, 3)
        out = np.empty(3 * len(edges) + 3)
        for k, ((a, b, z), w) in enumerate(zip(edges, weights, strict=True)):
            r = _rel2(p[a], p[b]) - z
            r[2] = math.remainder(r[2], 2 * math.pi)
            out[3 * k : 3 * k + 3] = r * w
        # Keep the first keyframe where mapping started.
        first = p[0] - anchor
        first[2] = math.remainder(first[2], 2 * math.pi)
        out[-3:] = first * 1e3
        return out

    sparsity = lil_matrix((3 * len(edges) + 3, 3 * n), dtype=int)
    for k, (a, b, _) in enumerate(edges):
        sparsity[3 * k : 3 * k + 3, 3 * a : 3 * a + 3] = 1
        sparsity[3 * k : 3 * k + 3, 3 * b : 3 * b + 3] = 1
    sparsity[-3:, 0:3] = 1
    result = least_squares(
        residuals,
        poses.ravel(),
        jac_sparsity=sparsity,
        loss="soft_l1" if robust else "linear",
        f_scale=3.0,
        x_scale="jac",
        max_nfev=200,
    )
    return result.x.reshape(n, 3)


def close_loops(
    keyframes: list[Keyframe], config: LoopConfig | None = None
) -> tuple[list[np.ndarray], list[Loop]] | None:
    """Corrected keyframe poses and the loops used, or None when no loop held.

    The keyframes themselves aren't changed.
    """
    cfg = config or LoopConfig()
    loops = find_loops(keyframes, cfg)
    if not loops:
        return None
    poses = np.array([_se2(kf.pose) for kf in keyframes])
    solved = _solve(poses, loops, cfg, robust=True)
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
        solved = _solve(poses, kept, cfg, robust=False)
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
