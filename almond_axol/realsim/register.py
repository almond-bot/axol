"""Making a capture's views agree with each other: multi-view registration.

Each view's camera pose comes from the robot's model (the arm's joints and
the calibrated URDF for a wrist camera; the torso and the 3D scene's floor
fit for the head camera). On a real robot those poses are off by a few
millimetres to centimetres, and differently for each camera, so the views'
depth doesn't line up: the same shelf board seen from two views lands
centimetres apart, and a fused mesh smears.

:func:`refine` corrects each view's pose by a small rigid motion:

1. Each view's depth in the region becomes a cloud (5 mm, with normals).
2. Every pair of views that overlaps is aligned by point-to-plane ICP, from
   the model's poses, coarse to fine. An alignment is kept only when enough
   of the clouds meet (``fitness``), they meet closely (``rmse``), and it moves
   less than the model's poses can be off (:data:`MAX_SHIFT_M`,
   :data:`MAX_TURN_DEG`): a repeating shelf can make ICP slide a whole hole
   over, and that is not a correction.
3. A pose graph over the kept pairs is optimized with one view held still:
   the wrist view with the most kept pairs (the wrist cameras agree with each
   other better than with the head camera, whose floor fit is a correction
   for the floor, not for the shelf).

The corrections are small by construction and recorded per view, so a report
can say how far off each camera was. It needs Open3D (``realsim`` extra);
without it the poses are left as they are.
"""

from __future__ import annotations

import logging
import math
from typing import Any

import numpy as np

from .model import Capture

_logger = logging.getLogger(__name__)

VOXEL_M = 0.005
STAGES_M = (0.03, 0.015, 0.008)
MIN_FITNESS = 0.25
MAX_RMSE_M = 0.008
MAX_SHIFT_M = 0.06
MAX_TURN_DEG = 6.0
MIN_POINTS = 2000
WEAK_SHARE = 0.05
NEAR_M = 0.2
"""Wrist depth nearer than this (m) is left out: close to the camera the
stereo depth is the noisiest."""


def available() -> bool:
    try:
        import open3d  # noqa: F401, PLC0415
    except Exception:  # noqa: BLE001 - a missing or broken install
        return False
    return True


def _clouds(capture: Capture, lo: np.ndarray, hi: np.ndarray) -> list[Any]:
    import open3d as o3d  # noqa: PLC0415

    out = []
    for v in capture.views:
        p, _c, _rc = v.points(near=NEAR_M)
        keep = np.all((p >= lo) & (p <= hi), axis=1)
        pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(p[keep]))
        pc = pc.voxel_down_sample(VOXEL_M)
        if len(pc.points) >= MIN_POINTS:
            pc.estimate_normals(
                o3d.geometry.KDTreeSearchParamHybrid(radius=0.02, max_nn=30)
            )
        out.append(pc)
    return out


def _turn_deg(T: np.ndarray) -> float:
    return math.degrees(math.acos(min(1.0, max(-1.0, (np.trace(T[:3, :3]) - 1) / 2))))


def _pair(a: Any, b: Any) -> tuple[np.ndarray, float, float] | None:
    """``a`` aligned onto ``b``: the motion, fitness and rmse; None when the
    alignment isn't one to keep (module docs)."""
    import open3d as o3d  # noqa: PLC0415

    T = np.eye(4)
    res = None
    for dist in STAGES_M:
        res = o3d.pipelines.registration.registration_icp(
            a, b, dist, T,
            o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        )  # fmt: skip
        T = res.transformation
    if res is None:
        return None
    T = _held_where_unconstrained(np.asarray(T), b, res)
    shift = float(np.linalg.norm(T[:3, 3]))
    if (
        res.fitness < MIN_FITNESS
        or res.inlier_rmse > MAX_RMSE_M
        or shift > MAX_SHIFT_M
        or _turn_deg(T) > MAX_TURN_DEG
    ):
        return None
    return np.asarray(T), float(res.fitness), float(res.inlier_rmse)


def _held_where_unconstrained(T: np.ndarray, target: Any, res: Any) -> np.ndarray:
    """``T`` without its shift along directions the matched surfaces don't
    pin down. A shelf's long boards and their front faces all lie along the
    shelf: point-to-plane ICP can slide along it freely, and noise picks
    where. A direction counts when the target normals at the matches give it
    at least :data:`WEAK_SHARE` of the strongest one's weight."""
    pairs = np.asarray(res.correspondence_set)
    if len(pairs) < 50 or not target.has_normals():
        return T
    n = np.asarray(target.normals)[pairs[:, 1]]
    w, vecs = np.linalg.eigh(n.T @ n)
    out = T.copy()
    for k in range(3):
        if w[k] < WEAK_SHARE * w[-1]:
            d = vecs[:, k]
            out[:3, 3] -= d * float(d @ out[:3, 3])
    return out


def consistency(
    capture: Capture, lo: np.ndarray, hi: np.ndarray, near: float = 0.02
) -> float:
    """The share of every view's points (in the region) that another view
    sees within ``near`` of its own depth there, over all pairs that see
    each other: 1 when all views agree."""
    pts = []
    for v in capture.views:
        p, _c, _rc = v.points(near=NEAR_M)
        keep = np.all((p >= lo) & (p <= hi), axis=1)
        pts.append(p[keep][::4])
    good = total = 0
    for i, p in enumerate(pts):
        for j, vb in enumerate(capture.views):
            if i == j or not len(p):
                continue
            T = np.linalg.inv(vb.T_base_cam)
            q = p @ T[:3, :3].T + T[:3, 3]
            z = q[:, 2]
            ok = z > 0.1
            fx, fy, cx, cy = vb.K
            u = np.round(q[ok, 0] / z[ok] * fx + cx).astype(int)
            w = np.round(q[ok, 1] / z[ok] * fy + cy).astype(int)
            h, wd = vb.depth.shape
            inb = (u >= 0) & (u < wd) & (w >= 0) & (w < h)
            d = vb.depth[w[inb], u[inb]]
            m = d > 0
            r = z[ok][inb][m] - d[m]
            if len(r) < 500:
                continue
            good += int((np.abs(r) < near).sum())
            total += len(r)
    return good / total if total else 0.0


def refine(capture: Capture) -> dict[str, Any]:
    """Correct ``capture``'s view poses in place (module docs); what was
    done, per view."""
    from .reconstruct import bounds  # noqa: PLC0415

    lo, hi = bounds(capture)
    if not available():
        return {"refined": False, "why": "Open3D isn't installed (the realsim extra)."}
    import open3d as o3d  # noqa: PLC0415

    before = consistency(capture, lo, hi)
    clouds = _clouds(capture, lo, hi)
    usable = [i for i, c in enumerate(clouds) if len(c.points) >= MIN_POINTS]
    edges: list[tuple[int, int, np.ndarray, np.ndarray]] = []
    for k, i in enumerate(usable):
        for j in usable[k + 1 :]:
            got = _pair(clouds[i], clouds[j])
            if got is None:
                continue
            T, _fit, _rmse = got
            info = o3d.pipelines.registration.get_information_matrix_from_point_clouds(
                clouds[i], clouds[j], STAGES_M[-1], T
            )
            edges.append((i, j, T, info))
    if not edges:
        return {"refined": False, "why": "No two views overlapped well enough.",
                "consistency": round(before, 3)}  # fmt: skip
    degree = {i: 0 for i in usable}
    for i, j, _T, _info in edges:
        degree[i] += 1
        degree[j] += 1
    wrists = [i for i in usable if capture.views[i].camera != "overhead" and degree[i]]
    anchor = max(wrists or usable, key=lambda i: degree[i])
    # The graph's nodes: each view's correction (base frame), the anchor's
    # held at identity. An edge i -> j says T_j^-1 T_i = the pair's motion.
    order = [anchor] + [i for i in usable if i != anchor and degree[i]]
    node = {v: n for n, v in enumerate(order)}
    graph = o3d.pipelines.registration.PoseGraph()
    for _v in order:
        graph.nodes.append(o3d.pipelines.registration.PoseGraphNode(np.eye(4)))
    for i, j, T, info in edges:
        if i not in node or j not in node:
            continue
        graph.edges.append(
            o3d.pipelines.registration.PoseGraphEdge(
                node[i], node[j], T, info, uncertain=False
            )
        )
    option = o3d.pipelines.registration.GlobalOptimizationOption(
        max_correspondence_distance=STAGES_M[-1], edge_prune_threshold=0.25,
        reference_node=0,
    )  # fmt: skip
    with o3d.utility.VerbosityContextManager(o3d.utility.VerbosityLevel.Error):
        o3d.pipelines.registration.global_optimization(
            graph,
            o3d.pipelines.registration.GlobalOptimizationLevenbergMarquardt(),
            o3d.pipelines.registration.GlobalOptimizationConvergenceCriteria(),
            option,
        )
    views = []
    for v_idx, v in enumerate(capture.views):
        if v_idx not in node:
            views.append({"view": v_idx, "camera": v.camera, "moved_cm": None})
            continue
        # The node's pose maps this view's cloud into the anchor's agreement.
        C = np.asarray(graph.nodes[node[v_idx]].pose)
        v.T_base_cam = C @ v.T_base_cam
        views.append({
            "view": v_idx, "camera": v.camera,
            "moved_cm": [round(float(x) * 100, 1) for x in C[:3, 3]],
            "turned_deg": round(_turn_deg(C), 2),
        })  # fmt: skip
    after = consistency(capture, lo, hi)
    out = {
        "refined": True,
        "anchor": anchor,
        "pairs": len(edges),
        "consistency_before": round(before, 3),
        "consistency_after": round(after, 3),
        "views": views,
    }
    _logger.info("realsim: registration %s", out)
    return out
