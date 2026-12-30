"""From a target's mask and the frame's depth to where it is.

:func:`place_target` back-projects the masked depth into the torso frame and
measures the target from those points:

- The mask is moved onto the depth grid and shrunk by a cell, so depth on
  the target's outline (which falls between it and the background) is left
  out. Points whose range from the camera is far from the mask's median
  range are dropped too: background seen through a gap, or a bad match.
- ``top``: the middle of the target's footprint across the approach axis
  (of the smallest rectangle around it, so the sides the camera also sees
  don't pull it toward the camera), at the height of its highest points.
- ``normal``: the plane normal of the points within :data:`TOP_BAND_M` of
  the highest (for an object seen from above, its top face), turned toward
  the camera.
- ``grasp_axis``, ``width_m``, ``length_m``: that rectangle's sides. The
  grasp axis is the short side, the way fingers coming in along the
  approach axis would close on it.

The rotation helpers here are the few the controller needs, in NumPy, so the
servo doesn't load the IK.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from .types import ServoFrame

# Points within this of the highest one, along the approach axis, are the
# target's top (m).
TOP_BAND_M = 0.01
# Fewest points that place a target.
MIN_POINTS = 12
# Points whose camera range is further than this from the mask's median
# range, or 3 deviations when those are larger, are dropped (m).
RANGE_GATE_M = 0.06


def mask_on_grid(mask: np.ndarray, frame: ServoFrame) -> np.ndarray:
    """``mask`` (image size) moved onto the frame's depth grid."""
    import cv2  # noqa: PLC0415

    gw, gh = frame.grid_size
    m = np.asarray(mask, bool)
    if m.shape == (gh, gw):
        return m
    small = cv2.resize(m.astype(np.uint8), (gw, gh), interpolation=cv2.INTER_NEAREST)
    return small.astype(bool)


def target_points(
    mask: np.ndarray, frame: ServoFrame, *, erode: bool = True
) -> np.ndarray:
    """The torso-frame points of the frame's depth inside ``mask``."""
    import cv2  # noqa: PLC0415

    grid = mask_on_grid(mask, frame)
    if erode and int(grid.sum()) > 60:
        shrunk = cv2.erode(grid.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        if int(shrunk.sum()) >= MIN_POINTS:
            grid = shrunk
    depth = np.asarray(frame.depth, np.float32)
    ok = grid & np.isfinite(depth) & (depth > 0.0)
    v, u = np.nonzero(ok)
    if len(v) == 0:
        return np.zeros((0, 3))
    z = depth[v, u].astype(np.float64)
    fx, fy, cx, cy = (float(k) for k in frame.K)
    cam = np.stack([(u - cx) / fx * z, (v - cy) / fy * z, z], axis=1)
    rng = np.linalg.norm(cam, axis=1)
    med = float(np.median(rng))
    mad = float(np.median(np.abs(rng - med))) * 1.4826
    keep = np.abs(rng - med) <= max(RANGE_GATE_M, 3.0 * mad)
    cam = cam[keep]
    T = np.asarray(frame.T_torso_cam, np.float64)
    with np.errstate(all="ignore"):  # Accelerate's matmul raises spurious flags
        return cam @ T[:3, :3].T + T[:3, 3]


def on_surface(mask: np.ndarray, frame: ServoFrame) -> ServoFrame | None:
    """``frame`` with the depth under ``mask`` replaced by the plane through
    what lies right around it: where a hole or a mark is in its surface. None
    when too little shows around it."""
    import cv2  # noqa: PLC0415

    grid = mask_on_grid(mask, frame).astype(np.uint8)
    reach = 2 * max(2, round(0.3 * math.sqrt(float(grid.sum())))) + 1
    ring = cv2.dilate(grid, np.ones((reach, reach), np.uint8)) > cv2.dilate(
        grid, np.ones((3, 3), np.uint8)
    )
    depth = np.asarray(frame.depth, np.float64)
    v, u = np.nonzero(ring & np.isfinite(depth) & (depth > 0.0))
    if len(v) < MIN_POINTS:
        return None
    # A plane's inverse depth is linear across the image. Fitted twice, the
    # second time without what stands out of the surface.
    A, inverse = np.c_[u, v, np.ones(len(u))], 1.0 / depth[v, u]
    keep = np.ones(len(u), bool)
    for _ in range(2):
        fit, *_rest = np.linalg.lstsq(A[keep], inverse[keep], rcond=None)
        off = np.abs(A @ fit - inverse)
        keep = off <= max(1e-6, 2.5 * float(np.median(off)))
    vv, uu = np.nonzero(grid)
    plane = uu * fit[0] + vv * fit[1] + fit[2]
    if not (plane > 1e-3).all():
        return None
    flat = np.array(frame.depth, np.float32)
    flat[vv, uu] = (1.0 / plane).astype(np.float32)
    return replace(frame, depth=flat)


def unit(v: np.ndarray) -> np.ndarray | None:
    n = float(np.linalg.norm(v))
    return None if not math.isfinite(n) or n < 1e-9 else np.asarray(v) / n


def place_target(
    mask: np.ndarray, frame: ServoFrame, axis: np.ndarray
) -> dict[str, object] | None:
    """Where the target under ``mask`` is (see the module docs), or None when
    too little depth falls on it. ``axis`` is the approach axis (unit, from
    the target back toward the wrist)."""
    pts = target_points(mask, frame)
    if len(pts) < MIN_POINTS:
        return None
    with np.errstate(all="ignore"):  # Accelerate's matmul raises spurious flags
        return _measure(pts, frame, axis)


def _measure(pts: np.ndarray, frame: ServoFrame, axis: np.ndarray) -> dict[str, object]:
    a = unit(np.asarray(axis, np.float64))
    if a is None:
        a = np.array([0.0, 0.0, 1.0])
    h = pts @ a
    high = float(np.percentile(h, 95))
    top_pts = pts[h >= high - TOP_BAND_M]
    if len(top_pts) < 3:
        top_pts = pts
    centroid = pts.mean(axis=0)
    cam = np.asarray(frame.T_torso_cam, np.float64)[:3, 3]
    normal = a.copy()
    if len(top_pts) >= MIN_POINTS:
        c = top_pts - top_pts.mean(axis=0)
        _w, vecs = np.linalg.eigh(c.T @ c)
        n = vecs[:, 0]
        if float(n @ (cam - centroid)) < 0:
            n = -n
        normal = n
    # The footprint: every point moved onto the plane across the approach
    # axis. Its smallest enclosing rectangle gives the size, the grasp axis
    # (the rectangle's short side) and where the top is (its middle). A
    # rectangle, not the points' mean or spread: the sides the camera also
    # sees crowd points along the near edges and would pull both.
    import cv2  # noqa: PLC0415

    e1 = unit(np.cross(a, [1.0, 0.0, 0.0]))
    if e1 is None:
        e1 = unit(np.cross(a, [0.0, 1.0, 0.0]))
    assert e1 is not None
    e2 = np.cross(a, e1)
    uv = np.stack([pts @ e1, pts @ e2], axis=1)
    origin = uv.mean(axis=0)
    (cx, cy), (w, h), angle = cv2.minAreaRect(
        ((uv - origin) * 1000.0).astype(np.float32)
    )
    theta = math.radians(angle)
    side_w = math.cos(theta) * e1 + math.sin(theta) * e2
    side_h = np.cross(a, side_w)
    w, h = w / 1000.0, h / 1000.0
    if w <= h:
        minor, width, length = side_w, w, h
    else:
        minor, width, length = side_h, h, w
    middle = origin + np.array([cx, cy]) / 1000.0
    top = e1 * middle[0] + e2 * middle[1] + a * high
    return {
        "top": top,
        "centroid": centroid,
        "normal": normal,
        "grasp_axis": minor,
        "width_m": float(width),
        "length_m": float(length),
        "points": len(pts),
    }


def mask_box(mask: np.ndarray) -> list[float] | None:
    """``[x1, y1, x2, y2]`` around ``mask``'s pixels, or None for an empty one."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]


# -- rotations -----------------------------------------------------------------


def rodrigues(axis: np.ndarray, angle: float) -> np.ndarray:
    """3x3 rotation by ``angle`` (rad) about the unit ``axis``."""
    x, y, z = (float(v) for v in axis)
    k = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + math.sin(angle) * k + (1.0 - math.cos(angle)) * (k @ k)


def rotvec(rotation: np.ndarray) -> np.ndarray:
    """The rotation vector (axis times angle, rad) of a 3x3 rotation."""
    R = np.asarray(rotation, np.float64)
    cos = max(-1.0, min(1.0, (float(np.trace(R)) - 1.0) / 2.0))
    angle = math.acos(cos)
    if angle < 1e-9:
        return np.zeros(3)
    if math.pi - angle < 1e-6:
        # Half a turn: the axis is the column of R + I with the largest norm.
        m = R + np.eye(3)
        col = m[:, int(np.argmax(np.linalg.norm(m, axis=0)))]
        return col / np.linalg.norm(col) * angle
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return w / (2.0 * math.sin(angle)) * angle


def turn_about(a: np.ndarray, u: np.ndarray, v: np.ndarray) -> float:
    """The angle (rad) about the unit axis ``a`` from line ``u`` to line ``v``
    (both taken across ``a``), folded into -90..90 degrees: a grasp axis is a
    line, so turning it half a turn changes nothing."""
    pu = u - a * float(u @ a)
    pv = v - a * float(v @ a)
    angle = math.atan2(float(np.cross(pu, pv) @ a), float(pu @ pv))
    if angle > math.pi / 2:
        angle -= math.pi
    elif angle < -math.pi / 2:
        angle += math.pi
    return angle


def frame_from_axes(x: np.ndarray, z: np.ndarray) -> np.ndarray:
    """The rotation whose +Z is ``z`` and +X is ``x`` made square to it."""
    zu = unit(np.asarray(z, np.float64))
    if zu is None:
        zu = np.array([0.0, 0.0, 1.0])
    xu = unit(np.asarray(x, np.float64) - zu * float(np.asarray(x) @ zu))
    if xu is None:
        xu = unit(np.cross([0.0, 1.0, 0.0], zu))
        if xu is None:
            xu = np.array([1.0, 0.0, 0.0])
    return np.column_stack([xu, np.cross(zu, xu), zu])
