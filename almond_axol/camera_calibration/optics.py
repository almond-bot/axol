"""Projection and board pose for the ZED camera models.

A :class:`Lens` wraps the factory intrinsics of one raw (unrectified) camera
image, as :func:`almond_axol.recording.mcap.zed_conf.camera_intrinsics` gives
them: ``plumb_bob`` or ``rational_polynomial`` for the head camera, the
``equidistant`` fisheye model for the wrist cameras. These are the same
intrinsics the MCAP recorder writes to ``camera_info``.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np

# Projected in front of the lens closer than this (m) counts as behind it.
_MIN_DEPTH = 1e-3
# Residual (px) for a point the camera could not see.
BEHIND_PX = 1000.0
# A board pose is estimated from the corners at most this far off the axis
# (deg). Fits in pixels use every corner.
_PLANE_MAX_DEG = 80.0


@dataclass(frozen=True)
class Lens:
    width: int
    height: int
    k: np.ndarray  # 3x3
    d: np.ndarray  # distortion coefficients
    fisheye: bool

    @classmethod
    def from_intrinsics(cls, intrinsics: object) -> Lens:
        fx = float(intrinsics.fx)  # type: ignore[attr-defined]
        fy = float(intrinsics.fy)  # type: ignore[attr-defined]
        cx = float(intrinsics.cx)  # type: ignore[attr-defined]
        cy = float(intrinsics.cy)  # type: ignore[attr-defined]
        model = str(intrinsics.distortion_model)  # type: ignore[attr-defined]
        return cls(
            width=int(intrinsics.width),  # type: ignore[attr-defined]
            height=int(intrinsics.height),  # type: ignore[attr-defined]
            k=np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]]),
            d=np.asarray(intrinsics.d, dtype=np.float64),  # type: ignore[attr-defined]
            fisheye=model == "equidistant",
        )

    @cached_property
    def max_theta(self) -> float:
        """How far off the axis (rad) the lens model holds: the equidistant
        model up to where its distortion stops growing, at most 180 degrees.
        Pinhole models hold in front of the lens only."""
        if not self.fisheye:
            return np.pi / 2
        theta = np.linspace(0.0, np.pi, 3601)
        k1, k2, k3, k4 = (float(v) for v in self.d[:4])
        t2 = theta * theta
        slope = 1 + t2 * (3 * k1 + t2 * (5 * k2 + t2 * (7 * k3 + t2 * 9 * k4)))
        bad = np.nonzero(slope <= 0)[0]
        return float(theta[bad[0] - 1]) if len(bad) else float(np.pi) - 1e-6

    def project(self, points: np.ndarray) -> np.ndarray:
        """Pixels of camera-frame points (N, 3); far off-image for a point
        the lens cannot see (behind a pinhole lens, or past a fisheye's
        field)."""
        import cv2

        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        out = np.full((len(points), 2), BEHIND_PX * 10, dtype=np.float64)
        if self.fisheye:
            # The equidistant model, from the angle off the axis. It holds
            # past 90 degrees, which a wrist camera's image reaches.
            r = np.hypot(points[:, 0], points[:, 1])
            theta = np.arctan2(r, points[:, 2])
            seen = (theta <= self.max_theta) & (
                np.linalg.norm(points, axis=1) > _MIN_DEPTH
            )
            if not seen.any():
                return out
            k1, k2, k3, k4 = (float(v) for v in self.d[:4])
            t, rr = theta[seen], r[seen]
            t2 = t * t
            theta_d = t * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))
            scale = np.zeros_like(rr)
            off = rr > 1e-12
            scale[off] = theta_d[off] / rr[off]
            x = points[seen, 0] * scale
            y = points[seen, 1] * scale
            k = self.k
            out[seen, 0] = k[0, 0] * x + k[0, 1] * y + k[0, 2]
            out[seen, 1] = k[1, 1] * y + k[1, 2]
            return out
        ahead = points[:, 2] > _MIN_DEPTH
        if not ahead.any():
            return out
        zero = np.zeros(3)
        px, _ = cv2.projectPoints(points[ahead], zero, zero, self.k, self.d)
        out[ahead] = px.reshape(-1, 2)
        return out

    def normalized(self, pixels: np.ndarray) -> np.ndarray:
        """Undistorted normalized coordinates (N, 2) of pixels in front of
        the lens. A fisheye pixel 90 degrees or more off the axis has none:
        use :meth:`rays`."""
        import cv2

        pts = np.asarray(pixels, dtype=np.float64).reshape(-1, 1, 2)
        if self.fisheye:
            rays = self.rays(pts.reshape(-1, 2))
            z = np.maximum(rays[:, 2], 1e-6)
            return rays[:, :2] / z[:, None]
        return cv2.undistortPoints(pts, self.k, self.d).reshape(-1, 2)

    def rays(self, pixels: np.ndarray) -> np.ndarray:
        """Unit directions (N, 3) the pixels see, in the camera frame."""
        pts = np.asarray(pixels, dtype=np.float64).reshape(-1, 2)
        if not self.fisheye:
            xy = self.normalized(pts)
            rays = np.c_[xy, np.ones(len(xy))]
            return rays / np.linalg.norm(rays, axis=1, keepdims=True)
        # The equidistant model inverted by bisection: it grows steadily up
        # to max_theta. (OpenCV's fisheye undistortion stops converging past
        # about 75 degrees, and Newton's method drifts past about 110.)
        k, d = self.k, self.d
        y = (pts[:, 1] - k[1, 2]) / k[1, 1]
        x = (pts[:, 0] - k[0, 2] - k[0, 1] * y) / k[0, 0]
        theta_d = np.hypot(x, y)
        k1, k2, k3, k4 = (float(v) for v in d[:4])
        lo = np.zeros_like(theta_d)
        hi = np.full_like(theta_d, self.max_theta)
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            t2 = mid * mid
            below = mid * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4)))) < theta_d
            lo = np.where(below, mid, lo)
            hi = np.where(below, hi, mid)
        theta = 0.5 * (lo + hi)
        scale = np.ones_like(theta_d)
        moved = theta_d > 1e-12
        scale[moved] = np.sin(theta[moved]) / theta_d[moved]
        return np.stack([x * scale, y * scale, np.cos(theta)], axis=1)

    def board_pose(
        self, object_points: np.ndarray, pixels: np.ndarray
    ) -> np.ndarray | None:
        """The board's pose in the camera (4x4) from its corners, or ``None``.
        A fisheye's corners far off the axis are left out of this estimate:
        the pose is found on the image plane, which they never reach."""
        import cv2

        if len(pixels) < 4:
            return None
        obj = np.asarray(object_points, dtype=np.float64).reshape(-1, 3)
        rays = self.rays(pixels)
        near = rays[:, 2] > np.cos(np.radians(_PLANE_MAX_DEG))
        if near.sum() < 4:
            return None
        obj = obj[near]
        norm = rays[near, :2] / rays[near, 2:]
        ok, rvec, tvec = cv2.solvePnP(
            obj, norm, np.eye(3), None, flags=cv2.SOLVEPNP_IPPE
        )
        if not ok:
            return None
        ok, rvec, tvec = cv2.solvePnP(
            obj,
            norm,
            np.eye(3),
            None,
            rvec,
            tvec,
            useExtrinsicGuess=True,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not ok:
            return None
        out = np.eye(4)
        out[:3, :3] = cv2.Rodrigues(rvec)[0]
        out[:3, 3] = tvec.reshape(3)
        # A degenerate set of corners (nearly in a line) can come back "ok"
        # with NaNs, which would poison every average it joins.
        if not np.all(np.isfinite(out)):
            return None
        # Every corner used is in front of the lens. (The board's origin can
        # be behind it when the board is far off the axis of a wide lens.)
        if np.any(obj @ out[:3, :3].T[:, 2] + out[2, 3] <= 0):
            return None
        return out
