"""Keep the head camera's floor on the floor.

The head camera's pose comes from the URDF and the measured lift height. On a
real robot that chain is off by a few centimetres and a degree or two (the
lift's reading, the column, the deck), and a camera 9 cm higher than the model
says puts the whole floor, and everything on it, 9 cm too low: half the floor
then lands below ``z = 0`` and the lidar map's floor.

The floor itself fixes this. The base frame's ``z = 0`` is the floor under the
robot, so a large horizontal plane the camera sees near ``z = 0`` is the
floor. :class:`FloorAnchor` fits that plane in the base frame each frame
(RANSAC on a few thousand depth points), on the pose the URDF and the lift
give, and keeps a small rigid correction ``C`` (a height offset plus a tilt
about the floor point under the camera) that moves the plane onto ``z = 0``.

The correction belongs to the torso, not to the camera: the head camera and
the arms hang off the same column, so what puts the camera 9 cm higher puts
the arms 9 cm higher too. The scene applies ``C`` to every link on the torso
(:attr:`almond_axol.scene.posing.RobotPoser.body_fix`):

``T_base_link_corrected = C @ T_base_link``

so the head camera, the arms and the wrist cameras keep the places the URDF
gives them on one another. Moving the camera alone would put the floor right
and shift everything the camera sees against the arms by the same ``C``: a
table 5 cm too high for the gripper, and the arms outside their own mask.
Where the camera really sits on the torso is a separate question, which the
camera calibration answers (:mod:`almond_axol.camera_calibration`).

The correction is the mean of the first ``SETTLE_FITS`` fits, then follows
new fits slowly (``SMOOTHING``): the column doesn't move while the lift holds,
so a fit that differs from the last is mostly noise, and a correction that
followed it would tilt the whole view a little every frame. It is kept while
the floor is out of view. It is only trusted inside ``MAX_OFFSET_M`` and
``MAX_TILT_DEG``: past that the plane is something else (a low table, a
ramp), and the frame is fused uncorrected. A lift move larger than
``LIFT_RESET`` restarts the fit: the next fit replaces the correction instead
of nudging it. Until that fit comes the correction stays as it was. Dropping
it would move the camera by the whole correction for those frames, and they
would fuse the table a few centimetres off and carve what was there.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# Only points this close to the model's floor are candidates (m).
SEARCH_M = 0.25
# Largest correction accepted: height (m) and tilt (deg).
MAX_OFFSET_M = 0.20
MAX_TILT_DEG = 6.0
# A plane must hold this many points, and this share of the candidates.
MIN_INLIERS = 1500
MIN_SHARE = 0.25
# Distance from the plane that counts as on it (m).
INLIER_M = 0.015
# Points farther than this from the camera (horizontally) aren't used (m).
MAX_RANGE_M = 3.5
# Fits averaged before the correction settles, and the weight of a new fit
# after that.
SETTLE_FITS = 20
SMOOTHING = 0.03
# Lift change (fraction of travel) that restarts the fit.
LIFT_RESET = 0.02
SAMPLES = 6000
ITERATIONS = 60


@dataclass(frozen=True, slots=True)
class FloorFit:
    """One frame's floor plane in the (uncorrected) base frame."""

    normal: np.ndarray
    """Unit normal, pointing up."""
    height: float
    """The plane's height under the camera (m): ``z`` of the plane at the
    camera's ``x, y``."""
    inliers: int


def fit_floor(
    points: np.ndarray,
    cam_xy: np.ndarray,
    *,
    rng: np.random.Generator | None = None,
) -> FloorFit | None:
    """The floor plane among base-frame ``points`` ``(n, 3)``, or None.

    Candidates are points within ``SEARCH_M`` of ``z = 0`` and within
    ``MAX_RANGE_M`` of the camera. The plane must be within ``MAX_TILT_DEG``
    of level and hold ``MIN_INLIERS`` points and ``MIN_SHARE`` of the
    candidates.
    """
    p = np.asarray(points, np.float64).reshape(-1, 3)
    near = np.abs(p[:, 2]) < SEARCH_M
    near &= np.hypot(p[:, 0] - cam_xy[0], p[:, 1] - cam_xy[1]) < MAX_RANGE_M
    cand = p[near]
    if len(cand) < MIN_INLIERS:
        return None
    rng = rng or np.random.default_rng(0)
    if len(cand) > SAMPLES:
        cand = cand[rng.choice(len(cand), SAMPLES, replace=False)]
    cos_max = math.cos(math.radians(MAX_TILT_DEG))
    # All hypotheses at once: one plane per random triple of candidates.
    tri = rng.integers(0, len(cand), size=(ITERATIONS, 3))
    a = cand[tri[:, 0]]
    n = np.cross(cand[tri[:, 1]] - a, cand[tri[:, 2]] - a)
    norm = np.sqrt(np.einsum("ij,ij->i", n, n))
    ok = norm >= 1e-9
    n = n[ok] / norm[ok, None]
    a = a[ok]
    n *= np.where(n[:, 2] < 0, -1.0, 1.0)[:, None]
    level = n[:, 2] >= cos_max
    n, a = n[level], a[level]
    if not len(n):
        return None
    d = -np.einsum("ij,ij->i", n, a)
    # Distance of every candidate to every plane, per axis (no matrix product).
    x, y, z = (cand[:, i : i + 1] for i in range(3))
    dist = x * n[:, 0] + y * n[:, 1] + z * n[:, 2] + d
    counts = np.count_nonzero(np.abs(dist) < INLIER_M, axis=0)
    best = int(np.argmax(counts))
    best_count = int(counts[best])
    if best_count == 0:
        return None
    share = best_count / len(cand)
    scaled = best_count * (int(near.sum()) / len(cand))
    if scaled < MIN_INLIERS or share < MIN_SHARE:
        return None
    # Refine with a least-squares fit to the inliers.
    inl = cand[np.abs(dist[:, best]) < INLIER_M]
    centre = inl.mean(axis=0)
    _u, _s, vt = np.linalg.svd(inl - centre, full_matrices=False)
    n = vt[2]
    if n[2] < 0:
        n = -n
    if n[2] < cos_max:
        return None
    d = -float(n @ centre)
    # Height of the plane at the camera's x, y.
    height = -(n[0] * cam_xy[0] + n[1] * cam_xy[1] + d) / n[2]
    return FloorFit(n, float(height), int(scaled))


def correction(fit: FloorFit, cam_xy: np.ndarray) -> np.ndarray:
    """The 4x4 base-frame correction that puts ``fit``'s plane on ``z = 0``.

    It rotates the plane's normal onto ``+z`` about the plane's point under
    the camera, then lowers that point to ``z = 0``.
    """
    n = fit.normal / np.linalg.norm(fit.normal)
    z = np.array([0.0, 0.0, 1.0])
    axis = np.cross(n, z)
    s, c = float(np.linalg.norm(axis)), float(n @ z)
    R = np.eye(3)
    if s > 1e-12:
        k = axis / s
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        ang = math.atan2(s, c)
        R = np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K
    pivot = np.array([cam_xy[0], cam_xy[1], fit.height])
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = pivot - R @ pivot - np.array([0.0, 0.0, fit.height])
    return T


class FloorAnchor:
    """The running floor correction from one head camera (see the module
    docs): the torso's pose over the base."""

    def __init__(self) -> None:
        self.offset = 0.0
        """Running height correction (m): added to the torso's ``z``."""
        self.tilt = np.zeros(2)
        """Running tilt correction: the plane normal's ``x, y`` (rad, small)."""
        self.fits = 0
        self.lift: float | None = None
        self._held = False

    @property
    def active(self) -> bool:
        return self.fits > 0 or self._held

    def reset(self) -> None:
        self.offset = 0.0
        self.tilt = np.zeros(2)
        self.fits = 0
        self._held = False

    def restart(self) -> None:
        """Start the fit again, keeping the correction until the next fit
        replaces it (the lift moved)."""
        self._held = self.active
        self.fits = 0

    def matrix(self, cam_xy: np.ndarray) -> np.ndarray:
        """The current correction as a 4x4 (identity before the first fit)."""
        if not self.active:
            return np.eye(4)
        nx, ny = self.tilt
        n = np.array([nx, ny, 1.0])
        n /= np.linalg.norm(n)
        return correction(FloorFit(n, -self.offset, 0), cam_xy)

    def update(
        self,
        points_base: np.ndarray,
        cam_xy: np.ndarray,
        lift: float | None = None,
    ) -> bool:
        """Fit this frame's floor and fold it into the running correction.

        ``points_base`` are the frame's depth points in the uncorrected base
        frame. Returns whether the frame showed a usable floor.
        """
        if lift is not None:
            if self.lift is not None and abs(lift - self.lift) > LIFT_RESET:
                self.restart()
            self.lift = lift
        fit = fit_floor(points_base, cam_xy)
        if fit is None:
            return False
        tilt = np.degrees(math.acos(min(1.0, float(fit.normal[2]))))
        if abs(fit.height) > MAX_OFFSET_M or tilt > MAX_TILT_DEG:
            return False
        nxy = fit.normal[:2] / fit.normal[2]
        if not self.fits:
            self.offset, self.tilt = -fit.height, nxy.copy()
        else:
            w = max(1.0 / (self.fits + 1), SMOOTHING)
            self.offset += w * (-fit.height - self.offset)
            self.tilt = self.tilt + w * (nxy - self.tilt)
        self.fits += 1
        return True
