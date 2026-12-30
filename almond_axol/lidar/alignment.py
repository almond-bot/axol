"""Line the lidar up with the cameras: its heading, and where the body sits.

``lidar.setup --measure-mount`` finds the lidar's height and tilt from a still
robot. Its heading can't be seen that way, and a degree of it moves what the
lidar sees 4 m away by 7 cm. A robot that drives shows it: the lidar's
odometry and the head camera both measure how the base moved, each in the
base frame as its own mount has it. Where the two frames are turned or shifted
against each other, the same motion reads differently (the hand-eye problem,
``A E = E B``):

- driving straight shows the turn between them,
- turning on the spot shows the shift.

The turn is taken as the lidar's: it sits in a round housing that can be
fitted at any angle, while the body is bolted to the lift. The shift is taken
as the body's: the lidar's place is a hole in the deck. Both go into one file
and the lidar's config, and nothing is saved unless the two halves of the
drive agree (:func:`problems`).

The camera's motion between two frames comes from image features placed by
their depth, solved both ways round (:func:`camera_motion`) so an error in the
depth's scale cancels.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..utils.paths import almond_path
from ..utils.state_files import secure_atomic_write_json, secure_read_text
from .config import LidarMount

FORMAT = "almond-jelly-alignment"
FILENAME = "jelly_alignment.json"

# What a drive needs before it is solved: metres driven and degrees turned
# while the head camera could follow.
MIN_DRIVE_M = 3.0
MIN_TURN_DEG = 180.0
# Frame pairs this far apart in time are compared (s).
PAIR_S = (1.0, 2.0, 3.0)
MIN_PAIRS = 60
# What a result may be (more is a loose mount or a bad drive), and how far
# apart the two halves of the drive may put it.
MAX_TURN_DEG = 6.0
MAX_SHIFT_M = 0.06
MAX_HALVES_DEG = 0.5
MAX_HALVES_M = 0.010
MAX_RESIDUAL_M = 0.015
# How far the head camera may lean against the lidar.
MAX_LEAN_DEG = 2.5

# How exact one pair's motion is: the residuals' scale (m, rad).
_SIGMA_M = 0.006
_SIGMA_RAD = 0.004
# A pair whose two solutions put the camera further apart than this is out (m).
_MAX_TWO_WAY_M = 0.03
_MIN_MATCHES = 40
_MIN_INLIERS = 30
_NEAR_M, _FAR_M = 0.3, 5.0


class AlignmentError(ValueError):
    """The drive can't be used; the message says why, for the operator."""


# -- the head camera's motion -------------------------------------------------


@dataclass(frozen=True)
class Features:
    """One frame's image features that have depth."""

    t: float  # capture time (s, the host's monotonic clock)
    pixels: np.ndarray  # Nx2, on the depth grid
    points: np.ndarray  # Nx3, optical frame (m)
    descriptors: np.ndarray
    k: np.ndarray  # 3x3, of the depth grid


def features(
    t: float,
    gray: np.ndarray,
    depth: np.ndarray,
    k: Sequence[float],
    keep_rows: float = 0.82,
) -> Features:
    """The features of one rectified image. ``k`` is ``fx fy cx cy`` of the
    depth grid. The bottom of the image shows the robot itself, which moves
    with the camera: only the top ``keep_rows`` is used."""
    import cv2

    h, w = depth.shape
    rows, cols = gray.shape
    sift = cv2.SIFT_create(2000, contrastThreshold=0.015)
    points, found = sift.detectAndCompute(gray, None)
    fx, fy, cx, cy = (float(v) for v in k)
    matrix = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    if not points:
        return Features(
            t, np.empty((0, 2)), np.empty((0, 3)), np.empty((0, 128)), matrix
        )
    px = (np.array([p.pt for p in points]) + 0.5) * [w / cols, h / rows] - 0.5
    at = px.round().astype(int).clip(0, [w - 1, h - 1])
    z = np.asarray(depth, np.float64)[at[:, 1], at[:, 0]]
    ok = np.isfinite(z) & (z > _NEAR_M) & (z < _FAR_M) & (px[:, 1] < keep_rows * h)
    px, z = px[ok], z[ok]
    xyz = np.column_stack(((px[:, 0] - cx) * z / fx, (px[:, 1] - cy) * z / fy, z))
    return Features(t, px, xyz, found[ok], matrix)


def camera_motion(a: Features, b: Features) -> np.ndarray | None:
    """Camera ``b``'s pose in camera ``a`` (4x4), or None when the two frames
    don't share enough."""
    import cv2

    if min(len(a.pixels), len(b.pixels)) < _MIN_MATCHES:
        return None
    pairs = cv2.BFMatcher().knnMatch(a.descriptors, b.descriptors, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
    if len(good) < _MIN_MATCHES:
        return None
    ia = [m.queryIdx for m in good]
    ib = [m.trainIdx for m in good]

    def solve(points: np.ndarray, pixels: np.ndarray, k: np.ndarray):
        ok, r, t, inliers = cv2.solvePnPRansac(
            points,
            pixels,
            k,
            None,
            iterationsCount=300,
            reprojectionError=1.2,
            confidence=0.9999,
            flags=cv2.SOLVEPNP_EPNP,
        )
        if not ok or inliers is None or len(inliers) < _MIN_INLIERS:
            return None
        use = inliers[:, 0]
        r, t = cv2.solvePnPRefineLM(points[use], pixels[use], k, None, r, t)
        out = np.eye(4)
        out[:3, :3] = cv2.Rodrigues(r)[0]
        out[:3, 3] = t[:, 0]
        return out

    # Each way round: a depth that reads long makes one move too long and the
    # other too short.
    forward = solve(a.points[ia], b.pixels[ib], b.k)
    back = solve(b.points[ib], a.pixels[ia], a.k)
    if forward is None or back is None:
        return None
    inverse = np.linalg.inv(forward)
    if np.linalg.norm(inverse[:3, 3] - back[:3, 3]) > _MAX_TWO_WAY_M:
        return None
    out = inverse.copy()
    out[:3, 3] = (inverse[:3, 3] + back[:3, 3]) / 2.0
    return out


# -- the solve ----------------------------------------------------------------


@dataclass(frozen=True)
class Pair:
    """The head camera's motion between two moments, in the base frame as
    the robot model has it."""

    t0: float
    t1: float
    motion: np.ndarray


class Track:
    """The base's pose over time, from the lidar."""

    def __init__(self, t: Sequence[float], poses: Sequence[np.ndarray]) -> None:
        from scipy.spatial.transform import Rotation, Slerp

        times, index = np.unique(np.asarray(t, np.float64), return_index=True)
        if len(times) < 2:
            raise AlignmentError(
                "The lidar gave no positions. Check that its map shows in the 3D "
                "view, then try again."
            )
        self.t = times
        self.poses = np.asarray(poses, np.float64)[index]
        self._turn = Slerp(times, Rotation.from_matrix(self.poses[:, :3, :3]))

    def at(self, t: np.ndarray) -> np.ndarray:
        t = np.clip(np.atleast_1d(t), self.t[0], self.t[-1])
        out = np.tile(np.eye(4), (len(t), 1, 1))
        out[:, :3, :3] = self._turn(t).as_matrix()
        for i in range(3):
            out[:, i, 3] = np.interp(t, self.t, self.poses[:, i, 3])
        return out

    def travel(self) -> tuple[float, float]:
        """Metres driven and degrees turned, counted twice a second."""
        at = self.at(np.arange(self.t[0], self.t[-1], 0.5))
        if len(at) < 2:
            return 0.0, 0.0
        step = np.linalg.norm(np.diff(at[:, :2, 3], axis=0), axis=1)
        yaw = np.unwrap(np.arctan2(at[:, 1, 0], at[:, 0, 0]))
        turn = np.abs(np.degrees(np.diff(yaw)))
        # Below these a still robot's noise would count as driving.
        return float(step[step > 0.01].sum()), float(turn[turn > 0.5].sum())


@dataclass(frozen=True)
class Alignment:
    """Where the camera's base frame sits in the lidar's: ``x``, ``y`` (m) and
    ``yaw``, ``pitch``, ``roll`` (degrees), and how well the motions agree."""

    x: float
    y: float
    yaw: float
    pitch: float
    roll: float
    delay_s: float
    residual_m: float
    pairs: int

    def matrix(self) -> np.ndarray:
        from scipy.spatial.transform import Rotation

        out = np.eye(4)
        out[:3, :3] = Rotation.from_euler(
            "ZYX", [self.yaw, self.pitch, self.roll], degrees=True
        ).as_matrix()
        out[0, 3], out[1, 3] = self.x, self.y
        return out


def solve(track: Track, pairs: Sequence[Pair]) -> Alignment:
    """The turn and shift that make the camera's motions the lidar's."""
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation

    if len(pairs) < MIN_PAIRS:
        raise AlignmentError(
            "The head camera could follow too little of the drive. Drive where "
            "there are things to see in front of the robot, in good light."
        )
    t0 = np.array([p.t0 for p in pairs])
    t1 = np.array([p.t1 for p in pairs])
    seen = np.stack([p.motion for p in pairs])

    def errors(x: np.ndarray) -> np.ndarray:
        frame = np.eye(4)
        frame[:3, :3] = Rotation.from_euler("ZYX", x[2:5]).as_matrix()
        frame[:2, 3] = x[:2]
        moved = np.linalg.inv(track.at(t0 + x[5])) @ track.at(t1 + x[5])
        apart = np.linalg.inv(moved @ frame) @ (frame @ seen)
        turn = Rotation.from_matrix(apart[:, :3, :3]).as_rotvec()
        return np.concatenate(
            ((apart[:, :3, 3] / _SIGMA_M).ravel(), (turn / _SIGMA_RAD).ravel())
        )

    fit = least_squares(
        errors, np.zeros(6), loss="soft_l1", x_scale=[0.01] * 5 + [0.02]
    )
    x = fit.x
    left = errors(x)[: 3 * len(pairs)].reshape(-1, 3) * _SIGMA_M
    return Alignment(
        x=float(x[0]),
        y=float(x[1]),
        yaw=math.degrees(x[2]),
        pitch=math.degrees(x[3]),
        roll=math.degrees(x[4]),
        delay_s=float(x[5]),
        residual_m=float(np.median(np.linalg.norm(left, axis=1))),
        pairs=len(pairs),
    )


@dataclass(frozen=True)
class Result:
    """One drive's outcome."""

    lidar_yaw: float  # the lidar's heading (degrees)
    turned: float  # how far that is from what was set (degrees)
    body: tuple[float, float]  # the body's shift on Jelly (m, +x forward, +y left)
    halves_deg: float
    halves_m: float
    fit: Alignment
    driven_m: float
    turned_deg: float

    @property
    def lean_deg(self) -> float:
        """How far the head camera leans against the lidar."""
        return math.hypot(self.fit.pitch, self.fit.roll)


def split(
    fit: Alignment, mount: LidarMount, head: Sequence[float] = (0.0, 0.0, 0.0)
) -> tuple[float, tuple[float, float]]:
    """A fit as the lidar's new heading and the body's shift.

    Turning the lidar where it sits doesn't turn the base about its centre, so
    what is left of the shift is worked out with the lidar already turned. It
    is taken at the ``head`` camera (its place on the base, m): a camera that
    leans a degree would read 2 cm of shift at the floor below it.
    """
    turned = LidarMount(**{**asdict(mount), "yaw": mount.yaw - fit.yaw})
    left = turned.matrix() @ np.linalg.inv(mount.matrix()) @ fit.matrix()
    at = np.asarray(head, np.float64)
    moved = left[:3, :3] @ at + left[:3, 3] - at
    return turned.yaw, (float(moved[0]), float(moved[1]))


def measure(
    track: Track,
    pairs: Sequence[Pair],
    mount: LidarMount,
    body: tuple[float, float] = (0.0, 0.0),
    head: Sequence[float] = (0.0, 0.0, 0.0),
) -> Result:
    """The lidar's heading and the body's shift from one drive. ``body`` is
    the shift the robot model already had while driving, ``head`` where the
    head camera sits on the base."""
    fit = solve(track, pairs)
    yaw, shift = split(fit, mount, head)
    # Every other 10 s of the drive, so each half has straights and turns.
    group = np.array([int(p.t0 // 10.0) % 2 for p in pairs])
    parts = []
    for g in (0, 1):
        some = [p for p, i in zip(pairs, group, strict=True) if i == g]
        parts.append(split(solve(track, some), mount, head))
    (yaw_a, at_a), (yaw_b, at_b) = parts
    driven, turned = track.travel()
    return Result(
        lidar_yaw=yaw,
        turned=yaw - mount.yaw,
        body=(body[0] + shift[0], body[1] + shift[1]),
        halves_deg=abs(yaw_a - yaw_b),
        halves_m=math.dist(at_a, at_b),
        fit=fit,
        driven_m=driven,
        turned_deg=turned,
    )


def problems(result: Result) -> list[str]:
    """Why a result isn't used. Empty: it is."""
    out = []
    if result.driven_m < MIN_DRIVE_M or result.turned_deg < MIN_TURN_DEG:
        out.append(
            f"The robot drove {result.driven_m:.1f} m and turned "
            f"{result.turned_deg:.0f} degrees. It needs {MIN_DRIVE_M:g} m and "
            f"{MIN_TURN_DEG:g} degrees."
        )
    if result.halves_deg > MAX_HALVES_DEG or result.halves_m > MAX_HALVES_M:
        out.append(
            "The two halves of the drive don't agree: "
            f"{result.halves_deg:.2f} degrees and {result.halves_m * 1000:.0f} mm "
            "apart. Drive slower, where there is more to see, and keep people out "
            "of the way."
        )
    if result.fit.residual_m > MAX_RESIDUAL_M:
        out.append(
            "The camera's and the lidar's motions are "
            f"{result.fit.residual_m * 1000:.0f} mm apart. Drive slower and try "
            "again."
        )
    if abs(result.turned) > MAX_TURN_DEG:
        out.append(
            f"The lidar reads {abs(result.turned):.1f} degrees from its set heading. "
            "Set its place with `axol lidar.setup --mount`, then try again."
        )
    if result.lean_deg > MAX_LEAN_DEG:
        out.append(
            f"The head camera leans {result.lean_deg:.1f} degrees against the lidar. "
            "Check that both are fixed firmly, run the camera calibration, then try "
            "again."
        )
    if math.hypot(*result.body) > MAX_SHIFT_M:
        out.append(
            f"The upper body measures {math.hypot(*result.body) * 1000:.0f} mm from "
            "its place on Jelly. Check that it is bolted down, and that the lidar's "
            "place in `axol lidar.setup --mount` is right."
        )
    return out


# -- the file -----------------------------------------------------------------


def path() -> Path:
    return almond_path(FILENAME)


def save(
    result: Result, *, robot_serial: str, measured_at: str, to: Path | None = None
) -> Path:
    """Save the body's shift (the lidar's heading goes into ``lidar.json``)."""
    target = to or path()
    secure_atomic_write_json(
        target,
        {
            "format": FORMAT,
            "version": 1,
            "robot_serial": robot_serial,
            "measured_at": measured_at,
            "body_on_jelly_m": [round(v, 5) for v in result.body],
            "lidar_yaw_deg": round(result.lidar_yaw, 3),
            "evidence": {
                "lidar_turned_deg": round(result.turned, 3),
                "halves_deg": round(result.halves_deg, 3),
                "halves_mm": round(result.halves_m * 1000, 2),
                "driven_m": round(result.driven_m, 2),
                "turned_deg": round(result.turned_deg, 1),
                "lean_deg": round(result.lean_deg, 2),
                "fit": asdict(result.fit),
            },
        },
        sort_keys=False,
    )
    return target


def load(robot_serial: str | None, source: Path | None = None) -> dict[str, Any] | None:
    """The saved alignment for this robot, or None when there is none that can
    be used."""
    source = source or path()
    try:
        doc = json.loads(secure_read_text(source))
        shift = [float(v) for v in doc["body_on_jelly_m"]]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if doc.get("format") != FORMAT or len(shift) != 2:
        return None
    if not robot_serial or doc.get("robot_serial") != robot_serial:
        return None
    if not all(map(math.isfinite, shift)) or math.hypot(*shift) > MAX_SHIFT_M:
        return None
    return doc


def body_shift(
    robot_serial: str | None, source: Path | None = None
) -> tuple[float, float]:
    """Where this robot's upper body sits on Jelly against the model (m)."""
    doc = load(robot_serial, source)
    if doc is None:
        return 0.0, 0.0
    x, y = doc["body_on_jelly_m"]
    return float(x), float(y)


def body_origins(tree: Any, shift: Iterable[float]) -> dict[str, np.ndarray]:
    """The joint origins of a robot model (:class:`UrdfTree`) that move its
    upper body by ``shift`` on Jelly, by joint name. Empty for a robot that
    isn't on Jelly."""
    x, y = shift
    if not (x or y) or not (tree.has_link("root") and tree.has_link("jelly")):
        return {}
    joint = tree.parent_joint.get("root")
    if joint is None:
        return {}
    # In the parent's frame: the lift's stages may be drawn turned.
    turn = tree.fk("jelly", joint.parent, {})[:3, :3]
    origin = joint.origin.copy()
    origin[:3, 3] += turn.T @ np.array([x, y, 0.0])
    return {joint.name: origin}
