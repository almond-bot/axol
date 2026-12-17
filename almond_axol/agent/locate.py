"""Where a station is now, measured with a wrist camera.

The camera sits on the gripper, so what it sees is where the arm works, and
the head camera's and most of the arm's own errors drop out. A :class:`Look`
is what it saw from one pose: depth (several frames averaged), the image, and
where the camera was in the torso frame by the arm's measured joints.

:func:`compare` finds how the station moved between two looks, the one kept
when it was taught and one taken now from nearly the same place: one rigid
motion in the torso frame, by least squares over everything both looks share:

- **Its shape.** Each point of the kept depth has to lie on the surface seen
  now. A flat plate says only its height and tilt. Edges, steps and holes say
  the rest.
- **Its picture.** Corners, holes and print found in both images (SIFT) have to
  be in the same place. They say what a flat plate's shape can't.
- **A printed marker** (:func:`marker_sheet`), when one is stuck on it. Its
  corners are found to a tenth of a pixel and can't be mistaken for others.

**A row of the same things** fits itself again one step further on. So the
search starts from everywhere the robot may have parked (:func:`_starts`), and
every answer is judged by how well depth and picture agree under it
(:class:`_Judge`). Two places that fit about as well are refused. A marker
settles it.

**How sure that is.** The fit's own covariance, with the depth's error counted
once per patch rather than once per pixel (a stereo camera's neighbours err
together). A direction nothing shows keeps the uncertainty of where the robot
parked, :data:`PARKED_M`, so a point that depends on it is refused
(``station.too_loose``), not guessed. :data:`LEAST_M` and :data:`LEAST_RAD` are added:
what no single view tells, such as the mount bending.

What to expect at a point of the station: in 51 simulated re-parkings by 1 to 3
cm and 1 to 2 degrees, a fixture with a wall, a block and a row of parts was
placed to 0.4 mm (median; 0.6 mm in 19 of 20) by shape and picture, and as well
with a 30 mm marker. What a marker adds is that it can't be taken for another
place. On a robot's own recordings the camera's motion between two looks from
one place came out to 0.01 to 0.14 mm. A bare plate is refused.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from ..constants import GRIPPER_TIP_OFFSET
from ..kinematics.arm_ik import exp_rotation
from . import repeat
from .robot import AgentError, RobotTools

_logger = logging.getLogger(__name__)

# Depth frames one look averages, and how long it waits for them (s).
FRAMES = 6
WAIT_S = 6.0
# What a look uses (m): nearer than a wrist camera reads, or so far that a
# millimetre is noise, is left out.
NEAR_M, FAR_M = 0.06, 0.55
# The depth's noise (m) at this distance, growing with its square: measured on
# a robot over a desk. It errs together over patches this wide (m).
NOISE_M, NOISE_AT_M = 0.0005, 0.17
PATCH_M = 0.01
# A picture corner's place in the image (pixels, one standard deviation), and a
# marker's corner's.
CORNER_PX, MARKER_PX = 0.45, 0.15
# The gripper in its tip frame (m): half its width across the jaws and across
# them, and how far past its tip it reaches. What is in there isn't the station.
HAND_M = (0.075, 0.030, 0.008)
# Where the robot parks again and how far it may be turned (one standard
# deviation), and the search's own limits.
PARKED_M, PARKED_RAD = 0.02, math.radians(1.5)
MOST_M, MOST_RAD = 0.12, math.radians(12.0)
# What no fit tells (m, rad): added to every result.
LEAST_M, LEAST_RAD = 0.00018, math.radians(0.03)
# How alike the normals round a point are (1: the same) for it to count.
EVEN = 0.985
# Normals this close (rad) are one face's, and the most faces told apart.
FACE_RAD, MOST_FACES = math.radians(14.0), 8
# The search: points kept of a look, and how far a point may be from its
# surface (m), coarse to fine.
POINTS, SURFACE_POINTS = 3000, 50_000
REACH_M = (0.012, 0.005, 0.003)
# At least this share of the kept shape must be seen again.
SEEN_SHARE = 0.35
# The first search: shifts in steps of this up to that (m) and turns (rad) over
# the station's main face, and how many of the best are followed up.
STEP_M, SPAN_M = 0.006, 0.042
TURNS_RAD = tuple(math.radians(v) for v in (-4.0, -2.0, 0.0, 2.0, 4.0))
FOLLOWED = 4
# What two looks agree by: points compared, and a difference in depth that
# counts as full disagreement (m). Two answers further apart than APART_MM that
# agree within TIE of each other are a tie.
AGREE_POINTS, AGREE_M = 2400, 0.004
APART_MM, TIE = 4.0, 0.015
# Moved this far over its main face (m), a station that the looks say the place
# of agrees worse by at least TIE.
PROBE_M = 0.006
# Both looks' images say the same thing: at least so many corners.
MIN_CORNERS = 8
# A fit takes the ones it starts this near to (m).
CORNER_NEAR_M = 0.008
MARKER_DICT = "DICT_4X4_50"
MARKERS = 50


@dataclass
class Look:
    """What a wrist camera saw from one pose."""

    depth: np.ndarray
    """``(h, w)`` metres, NaN: none."""
    K: np.ndarray
    """Focal lengths and middle of the depth image (pixels)."""
    gray: np.ndarray
    """The image, as many times larger as the camera gives it."""
    T: np.ndarray
    """The camera in the torso frame (x right, y down, z into the image)."""
    T_tip: np.ndarray
    """The gripper's tip in the torso frame then."""
    q: np.ndarray
    """The arm's measured joints."""
    arm: str = "right"

    @property
    def zoom(self) -> float:
        return self.gray.shape[1] / self.depth.shape[1]

    def save(self, path: Path) -> None:
        mm = np.nan_to_num(self.depth * 1e5).clip(0, 4_000_000).astype(np.uint32)
        with path.open("wb") as f:
            np.savez_compressed(
                f, depth=mm, K=self.K, gray=self.gray, T=self.T, T_tip=self.T_tip,
                q=self.q, arm=self.arm,
            )  # fmt: skip

    @classmethod
    def load(cls, path: Path) -> Look:
        try:
            with np.load(path) as d:
                depth = d["depth"].astype(np.float64) / 1e5
                depth[depth <= 0.0] = np.nan
                return cls(
                    depth, d["K"], d["gray"], d["T"], d["T_tip"], d["q"], str(d["arm"])
                )
        except (OSError, ValueError, KeyError) as exc:
            raise AgentError(
                "What the station looked like can't be read. Teach its look again."
            ) from exc


# -- taking one -----------------------------------------------------------------------


@lru_cache(maxsize=8)
def _mounts(path: str, arm: str) -> tuple[np.ndarray, ...]:
    """The wrist camera in ``arm``'s tip frame as the model has it: its depth
    lens, else its frame."""
    from ..scene.posing import SIM_WRIST_LINKS, SLOT_LINKS  # noqa: PLC0415
    from ..scene.urdf_chain import UrdfChain  # noqa: PLC0415

    chain = UrdfChain.load(Path(path))
    out = []
    for links in (SLOT_LINKS, SIM_WRIST_LINKS):
        link = links.get(f"{arm}_arm")
        if link is not None and link in chain.links:
            T = np.asarray(chain.relative(link, f"{arm}_gripper"), np.float64).copy()
            T[:3, 3] -= np.asarray(GRIPPER_TIP_OFFSET, np.float64)
            out.append(T)
    return tuple(out)


def _camera_on_tip(session: Any, arm: str, seen: np.ndarray) -> np.ndarray:
    """The camera in the tip frame: from the model when it agrees with
    ``seen``, where the scene has it now (which the base's pose shakes)."""
    path = getattr(repeat.kinematics(session), "urdf", None)
    if not path:
        try:
            from ..constants import urdf_path  # noqa: PLC0415

            kin = repeat.kinematics(session)
            path = urdf_path(
                kin.robot_model, gripper=kin.gripper, jelly=kin.jelly,
                wrist_camera=kin.wrist_camera,
            )  # fmt: skip
        except Exception:  # noqa: BLE001 - as the scene has it
            return seen
    try:
        mounts = _mounts(str(path), arm)
    except Exception:  # noqa: BLE001 - as the scene has it
        _logger.warning("agent: reading the camera's mount failed", exc_info=True)
        return seen
    near = [T for T in mounts if repeat.apart(T, seen)[0] < 15.0]
    if not near:
        return seen
    return min(near, key=lambda T: repeat.apart(T, seen)[0])


def take(tools: RobotTools, session: Any, arm: str, *, frames: int = FRAMES) -> Look:
    """What ``arm``'s wrist camera sees now, the arm standing still."""
    import cv2  # noqa: PLC0415

    from ..scene import clouds as live_clouds  # noqa: PLC0415

    slot = f"{arm}_arm"
    if slot not in tools.cameras():
        raise AgentError(
            f"The {arm} wrist camera isn't in the 3D scene, so the station can't be "
            "measured. Ask the operator to turn on Scene and check the camera."
        )
    q = repeat.settle(tools, session, arm)

    def newest() -> Any:
        msg = tools._scene.latest_cloud(slot)  # noqa: SLF001
        return None if msg is None else live_clouds.decode_cloud(msg)

    # The first new frame may have been under way while the arm still moved.
    first = newest()
    last = None if first is None else first.seq
    skip, kept = 1, []
    end = tools._clock() + WAIT_S  # noqa: SLF001
    while len(kept) < frames and tools._clock() < end:  # noqa: SLF001
        tools._check()  # noqa: SLF001
        frame = newest()
        if frame is not None and frame.seq != last:
            last = frame.seq
            if skip:
                skip -= 1
            else:
                kept.append(frame)
                continue
        tools._sleep(0.03)  # noqa: SLF001
    if len(kept) < 2:
        raise AgentError(
            f"The {arm} wrist camera doesn't send depth. Ask the operator to check it."
        )
    stack = np.array([f.depth for f in kept], np.float64)
    stack[stack <= 0.0] = np.nan
    seen = np.isfinite(stack).sum(0)
    total = np.nansum(stack, axis=0)
    depth = np.where(seen * 2 > len(kept), total / np.maximum(seen, 1), np.nan)
    loose = np.where(np.isfinite(stack), stack, -np.inf).max(0) - np.where(
        np.isfinite(stack), stack, np.inf
    ).min(0)
    depth[loose > 0.004] = np.nan
    image = cv2.imdecode(np.frombuffer(kept[-1].jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise AgentError("The camera image couldn't be read. Look again.")
    T_tip = repeat.tip_of(session, arm, q)
    T_torso = tools._torso_now()  # noqa: SLF001
    T_cam = np.asarray(kept[-1].T_scene_cam, np.float64)
    if T_torso is not None:
        T_cam = T_torso @ T_cam
    T = T_tip @ _camera_on_tip(session, arm, np.linalg.inv(T_tip) @ T_cam)
    return Look(depth, np.asarray(kept[-1].K), image, T, T_tip, q, arm)


# -- its shape -------------------------------------------------------------------------


@dataclass
class _Cloud:
    points: np.ndarray
    normals: np.ndarray
    sigma: np.ndarray
    """Each point's noise along its normal (m)."""
    kept: np.ndarray
    """The depth pixels they are from (a mask of the image)."""
    seen: np.ndarray
    """Every pixel with depth that isn't the gripper, edges too."""


def _in_hand(look: Look, points: np.ndarray, tool_m: float) -> np.ndarray:
    """Which torso-frame ``points`` are the gripper, or a tool it holds that
    reaches ``tool_m`` past its tip."""
    p = (points - look.T_tip[:3, 3]) @ look.T_tip[:3, :3]
    wide, deep, past = HAND_M
    hand = (np.abs(p[:, 0]) < wide) & (np.abs(p[:, 1]) < deep) & (p[:, 2] > -past)
    if tool_m > 0.0:
        near = np.hypot(p[:, 0], p[:, 1]) < 0.02
        hand |= near & (p[:, 2] > -tool_m - 0.005)
    return hand


def _cloud(look: Look, tool_m: float = 0.0) -> _Cloud:
    """``look``'s points with their normals, without the gripper, edges that
    smear and what is out of range."""
    import cv2  # noqa: PLC0415

    z = look.depth.copy()
    h, w = z.shape
    z[(z < NEAR_M) | (z > FAR_M)] = np.nan
    fx, fy, cx, cy = look.K
    v, u = np.mgrid[0:h, 0:w].astype(np.float64)
    cam = np.stack([(u - cx) / fx * z, (v - cy) / fy * z, z], -1)
    # Normals from means over a few pixels: the depth comes in steps of 1 mm.
    good = np.isfinite(z)
    filled = np.where(good[..., None], cam, 0.0)
    weight = cv2.blur(good.astype(np.float64), (7, 7))
    with np.errstate(all="ignore"):
        smooth = cv2.blur(filled, (7, 7)) / weight[..., None]
        ux = np.full_like(cam, np.nan)
        uy = np.full_like(cam, np.nan)
        ux[:, 4:-4] = smooth[:, 8:] - smooth[:, :-8]
        uy[4:-4] = smooth[8:] - smooth[:-8]
        n = np.cross(ux, uy)
        n /= np.linalg.norm(n, axis=-1, keepdims=True)
        # Where the depth jumps, the camera gives points between the two.
        low = np.where(good, z, np.inf)
        high = np.where(good, z, -np.inf)
        k = np.ones((5, 5), np.uint8)
        jump = cv2.dilate(high, k) - cv2.erode(low, k)
        flat = np.abs(((cam - smooth) * n).sum(-1))
        # A surface's normals agree with those round them; noise doesn't.
        known = np.isfinite(n).all(-1)
        share = cv2.blur(known.astype(np.float64), (9, 9))
        n = cv2.blur(np.where(known[..., None], n, 0.0), (9, 9)) / share[..., None]
        even = np.linalg.norm(n, axis=-1)
        n /= even[..., None]
        steep = np.abs((n * cam).sum(-1)) / np.linalg.norm(cam, axis=-1)
    keep = (
        good
        & (weight > 0.9)
        & known
        & (even > EVEN)
        & (jump < 0.06 * np.nan_to_num(z) + 0.004)
        & (flat < 0.0035)
        & (steep > 0.25)
    )
    R, t = look.T[:3, :3], look.T[:3, 3]
    seen = good.copy()
    hand = _in_hand(look, cam[good] @ R.T + t, tool_m)
    seen[tuple(np.argwhere(good)[hand].T)] = False
    keep &= seen
    points = cam[keep] @ R.T + t
    normals = n[keep] @ R.T
    normals = _faces(normals)
    sigma = NOISE_M * (z[keep] / NOISE_AT_M) ** 2 / steep[keep]
    return _Cloud(points, normals, np.maximum(sigma, 0.0003), keep, seen)


def _groups(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rows of ``values`` that round to the same: each row's group, and how many
    each has."""
    v = np.round(values).astype(np.int64) + (1 << 19)
    key = (v[:, 0] << 40) + (v[:, 1] << 20) + v[:, 2]
    _, group, counts = np.unique(key, return_inverse=True, return_counts=True)
    return group.reshape(-1), counts


def _faces(normals: np.ndarray) -> np.ndarray:
    """``normals`` with those of each flat face made the same. The depth's noise
    tilts each a little its own way, and to a fit that would look like a surface
    that says where a flat plate is along itself."""
    out = normals.copy()
    left = np.ones(len(normals), bool)
    least = max(60, len(normals) // 100)
    for _ in range(MOST_FACES):
        if left.sum() < least:
            break
        rest = normals[left]
        group, counts = _groups(rest * 4.0)
        if counts.max() < least:
            break
        n = rest[group == int(np.argmax(counts))].mean(0)
        n /= np.linalg.norm(n)
        for _again in range(3):
            near = left & (normals @ n > math.cos(FACE_RAD))
            if not near.any():
                break
            n = normals[near].mean(0)
            n /= np.linalg.norm(n)
        near = left & (normals @ n > math.cos(FACE_RAD))
        if not near.any():
            break
        out[near] = n
        left &= ~near
    return out


def _even(cloud: _Cloud, most: int) -> np.ndarray:
    """Indices of about ``most`` of its points that say the most: half spread
    evenly, half so that every way a surface faces counts the same."""
    n = len(cloud.points)
    if n <= most:
        return np.arange(n)
    rng = np.random.default_rng(0)
    even = rng.choice(n, most // 2, replace=False)
    group, counts = _groups(cloud.normals * 2.0)
    p = np.where(counts[group] < 40, 0.0, 1.0 / counts[group])
    if p.sum() <= 0.0:
        return even
    other = rng.choice(
        n, min(most // 2, int((p > 0).sum())), replace=False, p=p / p.sum()
    )
    return np.unique(np.concatenate([even, other]))


# -- its picture ------------------------------------------------------------------------


@dataclass
class _Corners:
    """The same places in both images."""

    was: np.ndarray
    """Where each was (torso frame, m)."""
    pixel: np.ndarray
    """Where it is in the image now (depth-image pixels)."""
    now: np.ndarray
    """The same as a torso-frame point, by the depth now (NaN: no depth)."""
    sigma_px: np.ndarray
    marker: np.ndarray
    """Whether it is a marker's corner."""


def _points_at(look: Look, pixels: np.ndarray, plane_px: int = 3) -> np.ndarray:
    """Torso-frame points at ``pixels`` (of the depth image, with fractions),
    by the plane of the depth round each (NaN: none)."""
    h, w = look.depth.shape
    fx, fy, cx, cy = look.K
    out = np.full((len(pixels), 3), np.nan)
    for i, (x, y) in enumerate(pixels):
        c, r = int(round(x)), int(round(y))
        if not (plane_px <= c < w - plane_px and plane_px <= r < h - plane_px):
            continue
        box = (
            slice(r - plane_px, r + plane_px + 1),
            slice(c - plane_px, c + plane_px + 1),
        )
        z = look.depth[box]
        good = np.isfinite(z)
        if good.sum() < 0.7 * z.size or np.ptp(z[good]) > 0.012:
            continue
        # 1 / depth is linear over a plane's image.
        v, u = np.mgrid[box].astype(np.float64)
        A = np.column_stack([u[good] - x, v[good] - y, np.ones(good.sum())])
        sol, *_ = np.linalg.lstsq(A, 1.0 / z[good], rcond=None)
        if sol[2] <= 0.0:
            continue
        d = 1.0 / sol[2]
        out[i] = [(x - cx) / fx * d, (y - cy) / fy * d, d]
    return out @ look.T[:3, :3].T + look.T[:3, 3]


def _pixel(look: Look, full: np.ndarray) -> np.ndarray:
    """Image pixels as depth-image pixels."""
    return (np.asarray(full, np.float64).reshape(-1, 2) + 0.5) / look.zoom - 0.5


def markers_in(gray: np.ndarray) -> dict[int, np.ndarray]:
    """The printed markers in an image: each number's four corners (image
    pixels, clockwise from its top left)."""
    import cv2  # noqa: PLC0415

    book = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, MARKER_DICT))
    how = cv2.aruco.DetectorParameters()
    how.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    how.cornerRefinementWinSize = 4
    how.cornerRefinementMaxIterations = 60
    how.cornerRefinementMinAccuracy = 0.005
    corners, ids, _ = cv2.aruco.ArucoDetector(book, how).detectMarkers(gray)
    if ids is None:
        return {}
    return {
        int(i): np.asarray(c, np.float64).reshape(4, 2)
        for i, c in zip(np.asarray(ids).reshape(-1), corners)
    }


def _plane_points(look: Look, corners: np.ndarray) -> np.ndarray | None:
    """A marker's corners (depth-image pixels) as torso-frame points on the
    plane of all the depth on and round it, or None when that isn't flat."""
    h, w = look.depth.shape
    middle = corners.mean(0)
    half = float(np.abs(corners - middle).max())
    for grow in (2.5, 1.6, 1.0):
        x0, y0 = np.maximum(np.floor(middle - grow * half), 0).astype(int)
        x1, y1 = np.minimum(np.ceil(middle + grow * half), [w - 1, h - 1]).astype(int)
        v, u = np.mgrid[y0 : y1 + 1, x0 : x1 + 1].astype(np.float64)
        z = look.depth[y0 : y1 + 1, x0 : x1 + 1]
        good = np.isfinite(z)
        if good.sum() < 60:
            continue
        A = np.column_stack([u[good], v[good], np.ones(good.sum())])
        inverse = 1.0 / z[good]
        keep = np.ones(len(A), bool)
        sol = np.zeros(3)
        for _ in range(6):
            sol, *_ = np.linalg.lstsq(A[keep], inverse[keep], rcond=None)
            off = np.abs(1.0 / (A @ sol) - z[good])
            keep = off < max(0.0015, 2.5 * float(np.median(off[keep])))
        if keep.mean() < 0.85 and grow > 1.0:
            continue
        d = 1.0 / (np.column_stack([corners, np.ones(4)]) @ sol)
        if np.any(~np.isfinite(d)) or np.any(d <= 0.0):
            return None
        fx, fy, cx, cy = look.K
        cam = np.column_stack(
            [(corners[:, 0] - cx) / fx * d, (corners[:, 1] - cy) / fy * d, d]
        )
        return cam @ look.T[:3, :3].T + look.T[:3, 3]
    return None


def _shared_markers(was: Look, now: Look) -> tuple[_Corners | None, list[int]]:
    a, b = markers_in(was.gray), markers_in(now.gray)
    rows_w, rows_p, rows_n, ids = [], [], [], []
    for i in sorted(set(a) & set(b)):
        there = _plane_points(was, _pixel(was, a[i]))
        here_px = _pixel(now, b[i])
        here = _plane_points(now, here_px)
        if there is None:
            continue
        rows_w.append(there)
        rows_p.append(here_px)
        rows_n.append(np.full((4, 3), np.nan) if here is None else here)
        ids.append(i)
    if not ids:
        return None, []
    n = 4 * len(ids)
    return _Corners(
        np.concatenate(rows_w), np.concatenate(rows_p), np.concatenate(rows_n),
        np.full(n, MARKER_PX / now.zoom), np.ones(n, bool),
    ), ids  # fmt: skip


def _shared_corners(was: Look, now: Look, tool_m: float) -> _Corners | None:
    """Corners and print that look the same in both images. Some are another of
    the same kind: each fit takes those near where it starts."""
    import cv2  # noqa: PLC0415

    sift = cv2.SIFT_create(nfeatures=1500, contrastThreshold=0.02)

    def found(look: Look) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        keys, what = sift.detectAndCompute(look.gray, None)
        if what is None or len(keys) < MIN_CORNERS:
            return None
        px = _pixel(look, np.array([k.pt for k in keys]))
        at = _points_at(look, px)
        ok = np.isfinite(at).all(1)
        ok[ok] &= ~_in_hand(look, at[ok], tool_m)
        return px[ok], at[ok], what[ok]

    a, b = found(was), found(now)
    if a is None or b is None or min(len(a[0]), len(b[0])) < MIN_CORNERS:
        return None
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(a[2], b[2], k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
    if len(good) < MIN_CORNERS:
        return None
    i = np.array([m.queryIdx for m in good])
    j = np.array([m.trainIdx for m in good])
    there, here, px = a[1][i], b[1][j], b[0][j]
    near = np.linalg.norm(there - here, axis=1) < MOST_M * 1.5
    there, here, px = there[near], here[near], px[near]
    n = len(there)
    if n < MIN_CORNERS:
        return None
    sigma = np.full(n, CORNER_PX / now.zoom * 2.0)
    return _Corners(there, px, here, sigma, np.zeros(n, bool))


def rigid(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The rigid motion (4x4) that brings points ``a`` nearest to ``b``."""
    ca, cb = a.mean(0), b.mean(0)
    U, _, Vt = np.linalg.svd((a - ca).T @ (b - cb))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return repeat.pose(cb - R @ ca, R)


def _likely(M: np.ndarray, where: np.ndarray) -> bool:
    """Whether a station moves like that when the robot parks again."""
    shift = float(np.linalg.norm(M[:3, :3] @ where + M[:3, 3] - where))
    angle = repeat.apart(M, np.eye(4))[1]
    return shift <= MOST_M and math.radians(angle) <= MOST_RAD


# -- the fit ----------------------------------------------------------------------------


@dataclass
class Motion:
    """How a station moved between two looks."""

    M: np.ndarray
    """4x4, torso frame: where a point of it is now is ``M`` times where it
    was."""
    cov: np.ndarray
    """6x6 (m, rad) about :attr:`about`."""
    about: np.ndarray
    by: list[str] = field(default_factory=list)
    """What it was found by: ``shape``, ``picture``, ``marker N``."""
    seen: float = 0.0
    """The share of the kept shape that was seen again."""
    off_mm: float = 0.0
    """How far the shape is off the surface after it (median, mm)."""
    corners: int = 0

    def at(self, where: Any) -> float:
        """How far off ``where`` may be (m, one standard deviation)."""
        from .station import shift_at  # noqa: PLC0415

        return shift_at(self.cov, self.about, where)

    def blind(self) -> str | None:
        """Which way nothing says where it is, in words, or None."""
        values, axes = np.linalg.eigh(self.cov[:3, :3])
        if math.sqrt(values[-1]) < 0.004:
            return None
        axis = np.abs(axes[:, -1])
        return ("forward or back", "sideways", "up or down")[int(np.argmax(axis))]


def _tukey(r: np.ndarray, c: float) -> np.ndarray:
    w = np.clip(1.0 - (r / c) ** 2, 0.0, None)
    return w * w


def compare(
    was: Look,
    now: Look,
    *,
    start: np.ndarray | None = None,
    tool_m: float = 0.0,
    parked: tuple[float, float] = (PARKED_M, PARKED_RAD),
) -> Motion:
    """How what ``was`` shows moved, as ``now`` shows it (see the module docs).
    ``start`` is a first guess, ``tool_m`` how far a held tool reaches past the
    gripper's tip (it moves with the camera, so it is left out). Raises when the
    two don't show the same thing."""
    from scipy.spatial import cKDTree  # noqa: PLC0415

    a, b = _cloud(was, tool_m), _cloud(now, tool_m)
    if len(a.points) < 400 or len(b.points) < 400:
        raise AgentError(
            "The wrist camera has too little depth there. Look from 15 to 30 cm, "
            "not at something clear or shiny."
        )
    marks, ids = _shared_markers(was, now)
    picture = _shared_corners(was, now, tool_m)
    about = a.points.mean(0)
    starts = [np.eye(4) if start is None else np.asarray(start, np.float64)]
    if marks is not None:
        both = np.isfinite(marks.now).all(1)
        if both.sum() >= 4:
            M = rigid(marks.was[both], marks.now[both])
            if _likely(M, about):
                starts.append(M)
    whole = b
    if len(b.points) > SURFACE_POINTS:
        some = np.random.default_rng(0).choice(len(b.points), SURFACE_POINTS, False)
        b = _Cloud(b.points[some], b.normals[some], b.sigma[some], b.kept, b.seen)
    tree = cKDTree(b.points)
    judge = _Judge(was, now, a, whole)
    if marks is None or len(starts) == 1:
        starts += _starts(judge, a, starts[0], parked)
    else:
        # A marker is what it says it is: the search starts there.
        starts = starts[1:2]
    found: list[tuple[float, Motion]] = []
    for first in starts:
        if any(_same(first, m.M, about) for _, m in found):
            continue  # the search already ended there
        motion = _fit(a, b, tree, now, marks, picture, first, about, parked)
        if motion is None or motion.seen < SEEN_SHARE:
            continue
        if any(_same(motion.M, m.M, about) for _, m in found):
            continue
        found.append((float(judge.agrees(motion.M[None])[0]), motion))
    if not found:
        raise AgentError(
            "The wrist camera doesn't see there what it saw when the station was "
            "taught. Check that the robot stands within about 4 cm and 4 degrees of "
            "where it did, that nothing covers the station, and look again."
        )
    found.sort(key=lambda f: -f[0])
    _logger.debug(
        "agent: places found %s", [(round(f[0], 3), f[1].seen) for f in found]
    )
    if marks is None and len(found) > 1 and found[0][0] - found[1][0] < TIE:
        off = repeat.apart(found[0][1].M @ _at(about), found[1][1].M @ _at(about))[0]
        raise AgentError(
            f"The station looks the same {off:.0f} mm further on, so it can't be told "
            "which is right. Put a printed marker on it and teach its look again, or "
            "look from where its ends are in view."
        )
    best = found[0]
    motion = best[1]
    motion.cov = motion.cov + _unseen(judge, a, motion, best[0], parked[0])
    motion.by = [f"marker {i}" for i in ids] + ["shape"]
    if picture is not None:
        motion.by.append("picture")
        motion.corners = int(_near(picture, motion.M, 0.004).sum())
    return motion


def _near(c: _Corners, M: np.ndarray, within: float) -> np.ndarray:
    """Which corners ``M`` brings to within ``within`` (m) of where they are."""
    return np.linalg.norm(c.was @ M[:3, :3].T + M[:3, 3] - c.now, axis=1) < within


def _at(p: np.ndarray) -> np.ndarray:
    return repeat.pose(p, np.eye(3))


def _same(a: np.ndarray, b: np.ndarray, about: np.ndarray) -> bool:
    mm, deg = repeat.apart(a @ _at(about), b @ _at(about))
    return mm < APART_MM and deg < 1.5


class _Judge:
    """How well the looks agree when the station moved by some ``M``: what the
    first saw against the second, and the other way round."""

    def __init__(self, was: Look, now: Look, a: _Cloud, b: _Cloud) -> None:
        import cv2  # noqa: PLC0415

        size = was.depth.shape[::-1]

        def small(look: Look) -> np.ndarray:
            grey = cv2.resize(look.gray, size, interpolation=cv2.INTER_AREA)
            return cv2.GaussianBlur(grey.astype(np.float32), (0, 0), 1.5)

        greys = small(was), small(now)
        self._sides = [
            (*_telling(was, a, greys[0]), now, greys[1]),
            (*_telling(now, b, greys[1]), was, greys[0]),
        ]

    def agrees(self, Ms: np.ndarray, thin: int = 1) -> np.ndarray:
        """For each of ``Ms`` (``(n, 4, 4)``): 1 for the same depth everywhere,
        plus half the pictures' correlation."""
        out = np.empty(len(Ms))
        for k, M in enumerate(Ms):
            out[k] = np.mean(
                [
                    _seen_in(side, G, thin)
                    for side, G in zip(self._sides, (M, np.linalg.inv(M)), strict=True)
                ]
            )
        return out


def _telling(
    look: Look, cloud: _Cloud, grey: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Points to judge by and their grey: half anywhere, half where the picture
    or the shape changes."""
    import cv2  # noqa: PLC0415

    rough = np.abs(cv2.Laplacian(grey, cv2.CV_32F, ksize=5))
    rough = cv2.blur(rough, (9, 9))[cloud.seen]
    at = np.argwhere(cloud.seen)
    rng = np.random.default_rng(1)
    n = len(at)
    half = min(AGREE_POINTS // 2, n)
    some = rng.choice(n, half, replace=False)
    most = np.argsort(rough)[-max(half, n // 8) :]
    most = rng.choice(most, min(half, len(most)), replace=False)
    v, u = at[rng.permutation(np.concatenate([some, most]))].T
    fx, fy, cx, cy = look.K
    z = look.depth[v, u]
    cam = np.column_stack([(u - cx) / fx * z, (v - cy) / fy * z, z])
    return cam @ look.T[:3, :3].T + look.T[:3, 3], grey[v, u]


def _seen_in(side: tuple[Any, ...], M: np.ndarray, thin: int) -> float:
    """How well points moved by ``M`` agree with the look they are put into."""
    points, greys, look, grey = side
    p, g = points[::thin], greys[::thin]
    fx, fy, cx, cy = look.K
    h, w = look.depth.shape
    T = np.linalg.inv(look.T) @ M
    cam = p @ T[:3, :3].T + T[:3, 3]
    z = np.maximum(cam[:, 2], 1e-3)
    u = np.rint(fx * cam[:, 0] / z + cx).astype(int)
    v = np.rint(fy * cam[:, 1] / z + cy).astype(int)
    ok = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    if ok.mean() < SEEN_SHARE:
        return -1.0
    r = look.depth[v[ok], u[ok]] - z[ok]
    there = np.isfinite(r)
    if there.sum() < 50:
        return -1.0
    # All of it a little nearer or further is left to the fit.
    level = float(np.clip(np.median(r[there]), -0.008, 0.008))
    off = np.full(len(r), 0.5)  # no depth there says a little against it
    off[there] = np.minimum(np.abs(r[there] - level) / AGREE_M, 1.0)
    x, y = g[ok], grey[v[ok], u[ok]]
    x, y = x - x.mean(), y - y.mean()
    size = math.sqrt(float((x * x).sum()) * float((y * y).sum()))
    alike = float((x * y).sum()) / size if size > 1e-6 else 0.0
    return 1.0 - float(off.mean()) + 0.5 * alike


def _main_face(a: _Cloud) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The way most of a look's surface faces, and two ways along it."""
    group, counts = _groups(a.normals * 3.0)
    n = a.normals[group == int(np.argmax(counts))].mean(0)
    n /= np.linalg.norm(n)
    u = np.cross(n, [0.0, 0.0, 1.0] if abs(n[2]) < 0.9 else [1.0, 0.0, 0.0])
    u /= np.linalg.norm(u)
    return n, u, np.cross(n, u)


def _unseen(
    judge: _Judge, a: _Cloud, motion: Motion, score: float, parked: float
) -> np.ndarray:
    """What to add to a fit's covariance for the ways the station could as well
    be moved, by trying: the fit itself takes noise for a hold."""
    _, u, v = _main_face(a)
    out = np.zeros((6, 6))
    for turn in np.arange(8) * math.pi / 8.0:
        way = math.cos(turn) * u + math.sin(turn) * v
        tries = np.array([_shifted(motion.M, way * d) for d in (PROBE_M, -PROBE_M)])
        if float(judge.agrees(tries).max()) > score - TIE:
            out[:3, :3] += np.outer(way, way) * parked**2
    return out


def _shifted(M: np.ndarray, by: np.ndarray) -> np.ndarray:
    out = M.copy()
    out[:3, 3] += by
    return out


def _starts(
    judge: _Judge, a: _Cloud, first: np.ndarray, parked: tuple[float, float]
) -> list[np.ndarray]:
    """Where the search starts from: the best of every shift and turn over the
    station's main face that the robot may have parked off by."""
    n, u, v = _main_face(a)
    about = a.points.mean(0)
    span = min(SPAN_M, 2.5 * parked[0])
    steps = np.arange(-math.ceil(span / STEP_M), math.ceil(span / STEP_M) + 1) * STEP_M
    tries = []
    for t in TURNS_RAD:
        if abs(t) > 3.0 * parked[1]:
            continue
        R = exp_rotation(n * t)
        turned = repeat.pose(about - R @ about, R)
        for x in steps:
            for y in steps:
                if math.hypot(x, y) <= span + 1e-9:
                    M = turned.copy()
                    M[:3, 3] += u * x + v * y
                    tries.append(M @ first)
    Ms = np.array(tries)
    score = judge.agrees(Ms, thin=4)
    out: list[np.ndarray] = []
    for k in np.argsort(-score):
        if len(out) >= FOLLOWED or score[k] < 0.0:
            break
        if all(repeat.apart(Ms[k] @ _at(about), m @ _at(about))[0] > 8.0 for m in out):
            out.append(Ms[k])
    return out


def _fit(
    a: _Cloud,
    b: _Cloud,
    tree: Any,
    now: Look,
    marks: _Corners | None,
    picture: _Corners | None,
    first: np.ndarray,
    about: np.ndarray,
    parked: tuple[float, float],
) -> Motion | None:
    """Least squares from ``first``, or None when it ends nowhere."""
    use = _even(a, POINTS)
    p, n_p, s_p = a.points[use], a.normals[use], a.sigma[use]
    prior = np.diag([1.0 / parked[0] ** 2] * 3 + [1.0 / parked[1] ** 2] * 3)
    M = first.copy()
    corner_sets = [] if marks is None else [marks]
    if picture is not None:
        near = _near(picture, first, CORNER_NEAR_M)
        if near.sum() >= MIN_CORNERS:
            corner_sets.append(
                _Corners(
                    picture.was[near], picture.pixel[near], picture.now[near],
                    picture.sigma_px[near], picture.marker[near],
                )
            )  # fmt: skip
    R_cam, t_cam = now.T[:3, :3], now.T[:3, 3]
    fx, fy, cx, cy = now.K
    H = prior.copy()
    share = off = 0.0
    for reach in REACH_M:
        for _ in range(10 if reach > 0.01 else 6):
            q = p @ M[:3, :3].T + M[:3, 3]
            turned = n_p @ M[:3, :3].T
            far, near = tree.query(q, distance_upper_bound=reach)
            ok = np.isfinite(far)
            near = np.where(ok, near, 0)
            ok &= (turned * b.normals[near]).sum(1) > 0.7
            if ok.sum() < 200:
                return None
            normal = b.normals[near[ok]]
            r = ((q[ok] - b.points[near[ok]]) * normal).sum(1)
            sigma = np.hypot(s_p[ok], b.sigma[near[ok]])
            # Off by more than its noise and half the reach is another surface.
            w = _tukey(r, max(3.5 * float(np.median(sigma)), 0.35 * reach)) / sigma**2
            # What the pixels say together: as many as there are patches.
            patches = len(_groups(q[ok] / PATCH_M)[1])
            w *= min(1.0, patches / max(1.0, float((w > 0.0).sum())))
            lever = q[ok] - about
            J = np.column_stack([normal, np.cross(lever, normal)])
            H = prior + (J * w[:, None]).T @ J
            g = (J * w[:, None]).T @ r
            # The prior pulls toward where the search started.
            g = g + prior @ _between(first, M, about)
            for c in corner_sets:
                x = c.was @ M[:3, :3].T + M[:3, 3]
                cam = (x - t_cam) @ R_cam
                z = np.maximum(cam[:, 2], 1e-3)
                rx = fx * cam[:, 0] / z + cx - c.pixel[:, 0]
                ry = fy * cam[:, 1] / z + cy - c.pixel[:, 1]
                size = np.hypot(rx, ry)
                most = max(6.0 * float(c.sigma_px[0]), fx * reach / float(np.median(z)))
                w = _tukey(size, most) / c.sigma_px**2
                du = (
                    np.column_stack([fx / z, np.zeros_like(z), -fx * cam[:, 0] / z**2])
                    @ R_cam.T
                )
                dv = (
                    np.column_stack([np.zeros_like(z), fy / z, -fy * cam[:, 1] / z**2])
                    @ R_cam.T
                )
                for d, res in ((du, rx), (dv, ry)):
                    J = np.column_stack([d, np.cross(x - about, d)])
                    H = H + (J * w[:, None]).T @ J
                    g = g + (J * w[:, None]).T @ res
            step = -np.linalg.solve(H, g)
            turn = exp_rotation(step[3:])
            D = repeat.pose(about + step[:3] - turn @ about, turn)
            M = D @ M
            if np.abs(step[:3]).max() < 1e-5 and np.abs(step[3:]).max() < 3e-5:
                break
        share, off = float(ok.mean()), float(np.median(np.abs(r)))
    if not _likely(M, about):
        return None
    cov = np.linalg.inv(H) + np.diag([LEAST_M**2] * 3 + [LEAST_RAD**2] * 3)
    # A fit worse than the noise explains is less sure than it says.
    usual = 0.67 * float(np.median(np.hypot(s_p, s_p)))
    cov *= max(1.0, off / usual) ** 2
    return Motion(M, cov, about, [], share, off * 1000.0)


def _between(a: np.ndarray, b: np.ndarray, about: np.ndarray) -> np.ndarray:
    """From ``a`` to ``b`` as a shift and a turn about ``about``."""
    from ..kinematics.arm_ik import rotation_vector  # noqa: PLC0415

    D = b @ np.linalg.inv(a)
    return np.r_[D[:3, :3] @ about + D[:3, 3] - about, rotation_vector(D[:3, :3])]


def join(motions: list[Motion]) -> Motion:
    """What several looks say together: each counts as sure as it is."""
    if len(motions) == 1:
        return motions[0]
    about = np.mean([m.about for m in motions], axis=0)
    base = motions[0].M
    H, g = np.zeros((6, 6)), np.zeros(6)
    for m in motions:
        # Each one's covariance about the shared middle.
        r = about - m.about
        A = np.eye(6)
        A[:3, 3:] = -np.array([[0, -r[2], r[1]], [r[2], 0, -r[0]], [-r[1], r[0], 0]])
        info = np.linalg.inv(A @ m.cov @ A.T)
        H += info
        g += info @ _between(base, m.M, about)
    step = np.linalg.solve(H, g)
    turn = exp_rotation(step[3:])
    M = repeat.pose(about + step[:3] - turn @ about, turn) @ base
    by = list(dict.fromkeys(b for m in motions for b in m.by))
    return Motion(
        M, np.linalg.inv(H) + np.diag([LEAST_M**2] * 3 + [LEAST_RAD**2] * 3), about, by,
        min(m.seen for m in motions), max(m.off_mm for m in motions),
        sum(m.corners for m in motions),
    )  # fmt: skip


def shape_says(look: Look, tool_m: float = 0.0) -> Motion:
    """How well a look like this one alone will find the station again."""
    return compare(look, replace(look), tool_m=tool_m)


# -- the marker to print ------------------------------------------------------------------


def marker_sheet(path: Path, numbers: list[int], size_mm: float) -> Path:
    """A page (A4, 600 dpi; ``.pdf`` or ``.png``) with the markers ``numbers``,
    each ``size_mm`` wide over its black square, with their white border, number
    and a line to check the print by."""
    import cv2  # noqa: PLC0415
    from PIL import Image, ImageDraw, ImageFont  # noqa: PLC0415

    if not numbers or not all(0 <= n < MARKERS for n in numbers):
        raise AgentError(f"Markers are numbered 0 to {MARKERS - 1}.")
    if not 15.0 <= size_mm <= 120.0:
        raise AgentError("A marker is 15 to 120 mm wide.")
    dpi = 600
    px = lambda mm: int(round(mm / 25.4 * dpi))  # noqa: E731
    page = Image.new("L", (px(210.0), px(297.0)), 255)
    draw = ImageDraw.Draw(page)
    font = ImageFont.load_default(px(3.0))
    book = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, MARKER_DICT))
    border = max(4.0, size_mm / 5.0)
    cell = size_mm + 2.0 * border
    across = max(1, int(180.0 // (cell + 4.0)))
    if math.ceil(len(numbers) / across) * (cell + 8.0) > 250.0:
        raise AgentError("That many markers don't fit on a page. Print fewer at once.")
    for k, number in enumerate(numbers):
        x = 15.0 + (k % across) * (cell + 4.0)
        y = 15.0 + (k // across) * (cell + 8.0)
        image = cv2.aruco.generateImageMarker(book, number, px(size_mm))
        page.paste(Image.fromarray(image), (px(x + border), px(y + border)))
        draw.rectangle([px(x), px(y), px(x + cell), px(y + cell)], outline=200, width=2)
        draw.text((px(x), px(y + cell + 1.0)), f"{number}", fill=0, font=font)
    y = 280.0
    draw.line([px(15.0), px(y), px(115.0), px(y)], fill=0, width=px(0.3))
    for x in (15.0, 115.0):
        draw.line([px(x), px(y - 2.0), px(x), px(y + 2.0)], fill=0, width=px(0.3))
    draw.text((px(120.0), px(y - 2.0)), "100 mm. Print at 100%.", fill=0, font=font)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    page.save(path, dpi=(dpi, dpi), resolution=float(dpi))
    return path
