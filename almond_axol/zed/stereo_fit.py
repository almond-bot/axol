"""The head camera's eye-to-eye calibration, fitted on the calibration board.

The ZED SDK turns the shift between the two eyes' images (the disparity) into
distance with the factory's calibration of the pair. That goes slightly off
after the factory: on one ZED X Mini the right eye was turned 0.05 degrees and
its horizontal focal length was off by 0.1%. Under a pixel, but with a 50 mm
baseline the error grows with the square of the distance: 1% too far at 0.5 m,
2.5% at 1.4 m (the floor 3 cm too low), and surfaces tilted by 1 to 2 degrees.

The camera calibration's recordings hold what is needed to measure it: both
eyes' views of a board of known size, at the same moment. :func:`fit` solves
the right eye's turn and horizontal focal scale with each view's board pose
free; :func:`check` measures a fit on views it wasn't made from. The baseline
isn't fitted: board views don't separate it from the board's own size.

:func:`save` writes the result as the OpenCV calibration file the SDK can open
a camera with (``SN<serial>.yml``), and a JSON file beside it with the numbers
and the hash of the factory file it corrects. :func:`calibration_file` finds
it for the camera pipelines; the factory file itself is never changed.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .calibration import SETTINGS_DIR
from .calibration import calibration_path as factory_path

_logger = logging.getLogger(__name__)

DEFAULT_DIR = Path.home() / ".almond" / "zed_stereo"
FORMAT = "almond-zed-stereo"
# The image size the calibration recordings are made at, which the file is for.
SIZE = (1920, 1200)
RESOLUTION = "HD1200"
# Two views count as one moment within this.
PAIR_NS = 2_000_000
MIN_CORNERS = 10
MIN_VIEWS = 12
# More views than this don't sharpen the fit, only slow it.
MAX_VIEWS = 80
# A fit past these isn't wear: something else is wrong (degrees, fraction).
MAX_TURN_DEG = 0.5
MAX_FOCAL = 0.01
# What a fit may leave on the views it wasn't made from: the distance error.
MAX_DISTANCE_ERROR = 0.005


class StereoFitError(ValueError):
    """The correction can't be made; the message says why, for the operator."""


@dataclass(frozen=True)
class Eye:
    """One eye's lens: 3x3 ``k`` and OpenCV distortion ``d``."""

    k: np.ndarray
    d: np.ndarray


@dataclass(frozen=True)
class StereoView:
    """The board seen by both eyes at one moment: the corners' places on the
    board (m) and in each eye's image (px)."""

    board: np.ndarray
    left: np.ndarray
    right: np.ndarray


@dataclass(frozen=True)
class Correction:
    """What to change in the factory's calibration of the right eye."""

    turn: np.ndarray  # rotation vector (rad), applied in the right eye's frame
    focal: float  # its horizontal focal length, as a fraction of the factory's

    def as_dict(self) -> dict[str, Any]:
        return {
            "right_eye_turn_deg": [round(v, 5) for v in np.degrees(self.turn).tolist()],
            "right_eye_focal_x_percent": round(100.0 * self.focal, 5),
        }


NONE = Correction(np.zeros(3), 0.0)


@dataclass(frozen=True)
class Quality:
    """A correction measured on a set of views."""

    views: int
    distance_error: float  # median, as a fraction: positive reads too far
    pixel_error: float  # median distance from where the right eye saw a corner

    def as_dict(self) -> dict[str, Any]:
        return {
            "views": self.views,
            "distance_error_percent": round(100.0 * self.distance_error, 3),
            "pixel_error": round(self.pixel_error, 3),
        }


def _exp(w: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return Rotation.from_rotvec(np.asarray(w, np.float64)).as_matrix()


def pair_views(
    frames: Iterable[Mapping[str, Any]], squares_x: int, square_m: float
) -> list[StereoView]:
    """Both eyes' views of the same moments, from the ``frames`` of a
    calibration package's ``corners_*.json``."""
    left = []
    right = []
    for frame in frames:
        if frame.get("camera") == "head_left":
            left.append(frame)
        elif frame.get("camera") == "head_right":
            right.append(frame)
    if not left or not right:
        return []
    stamps = np.array([f["stamp_ns"] for f in right], np.int64)
    out = []
    for frame in left:
        i = int(np.argmin(np.abs(stamps - frame["stamp_ns"])))
        if abs(int(stamps[i]) - int(frame["stamp_ns"])) > PAIR_NS:
            continue
        common, a, b = np.intersect1d(
            frame["ids"], right[i]["ids"], return_indices=True
        )
        if len(common) < MIN_CORNERS:
            continue
        common = common.astype(int)
        across = squares_x - 1
        board = np.c_[common % across, common // across, np.zeros(len(common))]
        out.append(
            StereoView(
                board * square_m,
                np.asarray(frame["pixels"], np.float64)[a],
                np.asarray(right[i]["pixels"], np.float64)[b],
            )
        )
    return out


def _spread(views: Sequence[StereoView], most: int) -> list[StereoView]:
    if len(views) <= most:
        return list(views)
    picks = np.linspace(0, len(views) - 1, most).round().astype(int)
    return [views[i] for i in picks]


def _project(points: np.ndarray, eye: Eye, focal: float = 0.0) -> np.ndarray:
    import cv2

    k = eye.k
    if focal:
        k = k.copy()
        k[0, 0] *= 1.0 + focal
    px, _ = cv2.projectPoints(points, np.zeros(3), np.zeros(3), k, eye.d)
    return px[:, 0]


def _board_poses(views: Sequence[StereoView], left: Eye) -> list[np.ndarray]:
    """Each view's board pose in the left eye, from that eye alone:
    rotation vector and position."""
    import cv2

    out = []
    for view in views:
        ok, r, t = cv2.solvePnP(view.board, view.left, left.k, left.d)
        if not ok:
            raise StereoFitError("The board's place in a head camera view is unclear.")
        out.append(np.r_[r[:, 0], t[:, 0]])
    return out


def fit(
    views: Sequence[StereoView], left: Eye, right: Eye, stereo: np.ndarray
) -> Correction:
    """The right eye's correction from ``views``. ``stereo`` is the factory's
    pose of the right eye in the left (4x4)."""
    from scipy.optimize import least_squares
    from scipy.sparse import lil_matrix

    if len(views) < MIN_VIEWS:
        raise StereoFitError(
            f"Only {len(views)} moments show the board to both of the head "
            f"camera's lenses. At least {MIN_VIEWS} are needed."
        )
    views = _spread(views, MAX_VIEWS)
    poses = _board_poses(views, left)
    shared = 4
    rows = sum(4 * len(v.board) for v in views)
    pattern = lil_matrix((rows, shared + 6 * len(views)), dtype=np.int8)
    at = 0
    for i, view in enumerate(views):
        n = 2 * len(view.board)
        pattern[at : at + 2 * n, shared + 6 * i : shared + 6 * i + 6] = 1
        pattern[at + n : at + 2 * n, :shared] = 1
        at += 2 * n

    def residuals(x: np.ndarray) -> np.ndarray:
        turned = stereo[:3, :3] @ _exp(x[:3])
        out = []
        for i, view in enumerate(views):
            pose = x[shared + 6 * i : shared + 6 * i + 6]
            points = view.board @ _exp(pose[:3]).T + pose[3:]
            out.append((_project(points, left) - view.left).ravel())
            seen = (points - stereo[:3, 3]) @ turned
            # The focal scale is fitted in percent, near the turns' size.
            out.append((_project(seen, right, x[3] / 100.0) - view.right).ravel())
        return np.concatenate(out)

    x = np.concatenate([np.zeros(shared), *poses])
    # Plain squares first: from far off, the robust loss alone creeps.
    for loss, steps in (("linear", 6), ("huber", 15)):
        x = least_squares(
            residuals,
            x,
            jac_sparsity=pattern,
            loss=loss,
            f_scale=0.5,
            x_scale="jac",
            max_nfev=steps,
        ).x
    found = Correction(x[:3].copy(), float(x[3]) / 100.0)
    turn = math.degrees(float(np.linalg.norm(found.turn)))
    if turn > MAX_TURN_DEG or abs(found.focal) > MAX_FOCAL:
        raise StereoFitError(
            f"The head camera's lenses look {turn:.2f} degrees apart from the "
            "factory calibration, too much to correct. Check the camera for damage."
        )
    return found


def check(
    views: Sequence[StereoView],
    left: Eye,
    right: Eye,
    stereo: np.ndarray,
    correction: Correction = NONE,
) -> Quality:
    """How well ``correction`` fits ``views``: the distance the pair of eyes
    gives the board against the distance its known size gives."""
    import cv2

    if not views:
        raise StereoFitError("No view shows the board to both lenses.")
    turned = stereo[:3, :3] @ _exp(correction.turn)
    t = stereo[:3, 3]
    k = right.k.copy()
    k[0, 0] *= 1.0 + correction.focal
    second = np.c_[turned.T, -turned.T @ t]
    distance = []
    pixels = []
    for view, pose in zip(views, _board_poses(views, left), strict=True):
        known = view.board @ _exp(pose[:3]).T + pose[3:]
        a = cv2.undistortPoints(view.left[:, None], left.k, left.d)[:, 0]
        b = cv2.undistortPoints(view.right[:, None], k, right.d)[:, 0]
        seen = cv2.triangulatePoints(np.eye(3, 4), second, a.T, b.T)
        seen = (seen[:3] / seen[3]).T
        distance.append(
            np.linalg.norm(seen.mean(axis=0)) / np.linalg.norm(known.mean(axis=0)) - 1.0
        )
        px = _project((known - t) @ turned, right, correction.focal)
        pixels.append(np.linalg.norm(px - view.right, axis=1))
    return Quality(
        len(views), float(np.median(distance)), float(np.median(np.concatenate(pixels)))
    )


@dataclass(frozen=True)
class Result:
    """A checked correction, ready for :func:`save`."""

    correction: Correction
    before: Quality  # the factory calibration on the second recording
    after: Quality  # the first recording's fit on the second recording

    def as_dict(self) -> dict[str, Any]:
        return {
            **self.correction.as_dict(),
            "factory": self.before.as_dict(),
            "corrected": self.after.as_dict(),
        }


def measure(
    views_a: Sequence[StereoView],
    views_b: Sequence[StereoView],
    left: Eye,
    right: Eye,
    stereo: np.ndarray,
) -> Result:
    """Fit on Recording A, check on Recording B, then fit on both.

    Raises :class:`StereoFitError` when A's fit doesn't improve B, or leaves
    more than :data:`MAX_DISTANCE_ERROR` on it."""
    first = fit(views_a, left, right, stereo)
    before = check(views_b, left, right, stereo)
    after = check(views_b, left, right, stereo, first)
    if (
        abs(after.distance_error) > MAX_DISTANCE_ERROR
        or after.pixel_error > before.pixel_error
    ):
        raise StereoFitError(
            "The two recordings don't agree on the head camera's lenses, so its "
            "factory calibration stays in use."
        )
    half = MAX_VIEWS // 2
    both = [*_spread(views_a, half), *_spread(views_b, half)]
    return Result(fit(both, left, right, stereo), before, after)


@dataclass(frozen=True)
class Pair:
    """The head camera's factory calibration, as a calibration records it."""

    serial: int
    left: Eye
    right: Eye
    stereo: np.ndarray  # the right eye's pose in the left (4x4, m)


def eye_of(intrinsics: Mapping[str, Any]) -> Eye:
    """An eye's lens from a package's ``intrinsics`` entry."""
    k = np.array(
        [
            [intrinsics["fx"], 0.0, intrinsics["cx"]],
            [0.0, intrinsics["fy"], intrinsics["cy"]],
            [0.0, 0.0, 1.0],
        ],
        np.float64,
    )
    return Eye(k, np.asarray(intrinsics["d"], np.float64))


def measure_corners(
    pair: Pair,
    frames_a: Iterable[Mapping[str, Any]],
    frames_b: Iterable[Mapping[str, Any]],
    squares_x: int,
    square_m: float,
) -> Result:
    """:func:`measure` on the two recordings' detected corners."""
    return measure(
        pair_views(frames_a, squares_x, square_m),
        pair_views(frames_b, squares_x, square_m),
        pair.left,
        pair.right,
        pair.stereo,
    )


def measure_package(folder: Path) -> tuple[Pair, Result]:
    """The correction from a finished calibration's package folder."""
    from ..camera_calibration.file import quaternion_matrix

    try:
        package = json.loads((folder / "package.json").read_text())
        corners = [
            json.loads((folder / f"corners_{name}.json").read_text())["frames"]
            for name in ("A", "B")
        ]
        lenses = package["intrinsics"]
        for key in ("head_left", "head_right"):
            if (lenses[key]["width"], lenses[key]["height"]) != SIZE:
                raise StereoFitError(
                    f"The calibration wasn't recorded at {SIZE[0]} x {SIZE[1]}."
                )
        serial = next(
            int(t["camera_serial"])
            for t in package["transforms"]["calibrated"]
            if t["child"] == "head_camera_left_optical"
        )
        eye = next(
            t
            for t in package["transforms"]["verified_factory"]
            if t["child"] == "head_camera_right_optical"
        )
        stereo = np.eye(4)
        stereo[:3, :3] = quaternion_matrix(eye["rotation_xyzw"])
        stereo[:3, 3] = eye["translation_m"]
        board = package["identity"]["board"]
        pair = Pair(
            serial, eye_of(lenses["head_left"]), eye_of(lenses["head_right"]), stereo
        )
        size = (int(board["squares"][0]), float(board["square_mm"]) / 1000.0)
    except (OSError, KeyError, TypeError, StopIteration, json.JSONDecodeError) as exc:
        raise StereoFitError(
            f"{folder} has no calibration with both of the head camera's lenses."
        ) from exc
    return pair, measure_corners(pair, *corners, *size)


def _matrix(name: str, value: np.ndarray) -> str:
    value = np.atleast_2d(np.asarray(value, np.float64))
    data = ", ".join(repr(float(v)) for v in value.ravel())
    return (
        f"{name}: !!opencv-matrix\n   rows: {value.shape[0]}\n"
        f"   cols: {value.shape[1]}\n   dt: d\n   data: [ {data} ]\n"
    )


def opencv_text(pair: Pair, correction: Correction) -> str:
    """The corrected pair as the SDK's OpenCV calibration file: ``R`` is a
    rotation vector and ``T`` is in millimetres, mapping left to right."""
    from scipy.spatial.transform import Rotation

    turned = pair.stereo[:3, :3] @ _exp(correction.turn)
    k = pair.right.k.copy()
    k[0, 0] *= 1.0 + correction.focal
    return (
        f"%YAML:1.0\n---\nSize: [ {SIZE[0]}, {SIZE[1]} ]\n"
        + _matrix("K_LEFT", pair.left.k)
        + _matrix("K_RIGHT", k)
        + _matrix("D_LEFT", pair.left.d)
        + _matrix("D_RIGHT", pair.right.d)
        + _matrix("R", Rotation.from_matrix(turned.T).as_rotvec()[:, None])
        + _matrix("T", (-1000.0 * turned.T @ pair.stereo[:3, 3])[:, None])
    )


def _sha256(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    draft = path.with_name(path.name + ".tmp")
    draft.write_text(text)
    os.replace(draft, path)


def save(
    pair: Pair,
    result: Result,
    *,
    source: str = "",
    directory: Path | None = None,
    factory_dir: Path = SETTINGS_DIR,
) -> Path:
    """Write the pair's correction; returns the OpenCV file."""
    serial = pair.serial
    folder = DEFAULT_DIR if directory is None else directory
    path = folder / f"SN{int(serial)}.yml"
    note = {
        "format": FORMAT,
        "camera_serial": int(serial),
        "source": source,
        "factory_sha256": _sha256(factory_path(serial, factory_dir)),
        **result.as_dict(),
    }
    # The note first: a file without a matching one isn't used.
    _write(path.with_suffix(".json"), json.dumps(note, indent=2) + "\n")
    _write(path, opencv_text(pair, result.correction))
    return path


def remove(serial: int, directory: Path | None = None) -> bool:
    """Go back to camera ``serial``'s factory calibration. Whether there was
    a correction to remove."""
    path = (DEFAULT_DIR if directory is None else directory) / f"SN{int(serial)}.yml"
    had = path.is_file()
    path.unlink(missing_ok=True)
    path.with_suffix(".json").unlink(missing_ok=True)
    return had


def calibration_file(
    serial: int,
    resolution: str = RESOLUTION,
    *,
    directory: Path | None = None,
    factory_dir: Path = SETTINGS_DIR,
) -> Path | None:
    """Camera ``serial``'s correction for the SDK to open it with, or None.

    None without one, at another resolution than it was measured at, and when
    the factory file isn't the one it corrects (the camera was serviced)."""
    if resolution != RESOLUTION:
        return None
    path = (DEFAULT_DIR if directory is None else directory) / f"SN{int(serial)}.yml"
    try:
        note = json.loads(path.with_suffix(".json").read_text())
        if not path.is_file() or note.get("format") != FORMAT:
            return None
        known = note.get("factory_sha256")
    except (OSError, ValueError, AttributeError):
        return None
    now = _sha256(factory_path(serial, factory_dir))
    if known and now and known != now:
        _logger.warning(
            "Head camera SN%d has another factory calibration than its depth "
            "correction was measured with. Calibrate the cameras again.",
            serial,
        )
        return None
    return path
