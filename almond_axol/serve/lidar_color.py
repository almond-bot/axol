"""Color the live lidar scan with the overhead camera's image.

Each scan's points (base frame, see :mod:`.lidar_link`) are projected into
the overhead camera's latest image, and each point that lands in the image
takes the color there. Points outside the camera's view, or hidden from it
behind nearer points, stay uncolored, and the viewer draws them as before.

What it needs:

- The image: Jog's video relay owns the cameras, and publishes a small, slow
  preview of the overhead camera's left eye (:mod:`almond_axol.video.preview`)
  that runs only while this module asks for it.
- Where the camera is: the ``head_camera_left_optical`` link of the robot's
  URDF, relative to its ``floor`` link (the base frame's origin, on the floor
  under the centre of the base). The camera rides the lift, so its height
  follows the Jog session's live lift height.
- The lens: the ZED SDK's calibration file for the camera's serial
  (``/usr/local/zed/settings/SN<serial>.conf``), scaled to the preview's
  size. The preview is the sensor's unrectified image, so its distortion is
  applied too.
- Timing: each scan spans ~0.1 s. The camera frame exposed nearest the
  middle of the scan is used (both clocks are the host's monotonic clock).
"""

from __future__ import annotations

import configparser
import functools
import logging
import math
import threading
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..lidar.config import pose_matrix
from ..video import preview as camera_preview

_logger = logging.getLogger(__name__)

CAMERA_LINK = "head_camera_left_optical"
BASE_LINKS = ("floor", "jelly", "cart")
LIFT_JOINT = "lift"

# A scan point closer than this to the camera plane isn't colored (m).
MIN_DEPTH = 0.1
# Occlusion test: points are binned into image cells this many pixels wide,
# and a point farther than ``near * OCCLUSION_RATIO + OCCLUSION_MARGIN``
# behind its cell's nearest point is hidden from the camera.
OCCLUSION_CELL_PX = 6
OCCLUSION_RATIO = 1.2
OCCLUSION_MARGIN = 0.25
# A camera frame within this of the middle of the scan is used; otherwise the
# newest frame, if it's within STALE_S.
NEAREST_TOLERANCE_S = 0.12
STALE_S = 0.5
# With no frame for this long while asking, the camera has stopped.
STOPPED_S = 3.0

# ZED SDK calibration sections by the resolution names the camera settings use.
_ZED_SECTIONS = {
    "HD1200": ("FHD1200", "HD1200"),
    "HD1080": ("FHD", "HD1080"),
    "SVGA": ("SVGA",),
}
_ZED_DIMS = {"HD1200": (1920, 1200), "HD1080": (1920, 1080), "SVGA": (960, 600)}
ZED_SETTINGS_DIR = Path("/usr/local/zed/settings")

# Status lines (shown beside the Camera color switch).
WAITING = "waiting"
LIVE = "live"
UNAVAILABLE = "unavailable"
START_JOG = "Start Teleop to see camera colors."
WAITING_CAMERA = "Waiting for the overhead camera…"
CAMERA_STOPPED = "The overhead camera stopped sending images. Restart Teleop."
NO_POSE = "Camera color isn't available on this robot model."


class CalibrationError(Exception):
    """The camera's calibration can't be read; ``str`` is the operator's line."""


# -- the lens ---------------------------------------------------------------


@dataclass(frozen=True)
class CameraIntrinsics:
    """A pinhole camera with OpenCV's lens distortion (k1, k2, p1, p2, k3..k6).

    Pixel ``(0, 0)`` is the centre of the top-left pixel.
    """

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    dist: tuple[float, ...] = (0.0,) * 8

    def scaled(self, width: int, height: int) -> CameraIntrinsics:
        """The same lens on an image resized to ``width`` x ``height``."""
        sx, sy = width / self.width, height / self.height
        return CameraIntrinsics(
            width,
            height,
            self.fx * sx,
            self.fy * sy,
            (self.cx + 0.5) * sx - 0.5,
            (self.cy + 0.5) * sy - 0.5,
            self.dist,
        )


# OpenCV's order for the rational lens model the ZED SDK calibrates.
_DIST_KEYS = ("k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6")


def read_zed_intrinsics(
    serial: int,
    resolution: str,
    eye: str = "left",
    directory: Path | None = None,
) -> CameraIntrinsics:
    """The factory lens calibration of a ZED camera at a capture resolution."""
    path = (directory or ZED_SETTINGS_DIR) / f"SN{int(serial)}.conf"
    if not path.exists():
        raise CalibrationError(
            "No calibration file for the overhead camera. Open it once with ZED "
            "Explorer, then restart Teleop."
        )
    parser = configparser.ConfigParser()
    try:
        parser.read_string(path.read_text())
    except (OSError, configparser.Error) as exc:
        raise CalibrationError(
            "Can't read the overhead camera's calibration file. Run `sudo axol "
            "provision`, then restart Teleop."
        ) from exc
    side = "RIGHT" if eye == "right" else "LEFT"
    for name in _ZED_SECTIONS.get(resolution, (resolution,)):
        section = f"{side}_CAM_{name}"
        if parser.has_section(section):
            values = parser[section]
            width, height = _ZED_DIMS.get(resolution, (0, 0))
            # The SDK keeps each eye's distortion in its own section
            # ([LEFT_DISTO] / [RIGHT_DISTO], [DISTO] for a mono camera); a
            # resolution section may carry it too.
            terms = values
            if not any(k in values for k in _DIST_KEYS):
                for name in (f"{side}_DISTO", "DISTO"):
                    if parser.has_section(name):
                        terms = parser[name]
                        break
            try:
                dist = tuple(float(terms.get(k, "0")) for k in _DIST_KEYS)
                return CameraIntrinsics(
                    width,
                    height,
                    float(values["fx"]),
                    float(values["fy"]),
                    float(values["cx"]),
                    float(values["cy"]),
                    dist,
                )
            except (KeyError, ValueError) as exc:
                raise CalibrationError(
                    "The overhead camera's calibration file is incomplete."
                ) from exc
    raise CalibrationError(
        f"The overhead camera's calibration file has no {resolution} entry."
    )


def _radial(dist: tuple[float, ...], r2: np.ndarray) -> np.ndarray:
    k1, k2, _p1, _p2, k3, k4, k5, k6 = dist
    num = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
    den = 1 + r2 * (k4 + r2 * (k5 + r2 * k6))
    return num / den


@functools.lru_cache(maxsize=8)
def max_valid_r2(dist: tuple[float, ...]) -> float:
    """Largest squared normalized radius where the distortion still spreads out.

    Past it, a wide lens's polynomial folds back and would put points from
    far outside the view into the image.
    """
    r = np.linspace(0.0, 4.0, 4001)
    rd = r * _radial(dist, r * r)
    bad = np.nonzero((np.diff(rd) <= 0) | ~np.isfinite(rd[1:]))[0]
    limit = r[bad[0]] if len(bad) else r[-1]
    return float(limit * limit)


def project(
    xyz_cam: np.ndarray, lens: CameraIntrinsics, distorted: bool = True
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pixel ``(u, v)`` of camera-frame points (z forward), and which land.

    A point lands when it is in front of the camera, inside the lens's valid
    range and inside the image.
    """
    x, y, z = xyz_cam[:, 0], xyz_cam[:, 1], xyz_cam[:, 2]
    front = z > MIN_DEPTH
    safe = np.where(front, z, 1.0)
    xn, yn = x / safe, y / safe
    r2 = xn * xn + yn * yn
    if distorted and any(lens.dist):
        ok = front & (r2 < max_valid_r2(lens.dist))
        radial = _radial(lens.dist, r2)
        _k1, _k2, p1, p2 = lens.dist[:4]
        xd = xn * radial + 2 * p1 * xn * yn + p2 * (r2 + 2 * xn * xn)
        yd = yn * radial + p1 * (r2 + 2 * yn * yn) + 2 * p2 * xn * yn
    else:
        ok = front
        xd, yd = xn, yn
    u = lens.fx * xd + lens.cx
    v = lens.fy * yd + lens.cy
    ok &= (u >= -0.5) & (u < lens.width - 0.5) & (v >= -0.5) & (v < lens.height - 0.5)
    return u, v, ok


def visible(u: np.ndarray, v: np.ndarray, depth: np.ndarray, width: int) -> np.ndarray:
    """Which landed points the camera sees: not far behind a nearer point."""
    if len(depth) == 0:
        return np.zeros(0, dtype=bool)
    cols = width // OCCLUSION_CELL_PX + 1
    cell = (np.round(v).astype(np.int64) // OCCLUSION_CELL_PX) * cols + (
        np.round(u).astype(np.int64) // OCCLUSION_CELL_PX
    )
    near = np.full(int(cell.max()) + 1, np.inf)
    np.minimum.at(near, cell, depth)
    return depth <= near[cell] * OCCLUSION_RATIO + OCCLUSION_MARGIN


def colorize(
    xyz_base: np.ndarray,
    cam_from_base: np.ndarray,
    lens: CameraIntrinsics,
    image: np.ndarray,
    distorted: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """``(rgb, mask)``: each point's color in ``image``, and which got one.

    ``cam_from_base`` is the 4x4 transform from the base frame to the camera's
    optical frame; ``image`` is ``(height, width, 3)`` uint8 RGB matching
    ``lens``. Uncolored points get black in ``rgb``.
    """
    n = len(xyz_base)
    rgb = np.zeros((n, 3), dtype=np.uint8)
    if n == 0:
        return rgb, np.zeros(0, dtype=bool)
    rot = cam_from_base[:3, :3].astype(np.float32)
    trans = cam_from_base[:3, 3].astype(np.float32)
    xyz_cam = xyz_base.astype(np.float32) @ rot.T + trans
    u, v, ok = project(xyz_cam, lens, distorted)
    idx = np.nonzero(ok)[0]
    seen = visible(u[idx], v[idx], xyz_cam[idx, 2], lens.width)
    idx = idx[seen]
    iu = np.clip(np.round(u[idx]).astype(np.int64), 0, lens.width - 1)
    iv = np.clip(np.round(v[idx]).astype(np.int64), 0, lens.height - 1)
    rgb[idx] = image[iv, iu, :3]
    mask = np.zeros(n, dtype=bool)
    mask[idx] = True
    return rgb, mask


# -- where the camera is ------------------------------------------------------


@dataclass(frozen=True)
class _Joint:
    name: str
    kind: str
    parent: str
    child: str
    origin: np.ndarray
    axis: np.ndarray
    mimic: tuple[str, float, float] | None


def _floats(text: str | None, default: str) -> list[float]:
    return [float(v) for v in (text or default).split()]


class UrdfChain:
    """Forward kinematics of a URDF's fixed, prismatic and revolute joints, in NumPy.

    Enough to place a link (a camera) that hangs from a lift or rides an arm.
    Revolute and continuous joints turn about their axis by the angle in
    ``q`` (radians); a joint missing from ``q`` is taken at zero. Mimic joints
    follow the joint they mimic.
    """

    def __init__(self, xml: str) -> None:
        root = ET.fromstring(xml)
        self.joints: dict[str, _Joint] = {}
        self._by_child: dict[str, _Joint] = {}
        for el in root.findall("joint"):
            origin = el.find("origin")
            xyz = _floats(origin.get("xyz") if origin is not None else None, "0 0 0")
            rpy = _floats(origin.get("rpy") if origin is not None else None, "0 0 0")
            axis_el = el.find("axis")
            axis = np.array(
                _floats(axis_el.get("xyz") if axis_el is not None else None, "1 0 0")
            )
            mimic_el = el.find("mimic")
            mimic = None
            if mimic_el is not None:
                mimic = (
                    str(mimic_el.get("joint")),
                    float(mimic_el.get("multiplier", "1")),
                    float(mimic_el.get("offset", "0")),
                )
            joint = _Joint(
                str(el.get("name")),
                str(el.get("type")),
                str(el.find("parent").get("link")),  # type: ignore[union-attr]
                str(el.find("child").get("link")),  # type: ignore[union-attr]
                pose_matrix(*xyz, *rpy),
                axis / (np.linalg.norm(axis) or 1.0),
                mimic,
            )
            self.joints[joint.name] = joint
            self._by_child[joint.child] = joint
        self.links = {str(el.get("name")) for el in root.findall("link")}

    @classmethod
    def load(cls, path: Path) -> UrdfChain:
        return cls(Path(path).read_text())

    @staticmethod
    def _rotation(axis: np.ndarray, angle: float) -> np.ndarray:
        """4x4 rotation by ``angle`` (rad) about the unit ``axis`` (Rodrigues)."""
        x, y, z = axis
        k = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
        out = np.eye(4)
        out[:3, :3] = (
            np.eye(3) + math.sin(angle) * k + (1.0 - math.cos(angle)) * (k @ k)
        )
        return out

    def _value(self, joint: _Joint, q: dict[str, float]) -> float:
        if joint.mimic is not None:
            source, mult, offset = joint.mimic
            return q.get(source, 0.0) * mult + offset
        return q.get(joint.name, 0.0)

    def world(self, link: str, q: dict[str, float] | None = None) -> np.ndarray:
        """4x4 pose of ``link`` in the tree's root frame."""
        q = q or {}
        out = np.eye(4)
        seen = set()
        while link in self._by_child:
            if link in seen:
                raise ValueError(f"the URDF's joints loop at {link}")
            seen.add(link)
            joint = self._by_child[link]
            local = joint.origin.copy()
            if joint.kind == "prismatic":
                shift = np.eye(4)
                shift[:3, 3] = joint.axis * self._value(joint, q)
                local = local @ shift
            elif joint.kind in ("revolute", "continuous"):
                angle = self._value(joint, q)
                if angle:
                    local = local @ self._rotation(joint.axis, angle)
            out = local @ out
            link = joint.parent
        return out

    def relative(
        self, link: str, base: str, q: dict[str, float] | None = None
    ) -> np.ndarray:
        """4x4 pose of ``link`` in ``base``'s frame."""
        return np.linalg.inv(self.world(base, q)) @ self.world(link, q)


class CameraMount:
    """The camera's pose in the base frame, for the lift's live height."""

    def __init__(
        self,
        chain: UrdfChain,
        travel: float,
        camera: str = CAMERA_LINK,
        lift_joint: str = LIFT_JOINT,
    ) -> None:
        if camera not in chain.links:
            raise LookupError(f"the URDF has no {camera} link")
        base = next((b for b in BASE_LINKS if b in chain.links), None)
        if base is None:
            raise LookupError("the URDF has no floor or base link")
        self.camera = camera
        self.base = base
        self.travel = travel if lift_joint in chain.joints else 0.0
        self._lift_joint = lift_joint
        self._chain = chain
        self._cache: tuple[float, np.ndarray] | None = None

    def base_from_camera(self, raised: float | None) -> np.ndarray:
        """``T_base_camera`` with the lift at ``raised`` (fraction, 1 = top).

        An unknown height (None) is taken as fully raised, as the 3D view
        draws it.
        """
        r = 1.0 if raised is None else min(max(float(raised), 0.0), 1.0)
        q = round((1.0 - r) * self.travel, 4)
        cached = self._cache
        if cached is not None and cached[0] == q:
            return cached[1]
        pose = self._chain.relative(self.camera, self.base, {self._lift_joint: q})
        self._cache = (q, pose)
        return pose


def _travel_from_xml(path: Path, joint: str = LIFT_JOINT) -> float:
    root = ET.fromstring(Path(path).read_text())
    for el in root.findall("joint"):
        if el.get("name") == joint:
            limit = el.find("limit")
            if limit is not None:
                return float(limit.get("upper", "0"))
    return 0.0


def robot_camera_mount() -> CameraMount:
    """The overhead camera's mount on this host's robot (its URDF)."""
    from ..constants import AxolModel, urdf_path
    from ..settings import resolve_gripper, resolve_jelly_design, resolve_robot_model

    model = resolve_robot_model()
    mobile = model is AxolModel.MOBILE
    path = urdf_path(
        model,
        gripper=resolve_gripper(None) if mobile else "parallel",
        jelly=resolve_jelly_design(None) if mobile else "standard",
    )
    return CameraMount(UrdfChain.load(path), _travel_from_xml(path))


# -- per scan -----------------------------------------------------------------


def _jog_lift_raised() -> float | None:
    from ..jog.session import active_session

    session = active_session()
    getter = getattr(session, "lift_raised", None)
    return getter() if getter is not None else None


class LidarColorizer:
    """Colors scans with the overhead camera while someone asks for colors.

    :meth:`color` is called once per scan from the lidar thread; it keeps the
    camera's preview open while it's called and reports how it went in
    :meth:`status`. :meth:`release` closes the preview at once.
    """

    def __init__(
        self,
        *,
        preview_state: Callable[
            [], camera_preview.PreviewState
        ] = camera_preview.current,
        mount_factory: Callable[[], CameraMount] = robot_camera_mount,
        intrinsics: Callable[..., CameraIntrinsics] = read_zed_intrinsics,
        lift_raised: Callable[[], float | None] = _jog_lift_raised,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._preview_state = preview_state
        self._mount_factory = mount_factory
        self._intrinsics = intrinsics
        self._lift_raised = lift_raised
        self._clock = clock
        self._lock = threading.Lock()
        self._mount: CameraMount | None = None
        self._mount_error: str | None = None
        self._lens: tuple[tuple[Any, ...], CameraIntrinsics] | None = None
        self._lens_error: tuple[tuple[Any, ...], str] | None = None
        self._source: Any = None
        self._asked_at: float | None = None
        self._last_frame_at: float | None = None
        self._state = WAITING
        self._message: str | None = WAITING_CAMERA

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {"state": self._state, "message": self._message}

    def _set(self, state: str, message: str | None) -> None:
        with self._lock:
            self._state, self._message = state, message

    def release(self) -> None:
        source, self._source = self._source, None
        self._asked_at = None
        self._last_frame_at = None
        if source is not None:
            try:
                source.release()
            except Exception:  # noqa: BLE001 - the relay may be gone
                pass
        self._set(WAITING, WAITING_CAMERA)

    def _camera_mount(self) -> CameraMount | None:
        if self._mount is None and self._mount_error is None:
            try:
                self._mount = self._mount_factory()
            except Exception as exc:  # noqa: BLE001 - shown to the operator
                _logger.info("lidar colors: no camera pose: %s", exc)
                self._mount_error = NO_POSE
        return self._mount

    def _lens_for(self, source: Any) -> CameraIntrinsics | None:
        key = (
            source.serial,
            source.resolution,
            source.eye,
            source.width,
            source.height,
        )
        if self._lens is not None and self._lens[0] == key:
            return self._lens[1]
        if self._lens_error is not None and self._lens_error[0] == key:
            return None
        try:
            full = self._intrinsics(source.serial, source.resolution, source.eye)
        except CalibrationError as exc:
            self._lens_error = (key, str(exc))
            return None
        lens = full.scaled(source.width, source.height)
        self._lens = (key, lens)
        return lens

    def _frame(self, source: Any, target: float) -> tuple[np.ndarray, float] | None:
        try:
            image, cap = source.read_nearest(target, NEAREST_TOLERANCE_S)
        except LookupError:
            try:
                image, cap = source.read_latest()
            except Exception:  # noqa: BLE001 - nothing yet, or closed
                return None
            if abs(cap - target) > STALE_S:
                return None
        except Exception:  # noqa: BLE001 - nothing yet, or closed
            return None
        return np.asarray(image), cap

    def color(
        self, xyz_base: np.ndarray, stamp: float, duration: float
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """``(rgb, mask)`` for one scan's base-frame points, or None for none."""
        state = self._preview_state()
        source = state.source if state.status == camera_preview.READY else None
        if source is not self._source:
            if self._source is not None:
                try:
                    self._source.release()
                except Exception:  # noqa: BLE001 - the relay may be gone
                    pass
            self._source = source
            self._asked_at = None
            self._last_frame_at = None
        if source is None:
            if state.status == camera_preview.STARTING:
                self._set(WAITING, WAITING_CAMERA)
            elif state.status == camera_preview.FAILED:
                self._set(UNAVAILABLE, state.message)
            else:
                self._set(UNAVAILABLE, START_JOG)
            return None
        mount = self._camera_mount()
        if mount is None:
            self._set(UNAVAILABLE, self._mount_error)
            return None
        lens = self._lens_for(source)
        if lens is None:
            self._set(UNAVAILABLE, self._lens_error[1] if self._lens_error else None)
            return None
        now = self._clock()
        try:
            source.request()
        except Exception:  # noqa: BLE001 - the relay may be gone
            return None
        if self._asked_at is None:
            self._asked_at = now
        found = self._frame(source, stamp + duration / 2)
        if found is None:
            since = (
                self._last_frame_at
                if self._last_frame_at is not None
                else self._asked_at
            )
            if now - since > STOPPED_S:
                self._set(UNAVAILABLE, CAMERA_STOPPED)
            elif self._last_frame_at is None:
                self._set(WAITING, WAITING_CAMERA)
            return None
        image, _cap = found
        if image.shape[:2] != (lens.height, lens.width):
            return None
        self._last_frame_at = now
        try:
            raised = self._lift_raised()
        except Exception:  # noqa: BLE001 - the session may be stopping
            raised = None
        cam_from_base = np.linalg.inv(mount.base_from_camera(raised))
        rgb, mask = colorize(
            xyz_base, cam_from_base, lens, image, distorted=not source.rectified
        )
        self._set(LIVE, None)
        return rgb, mask
