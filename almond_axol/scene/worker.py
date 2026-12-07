"""The scene worker: stereo pairs plus robot poses in, SCN1 voxel chunks out.

:class:`SceneWorkerHandle` is what the serve side (:mod:`almond_axol.serve.scene_link`)
holds. It runs a :class:`SceneEngine` in a subprocess (``mode="process"``, the
default: depth and fusion stay off the serve process's GIL) or in a thread
(``mode="thread"``, for tests and tools). Both modes behave the same.

Handle API
──────────
All methods are thread-safe and none blocks for long unless noted.

It implements the ``SceneWorker`` protocol of :mod:`almond_axol.serve.scene_link`
(the hub builds it with no arguments) and adds a few extras.

``SceneWorkerHandle(*, urdf=None, mode="process", lods=(0,), options=None)``
    ``urdf``: the robot's URDF path (None: the ``"urdf"`` a depth source's
    ``shm_meta`` names at the first ``start``, else this host's model from
    the settings). ``lods``: the levels of detail produced for every change
    (the hub wants LOD 0 only and builds LOD 1 itself).
    ``options``: :class:`EngineOptions` fields as a dict (voxel size, voxel
    budget, stereo backend, ``calib_dir``, ``autosave``...).
``start(sources: list[DepthSourceSpec]) -> None``
    Start the worker if needed and use these depth cameras. Called again on
    a running handle it switches cameras and keeps the fused scene (an empty
    list keeps the worker and its scene, idle).
``stop() -> None``
    Stop the worker. The scene is dropped (and autosaved first, if set).
``running -> bool``
``feed(batch: FeedBatch) -> None``
    Forward joint and base samples (:func:`almond_axol.scene.feed.read_batch`,
    ~10 Hz). Cheap: one pipe send.
``take_updates() -> list[bytes]``
    SCN1 messages produced since the last call, at every LOD in ``lods``:
    changed chunks (whole-chunk replace, with versions), deletes, and a clear
    (flags ``1|2``) after a reset or a new epoch. With the fine level on
    (``EngineOptions.fine``), also LOD -1 messages: the 1 cm octants near the
    grippers that are shown, and an LOD -1 delete when one is withdrawn
    (:mod:`almond_axol.scene.fine`). Never blocks.
``take_live() -> list[bytes]``
    Live view messages (:mod:`almond_axol.scene.live`) since the last call:
    a setup when the head camera's grid changes, then its newest frame.
    Never blocks.
``snapshot(lod: int | None = None, timeout=2.0) -> list[bytes]``
    The whole scene for a new viewer: at each LOD (or only ``lod``), the first
    message flagged replace-all (a clear if the scene is empty), then the shown
    fine octants (with ``lod`` None or -1). Blocks for a worker round trip.
``pick(origin, direction, timeout=1.0) -> PickHit | None``
    Ray from ``origin`` along ``direction`` (scene frame) against the full-
    resolution scene. None for a miss or a timeout. Blocks for a round trip.
``reset() -> None``
    Clear the scene and bump its epoch (a clear message follows). Once it
    returns, ``take_updates`` returns nothing fused before the reset.
``set_paused(on: bool) -> None``
    Stop or resume fusing; the scene is kept.
``set_pose_lost(lost: bool) -> None``
    The lidar localizer lost the robot (or found it again). Frames are not
    fused while lost.
``status() -> dict``
    The latest status, ready for the scene socket's ``status`` message (add
    ``"type": "status"``): ``state``, ``message``, ``frame``, ``epoch``,
    ``mapEpoch``, ``voxel``, ``chunk``, ``voxels``, ``memoryMB``, ``pose``,
    ``cameras`` (section 3.3 of the plan), plus ``cameraPoses`` (as
    :meth:`camera_poses`), ``sessionS`` (seconds since the scene's session
    started, the clock ``seen`` counts in), ``backend``, ``frameMs`` (the
    last frame's fusion time, fine level included), ``fineVoxel`` (the fine
    level's cell size, or None when it is off), ``fineMs`` and ``fine``
    (``{"voxels", "chunks", "shown", "memoryMB"}``; ``memoryMB`` above
    includes it).
``camera_poses() -> list[dict]``
    ``[{"slot", "m": [12], "fov": [h, v]}]`` for the ``cameras`` message:
    each depth camera's latest pose in the scene frame (top 3 rows of the 4x4,
    row-major) and its field of view in degrees.
``torso_from_scene() -> list[float] | None``
    ``T_torso_scene`` (12 numbers) at the latest pose: maps scene-frame points
    into the torso (URDF ``root``) frame, for pick replies.
``save(path) -> None`` / ``load(path) -> None``
    Write the scene to an ``.npz`` file, or replace it with one
    (:mod:`almond_axol.scene.history`). Loaded cells count as seen at the
    session start.

The scene frame is the lidar map's frame when the base pose comes from the
lidar (``frame: "map"``), else the base's odometry or fixed frame
(``frame: "base"``). A new map epoch from the base samples clears the scene.

Rules the engine applies per frame (plan section 2.4): only ``stereo-shm``,
``depth-shm`` (the ZED SDK's depth, :mod:`almond_axol.scene.sdk_depth`) and
``sim`` sources; skip when the camera moves faster than 0.15 m/s or
0.5 rad/s, when joint samples have a gap, or when the frame is older than
0.3 s when processed; on odometry (Jelly without lidar) skip while the base
moves and for 0.5 s after, and clear the scene after more than 5 cm of
travel since the last fused frame.
"""

from __future__ import annotations

import contextlib
import logging
import math
import multiprocessing as mp
import os
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from .feed import BaseSample, FeedBatch, JointSample
from .fine import GRIPPER_LINKS, FineLevel
from .fine import MAX_VOXELS as FINE_MAX_VOXELS
from .fine import RANGE_M as FINE_RANGE_M
from .fine import REACH_M as FINE_REACH_M
from .floor import FloorAnchor
from .history import RobotHistory, load_scene, pose_distance, save_scene
from .live import LivePublisher
from .live import frame_setup as live_frame_setup
from .live import message_kind as live_kind
from .posing import (
    HEAD_SLOT,
    SIM_WRIST_LINKS,
    STALE_S,
    STEADY_MPS,
    STEADY_RADPS,
    TORSO_LINK,
    RobotPoser,
    camera_link,
    pose_at,
    pose_frame,
)
from .protocol import CHUNK, FINE_LOD, encode_clear
from .types import DepthFrame, DepthSourceSpec, PickHit
from .voxels import INSERT_RAYS, ChunkedScene

_logger = logging.getLogger(__name__)

# Depth ranges by camera (metres): (min, max).
HEAD_RANGE = (0.3, 4.0)
NANO_RANGE = (0.1, 1.2)
DEFAULT_FPS = 3.0
# A camera moving faster than STEADY_MPS / STEADY_RADPS fuses only this far
# (m): at 1 rad/s, 5 ms of timing error moves a point 1 cm at 2 m.
MOVING_RANGE_M = 2.0
# Frames held while their pose arrives (lidar poses come ~0.1-0.2 s late).
QUEUE_LEN = 8
# Points this far below the fitted floor are dropped (m): stereo noise only.
FLOOR_GUARD_M = 0.04
INSERT_W = INSERT_RAYS[0]
STEP_S = 0.01
STATUS_S = 0.5
FPS_WINDOW_S = 5.0
# Odometry (no lidar): the base must be still this long before a frame.
ODOM_SETTLE_S = 0.5
ODOM_STILL_M = 0.005
ODOM_STILL_RAD = 0.01
ODOM_CLEAR_M = 0.05
ODOM_CLEAR_RAD = 0.1

# Status lines (shown in the Teleop page and the headset).
NO_CAMERAS = "No depth camera is streaming."
WAITING = "Waiting for the first depth frame."
PAUSED = "Scene paused."
LOST = "The robot is lost on its map. Set its position to resume the scene."
CAMERA_WAITING = "Waiting for images."
CAMERA_UNSUPPORTED = "This camera has no depth."
CALIBRATION_FAILED = "Can't read this camera's calibration. Restart Teleop."


@dataclass
class EngineOptions:
    voxel: float = 0.02
    max_voxels: int = 2_000_000
    backend: str = "auto"
    """Stereo backend: ``"auto"`` (VPI if available, else SGBM), ``"vpi"``, ``"sgbm"``."""
    depth_scale: float | None = None
    """Stereo matching size relative to the shared pair. None: full size with
    VPI, else this host's profile
    (:func:`almond_axol.video.depth_specs.host_profile`): full size on an AGX
    Thor or AGX Orin, half (320x200) elsewhere. A full-size match is fused at
    half size (2x2 blocks whose depths agree), which also drops the pixels
    straddling an edge."""
    floor_anchor: bool = True
    """Fit the floor the head camera sees and correct its pose so the floor
    sits at ``z = 0`` (:mod:`almond_axol.scene.floor`). Only with depth
    matched at full size."""
    calib_dir: str | None = None
    """Folder with ``SN<serial>.conf`` (None: the ZED SDK's settings folder)."""
    autosave: str | None = None
    """Scene file loaded at start and written at stop (None: no autosave)."""
    threads: int = 2
    """OpenCV threads in the worker."""
    stale_s: float = STALE_S
    fine: bool = True
    """Also fuse ``voxel / 2`` cells near the grippers (SCN1 LOD -1,
    :mod:`almond_axol.scene.fine`)."""
    fine_reach: float = FINE_REACH_M
    fine_range: float = FINE_RANGE_M
    fine_max_voxels: int = FINE_MAX_VOXELS
    live: bool = True
    """Hand each fused head-camera frame to the live view
    (:mod:`almond_axol.scene.live`)."""
    live_align: tuple[float, float, float] | None = None
    """Extra rotation (rad, a rotation vector) between the ZED SDK's rectified
    frame and the factory calibration's, for the live view's colors
    (:func:`almond_axol.scene.live.fit_alignment`)."""


# -- per camera ---------------------------------------------------------------


@dataclass
class _Cam:
    spec: DepthSourceSpec
    link: str | None = None
    state: str = "live"
    message: str | None = None
    min_range: float = 0.3
    max_range: float = 4.0
    fps_target: float = DEFAULT_FPS
    reader: Any = None
    stereo: Any = None
    sdk: Any = None
    sim: Any = None
    queue: deque = field(default_factory=lambda: deque(maxlen=QUEUE_LEN))
    last_t: float = -math.inf
    fuse_range: float = 4.0
    next_poll: float = 0.0
    fused: deque = field(default_factory=lambda: deque(maxlen=64))
    skipped: dict = field(default_factory=lambda: {"moving": 0, "stale": 0})
    K: tuple[float, float, float, float] | None = None
    dims: tuple[int, int] | None = None
    last_verdict: str = ""
    last_verdict_at: float = -math.inf
    anchor: FloorAnchor | None = None
    sdk_K: tuple[float, float, float, float] | None = None

    @property
    def slot(self) -> str:
        return self.spec.slot


def _is_nano(spec: DepthSourceSpec) -> bool:
    return "nano" in spec.model_name.lower()


class SceneEngine:
    """The worker's single-threaded core: sources, history, fusion, output."""

    def __init__(
        self,
        poser: RobotPoser,
        options: EngineOptions | None = None,
        *,
        lods: Iterable[int] = (0,),
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.poser = poser
        self.options = options or EngineOptions()
        self.lods = tuple(sorted(set(lods)))
        self.clock = clock
        self.t0 = clock()
        self.scene = ChunkedScene(
            voxel=self.options.voxel, max_voxels=self.options.max_voxels
        )
        self.fine = (
            FineLevel(
                self.options.voxel,
                reach_m=self.options.fine_reach,
                range_m=self.options.fine_range,
                max_voxels=self.options.fine_max_voxels,
            )
            if self.options.fine
            else None
        )
        self._gripper_links = [lk for lk in GRIPPER_LINKS if poser.has_link(lk)]
        self._last_fine_ms = 0.0
        self.history = RobotHistory()
        self.live = (
            LivePublisher(
                calib_dir=self.options.calib_dir, align=self.options.live_align
            )
            if self.options.live
            else None
        )
        self.cams: dict[str, _Cam] = {}
        self.paused = False
        self.pose_lost = False
        self._out: list[bytes] = []
        self.reset_gen = 0
        self._odom_anchor: np.ndarray | None = None
        self._frames = 0
        self._last_frame_ms = 0.0
        # Depth pixels cut out because they landed on the robot.
        self.masked_px = 0
        # Depth pixels cut out because they landed below the fitted floor.
        self.floor_dropped_px = 0
        if self.options.autosave:
            if load_scene(Path(self.options.autosave), self.scene):
                _logger.info("scene: loaded %s", self.options.autosave)
            self._emit_clear()

    # -- inputs ----------------------------------------------------------------

    def set_sources(self, specs: Iterable[DepthSourceSpec]) -> None:
        specs = list(specs)
        wanted = {s.slot: s for s in specs}
        for slot in list(self.cams):
            if slot not in wanted or wanted[slot] != self.cams[slot].spec:
                self._close_cam(self.cams.pop(slot))
        for slot, spec in wanted.items():
            if slot not in self.cams:
                self.cams[slot] = self._open_cam(spec)

    def _open_cam(self, spec: DepthSourceSpec) -> _Cam:
        cam = _Cam(spec)
        cam.min_range, cam.max_range = NANO_RANGE if _is_nano(spec) else HEAD_RANGE
        override = None
        if spec.kind == "sim":
            from .sim import SimDepthSource  # noqa: PLC0415

            try:
                cam.sim = SimDepthSource.from_spec(spec)
            except Exception as exc:  # noqa: BLE001 - shown in status
                _logger.warning("scene: sim camera %s: %s", spec.slot, exc)
                cam.state, cam.message = "unavailable", CAMERA_UNSUPPORTED
                return cam
            override = cam.sim.options.link or SIM_WRIST_LINKS.get(spec.slot)
            cam.fps_target = cam.sim.options.fps
            cam.K, cam.dims = cam.sim.K, cam.sim.options.dims
        elif spec.kind in ("stereo-shm", "depth-shm"):
            meta = spec.shm_meta or {}
            cam.fps_target = float(meta.get("fps", DEFAULT_FPS))
        else:
            cam.state, cam.message = "unavailable", CAMERA_UNSUPPORTED
            return cam
        link, problem = camera_link(self.poser, spec.slot, override)
        if link is None:
            cam.state, cam.message = "unavailable", problem
            return cam
        cam.link = link
        cam.state, cam.message = "live", CAMERA_WAITING
        if (
            self.options.floor_anchor
            and spec.slot == HEAD_SLOT
            and self.poser.base == "floor"
        ):
            cam.anchor = FloorAnchor()
        return cam

    def _close_cam(self, cam: _Cam) -> None:
        if cam.reader is not None:
            with contextlib.suppress(Exception):
                cam.reader.close()
        cam.reader = None

    def feed(self, batch: FeedBatch) -> None:
        self.history.add(batch)
        if self.history.take_epoch_change():
            self.reset()

    def reset(self) -> None:
        self._out.clear()  # nothing fused before the reset may come out
        self.scene.clear(new_epoch=True)
        if self.fine is not None:
            self.fine.clear()
        self._odom_anchor = None
        self._emit_clear()

    def _emit_clear(self) -> None:
        self.scene.take_dirty()
        self._out.extend(encode_clear(self.scene.epoch, lod) for lod in self.lods)
        for key in self.scene.keys():
            self._out.extend(self.scene.encode(key, lod) for lod in self.lods)
        if self.fine is not None:
            self.fine.scene.take_dirty()
            self._out.extend(self.fine.snapshot(self.scene.epoch))

    def set_paused(self, on: bool) -> None:
        self.paused = bool(on)

    def set_pose_lost(self, lost: bool) -> None:
        self.pose_lost = bool(lost)

    # -- the loop body ---------------------------------------------------------

    def step(self, now: float | None = None) -> int:
        """Poll every camera once and fuse what is ready. Returns frames fused."""
        now = self.clock() if now is None else now
        if self.paused:
            return 0
        fused = 0
        for cam in self.cams.values():
            if cam.link is None or cam.state == "unavailable":
                continue
            try:
                fused += self._step_cam(cam, now)
            except Exception as exc:  # noqa: BLE001 - one camera must not stop the rest
                _logger.exception("scene: camera %s failed", cam.slot)
                cam.state, cam.message = "unavailable", str(exc) or CAMERA_UNSUPPORTED
        return fused

    def _step_cam(self, cam: _Cam, now: float) -> int:
        if cam.sim is not None:
            return self._step_sim(cam, now)
        sdk = cam.spec.kind == "depth-shm"
        if now >= cam.next_poll:
            cam.next_poll = now + 1.0 / (2.0 * max(cam.fps_target, 0.5))
            pair = self._read_depth(cam) if sdk else self._read_pair(cam)
            newest = cam.queue[-1][2] if cam.queue else cam.last_t
            if pair is not None and pair[2] > newest:
                cam.queue.append(pair)
        # Oldest first: a frame waiting for its pose (the lidar's comes late)
        # is never replaced by a newer frame that would wait even longer.
        while True:
            if not cam.queue:
                return 0
            left, right, t = cam.queue[0]
            verdict = self._judge(cam, t, now)
            if verdict is None:
                return 0
            cam.queue.popleft()
            cam.last_t = t
            if verdict[0] == "ok":
                break
        if sdk:
            # ``left`` is the depth map, ``right`` its rectified RGB eye.
            frame = self._sdk_for(cam).frame(cam.slot, t, left, right, cam.sdk_K)
            return self._fuse(cam, frame, verdict[1], now)
        stereo = self._stereo_for(cam, left)
        if stereo is None:
            return 0
        frame = stereo.frame(cam.slot, t, left, right)
        T = verdict[1] @ stereo.left_from_rect
        return self._fuse(cam, frame, T, now)

    def _anchor_floor(
        self, cam: _Cam, frame: DepthFrame, T_world_cam: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """``(T_world_cam, guard)``: the pose with the floor correction applied,
        and the pixels to drop as below the floor (None: no guard yet).

        See :mod:`almond_axol.scene.floor`. The guard only runs once the floor
        has been fitted, so a camera that never sees the floor loses nothing.
        """
        anchor = cam.anchor
        # Depth matched at half size is too coarse on the floor (a few
        # pixels of disparity): its plane can be centimetres off.
        if anchor is None or (cam.stereo is not None and cam.stereo.scale < 1.0):
            return T_world_cam, None
        _s, base = self.history.base_at(frame.t)
        T_world_base = base.T_world_base if base is not None else np.eye(4)
        T_base_cam = np.linalg.inv(T_world_base) @ np.asarray(T_world_cam, float)
        _js, joints = self.history.joints_at(frame.t)
        lift = joints.lift_raised if joints is not None else None
        cam_xy = T_base_cam[:2, 3]
        depth = np.where(frame.depth <= cam.max_range, frame.depth, 0.0)
        pts, _idx = _depth_points(depth, frame.K, T_base_cam, step=2)
        anchor.update(pts, cam_xy, lift)
        if not anchor.active:
            return T_world_cam, None
        C = anchor.matrix(cam_xy)
        T_base_fixed = C @ T_base_cam
        full, fidx = _depth_points(frame.depth, frame.K, T_base_fixed, step=1)
        guard = np.zeros(frame.depth.shape, bool)
        low = full[:, 2] < -FLOOR_GUARD_M
        guard[fidx[0][low], fidx[1][low]] = True
        return T_world_base @ T_base_fixed, guard

    def _step_sim(self, cam: _Cam, now: float) -> int:
        if now < cam.next_poll:
            return 0
        window = 0.05
        t = now
        if not self.poser.is_static(cam.link):
            newest = self.history.newest_joint_t
            if newest is None:
                return 0
            t = min(t, newest)
        if (
            self.history.base_source != "fixed"
            and self.history.newest_base_t is not None
        ):
            t = min(t, self.history.newest_base_t)
        t -= window + 1e-3
        if t <= cam.last_t:
            return 0
        cam.next_poll = now + 1.0 / max(cam.fps_target, 0.1)
        verdict = self._judge(cam, t, now)
        cam.last_t = t
        if verdict is None or verdict[0] != "ok":
            return 0
        frame = cam.sim.frame(t, verdict[1])
        return self._fuse(cam, frame, verdict[1], now)

    def _read_pair(self, cam: _Cam) -> tuple[np.ndarray, np.ndarray, float] | None:
        if cam.reader is None:
            from ..video.depth_frames import StereoPairReader  # noqa: PLC0415

            try:
                cam.reader = StereoPairReader(cam.spec.shm_meta or {})
            except Exception as exc:  # noqa: BLE001 - relay not ready yet
                _logger.debug("scene: %s reader: %s", cam.slot, exc)
                cam.message = CAMERA_WAITING
                return None
        try:
            left, right, ts = cam.reader.read_latest()
        except RuntimeError:
            return None
        return left, right, float(ts)

    def _read_depth(self, cam: _Cam) -> tuple[np.ndarray, np.ndarray, float] | None:
        """``(depth, rgb, t)``: the camera's newest ZED SDK depth map."""
        if cam.reader is None:
            from ..video.depth_frames import DepthMapReader  # noqa: PLC0415

            try:
                cam.reader = DepthMapReader(cam.spec.shm_meta or {})
            except Exception as exc:  # noqa: BLE001 - relay not ready yet
                _logger.debug("scene: %s reader: %s", cam.slot, exc)
                cam.message = CAMERA_WAITING
                return None
        try:
            depth, rgb, ts = cam.reader.read_latest()
        except RuntimeError:
            return None
        K = cam.reader.K
        if K is None:
            return None
        cam.sdk_K = K
        return depth, rgb, float(ts)

    def _sdk_for(self, cam: _Cam) -> Any:
        if cam.sdk is None:
            from .sdk_depth import SdkDepth  # noqa: PLC0415

            w = cam.reader.width if cam.reader is not None else 0
            cam.sdk = SdkDepth(
                min_depth=cam.min_range,
                max_depth=cam.max_range * 1.5,
                # Like stereo: a full-size map is fused at half size.
                decimate=2 if w >= 2 * INSERT_W else 1,
            )
        return cam.sdk

    def _stereo_for(self, cam: _Cam, left: np.ndarray) -> Any:
        h, w = left.shape[:2]
        if cam.stereo is not None:
            rect = cam.stereo.rectifier
            if (rect.width, rect.height) == (w, h):
                return cam.stereo
        from ..serve.lidar_color import CalibrationError  # noqa: PLC0415
        from .stereo import StereoDepth, read_zed_stereo  # noqa: PLC0415

        try:
            calib_dir = Path(self.options.calib_dir) if self.options.calib_dir else None
            calib = read_zed_stereo(
                cam.spec.serial, cam.spec.calib_resolution, calib_dir
            )
        except (CalibrationError, OSError) as exc:
            _logger.warning("scene: %s calibration: %s", cam.slot, exc)
            cam.state, cam.message = "unavailable", CALIBRATION_FAILED
            return None
        scale = self._depth_scale()
        cam.stereo = StereoDepth(
            calib,
            w,
            h,
            scale=scale,
            min_depth=cam.min_range,
            max_depth=cam.max_range * 1.5,
            backend=self.options.backend,
            # A full-size match is fused at half size: the scene's rays are
            # about 2 cm apart at 3 m either way, and the 2x2 agreement test
            # drops edge pixels.
            decimate=2 if scale * w >= 2 * INSERT_W else 1,
        )
        cam.dims = (w, h)
        cam.K = cam.stereo.K
        return cam.stereo

    def _depth_scale(self) -> float:
        if self.options.depth_scale is not None:
            return float(self.options.depth_scale)
        from ..video.depth_specs import host_profile  # noqa: PLC0415
        from .stereo import vpi_available  # noqa: PLC0415

        hardware = self.options.backend in ("auto", "vpi") and vpi_available()
        return 1.0 if hardware else host_profile().match_scale

    def _judge(
        self, cam: _Cam, t: float, now: float
    ) -> tuple[str, np.ndarray | None] | None:
        """``None`` = wait; else ``("ok", T_world_cam)`` or ``(reason, None)``."""
        if self.pose_lost and self.history.base_source == "lidar":
            self._mark(cam, "lost", now)
            return ("lost", None)
        assert cam.link is not None
        fp = pose_frame(
            self.poser, self.history, cam.link, t, now, stale_s=self.options.stale_s
        )
        if fp.verdict == "wait":
            return None
        if fp.verdict != "ok":
            key = "moving" if fp.verdict == "moving" else "stale"
            cam.skipped[key] += 1
            self._mark(cam, fp.verdict, now)
            return (fp.verdict, None)
        if fp.base_source == "odometry":
            moved = self.history.base_motion(t - ODOM_SETTLE_S, t + 0.05)
            if moved is None or moved[0] > ODOM_STILL_M or moved[1] > ODOM_STILL_RAD:
                cam.skipped["moving"] += 1
                self._mark(cam, "moving", now)
                return ("moving", None)
            _s, base = self.history.base_at(t)
            if base is not None:
                if self._odom_anchor is not None:
                    lin, ang = pose_distance(self._odom_anchor, base.T_world_base)
                    if lin > ODOM_CLEAR_M or ang > ODOM_CLEAR_RAD:
                        self.reset()
                self._odom_anchor = base.T_world_base
        lin, ang = fp.speed
        steady = lin <= STEADY_MPS and ang <= STEADY_RADPS
        cam.fuse_range = cam.max_range if steady else min(cam.max_range, MOVING_RANGE_M)
        self._mark(cam, "ok", now)
        return ("ok", fp.T_world_cam)

    def _mark(self, cam: _Cam, verdict: str, now: float) -> None:
        cam.last_verdict, cam.last_verdict_at = verdict, now

    def _fuse(
        self, cam: _Cam, frame: DepthFrame, T_world_cam: np.ndarray, now: float
    ) -> int:
        start = time.perf_counter()
        T_world_cam, guard = self._anchor_floor(cam, frame, T_world_cam)
        depth = self._mask_robot(frame, T_world_cam)
        if guard is not None and guard.any():
            if depth is frame.depth:
                depth = np.array(depth, dtype=np.float32, copy=True)
            depth[guard] = 0.0
            self.floor_dropped_px += int(guard.sum())
        if self.live is not None:
            self.live.publish(
                cam.spec, depth, frame.K, T_world_cam, frame.t, self.scene.epoch
            )
        self.scene.integrate(
            depth,
            frame.rgb,
            frame.K,
            T_world_cam,
            frame.t - self.t0,
            min_range=cam.min_range,
            max_range=cam.fuse_range,
        )
        if self.fine is not None:
            fine_start = time.perf_counter()
            self.fine.update_zone(
                self._grippers_at(frame.t), self._zone_camera(cam, frame.t, T_world_cam)
            )
            self.fine.integrate(
                depth,
                frame.rgb,
                frame.K,
                T_world_cam,
                frame.t - self.t0,
                min_range=cam.min_range,
                max_range=cam.fuse_range,
            )
            self.fine.review(self.scene)
            self._last_fine_ms = (time.perf_counter() - fine_start) * 1e3
        self._last_frame_ms = (time.perf_counter() - start) * 1e3
        cam.fused.append(now)
        cam.message = None
        cam.K = frame.K
        cam.dims = (frame.w, frame.h)
        self._frames += 1
        self._collect()
        return 1

    def _grippers_at(self, t: float) -> list[np.ndarray]:
        """The grippers' positions in the scene frame at ``t``."""
        out = []
        for link in self._gripper_links:
            _s, T, _src = pose_at(self.poser, self.history, link, t)
            if T is not None:
                out.append(T[:3, 3])
        return out

    def _zone_camera(
        self, cam: _Cam, t: float, T_world_cam: np.ndarray
    ) -> np.ndarray | None:
        """Where the fine zone's range is measured from: the head camera when
        there is one, else the camera that took this frame."""
        if cam.slot != HEAD_SLOT:
            head = self.cams.get(HEAD_SLOT)
            if head is not None and head.link is not None:
                _s, T, _src = pose_at(self.poser, self.history, head.link, t)
                if T is not None:
                    return T[:3, 3]
        return np.asarray(T_world_cam, float)[:3, 3]

    def _mask_robot(self, frame: DepthFrame, T_world_cam: np.ndarray) -> np.ndarray:
        """``frame.depth`` with the robot's own arms and body cut out.

        The head camera sees the arms; fused, they would leave a ghost arm in
        the scene that picks could land on.
        """
        if not self.poser.shapes:
            return frame.depth
        _status, joints = self.history.joints_at(frame.t)
        if joints is None:
            joints = self.history.latest_joints()
        _s, base = self.history.base_at(frame.t)
        T_world_base = base.T_world_base if base is not None else np.eye(4)
        T_base_cam = np.linalg.inv(T_world_base) @ np.asarray(T_world_cam, float)
        mask = self.poser.robot_mask(
            frame.depth,
            frame.K,
            T_base_cam,
            joints.q_left if joints is not None else None,
            joints.q_right if joints is not None else None,
            joints.lift_raised if joints is not None else None,
        )
        if not mask.any():
            return frame.depth
        depth = np.array(frame.depth, dtype=np.float32, copy=True)
        depth[mask] = 0.0
        self.masked_px += int(mask.sum())
        return depth

    def _collect(self) -> None:
        changed, deleted = self.scene.take_dirty()
        for key in deleted:
            for lod in self.lods:
                self._out.append(self.scene.encode(key, lod))
        for key in changed:
            for lod in self.lods:
                self._out.append(self.scene.encode(key, lod))
        if self.fine is not None:
            self._out.extend(self.fine.take_messages(self.scene.epoch, self.clock()))

    # -- outputs ---------------------------------------------------------------

    def take_updates(self) -> list[bytes]:
        self._collect()
        out, self._out = self._out, []
        return out

    def take_live(self) -> list[bytes]:
        return self.live.take() if self.live is not None else []

    def snapshot(self, lod: int | None = None) -> list[bytes]:
        lods = self.lods if lod is None else (lod,)
        out: list[bytes] = []
        for lv in lods:
            if lv != FINE_LOD:
                out.extend(self.scene.snapshot(lv))
        if self.fine is not None and lod in (None, FINE_LOD):
            out.extend(self.fine.snapshot(self.scene.epoch))
        return out

    def pick(self, origin: Any, direction: Any) -> PickHit | None:
        o = np.asarray(origin, float)
        d = np.asarray(direction, float)
        hit = self.scene.pick(o, d)
        if self.fine is None or not self.fine.published:
            return hit
        # Where the fine level is shown, the 1 cm cells answer: a fine hit
        # that is not behind the 2 cm one (by more than a 2 cm cell) wins.
        fine = self.fine.scene.pick(o, d)
        if fine is None or not self.fine.shows(fine.point):
            return hit
        if hit is not None:
            u = d / (np.linalg.norm(d) or 1.0)
            behind = float(np.dot(fine.point - hit.point, u))
            if behind > self.scene.voxel:
                return hit
        return fine

    def frame_name(self) -> str:
        return "map" if self.history.base_source == "lidar" else "base"

    def status(self, now: float | None = None) -> dict[str, Any]:
        now = self.clock() if now is None else now
        cams = []
        for cam in self.cams.values():
            recent = [t for t in cam.fused if now - t <= FPS_WINDOW_S]
            fps = (
                (len(recent) - 1) / (recent[-1] - recent[0])
                if len(recent) >= 2 and recent[-1] > recent[0]
                else 0.0
            )
            state = cam.state
            if state == "live" and self.paused:
                state = "paused"
            cams.append(
                {
                    "slot": cam.slot,
                    "name": cam.spec.model_name,
                    "depth": True,
                    "state": state,
                    "message": cam.message,
                    "fps": round(fps, 2),
                    "skipped": dict(cam.skipped),
                }
            )
        usable = [c for c in self.cams.values() if c.state != "unavailable"]
        if not self.cams:
            state, message = "off", NO_CAMERAS
        elif not usable:
            state = "error"
            message = next(
                (c.message for c in self.cams.values() if c.message), NO_CAMERAS
            )
        elif self.paused:
            state, message = "paused", PAUSED
        elif self.pose_lost and self.history.base_source == "lidar":
            state, message = "live", LOST
        elif self._frames == 0:
            state, message = "starting", WAITING
        else:
            state, message = "live", None
        quality = "ok"
        if self.pose_lost and self.history.base_source == "lidar":
            quality = "lost"
        elif any(
            c.last_verdict == "moving" and now - c.last_verdict_at < 1.0
            for c in self.cams.values()
        ):
            quality = "moving"
        backend = next(
            (c.stereo.backend.name for c in self.cams.values() if c.stereo is not None),
            next(
                (
                    c.sdk.backend_name if c.sdk is not None else c.sim.backend_name
                    for c in self.cams.values()
                    if c.sdk is not None or c.sim is not None
                ),
                None,
            ),
        )
        return {
            "state": state,
            "message": message,
            "frame": self.frame_name(),
            "epoch": self.scene.epoch,
            "mapEpoch": self.history.epoch
            if self.history.base_source == "lidar"
            else None,
            "voxel": self.scene.voxel,
            "chunk": CHUNK,
            "voxels": self.scene.voxel_count,
            "memoryMB": round(
                (
                    self.scene.memory_bytes
                    + (self.fine.memory_bytes if self.fine is not None else 0)
                )
                / 1e6,
                2,
            ),
            "pose": {"source": self.history.base_source, "quality": quality},
            "cameras": cams,
            "sessionS": round(now - self.t0, 2),
            "backend": backend,
            "frameMs": round(self._last_frame_ms, 1),
            "floor": self._floor_status(),
            "fineVoxel": self.fine.voxel if self.fine is not None else None,
            "fineMs": round(self._last_fine_ms, 1),
            "fine": self.fine.status() if self.fine is not None else None,
        }

    def _floor_status(self) -> dict[str, Any] | None:
        """The head camera's floor correction: ``{"offsetM", "tiltDeg"}``."""
        for cam in self.cams.values():
            a = cam.anchor
            if a is not None and a.active:
                tilt = math.degrees(math.atan(float(np.hypot(*a.tilt))))
                return {"offsetM": round(a.offset, 3), "tiltDeg": round(tilt, 2)}
        return None

    def _latest_t(self, now: float) -> float:
        t = self.history.newest_joint_t
        return now if t is None else t

    def camera_poses(self, now: float | None = None) -> list[dict[str, Any]]:
        now = self.clock() if now is None else now
        t = self._latest_t(now)
        out = []
        for cam in self.cams.values():
            if cam.link is None:
                continue
            _s, T, _src = pose_at(self.poser, self.history, cam.link, t)
            if T is None:
                _s, T, _src = pose_at(
                    self.poser, self.history, cam.link, self.history.newest_base_t or t
                )
            if T is None:
                continue
            fov = [0.0, 0.0]
            if cam.K is not None and cam.dims is not None:
                fx, fy, _cx, _cy = cam.K
                w, h = cam.dims
                fov = [
                    round(math.degrees(2 * math.atan(w / (2 * fx))), 2),
                    round(math.degrees(2 * math.atan(h / (2 * fy))), 2),
                ]
            out.append({"slot": cam.slot, "m": _rows12(T), "fov": fov})
        return out

    def torso_from_scene(self, now: float | None = None) -> list[float] | None:
        now = self.clock() if now is None else now
        if not self.poser.has_link(TORSO_LINK):
            return None
        _s, T, _src = pose_at(self.poser, self.history, TORSO_LINK, self._latest_t(now))
        if T is None:
            return None
        return _rows12(np.linalg.inv(T))

    def save(self, path: str | Path) -> None:
        save_scene(self.scene, Path(path))

    def load(self, path: str | Path) -> bool:
        ok = load_scene(Path(path), self.scene)
        if ok:
            if self.fine is not None:
                self.fine.clear()
            self._emit_clear()
        return ok

    def close(self) -> None:
        if self.options.autosave and self.scene.voxel_count:
            try:
                self.save(self.options.autosave)
            except OSError as exc:
                _logger.warning("scene: autosave failed: %s", exc)
        for cam in self.cams.values():
            self._close_cam(cam)
        self.cams.clear()


def _depth_points(
    depth: np.ndarray,
    K: tuple[float, float, float, float],
    T: np.ndarray,
    step: int = 1,
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
    """Valid depth pixels (every ``step``-th) as points through ``T``, with
    their ``(rows, cols)``."""
    fx, fy, cx, cy = (float(v) for v in K)
    sub = np.asarray(depth)[::step, ::step]
    vv, uu = np.nonzero(sub > 0)
    z = sub[vv, uu].astype(np.float64)
    vv, uu = vv * step, uu * step
    p = np.stack([(uu - cx) / fx * z, (vv - cy) / fy * z, z], axis=1)
    with np.errstate(all="ignore"):
        out = p @ np.asarray(T, float)[:3, :3].T + np.asarray(T, float)[:3, 3]
    return out, (vv, uu)


def _rows12(T: np.ndarray) -> list[float]:
    return [round(float(v), 6) for v in np.asarray(T)[:3, :4].reshape(-1)]


# -- batches over a pipe ----------------------------------------------------------


def pack_batch(batch: FeedBatch) -> tuple[Any, ...]:
    """A compact, picklable form of a :class:`FeedBatch`."""
    j = batch.joints
    if j:
        joints = (
            np.array([s.seq for s in j], np.int64),
            np.array([s.t for s in j], np.float64),
            np.stack([s.q_left for s in j]),
            np.stack([s.q_right for s in j]),
            np.array([np.nan if s.lift_raised is None else s.lift_raised for s in j]),
        )
    else:
        joints = None
    base = [
        (s.seq, s.t, np.asarray(s.T_world_base), s.source, s.epoch) for s in batch.base
    ]
    return joints, base


def unpack_batch(packed: tuple[Any, ...]) -> FeedBatch:
    joints, base = packed
    js: list[JointSample] = []
    if joints is not None:
        seq, t, ql, qr, lift = joints
        for i in range(len(t)):
            lf = None if math.isnan(lift[i]) else float(lift[i])
            js.append(JointSample(int(seq[i]), float(t[i]), ql[i], qr[i], lf))
    bs = tuple(BaseSample(int(a), float(b), c, d, int(e)) for a, b, c, d, e in base)
    return FeedBatch(tuple(js), bs)


# -- the handle -------------------------------------------------------------------


Mode = Literal["process", "thread"]


def _make_engine(
    urdf: str | None, options: dict[str, Any], lods: tuple[int, ...]
) -> SceneEngine:
    poser = RobotPoser.from_urdf(urdf) if urdf else RobotPoser.for_robot()
    return SceneEngine(poser, EngineOptions(**options), lods=lods)


def _worker_main(
    conn: Any, urdf: str | None, options: dict[str, Any], lods: tuple[int, ...]
) -> None:
    """Subprocess entry: run the engine until told to stop or the pipe closes."""
    with contextlib.suppress(Exception):
        from ..utils.affinity import pin_background  # noqa: PLC0415

        pin_background()
    with contextlib.suppress(OSError, AttributeError):
        os.nice(10)
    try:
        import cv2  # noqa: PLC0415

        cv2.setNumThreads(int(options.get("threads", 2)))
    except Exception:  # noqa: BLE001
        pass
    try:
        engine = _make_engine(urdf, options, lods)
    except Exception as exc:  # noqa: BLE001 - report and exit
        _logger.exception("scene worker failed to start")
        with contextlib.suppress(Exception):
            conn.send(("fatal", str(exc)))
        return
    last_status = 0.0
    try:
        while True:
            deadline = time.perf_counter() + STEP_S
            while conn.poll(max(0.0, deadline - time.perf_counter())):
                msg = conn.recv()
                if not _apply(engine, msg, conn.send):
                    return
                if time.perf_counter() >= deadline:
                    break
            engine.step()
            updates = engine.take_updates()
            if updates:
                conn.send(("updates", engine.reset_gen, updates))
            live = engine.take_live()
            if live:
                conn.send(("live", engine.reset_gen, live))
            now = time.perf_counter()
            if now - last_status >= STATUS_S:
                last_status = now
                conn.send(
                    (
                        "status",
                        engine.status(),
                        engine.camera_poses(),
                        engine.torso_from_scene(),
                    )
                )
    except (EOFError, BrokenPipeError, OSError):
        pass
    finally:
        engine.close()


def _apply(
    engine: SceneEngine, msg: tuple[Any, ...], reply: Callable[[Any], None]
) -> bool:
    kind = msg[0]
    if kind == "stop":
        return False
    if kind == "feed":
        engine.feed(unpack_batch(msg[1]))
    elif kind == "sources":
        engine.set_sources(msg[1])
    elif kind == "reset":
        engine.reset()
        if len(msg) > 1:
            engine.reset_gen = msg[1]
    elif kind == "pause":
        engine.set_paused(msg[1])
    elif kind == "lost":
        engine.set_pose_lost(msg[1])
    elif kind == "pick":
        seq, origin, direction = msg[1:]
        reply(("reply", seq, engine.pick(origin, direction)))
    elif kind == "snapshot":
        seq, lod = msg[1:]
        reply(("reply", seq, engine.snapshot(lod)))
    elif kind == "save":
        seq, path = msg[1:]
        try:
            engine.save(path)
            reply(("reply", seq, None))
        except OSError as exc:
            reply(("reply", seq, exc))
    elif kind == "load":
        seq, path = msg[1:]
        reply(("reply", seq, engine.load(path)))
    return True


class SceneWorkerHandle:
    """The serve side's handle on the scene worker (see the module docstring)."""

    def __init__(
        self,
        *,
        urdf: str | Path | None = None,
        mode: Mode = "process",
        lods: Iterable[int] = (0,),
        options: dict[str, Any] | None = None,
    ) -> None:
        self.urdf = str(urdf) if urdf is not None else None
        self.mode = mode
        self.lods = tuple(sorted(set(lods)))
        self.options = asdict(EngineOptions(**(options or {})))
        self._lock = threading.RLock()
        self._updates: list[bytes] = []
        self._live: list[bytes] = []
        self._status: dict[str, Any] = _off_status(self.options["voxel"])
        self._poses: list[dict[str, Any]] = []
        self._torso: list[float] | None = None
        self._seq = 0
        self._gen = 0  # reset generation: updates from before a reset are dropped
        self._replies: dict[int, list[Any]] = {}
        self._reply_cv = threading.Condition(self._lock)
        self._sources: list[DepthSourceSpec] = []
        # process mode
        self._proc: Any = None
        self._conn: Any = None
        self._reader: threading.Thread | None = None
        # thread mode
        self._engine: SceneEngine | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    # -- lifecycle ---------------------------------------------------------------

    @property
    def running(self) -> bool:
        with self._lock:
            if self.mode == "thread":
                return self._thread is not None and self._thread.is_alive()
            return self._proc is not None and self._proc.is_alive()

    def start(self, sources: Iterable[DepthSourceSpec]) -> None:
        sources = list(sources)
        with self._lock:
            self._sources = sources
            if self.urdf is None:
                # The operation names its robot model in the sources (a run's
                # flags can differ from the saved settings).
                self.urdf = next(
                    (
                        str(s.shm_meta["urdf"])
                        for s in sources
                        if s.shm_meta and s.shm_meta.get("urdf")
                    ),
                    None,
                )
            if not self.running:
                self._launch()
            self._send(("sources", sources))

    def _launch(self) -> None:
        if self.mode == "thread":
            self._engine = _make_engine(self.urdf, self.options, self.lods)
            self._stop.clear()
            self._thread = threading.Thread(
                target=self._thread_loop, name="scene-worker", daemon=True
            )
            self._thread.start()
            return
        ctx = mp.get_context("spawn")
        parent, child = ctx.Pipe(duplex=True)
        self._proc = ctx.Process(
            target=_worker_main,
            args=(child, self.urdf, self.options, self.lods),
            name="axol-scene",
            daemon=True,
        )
        self._proc.start()
        child.close()
        self._conn = parent
        self._reader = threading.Thread(
            target=self._read_loop, args=(parent,), name="scene-reader", daemon=True
        )
        self._reader.start()

    def stop(self) -> None:
        with self._lock:
            thread, self._thread = self._thread, None
            proc, self._proc = self._proc, None
            conn, self._conn = self._conn, None
            self._stop.set()
        if thread is not None:
            thread.join(timeout=5.0)
            engine, self._engine = self._engine, None
            if engine is not None:
                engine.close()
        if conn is not None:
            with contextlib.suppress(Exception):
                conn.send(("stop",))
        if proc is not None:
            proc.join(timeout=5.0)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=2.0)
        if conn is not None:
            with contextlib.suppress(Exception):
                conn.close()
        with self._lock:
            self._updates.clear()
            self._live.clear()
            self._status = _off_status(self.options["voxel"])
            self._poses = []
            self._torso = None
            self._reply_cv.notify_all()

    # -- thread mode -------------------------------------------------------------

    def _thread_loop(self) -> None:
        last_status = 0.0
        while not self._stop.is_set():
            with self._lock:
                engine = self._engine
                if engine is None:
                    return
                engine.step()
                updates = engine.take_updates()
                if updates:
                    self._updates.extend(updates)
                self._add_live(engine.take_live())
                now = time.perf_counter()
                if now - last_status >= STATUS_S:
                    last_status = now
                    self._status = engine.status()
                    self._poses = engine.camera_poses()
                    self._torso = engine.torso_from_scene()
            self._stop.wait(STEP_S)

    # -- process mode --------------------------------------------------------------

    def _read_loop(self, conn: Any) -> None:
        while True:
            try:
                msg = conn.recv()
            except (EOFError, OSError):
                break
            kind = msg[0]
            with self._lock:
                if kind == "updates":
                    if msg[1] == self._gen:
                        self._updates.extend(msg[2])
                elif kind == "live":
                    if msg[1] == self._gen:
                        self._add_live(msg[2])
                elif kind == "status":
                    self._status, self._poses, self._torso = msg[1], msg[2], msg[3]
                elif kind == "reply":
                    self._replies[msg[1]] = [msg[2]]
                    self._reply_cv.notify_all()
                elif kind == "fatal":
                    self._status = {
                        **_off_status(self.options["voxel"]),
                        "state": "error",
                        "message": msg[1],
                    }
        with self._lock:
            self._reply_cv.notify_all()

    def _send(self, msg: tuple[Any, ...]) -> None:
        """Deliver a command (thread mode: apply it directly)."""
        if self.mode == "thread":
            with self._lock:
                if self._engine is not None:
                    _apply(
                        self._engine,
                        msg,
                        lambda r: self._replies.__setitem__(r[1], [r[2]]),
                    )
            return
        conn = self._conn
        if conn is None:
            return
        try:
            conn.send(msg)
        except (OSError, BrokenPipeError, ValueError):
            _logger.warning("scene: worker pipe closed")

    def _request(self, kind: str, *args: Any, timeout: float) -> Any:
        with self._lock:
            if not self.running:
                return None
            self._seq += 1
            seq = self._seq
        if self.mode == "thread":
            msg = (kind, seq, *args)
            self._send(msg)
            with self._lock:
                return self._replies.pop(seq, [None])[0]
        self._send((kind, seq, *args))
        end = time.monotonic() + timeout
        with self._lock:
            while seq not in self._replies:
                left = end - time.monotonic()
                if left <= 0 or self._conn is None:
                    return None
                self._reply_cv.wait(left)
            return self._replies.pop(seq)[0]

    # -- API -------------------------------------------------------------------------

    def feed(self, batch: FeedBatch) -> None:
        if not batch:
            return
        if self.mode == "thread":
            with self._lock:
                if self._engine is not None:
                    self._engine.feed(batch)
            return
        self._send(("feed", pack_batch(batch)))

    def take_updates(self) -> list[bytes]:
        with self._lock:
            out, self._updates = self._updates, []
        return out

    def _add_live(self, messages: list[bytes]) -> None:
        """Keep new setups and only the newest frame of each (lock held)."""
        for msg in messages:
            if live_kind(msg) == "frame":
                sid = live_frame_setup(msg)
                self._live = [
                    m
                    for m in self._live
                    if live_kind(m) != "frame" or live_frame_setup(m) != sid
                ]
            self._live.append(msg)

    def take_live(self) -> list[bytes]:
        with self._lock:
            out, self._live = self._live, []
        return out

    def snapshot(self, lod: int | None = None, timeout: float = 2.0) -> list[bytes]:
        out = self._request("snapshot", lod, timeout=timeout)
        return list(out) if out else []

    def pick(self, origin: Any, direction: Any, timeout: float = 1.0) -> PickHit | None:
        o = np.asarray(origin, float).reshape(3)
        d = np.asarray(direction, float).reshape(3)
        return self._request("pick", o, d, timeout=timeout)

    def reset(self) -> None:
        """Clear the scene. Once this returns, :meth:`take_updates` gives
        nothing fused before the reset (in-flight updates are dropped)."""
        with self._lock:
            self._gen += 1
            self._updates.clear()
            self._live.clear()
            self._send(("reset", self._gen))

    def set_paused(self, on: bool) -> None:
        self._send(("pause", bool(on)))

    def set_pose_lost(self, lost: bool) -> None:
        self._send(("lost", bool(lost)))

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {**self._status, "cameraPoses": list(self._poses)}

    def camera_poses(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._poses)

    def torso_from_scene(self) -> list[float] | None:
        with self._lock:
            return None if self._torso is None else list(self._torso)

    def save(self, path: str | Path, timeout: float = 10.0) -> None:
        result = self._request("save", str(path), timeout=timeout)
        if isinstance(result, Exception):
            raise result

    def load(self, path: str | Path, timeout: float = 10.0) -> bool:
        return bool(self._request("load", str(path), timeout=timeout))


def _off_status(voxel: float) -> dict[str, Any]:
    return {
        "state": "off",
        "message": NO_CAMERAS,
        "frame": "base",
        "epoch": 0,
        "mapEpoch": None,
        "voxel": voxel,
        "chunk": CHUNK,
        "voxels": 0,
        "memoryMB": 0.0,
        "pose": {"source": "fixed", "quality": "ok"},
        "cameras": [],
        "sessionS": 0.0,
        "backend": None,
        "frameMs": 0.0,
        "fineVoxel": None,
    }
