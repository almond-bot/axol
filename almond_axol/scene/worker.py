"""The scene worker: depth maps plus robot poses in, SCN1 voxel chunks out.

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
    (the hub asks for LOD 0 and 1, so it doesn't build LOD 1 itself).
    ``options``: :class:`EngineOptions` fields as a dict (voxel size, voxel
    budget, ``autosave``...).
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
``take_clouds() -> list[bytes]``
    Live point clouds (:mod:`almond_axol.scene.clouds`) since the last call:
    the newest ``LPC1`` of each depth camera. Never blocks.
``set_outputs(live: bool, clouds: bool) -> None``
    Which live outputs anyone is watching: the head camera's live view and
    the point clouds. An output nobody watches is not made (both are on
    until this is called).
``take_views() -> list[bytes]``
    Captured view messages (:mod:`almond_axol.scene.views`) since the last
    call, oldest first: new views, tile updates, drops, and a clear after a
    reset. Never blocks.
``view_coverage(points, timeout=1.0) -> np.ndarray | None``
    Which scene-frame points some captured view shows; the others are the
    gaps no view has seen. Blocks for a round trip.
``snapshot(lod: int | None = None, timeout=2.0) -> list[bytes]``
    The whole scene for a new viewer: at each LOD (or only ``lod``), the first
    message flagged replace-all (a clear if the scene is empty), then the shown
    fine octants (with ``lod`` None or -1). Blocks for a worker round trip.
``pick(origin, direction, timeout=1.0) -> PickHit | None``
    Ray from ``origin`` along ``direction`` (scene frame) against the full-
    resolution scene. None for a miss or a timeout. Blocks for a round trip.
``coverage(T_scene_box, shape, cell, timeout=2.0) -> ndarray | None``
    Which cells of a box the cameras have seen: free, a surface, or unknown
    (:mod:`almond_axol.scene.coverage`), for the arm-camera scan. Blocks for
    a worker round trip.
``unproven(centre, radius, timeout=1.0) -> ndarray | None``
    The shown cells near a point that were never seen with the robot away
    from them: what may be the robot's own outline rather than a thing in
    the room. Blocks for a worker round trip.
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
    last frame's fusion time, fine level included), ``cloudMs`` (the last
    point cloud's encode time), ``fineVoxel`` (the fine
    level's cell size, or None when it is off), ``fineMs`` and ``fine``
    (``{"voxels", "chunks", "shown", "memoryMB"}``; ``memoryMB`` above
    includes it).
``camera_poses() -> list[dict]``
    ``[{"slot", "m": [12], "fov": [h, v]}]`` for the ``cameras`` message:
    each depth camera's latest pose in the scene frame (top 3 rows of the 4x4,
    row-major) and its field of view in degrees. A wrist camera lined up
    with the head camera (:mod:`almond_axol.scene.agree`) also has ``fix``,
    12 numbers: a viewer draws its live cloud at the cloud's pose times it.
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

What the robot hides stays. The robot's own arms and body are cut out of
every depth map, with a band around them (:data:`~almond_axol.scene.posing.MASK_MARGIN_M`).
Nothing is carved through those pixels, and a proven cell inside the band
keeps its state, so a box the arm reaches over is still in the scene when
the arm leaves. It goes when a camera sees that space empty with nothing in
the way. A real wrist camera never carves (:data:`REAL_WRISTS_CARVE`).

Rules the engine applies per frame (plan section 2.4): only ``depth-shm``
(the ZED SDK's neural depth, :mod:`almond_axol.scene.sdk_depth`) and ``sim``
sources; a ``depth-shm`` source whose ``shm_meta`` has an ``"error"`` shows
that message instead; skip when the camera moves faster than 0.15 m/s or
0.5 rad/s, when joint samples have a gap, or when the frame is older than
0.3 s when processed; on odometry (Jelly without lidar) skip while the base
moves and for 0.5 s after, and clear the scene after more than 5 cm of
travel since the last fused frame.

Cost
────
The worker runs in its own process at ``nice`` 10, on the cores no real-time
camera thread uses where the host has them
(:func:`almond_axol.utils.affinity.pin_scene`), with one OpenCV thread and
one BLAS thread. A frame's work is all NumPy and OpenCV on the full depth map:
cleaning, the floor fit (on a grid about ``FLOOR_GRID_W`` wide), the robot
mask (on a grid about ``MASK_GRID_W`` wide), and the fusion, which picks its
own samples (:meth:`~almond_axol.scene.voxels.ChunkedScene.integrate`). A
960 x 600 map costs about 55 ms on one core of an x86 cloud host, so 10 maps
a second take about half a core.

In the worker process each depth camera has a thread (``scene-cam-<slot>``)
that reads, cleans and publishes its maps, and one more thread fuses
(:meth:`SceneEngine.start_intake`, :meth:`SceneEngine.start_fusion`). Most of
that work is NumPy, OpenCV and zlib, which release the GIL, so the cameras
spread over the cores the worker has. A map nobody needs (not fused, and no
live view or cloud due) is not cleaned. When fusion falls behind it fuses the
newest frame whose pose is known and counts the older ones as stale: Teleop
doesn't record, so a fresh scene is worth more than a complete one.
"""

from __future__ import annotations

import contextlib
import functools
import logging
import math
import multiprocessing as mp
import os
import secrets
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from .agree import EVERY_S, LOAD, Agreement
from .clouds import CloudPublisher, cloud_slot
from .coverage import OBSERVE_EVERY_S, Coverage
from .feed import BaseSample, FeedBatch, JointSample
from .fine import GRIPPER_LINKS, FineLevel
from .fine import MAX_VOXELS as FINE_MAX_VOXELS
from .fine import RANGE_M as FINE_RANGE_M
from .fine import REACH_M as FINE_REACH_M
from .floor import FloorAnchor
from .history import (
    JointState,
    RobotHistory,
    load_scene,
    pose_distance,
    save_scene,
)
from .live import LivePublisher
from .live import frame_setup as live_frame_setup
from .live import message_kind as live_kind
from .posing import (
    HEAD_SLOT,
    MASK_MARGIN_M,
    ROBOT_AWAY_M,
    WRIST_CLOUD_MARGIN_M,
    SIM_WRIST_LINKS,
    STALE_S,
    STEADY_MPS,
    STEADY_RADPS,
    CURRENT_FIX,
    TORSO_LINK,
    RobotPoser,
    camera_link,
    pose_at,
    pose_frame,
)
from .protocol import CHUNK, FINE_LOD, encode_clear
from .types import DepthFrame, DepthSourceSpec, PickHit
from .views import MAX_VIEWS, ViewKeeper
from .voxels import ChunkedScene

# Whether a real wrist camera's depth goes into the fused scene (else only
# to the live view and the point clouds). Simulated wrists (exact poses)
# always fuse.
FUSE_REAL_WRISTS = True
# Whether a real wrist camera's depth also carves: frees the cells in front
# of what it sees. A wrist camera is placed through seven arm joints, and its
# depth lands 2 to 3 cm and 5 to 7 degrees off the robot's own body, more
# than the 3 cm carve margin at arm's length. Carving with it frees a table
# top or a thin box wall that is really there. Off, a real wrist camera only
# fills gaps: it adds cells where the scene holds none nearby (the inside of
# a box, what the arm hides from the head camera), and never frees one.
REAL_WRISTS_CARVE = False
# How far a camera that only fills gaps reaches (m): 7 degrees off is 6 cm
# at this range, as far as the gap rule looks for a surface the scene
# already holds (:meth:`~almond_axol.scene.voxels.ChunkedScene.gap_filter`).
WRIST_FILL_RANGE_M = 0.5


def fuses_into_scene(spec: DepthSourceSpec) -> bool:
    """Whether ``spec``'s depth goes into the fused scene (see
    :data:`FUSE_REAL_WRISTS`); every camera still feeds the live view and
    the point clouds."""
    return spec.kind == "sim" or spec.slot == HEAD_SLOT or FUSE_REAL_WRISTS


def carves_scene(spec: DepthSourceSpec) -> bool:
    """Whether ``spec``'s depth frees cells it sees past, or only fills gaps
    (see :data:`REAL_WRISTS_CARVE`)."""
    return spec.kind == "sim" or spec.slot == HEAD_SLOT or REAL_WRISTS_CARVE


_logger = logging.getLogger(__name__)


def _log_floor(slot: str, moves: str, fit: FloorAnchor, T_base_raw: np.ndarray) -> None:
    """Log a floor correction as it settles: how far it moves what, the
    floor's tilt, and where the camera was (its height and how far it looks
    down), so a correction can be checked against what the cameras show."""
    look = -float(np.asarray(T_base_raw)[2, 2])  # the optical axis's downward share
    _logger.info(
        "scene: %s floor correction %+.1f cm on %s, floor tilt %.1f deg; "
        "camera at %.0f cm, looking %.0f deg down",
        slot,
        fit.offset * 100.0,
        moves,
        fit.tilt_deg,
        float(np.asarray(T_base_raw)[2, 3]) * 100.0,
        math.degrees(math.asin(max(-1.0, min(1.0, look)))),
    )


# Depth ranges by camera (metres): (min, max).
HEAD_RANGE = (0.3, 4.0)
NANO_RANGE = (0.03, 1.2)
# The fused scene takes nothing nearer to a real camera than this (m).
SCENE_NEAR_M = 0.3
DEFAULT_FPS = 3.0
# A camera moving faster than STEADY_MPS / STEADY_RADPS fuses only this far
# (m): at 1 rad/s, 5 ms of timing error moves a point 1 cm at 2 m.
MOVING_RANGE_M = 2.0
# Frames held while their pose arrives (lidar poses come ~0.1-0.2 s late).
QUEUE_LEN = 8
# Frames are fused at most this often (Hz). The camera may compute depth
# faster: every frame still goes to the live view at once.
FUSE_HZ = 10.0
# How often a camera is checked for a new depth map (s).
POLL_S = 0.01
# Points this far below the fitted floor are dropped (m): depth noise only.
FLOOR_GUARD_M = 0.04
# The floor fit samples about this many pixels across the map.
FLOOR_GRID_W = 160
# The robot mask tests a grid about this many pixels wide.
MASK_GRID_W = 240
STEP_S = 0.01
# The worker subprocess's name (its comm on Linux).
WORKER_NAME = "axol-scene"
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
CAMERA_STALLED = "No new images from this camera."

# A depth map counts as fresh when its capture time is at most this old when
# read (normally 0.1-0.2 s).
CAMERA_FRESH_S = 1.0
# A depth camera with no fresh map for this long shows as "stalled" (the
# video relay reconnects such a camera, see almond_axol.video.camera_watch).
CAMERA_STALL_S = 5.0
# Time a depth camera gets for its first map after it was added (s).
CAMERA_START_S = 15.0


@dataclass
class EngineOptions:
    voxel: float = 0.02
    max_voxels: int = 2_000_000
    floor_anchor: bool = True
    """Fit the floor the head camera sees and correct the torso's pose over
    the base so the floor sits at ``z = 0`` (:mod:`almond_axol.scene.floor`)."""
    autosave: str | None = None
    """Scene file loaded at start and written at stop (None: no autosave)."""
    threads: int = 1
    """OpenCV and BLAS threads in the worker process."""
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
    live_calib_dir: str | None = None
    """Where the head camera's ``SN<serial>.conf`` is (None: the ZED SDK's
    settings folder), for the live view's UVs into the raw video."""
    live_align: tuple[float, float, float] | None = None
    """Extra rotation (rad, a rotation vector) between the ZED SDK's rectified
    frame and the factory calibration's, for the live view's colors
    (:func:`almond_axol.scene.live.fit_alignment`)."""
    coverage: bool = True
    """Record which space the cameras have seen (:mod:`almond_axol.scene.coverage`),
    for the arm-camera scan."""
    clouds: bool = True
    """Make a live point cloud of every depth camera's frames
    (:mod:`almond_axol.scene.clouds`)."""
    views: bool = True
    """Keep captured views: camera-quality keyframes of every depth camera
    (:mod:`almond_axol.scene.views`)."""
    max_views: int = MAX_VIEWS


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
    sdk: Any = None
    sim: Any = None
    queue: deque = field(default_factory=lambda: deque(maxlen=QUEUE_LEN))
    """``_Pending`` frames waiting for their pose, oldest first."""
    last_t: float = -math.inf
    queued_t: float = -math.inf
    """Fusion slot clock: the time the newest queued frame was counted at."""
    live_t: float = -math.inf
    """Capture time of the newest frame sent to the live view."""
    live: deque = field(default_factory=lambda: deque(maxlen=64))
    """``(now, age_s)`` per frame sent to the live view."""
    cloud_t: float = -math.inf
    """Capture time of the newest frame made into a point cloud."""
    fuse_range: float = 4.0
    next_poll: float = 0.0
    fused: deque = field(default_factory=lambda: deque(maxlen=64))
    skipped: dict = field(default_factory=lambda: {"moving": 0, "stale": 0})
    K: tuple[float, float, float, float] | None = None
    dims: tuple[int, int] | None = None
    last_verdict: str = ""
    last_verdict_at: float = -math.inf
    anchor: FloorAnchor | None = None
    floor_check: FloorAnchor | None = None
    """A wrist camera's own floor fit, on its raw pose: whether the head
    camera's correction (:attr:`RobotPoser.body_fix`) holds where it is."""
    sdk_K: tuple[float, float, float, float] | None = None
    read_ms: float = 0.0
    map_size: tuple[int, int] | None = None
    """``(w, h)`` of the newest depth map read."""
    opened_at: float = -math.inf
    """When the camera was added (the engine's clock)."""
    fresh_at: float = -math.inf
    """When the camera last gave a fresh depth map (see ``CAMERA_FRESH_S``)."""
    coverage_t: float = -math.inf
    """Capture time of the newest frame added to the coverage record."""
    speed: tuple[float, float] = (math.inf, math.inf)
    """The camera's speed (m/s, rad/s) at the frame being fused."""

    @property
    def slot(self) -> str:
        return self.spec.slot


def _live_status(cam: _Cam, now: float) -> dict[str, Any]:
    """``liveFps`` and ``liveAgeMs`` (median capture-to-send time) over the
    last ``FPS_WINDOW_S``, for a camera with a live view."""
    recent = [(t, age) for t, age in cam.live if now - t <= FPS_WINDOW_S]
    if not recent:
        return {}
    fps = (
        (len(recent) - 1) / (recent[-1][0] - recent[0][0])
        if len(recent) >= 2 and recent[-1][0] > recent[0][0]
        else 0.0
    )
    ages = sorted(age for _t, age in recent)
    return {"liveFps": round(fps, 2), "liveAgeMs": round(ages[len(ages) // 2] * 1e3)}


@dataclass
class _Pending:
    frame: DepthFrame
    masked: np.ndarray | None = None
    """``frame.depth`` with the robot cut out, when already worked out with
    the joints at the frame's time (the live view did it)."""
    away: Any = None
    """With ``masked``: the pixels that show something well away from the
    robot (:meth:`SceneEngine._mask_robot_base`)."""


def _is_nano(spec: DepthSourceSpec) -> bool:
    return "nano" in spec.model_name.lower()


def _scene_locked(method):  # noqa: ANN001, ANN202
    """Run ``method`` holding the engine's scene lock."""

    @functools.wraps(method)
    def run(self, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003, ANN202
        with self._scene_lock:
            return method(self, *args, **kwargs)

    return run


class SceneEngine:
    """The worker's core: sources, history, fusion, output.

    :meth:`step` polls the cameras, sends each new depth map to the live view
    and fuses what is ready, all on the calling thread. The worker process
    calls :meth:`start_fusion` and :meth:`start_intake` instead.
    :meth:`start_fusion` moves fusion to a thread of its own: a fused frame
    takes several times as long as a live one, and on the calling thread it
    held up the live view and the robot's samples behind it.
    :meth:`start_intake` gives each depth camera a thread of its own that
    reads, cleans and publishes its maps (live view and point cloud): most
    of that work is OpenCV, zlib and large NumPy operations that let go of
    the GIL, so the cameras run side by side on the worker's cores instead
    of queueing behind one another. The scene, its output and the robot
    history each have a lock.

    When fusion falls behind (a slow host, three cameras), it fuses each
    camera's newest frame whose pose is known and drops the older ones:
    freshness beats completeness.
    """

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
        self.coverage = Coverage() if self.options.coverage else None
        self.history = RobotHistory()
        self.live = (
            LivePublisher(
                calib_dir=self.options.live_calib_dir, align=self.options.live_align
            )
            if self.options.live
            else None
        )
        self.views = (
            ViewKeeper(
                max_views=self.options.max_views, start_id=secrets.randbits(30) + 1
            )
            if self.options.views
            else None
        )
        self.clouds = CloudPublisher() if self.options.clouds else None
        # Lines the wrist cameras up with the head camera, on a thread of its
        # own that starts with the first real wrist camera's frame.
        self.agreement = Agreement(HEAD_SLOT)
        self._agree_thread: threading.Thread | None = None
        self._agree_stop = threading.Event()
        # Whether anyone watches the live view and the clouds (set_outputs).
        self.want_live = True
        self.want_clouds = True
        self._last_cloud_ms = 0.0
        if self.views is not None:
            self.views.epoch = self.scene.epoch
        self._view_out: list[bytes] = []
        self.cams: dict[str, _Cam] = {}
        # Held while the scene (coarse and fine) changes or is read.
        self._scene_lock = threading.RLock()
        # Held while ``_out`` changes.
        self._out_lock = threading.Lock()
        self._fusion: threading.Thread | None = None
        self._fusion_stop = threading.Event()
        # Per-camera intake threads (start_intake): slot -> (thread, stop).
        self._intake_on = False
        self._intake: dict[str, tuple[threading.Thread, threading.Event]] = {}
        self.paused = False
        self.pose_lost = False
        self._out: list[bytes] = []
        self.reset_gen = 0
        self._odom_anchor: np.ndarray | None = None
        self._frames = 0
        self._last_frame_ms = 0.0
        self._last_step_ms = 0.0
        self._last_live_ms = 0.0
        # Depth pixels cut out because they landed on the robot.
        self.masked_px = 0
        # Per frame (slot, t): its pixels well away from the robot, from
        # _mask_robot_base until the frame's caller takes them.
        self._aways: dict[tuple[str, float], np.ndarray] = {}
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
                self._start_intake_for(self.cams[slot])

    def _open_cam(self, spec: DepthSourceSpec) -> _Cam:
        cam = _Cam(spec)
        cam.opened_at = self.clock()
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
        elif spec.kind == "depth-shm":
            meta = spec.shm_meta or {}
            if meta.get("error"):
                # The camera streams video but gives no depth (see
                # almond_axol.video.depth_specs): say why.
                cam.state, cam.message = "unavailable", str(meta["error"])
                return cam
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
        elif self.options.floor_anchor and self.poser.base == "floor":
            cam.floor_check = FloorAnchor()
        return cam

    def _fix_for(self, cam: _Cam) -> np.ndarray | None:
        """The torso correction ``cam``'s frames are posed and masked with.

        The head camera's floor fit moves everything on the lift
        (:attr:`RobotPoser.body_fix`), which is right when the lift's reading
        is off. When only the head camera's own pose or depth is off, the
        arms are where the URDF puts them, and moving them puts a wrist
        camera's floor, and the robot's base it sees, that far off: a sheet
        above the floor and one above the base. A wrist camera that has
        fitted the floor itself uses its own correction.
        """
        fix = self.poser.body_fix
        check = cam.floor_check
        if check is None or not check.active:
            return fix
        return check.matrix()

    def _close_cam(self, cam: _Cam) -> None:
        if cam.anchor is not None:
            self.poser.body_fix = None
        self._stop_intake_for(cam)
        if self.clouds is not None:
            self.clouds.forget(cam.slot)
        self.agreement.forget(cam.slot)
        if cam.reader is not None:
            with contextlib.suppress(Exception):
                cam.reader.close()
        cam.reader = None

    def feed(self, batch: FeedBatch) -> None:
        self.history.add(batch)
        if self.history.take_epoch_change():
            self.reset()

    @_scene_locked
    def reset(self) -> None:
        with self._out_lock:
            self._out.clear()  # nothing fused before the reset may come out
            self._view_out.clear()
        self.scene.clear(new_epoch=True)
        if self.fine is not None:
            self.fine.clear()
        if self.coverage is not None:
            self.coverage.clear()
        self._odom_anchor = None
        self._emit_clear()
        self._clear_views()

    def _clear_views(self) -> None:
        """Drop every captured view (scene lock held)."""
        if self.views is None:
            return
        self.views.clear(self.scene.epoch)
        self._collect_views()

    def _collect_views(self) -> None:
        if self.views is None:
            return
        out = self.views.take()
        if out:
            with self._out_lock:
                self._view_out.extend(out)

    @_scene_locked
    def _emit_clear(self) -> None:
        self.scene.take_dirty()
        self.scene.forget_sent()
        out = [encode_clear(self.scene.epoch, lod) for lod in self.lods]
        for key in self.scene.keys():
            for lod in self.lods:
                msg = self.scene.encode_update(key, lod)
                if msg is not None:
                    out.append(msg)
        if self.fine is not None:
            self.fine.scene.take_dirty()
            out.extend(self.fine.snapshot(self.scene.epoch))
        with self._out_lock:
            self._out.extend(out)

    def set_paused(self, on: bool) -> None:
        if self.paused and not on:
            # Nothing was read while paused: start the stall clocks again.
            now = self.clock()
            for cam in self.cams.values():
                cam.fresh_at = max(cam.fresh_at, now)
        self.paused = bool(on)

    def set_pose_lost(self, lost: bool) -> None:
        self.pose_lost = bool(lost)

    def set_outputs(self, live: bool, clouds: bool) -> None:
        """Which live outputs anyone watches: what nobody watches isn't made."""
        self.want_live = bool(live)
        self.want_clouds = bool(clouds)
        if not clouds and self.clouds is not None:
            self.clouds.take()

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
        if cam.slot in self._intake:
            return 0  # its own thread reads it
        self._poll_cam(cam, now)
        if self._fusion is not None:
            return 0
        return self._fuse_next(cam, now)

    def _poll_cam(self, cam: _Cam, now: float) -> None:
        """Read a new depth map, if there is one, into the live view and the queue."""
        if now >= cam.next_poll:
            cam.next_poll = now + POLL_S
            got = self._read_depth(cam)
            if got is not None:
                if now - got[2] <= CAMERA_FRESH_S:
                    cam.fresh_at = now
                self._accept(cam, *got, now)

    def _fuse_next(self, cam: _Cam, now: float) -> int:
        """Fuse the newest queued frame whose pose is known. Returns frames fused.

        Frames are judged oldest first, and judging stops at the first one
        still waiting for its pose (the lidar's comes late): a newer frame
        that would wait even longer never takes its place. Of the frames
        whose pose is known, only the newest is fused; the older ones count
        as stale. That only happens when fusion fell behind the cameras, and
        then a fresh frame is worth more than an old one.
        """
        ready: tuple[_Pending, np.ndarray] | None = None
        while cam.queue:
            item = cam.queue[0]
            verdict = self._judge(cam, item.frame.t, now)
            if verdict is None:
                break
            cam.queue.popleft()
            cam.last_t = item.frame.t
            if verdict[0] != "ok":
                continue
            if ready is not None:
                cam.skipped["stale"] += 1
            ready = (item, verdict[1])
        if ready is None:
            return 0
        item, T_world_cam = ready
        start = time.perf_counter()
        fused = self._fuse(
            cam, item.frame, T_world_cam, now, masked=item.masked, away=item.away
        )
        self._last_step_ms = (time.perf_counter() - start) * 1e3
        return fused

    def _accept(
        self, cam: _Cam, depth: np.ndarray, rgb: np.ndarray, t: float, now: float
    ) -> None:
        """A new depth map: show it in the live view now, and queue it for
        fusion (at most ``FUSE_HZ``) to wait for its pose."""
        try:
            newest = cam.queue[-1].frame.t
        except IndexError:  # empty, or fusion just took the last one
            newest = cam.last_t
        if t <= max(newest, cam.live_t, cam.cloud_t):
            return
        gap = 1.0 / FUSE_HZ
        fuse = t - cam.queued_t >= 0.9 * gap
        if not fuse and not self._wants_live(cam, t):
            return  # nobody needs this map: don't clean it
        start = time.perf_counter()
        frame = self._sdk_for(cam).frame(cam.slot, t, depth, rgb, cam.sdk_K)
        masked = self._publish_live(cam, frame, now)
        away = self._aways.pop((frame.slot, frame.t), None)
        self._last_live_ms = cam.read_ms + (time.perf_counter() - start) * 1e3
        if fuse:
            # Count the slot from where it was due, so a 15 Hz camera fuses
            # two frames in three (10 Hz), not every other one.
            cam.queued_t = max(cam.queued_t + gap, t - gap)
            cam.queue.append(_Pending(frame, masked, away))

    def _wants_live(self, cam: _Cam, t: float) -> bool:
        """Whether a map captured at ``t`` goes to the live view or the
        point clouds."""
        live = self.live
        if live is not None and self.want_live and cam.slot in live.slots:
            return True
        clouds = self.clouds
        return clouds is not None and self.want_clouds and clouds.due(cam.slot, t)

    def _publish_live(
        self, cam: _Cam, frame: DepthFrame, now: float
    ) -> np.ndarray | None:
        """Send ``frame`` to the live view and the point clouds without
        waiting for its pose: the joints at its time (or the newest), and the
        base pose carried forward from the newest one
        (:meth:`RobotHistory.base_predict`). The robot is cut out and the
        floor guard applied as in fusion (with the floor fit as it stands).
        Returns the depth with the robot cut out when the joints at the
        frame's time were known, for fusion to reuse."""
        live = self.live
        live_on = live is not None and self.want_live and cam.slot in live.slots
        clouds = self.clouds
        cloud_on = (
            clouds is not None and self.want_clouds and clouds.due(cam.slot, frame.t)
        )
        if not (live_on or cloud_on) or cam.link is None:
            return None
        if self.pose_lost and self.history.base_source == "lidar":
            return None
        _js, joints = self.history.joints_at(frame.t)
        exact = joints is not None
        if joints is None:
            joints = self.history.latest_joints()
            if joints is None and not self.poser.is_static(cam.link):
                return None
        base = self.history.base_predict(frame.t)
        if base is None:
            return None
        # The pose with the floor fit as it stands: the fit moves the torso,
        # so the camera and the arms it sees move together. One copy of the
        # fit for the pose and the mask (the fusion thread updates it).
        fix = self._fix_for(cam)
        T_base_cam = self.poser.fixed(
            cam.link, self._base_cam(cam, joints, raw=True), fix
        )
        masked = self._mask_robot_base(frame, T_base_cam, joints, fix)
        depth = masked
        anchor = cam.anchor
        if anchor is not None and anchor.active:
            guard = _below(frame.depth, frame.K, T_base_cam, -FLOOR_GUARD_M)
            if np.any(guard):
                depth = np.where(guard, np.float32(0.0), depth)
        T_world_cam = base.T_world_base @ T_base_cam
        cut = (frame.depth > 0) & (masked <= 0)
        C = self.agreement.correction(cam.slot, T_base_cam)
        T_shown = T_world_cam if C is None else T_world_cam @ C
        if live_on and live.publish(  # type: ignore[union-attr]
            cam.spec, depth, frame.K, T_shown, frame.t, self.scene.epoch, cut
        ):
            cam.live_t = frame.t
            cam.live.append((now, now - frame.t))
        if cloud_on:
            depth, cut = self._cloud_cut(
                cam, frame, depth, cut, T_base_cam, joints, fix
            )
            self._publish_cloud(cam, frame, depth, T_world_cam, cut)
        return masked if exact else None

    def _cloud_cut(
        self,
        cam: _Cam,
        frame: DepthFrame,
        depth: np.ndarray,
        cut: np.ndarray,
        T_base_cam: np.ndarray,
        joints: JointState | None,
        fix: Any,
    ) -> tuple[np.ndarray, np.ndarray]:
        """The depth ``frame``'s point cloud shows, and where the robot is cut
        out of it: ``depth`` and ``cut`` as they are, but for a wrist camera
        with a narrower band round the robot
        (:data:`~.posing.WRIST_CLOUD_MARGIN_M`)."""
        if cam.slot == HEAD_SLOT or not self.poser.shapes or not cut.any():
            return depth, cut
        mask = self.poser.robot_mask(
            frame.depth,
            frame.K,
            T_base_cam,
            joints.q_left if joints is not None else None,
            joints.q_right if joints is not None else None,
            joints.lift_raised if joints is not None else None,
            margin=WRIST_CLOUD_MARGIN_M,
            step=max(1, frame.w // MASK_GRID_W),
            fix=fix,
        )
        back = cut & ~mask
        return np.where(back, frame.depth, depth), mask

    def _publish_cloud(
        self,
        cam: _Cam,
        frame: DepthFrame,
        depth: np.ndarray,
        T_world_cam: np.ndarray,
        cut: np.ndarray | None,
    ) -> None:
        """Make ``frame`` (its depth as cut and guarded) into a point cloud."""
        clouds = self.clouds
        if clouds is None or frame.rgb is None:
            return
        if clouds.publish(
            cam.slot,
            depth,
            frame.rgb,
            frame.K,
            T_world_cam,
            frame.t,
            self.scene.epoch,
            cut,
        ):
            cam.cloud_t = frame.t
            self._last_cloud_ms = clouds.last_ms

    def _base_cam(
        self, cam: _Cam, joints: JointState | None, *, raw: bool = False
    ) -> np.ndarray:
        """The camera's pose on the robot (``T_base_cam``) at ``joints``,
        with the floor fit's correction of the torso (``raw``: as the URDF
        and the lift put it)."""
        assert cam.link is not None
        if self.poser.is_static(cam.link) or joints is None:
            return self.poser.base_from(cam.link, raw=raw)
        return self.poser.base_from(
            cam.link,
            joints.q_left,
            joints.q_right,
            joints.lift_raised,
            head=joints.head,
            raw=raw,
        )

    def _place(
        self, cam: _Cam, frame: DepthFrame, T_world_raw: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
        """``(T_world_cam, T_base_cam, fix, guard)`` for a frame posed by the
        URDF and the lift (``T_world_raw``): its pose with the floor fit's
        height correction, the correction used, and the pixels to drop as
        below the floor (None: no guard).

        See :mod:`almond_axol.scene.floor`. The head camera's frame is folded
        into the fit first, on its raw pose, and the correction goes to the
        poser (:attr:`RobotPoser.body_fix`): it moves everything on the lift,
        so the head camera, the arms and the wrist cameras all move together. The guard
        only runs for the camera with the fit, once the floor has been
        fitted, so a camera that never sees the floor loses nothing.
        """
        _s, base = self.history.base_at(frame.t)
        T_world_base = base.T_world_base if base is not None else np.eye(4)
        T_base_raw = np.linalg.inv(T_world_base) @ np.asarray(T_world_raw, float)
        anchor = cam.anchor
        if anchor is not None:
            _js, joints = self.history.joints_at(frame.t)
            lift = joints.lift_raised if joints is not None else None
            cam_xy = T_base_raw[:2, 3]
            # The fit wants a few thousand points: a grid about FLOOR_GRID_W wide.
            step = max(1, round(frame.w / FLOOR_GRID_W))
            sub = frame.depth[::step, ::step]
            sub = np.where(sub <= cam.max_range, sub, np.float32(0.0))
            pts, _idx = _depth_points(sub, _sub_K(frame.K, step), T_base_raw)
            was = anchor.settled
            anchor.update(pts, cam_xy, lift)
            self.poser.body_fix = anchor.matrix() if anchor.active else None
            if anchor.settled and not was:
                _log_floor(
                    cam.slot, "the torso (every camera on it)", anchor, T_base_raw
                )
        elif cam.floor_check is not None:
            _js, joints = self.history.joints_at(frame.t)
            lift = joints.lift_raised if joints is not None else None
            step = max(1, round(frame.w / FLOOR_GRID_W))
            sub = frame.depth[::step, ::step]
            sub = np.where(sub <= cam.max_range, sub, np.float32(0.0))
            pts, _idx = _depth_points(sub, _sub_K(frame.K, step), T_base_raw)
            if len(pts) and joints is not None and self.poser.shapes:
                # Not the robot's own deck, a flat plate just above the floor.
                on = self.poser.points_on_robot(
                    pts, joints.q_left, joints.q_right, lift
                )
                pts = pts[~np.asarray(on, bool)]
            was = cam.floor_check.settled
            cam.floor_check.update(pts, T_base_raw[:2, 3], lift)
            if cam.floor_check.settled and not was:
                _log_floor(cam.slot, "this camera", cam.floor_check, T_base_raw)
        fix = self._fix_for(cam)
        assert cam.link is not None
        T_base_cam = self.poser.fixed(cam.link, T_base_raw, fix)
        guard = None
        if anchor is not None and anchor.active:
            guard = _below(frame.depth, frame.K, T_base_cam, -FLOOR_GUARD_M)
        return T_world_base @ T_base_cam, T_base_cam, fix, guard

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
        # A simulated camera is where the URDF puts it (the verdict's pose):
        # the floor fit's correction is the engine's estimate, not the
        # simulator's truth.
        if cam.sim.options.robot:
            frame = cam.sim.frame(t, verdict[1], robot=self._robot_spheres(t))
        else:
            frame = cam.sim.frame(t, verdict[1])
        return self._fuse(cam, frame, verdict[1], now)

    def _robot_spheres(self, t: float) -> tuple[np.ndarray, np.ndarray] | None:
        """The robot's shapes at ``t`` as spheres in the scene frame, for a
        simulated camera to draw (as the URDF and the lift put them)."""
        if not self.poser.shapes:
            return None
        _js, joints = self.history.joints_at(t)
        if joints is None:
            joints = self.history.latest_joints()
        _bs, base = self.history.base_at(t)
        centres, radii = self.poser.spheres(
            joints.q_left if joints is not None else None,
            joints.q_right if joints is not None else None,
            joints.lift_raised if joints is not None else None,
        )
        if base is not None:
            T = base.T_world_base
            centres = centres @ T[:3, :3].T + T[:3, 3]
        return centres, radii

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
        reader = cam.reader
        if reader.seq and reader.latest_seq() == reader.seq:
            reader.request()  # nothing new: keep the camera computing depth
            return None
        start = time.perf_counter()
        try:
            depth, rgb, ts = reader.read_latest()
        except RuntimeError:
            return None
        cam.read_ms = (time.perf_counter() - start) * 1e3
        cam.map_size = (int(depth.shape[1]), int(depth.shape[0]))
        K = reader.K
        if K is None:
            return None
        cam.sdk_K = K
        return depth, rgb, float(ts)

    def _sdk_for(self, cam: _Cam) -> Any:
        if cam.sdk is None:
            from .sdk_depth import SdkDepth  # noqa: PLC0415

            cam.sdk = SdkDepth(min_depth=cam.min_range, max_depth=cam.max_range * 1.5)
        return cam.sdk

    def _judge(
        self, cam: _Cam, t: float, now: float
    ) -> tuple[str, np.ndarray | None] | None:
        """``None`` = wait; else ``("ok", T_world_cam)`` or ``(reason, None)``."""
        if self.pose_lost and self.history.base_source == "lidar":
            self._mark(cam, "lost", now)
            return ("lost", None)
        assert cam.link is not None
        # The pose the URDF and the lift give: :meth:`_place` adds the floor
        # fit's correction when the frame is fused.
        fp = pose_frame(
            self.poser,
            self.history,
            cam.link,
            t,
            now,
            stale_s=self.options.stale_s,
            raw=True,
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
        cam.speed = (lin, ang)
        steady = lin <= STEADY_MPS and ang <= STEADY_RADPS
        cam.fuse_range = cam.max_range if steady else min(cam.max_range, MOVING_RANGE_M)
        self._mark(cam, "ok", now)
        return ("ok", fp.T_world_cam)

    def _mark(self, cam: _Cam, verdict: str, now: float) -> None:
        cam.last_verdict, cam.last_verdict_at = verdict, now

    @_scene_locked
    def _fuse(
        self,
        cam: _Cam,
        frame: DepthFrame,
        T_world_cam: np.ndarray,
        now: float,
        masked: np.ndarray | None = None,
        away: Any = None,
    ) -> int:
        start = time.perf_counter()
        T_world_cam, T_base_cam, fix, guard = self._place(cam, frame, T_world_cam)
        _status, joints = self.history.joints_at(frame.t)
        if joints is None:
            joints = self.history.latest_joints()
        depth = masked
        if depth is None or away is None:
            depth = self._mask_robot_base(frame, T_base_cam, joints, fix)
            away = self._aways.pop((frame.slot, frame.t), True)
        # The pixels the robot itself covers: nothing is carved through them.
        on_robot = None if depth is frame.depth else (frame.depth > 0) & (depth <= 0)
        if guard is not None:
            dropped = int(np.count_nonzero(guard))
            if dropped:
                if depth is frame.depth:
                    depth = depth.copy()
                depth[guard] = 0.0
                self.floor_dropped_px += dropped
        # The camera as it is on the robot, for the clouds the agent measures
        # with, and lined up with the head camera, for everything drawn.
        T_exact = T_world_cam
        T_world_cam = self._lined_up(cam, frame, depth, T_world_cam, T_base_cam)
        # ``depth`` is the frame as fused: robot and below-floor pixels at 0.
        # A frame the live view didn't get on arrival (a sim camera's) goes
        # to it now.
        if (
            self.live is not None
            and frame.t > cam.live_t
            and (cam.sim is not None or self._fusion is None)
        ):
            if self.want_live and self.live.publish(
                cam.spec, depth, frame.K, T_world_cam, frame.t, self.scene.epoch
            ):
                cam.live_t = frame.t
                cam.live.append((now, now - frame.t))
        # And to the point clouds.
        if (
            self.clouds is not None
            and self.want_clouds
            and frame.t > cam.cloud_t
            and (cam.sim is not None or self._fusion is None)
            and self.clouds.due(cam.slot, frame.t)
        ):
            cut = (frame.depth > 0) & (depth <= 0)
            shown, cut = self._cloud_cut(
                cam, frame, depth, cut, T_base_cam, joints, fix
            )
            self._publish_cloud(cam, frame, shown, T_exact, cut)
        if not fuses_into_scene(cam.spec):
            self._last_frame_ms = (time.perf_counter() - start) * 1e3
            cam.fused.append(now)
            cam.message = None
            cam.K = frame.K
            cam.dims = (frame.w, frame.h)
            return 1
        carves = carves_scene(cam.spec)
        if cam.spec.kind != "sim":
            # What is right in front of a wrist camera is for the clouds: in
            # the gripper or about to be, not something to plan round.
            depth = np.where(depth < SCENE_NEAR_M, np.float32(0.0), depth)
        keep = self._keeper(T_world_cam, T_base_cam, joints) if carves else None
        self.scene.integrate(
            depth,
            frame.rgb,
            frame.K,
            T_world_cam,
            frame.t - self.t0,
            min_range=cam.min_range,
            max_range=cam.fuse_range
            if carves
            else min(cam.fuse_range, WRIST_FILL_RANGE_M),
            carve=carves,
            blocked=on_robot,
            keep=keep,
            # A camera that only fills gaps proves nothing: its cells are
            # centimetres off.
            away=away if carves else False,
            insert_filter=None if carves else self.scene.gap_filter(),
        )
        if self.fine is not None:
            fine_start = time.perf_counter()
            self.fine.update_zone(
                self._grippers_at(frame.t), self._zone_camera(cam, frame.t, T_world_cam)
            )
            if carves:
                # 1 cm cells from a camera placed 2 cm off say nothing.
                self.fine.integrate(
                    depth,
                    frame.rgb,
                    frame.K,
                    T_world_cam,
                    frame.t - self.t0,
                    min_range=cam.min_range,
                    max_range=cam.fuse_range,
                    blocked=on_robot,
                )
            self.fine.review(self.scene)
            self._last_fine_ms = (time.perf_counter() - fine_start) * 1e3
        if self.coverage is not None and frame.t - cam.coverage_t >= OBSERVE_EVERY_S:
            cam.coverage_t = frame.t
            self.coverage.observe(
                depth,
                frame.K,
                T_world_cam,
                min_range=cam.min_range,
                max_range=cam.fuse_range,
            )
        if self.views is not None:
            t_s = frame.t - self.t0
            self.views.offer(
                cam.slot, depth, frame.rgb, frame.K, T_world_cam, t_s, speed=cam.speed
            )
            self.views.check(self.scene, t_s)
            self._collect_views()
        self._last_frame_ms = (time.perf_counter() - start) * 1e3
        cam.fused.append(now)
        cam.message = None
        cam.K = frame.K
        cam.dims = (frame.w, frame.h)
        self._frames += 1
        self._collect()
        return 1

    def _lined_up(
        self,
        cam: _Cam,
        frame: DepthFrame,
        depth: np.ndarray,
        T_world_cam: np.ndarray,
        T_base_cam: np.ndarray,
    ) -> np.ndarray:
        """The pose to draw and fuse ``frame`` with: a wrist camera's lined
        up with the head camera (:mod:`almond_axol.scene.agree`). Hands the
        frame to the next fit too, when the camera is steady."""
        if cam.spec.kind == "sim":
            return T_world_cam  # exactly where the model puts it
        lin, ang = cam.speed
        if lin <= STEADY_MPS and ang <= STEADY_RADPS:
            self.agreement.see(
                cam.slot, frame.t, depth, frame.K, T_world_cam, T_base_cam
            )
        if cam.slot == HEAD_SLOT:
            return T_world_cam
        self._start_agree()
        C = self.agreement.correction(cam.slot, T_base_cam)
        return T_world_cam if C is None else T_world_cam @ C

    def _start_agree(self) -> None:
        if self._agree_thread is not None or self._fusion is None:
            return  # without a fusion thread, the caller steps the agreement
        self._agree_stop.clear()
        self._agree_thread = threading.Thread(
            target=self._agree_loop, name="scene-agree", daemon=True
        )
        self._agree_thread.start()

    def _agree_loop(self) -> None:
        while not self._agree_stop.is_set():
            start = time.perf_counter()
            try:
                self.agreement.step()
            except Exception:  # noqa: BLE001 - the scene goes on without it
                _logger.exception("scene: lining up the cameras failed")
            took = time.perf_counter() - start
            self._agree_stop.wait(max(EVERY_S / 2, took / LOAD))

    def _keeper(
        self,
        T_world_cam: np.ndarray,
        T_base_cam: np.ndarray,
        joints: JointState | None,
    ) -> Callable[[np.ndarray], np.ndarray] | None:
        """Which scene points lie in the band around the robot that its mask
        cuts out of the depth (:data:`MASK_MARGIN_M`): a proven cell there
        keeps its state, since no camera can tell whether it is still full."""
        if not self.poser.shapes:
            return None
        T_base_world = np.asarray(T_base_cam, float) @ np.linalg.inv(
            np.asarray(T_world_cam, float)
        )
        q_left = joints.q_left if joints is not None else None
        q_right = joints.q_right if joints is not None else None
        lift = joints.lift_raised if joints is not None else None

        def keep(points: np.ndarray) -> np.ndarray:
            in_base = points @ T_base_world[:3, :3].T + T_base_world[:3, 3]
            return self.poser.points_on_robot(
                in_base, q_left, q_right, lift, margin=MASK_MARGIN_M
            )

        return keep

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

    def _mask_robot_base(
        self,
        frame: DepthFrame,
        T_base_cam: np.ndarray,
        joints: JointState | None,
        fix: Any = CURRENT_FIX,
    ) -> np.ndarray:
        """``frame.depth`` with the robot's own arms and body cut out, the
        camera at ``T_base_cam`` (made with the torso correction ``fix``).

        The head camera sees the arms; fused, they would leave a ghost arm in
        the scene that picks could land on.
        """
        if not self.poser.shapes:
            return frame.depth
        mask, near = self.poser.robot_mask(
            frame.depth,
            frame.K,
            T_base_cam,
            joints.q_left if joints is not None else None,
            joints.q_right if joints is not None else None,
            joints.lift_raised if joints is not None else None,
            step=max(1, frame.w // MASK_GRID_W),
            fix=fix,
            wide=ROBOT_AWAY_M,
        )
        # The pixels that show something well away from the robot, for the
        # caller to take (the cells they fill are things in the room).
        if len(self._aways) > 64:
            self._aways.clear()
        self._aways[(frame.slot, frame.t)] = ~near
        n = int(np.count_nonzero(mask))
        if not n:
            return frame.depth
        depth = np.where(mask, np.float32(0.0), frame.depth)
        self.masked_px += n
        return depth

    @_scene_locked
    def _collect(self) -> None:
        changed, deleted = self.scene.take_dirty()
        out: list[bytes] = []
        for key in [*deleted, *changed]:
            for lod in self.lods:
                msg = self.scene.encode_update(key, lod)
                if msg is not None:
                    out.append(msg)
        if self.fine is not None:
            out.extend(self.fine.take_messages(self.scene.epoch, self.clock()))
        if out:
            with self._out_lock:
                self._out.extend(out)

    # -- outputs ---------------------------------------------------------------

    def take_updates(self) -> list[bytes]:
        # With fusion on its own thread, it collects after each frame (and
        # while idle): waiting here for the scene lock would hold up the
        # live view behind a frame being fused.
        if self._fusion is None:
            self._collect()
        with self._out_lock:
            out, self._out = self._out, []
        return out

    def take_live(self) -> list[bytes]:
        return self.live.take() if self.live is not None else []

    def take_clouds(self) -> list[bytes]:
        """Each depth camera's newest point cloud since the last call."""
        return self.clouds.take() if self.clouds is not None else []

    def take_views(self) -> list[bytes]:
        """Captured view messages (:mod:`almond_axol.scene.views`) since the
        last call, oldest first."""
        with self._out_lock:
            out, self._view_out = self._view_out, []
        return out

    @_scene_locked
    def view_coverage(self, points: Any) -> np.ndarray:
        """Which scene points some captured view shows (see
        :meth:`~almond_axol.scene.views.ViewKeeper.coverage`); all False
        without views."""
        if self.views is None:
            return np.zeros(len(np.asarray(points).reshape(-1, 3)), bool)
        return self.views.coverage(points)

    @_scene_locked
    def snapshot(self, lod: int | None = None) -> list[bytes]:
        lods = self.lods if lod is None else (lod,)
        out: list[bytes] = []
        for lv in lods:
            if lv != FINE_LOD:
                out.extend(self.scene.snapshot(lv))
        if self.fine is not None and lod in (None, FINE_LOD):
            out.extend(self.fine.snapshot(self.scene.epoch))
        return out

    @_scene_locked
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

    @_scene_locked
    def unproven(self, centre: Any, radius: float) -> np.ndarray:
        """The shown cells near ``centre`` (scene frame) never seen with the
        robot away from them (:meth:`ChunkedScene.unproven`)."""
        return self.scene.unproven(np.asarray(centre, float), float(radius))

    def _stalled(self, cam: _Cam, now: float) -> bool:
        """A depth camera that gave no fresh map for ``CAMERA_STALL_S``.

        Sim cameras render on demand and never stall.
        """
        if cam.spec.kind != "depth-shm" or cam.state != "live":
            return False
        if cam.fresh_at > -math.inf:
            return now - cam.fresh_at > CAMERA_STALL_S
        # No map yet: it gets CAMERA_START_S for the first one.
        return now - cam.opened_at > CAMERA_START_S

    @_scene_locked
    def coverage_states(
        self, T_scene_box: Any, shape: Any, cell: float
    ) -> np.ndarray | None:
        """States of a box of cells (see :meth:`Coverage.states`), or None
        without a coverage record."""
        if self.coverage is None:
            return None
        return self.coverage.states(
            np.asarray(T_scene_box, float), tuple(int(n) for n in shape), float(cell)
        )

    def frame_name(self) -> str:
        return "map" if self.history.base_source == "lidar" else "base"

    def status(self, now: float | None = None) -> dict[str, Any]:
        now = self.clock() if now is None else now
        cams = []
        for cam in self.cams.values():
            # A copy: fusion may be appending (list() runs under the GIL).
            recent = [t for t in list(cam.fused) if now - t <= FPS_WINDOW_S]
            fps = (
                (len(recent) - 1) / (recent[-1] - recent[0])
                if len(recent) >= 2 and recent[-1] > recent[0]
                else 0.0
            )
            state, message = cam.state, cam.message
            if state == "live" and self.paused:
                state = "paused"
            elif state == "live" and self._stalled(cam, now):
                state, message = "stalled", CAMERA_STALLED
            cams.append(
                {
                    "slot": cam.slot,
                    "name": cam.spec.model_name,
                    "depth": True,
                    "state": state,
                    "message": message,
                    "fps": round(fps, 2),
                    **_live_status(cam, now),
                    "skipped": dict(cam.skipped),
                    "mapSize": list(cam.map_size) if cam.map_size else None,
                }
            )
        usable = [c for c in self.cams.values() if c.state != "unavailable"]
        stalled = [c for c in usable if not self.paused and self._stalled(c, now)]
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
        elif stalled and len(stalled) == len(usable):
            # Every camera went quiet: that is the news, not the fusion.
            state = "live" if self._frames else "starting"
            message = CAMERA_STALLED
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
            (
                c.sdk.backend_name if c.sdk is not None else c.sim.backend_name
                for c in self.cams.values()
                if c.sdk is not None or c.sim is not None
            ),
            None,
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
            "stepMs": round(self._last_step_ms, 1),
            "liveStepMs": round(self._last_live_ms, 1),
            "cloudMs": round(self._last_cloud_ms, 1),
            "floor": self._floor_status(),
            "agree": {
                slot: fit
                for slot in self.cams
                if (fit := self.agreement.status(slot)) is not None
            },
            "fineVoxel": self.fine.voxel if self.fine is not None else None,
            "fineMs": round(self._last_fine_ms, 1),
            "fine": self.fine.status() if self.fine is not None else None,
            "views": self.views.status() if self.views is not None else None,
        }

    def _floor_status(self) -> dict[str, Any] | None:
        """The floor fit: ``{"offsetM", "tiltDeg", "tiltXYDeg", "fix"}``.

        ``offsetM`` is the height correction, ``fix`` the same as a 4x4 in
        the base frame (12 numbers). ``tiltDeg`` is how far the floor looks
        tilted to the head camera, and ``tiltXYDeg`` its slope along the
        base's ``x`` and ``y``: measured, not applied (see
        :mod:`almond_axol.scene.floor`).
        """
        for cam in self.cams.values():
            a = cam.anchor
            if a is not None and a.active:
                out: dict[str, Any] = {
                    "offsetM": round(a.offset, 3),
                    "tiltDeg": round(a.tilt_deg, 2),
                    "tiltXYDeg": [round(math.degrees(math.atan(v)), 2) for v in a.tilt],
                }
                fix = self.poser.body_fix
                if fix is not None:
                    out["fix"] = _rows12(fix)
                return out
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
            own = self._fix_for(cam)
            fix = self.poser.body_fix
            if own is not fix and self.poser.on_body(cam.link):
                # pose_at applied body_fix in the base frame; swap in this
                # camera's own correction.
                _bs, base = self.history.base_at(t)
                if base is not None:
                    T_wb = base.T_world_base
                    undo = np.eye(4) if fix is None else np.linalg.inv(fix)
                    T = T_wb @ own @ undo @ np.linalg.inv(T_wb) @ T
            fov = [0.0, 0.0]
            if cam.K is not None and cam.dims is not None:
                fx, fy, _cx, _cy = cam.K
                w, h = cam.dims
                fov = [
                    round(math.degrees(2 * math.atan(w / (2 * fx))), 2),
                    round(math.degrees(2 * math.atan(h / (2 * fy))), 2),
                ]
            pose = {"slot": cam.slot, "m": _rows12(T), "fov": fov}
            _bs, base = self.history.base_at(t)
            C = None
            if base is not None:
                C = self.agreement.correction(
                    cam.slot, np.linalg.inv(base.T_world_base) @ T
                )
            if C is not None:
                pose["fix"] = _rows12(C)
            out.append(pose)
        return out

    def torso_from_scene(self, now: float | None = None) -> list[float] | None:
        now = self.clock() if now is None else now
        if not self.poser.has_link(TORSO_LINK):
            return None
        _s, T, _src = pose_at(self.poser, self.history, TORSO_LINK, self._latest_t(now))
        if T is None:
            return None
        return _rows12(np.linalg.inv(T))

    @_scene_locked
    def save(self, path: str | Path) -> None:
        save_scene(self.scene, Path(path))

    @_scene_locked
    def load(self, path: str | Path) -> bool:
        ok = load_scene(Path(path), self.scene)
        if ok:
            if self.fine is not None:
                self.fine.clear()
            if self.coverage is not None:
                self.coverage.clear()
            self._emit_clear()
            self._clear_views()
        return ok

    def start_intake(self) -> None:
        """Read each depth camera on a thread of its own from now on (see
        the class docstring). Sim cameras stay on :meth:`step`."""
        self._intake_on = True
        for cam in list(self.cams.values()):
            self._start_intake_for(cam)

    def _start_intake_for(self, cam: _Cam) -> None:
        if (
            not self._intake_on
            or cam.sim is not None
            or cam.link is None
            or cam.state == "unavailable"
            or cam.slot in self._intake
        ):
            return
        stop = threading.Event()
        thread = threading.Thread(
            target=self._intake_loop,
            args=(cam, stop),
            name=f"scene-cam-{cam.slot}",
            daemon=True,
        )
        self._intake[cam.slot] = (thread, stop)
        thread.start()

    def _stop_intake_for(self, cam: _Cam) -> None:
        entry = self._intake.get(cam.slot)
        if entry is None:
            return
        thread, stop = entry
        stop.set()
        if thread is not threading.current_thread():
            thread.join(timeout=5.0)
        if self._intake.get(cam.slot) is entry:
            del self._intake[cam.slot]

    def _intake_loop(self, cam: _Cam, stop: threading.Event) -> None:
        while not stop.is_set():
            if not self.paused and cam.state != "unavailable":
                try:
                    self._poll_cam(cam, self.clock())
                except Exception as exc:  # noqa: BLE001 - as in step()
                    _logger.exception("scene: camera %s failed", cam.slot)
                    cam.state = "unavailable"
                    cam.message = str(exc) or CAMERA_UNSUPPORTED
            stop.wait(POLL_S)

    def start_fusion(self) -> None:
        """Fuse on a thread of its own from now on (see the class docstring)."""
        if self._fusion is not None:
            return
        self._fusion_stop.clear()
        self._fusion = threading.Thread(
            target=self._fusion_loop, name="scene-fusion", daemon=True
        )
        self._fusion.start()

    def _fusion_loop(self) -> None:
        while not self._fusion_stop.is_set():
            fused = 0
            if not self.paused:
                now = self.clock()
                for cam in list(self.cams.values()):
                    if cam.sim is not None or cam.link is None:
                        continue
                    if cam.state == "unavailable":
                        continue
                    try:
                        fused += self._fuse_next(cam, now)
                    except Exception as exc:  # noqa: BLE001 - as in step()
                        _logger.exception("scene: camera %s failed", cam.slot)
                        cam.state = "unavailable"
                        cam.message = str(exc) or CAMERA_UNSUPPORTED
            self._collect()
            if not fused:
                self._fusion_stop.wait(POLL_S)

    def close(self) -> None:
        self._intake_on = False
        for cam in list(self.cams.values()):
            self._stop_intake_for(cam)
        if self._fusion is not None:
            self._fusion_stop.set()
            self._fusion.join(timeout=5.0)
            self._fusion = None
        if self._agree_thread is not None:
            self._agree_stop.set()
            self._agree_thread.join(timeout=5.0)
            self._agree_thread = None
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
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
    """Valid depth pixels as ``(n, 3)`` points through ``T``, with their
    ``(rows, cols)``."""
    fx, fy, cx, cy = (float(v) for v in K)
    vv, uu = np.nonzero(depth > 0)
    z = depth[vv, uu].astype(np.float64)
    x = (uu - cx) * (z / fx)
    y = (vv - cy) * (z / fy)
    T = np.asarray(T, float)
    out = np.empty((len(z), 3))
    for i in range(3):
        out[:, i] = T[i, 0] * x + T[i, 1] * y + T[i, 2] * z + T[i, 3]
    return out, (vv, uu)


def _sub_K(
    K: tuple[float, float, float, float], step: int
) -> tuple[float, float, float, float]:
    """Intrinsics of ``depth[::step, ::step]``."""
    fx, fy, cx, cy = (float(v) for v in K)
    return fx / step, fy / step, cx / step, cy / step


def _below(
    depth: np.ndarray,
    K: tuple[float, float, float, float],
    T: np.ndarray,
    z_min: float,
) -> np.ndarray:
    """Pixels whose point lands below ``z = z_min`` through ``T``.

    A pixel's ``z`` after ``T`` is ``depth * (a u + b v + c) + T[2, 3]``, so
    this needs no point cloud: one row and one column term per frame.
    """
    fx, fy, cx, cy = (float(v) for v in K)
    h, w = depth.shape
    r = np.asarray(T, float)[2]
    col = ((np.arange(w) - cx) * (r[0] / fx)).astype(np.float32)
    row = ((np.arange(h) - cy) * (r[1] / fy) + r[2]).astype(np.float32)
    ray_z = row[:, None] + col[None, :]
    return (depth > 0) & (depth * ray_z < np.float32(z_min - r[3]))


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
            np.array([(np.nan, np.nan) if s.head is None else s.head for s in j]),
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
        seq, t, ql, qr, lift, head = joints
        for i in range(len(t)):
            lf = None if math.isnan(lift[i]) else float(lift[i])
            pan, tilt = (float(v) for v in head[i])
            look = None if math.isnan(pan) else (pan, tilt)
            js.append(JointSample(int(seq[i]), float(t[i]), ql[i], qr[i], lf, look))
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
    # A spawned process has no logging set up: its lines would go nowhere.
    options = dict(options)
    logging.basicConfig(
        level=int(options.pop("log_level", logging.INFO)),
        format="%(levelname)s:%(name)s:%(message)s",
    )
    threads = max(1, int(options.get("threads", 1)))
    with contextlib.suppress(Exception):
        import ctypes  # noqa: PLC0415

        # ``axol-scene`` in ps / top / pidstat (Linux's PR_SET_NAME).
        ctypes.CDLL(None).prctl(15, WORKER_NAME.encode(), 0, 0, 0)
    with contextlib.suppress(Exception):
        from ..utils.affinity import limit_blas_threads, pin_scene  # noqa: PLC0415

        pin_scene()
        # numpy's OpenBLAS starts a thread per core and keeps them spinning
        # after each large product: that alone cost the worker 2-3 cores.
        limit_blas_threads(threads)
    with contextlib.suppress(OSError, AttributeError):
        os.nice(10)
    try:
        import cv2  # noqa: PLC0415

        cv2.setNumThreads(threads)
    except Exception:  # noqa: BLE001
        pass
    try:
        engine = _make_engine(urdf, options, lods)
    except Exception as exc:  # noqa: BLE001 - report and exit
        _logger.exception("scene worker failed to start")
        with contextlib.suppress(Exception):
            conn.send(("fatal", str(exc)))
        return
    engine.start_fusion()
    engine.start_intake()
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
            clouds = engine.take_clouds()
            if clouds:
                conn.send(("clouds", engine.reset_gen, clouds))
            views = engine.take_views()
            if views:
                conn.send(("views", engine.reset_gen, views))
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
    elif kind == "outputs":
        engine.set_outputs(msg[1], msg[2])
    elif kind == "pick":
        seq, origin, direction = msg[1:]
        reply(("reply", seq, engine.pick(origin, direction)))
    elif kind == "snapshot":
        seq, lod = msg[1:]
        reply(("reply", seq, engine.snapshot(lod)))
    elif kind == "coverage":
        seq, T, shape, cell = msg[1:]
        reply(("reply", seq, engine.coverage_states(T, shape, cell)))
    elif kind == "view-coverage":
        seq, points = msg[1:]
        reply(("reply", seq, engine.view_coverage(points)))
    elif kind == "unproven":
        seq, centre, radius = msg[1:]
        reply(("reply", seq, engine.unproven(centre, radius)))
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
        self._clouds: dict[str, bytes] = {}
        self._outputs: tuple[bool, bool] | None = None
        self._views: list[bytes] = []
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
                if self._outputs is not None:
                    self._send(("outputs", *self._outputs))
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
        # The process logs as this one does: a spawned one starts with none.
        level = logging.getLogger().getEffectiveLevel()
        self._proc = ctx.Process(
            target=_worker_main,
            args=(child, self.urdf, {**self.options, "log_level": level}, self.lods),
            name=WORKER_NAME,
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
            self._clouds.clear()
            self._views.clear()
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
                self._add_clouds(engine.take_clouds())
                self._views.extend(engine.take_views())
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
                elif kind == "clouds":
                    if msg[1] == self._gen:
                        self._add_clouds(msg[2])
                elif kind == "views":
                    if msg[1] == self._gen:
                        self._views.extend(msg[2])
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

    def _add_clouds(self, messages: list[bytes]) -> None:
        """Keep only each camera's newest cloud (lock held)."""
        for msg in messages:
            self._clouds[cloud_slot(msg)] = msg

    def take_clouds(self) -> list[bytes]:
        """Each depth camera's newest ``LPC1`` since the last call."""
        with self._lock:
            out = list(self._clouds.values())
            self._clouds.clear()
        return out

    def set_outputs(self, live: bool, clouds: bool) -> None:
        """Which live outputs anyone watches (kept across a worker restart)."""
        with self._lock:
            self._outputs = (bool(live), bool(clouds))
            if not clouds:
                self._clouds.clear()
            self._send(("outputs", *self._outputs))

    def take_views(self) -> list[bytes]:
        """Captured view messages since the last call, oldest first."""
        with self._lock:
            out, self._views = self._views, []
        return out

    def view_coverage(self, points: Any, timeout: float = 1.0) -> np.ndarray | None:
        """Which scene points some captured view shows (None on a timeout).
        The points no view shows are the gaps a scan should fill."""
        p = np.asarray(points, np.float64).reshape(-1, 3)
        out = self._request("view-coverage", p, timeout=timeout)
        return None if out is None else np.asarray(out, bool)

    def snapshot(self, lod: int | None = None, timeout: float = 2.0) -> list[bytes]:
        out = self._request("snapshot", lod, timeout=timeout)
        return list(out) if out else []

    def pick(self, origin: Any, direction: Any, timeout: float = 1.0) -> PickHit | None:
        o = np.asarray(origin, float).reshape(3)
        d = np.asarray(direction, float).reshape(3)
        return self._request("pick", o, d, timeout=timeout)

    def coverage(
        self,
        T_scene_box: Any,
        shape: tuple[int, int, int],
        cell: float,
        timeout: float = 2.0,
    ) -> np.ndarray | None:
        """Which cells of a box the cameras have seen (see
        :meth:`SceneEngine.coverage_states`). None without a record, or on a
        timeout. Blocks for a worker round trip."""
        T = np.asarray(T_scene_box, float).reshape(4, 4)
        return self._request("coverage", T, tuple(shape), float(cell), timeout=timeout)

    def unproven(
        self, centre: Any, radius: float, timeout: float = 1.0
    ) -> np.ndarray | None:
        """The shown cells within ``radius`` of ``centre`` (scene frame)
        that were never seen with the robot away from them, as ``(n, 3)``
        cell coordinates (see :meth:`ChunkedScene.unproven`): what may be
        the robot's own outline. None on a timeout. Blocks for a round trip."""
        c = np.asarray(centre, float).reshape(3)
        out = self._request("unproven", c, float(radius), timeout=timeout)
        return None if out is None else np.asarray(out, np.int64).reshape(-1, 3)

    def reset(self) -> None:
        """Clear the scene. Once this returns, :meth:`take_updates` gives
        nothing fused before the reset (in-flight updates are dropped)."""
        with self._lock:
            self._gen += 1
            self._updates.clear()
            self._live.clear()
            self._clouds.clear()
            self._views.clear()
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
