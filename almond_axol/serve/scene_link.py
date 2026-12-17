"""The fused 3D scene for the control panel and the VR headset.

:class:`SceneHub` runs the scene worker (:mod:`almond_axol.scene.worker`)
while at least one viewer watches and the running operation streams a camera
with depth (:func:`almond_axol.scene.feed.current_sources`). It forwards the
operation's joint and base samples to the worker, keeps the newest copy of
every chunk the worker sends, and streams them to each viewer within that
viewer's level of detail, point budget and byte rate.

Sockets: ``/api/scene/ws`` on the panel port and ``/scene/ws`` on the VR port
(:func:`almond_axol.serve.sockets.scene_socket`). The query may set the
starting view: ``?lod=1&budget=300000&focus=x,y,z&fine=1``.

Server to client
────────────────
* Binary SCN1 chunks (:mod:`almond_axol.scene.protocol`). On connect: the
  status, a clear message (:func:`~almond_axol.scene.protocol.encode_clear`)
  at the current epoch, then the snapshot, nearest the focus first. After
  that, each chunk again whenever it changes, and a delete when it empties or
  leaves the viewer's budget. A reset or a new map sends a clear at the new
  epoch first.
* ``status`` once a second and when the state changes, ``cameras`` twice a
  second while the worker reports camera poses, and ``pick`` replies. Their
  fields are in the plan's section 3.3 and ``web/app/src/lib/scene-protocol.ts``.

Fine level
──────────
When the worker keeps 1 cm cells near the grippers (the status's
``fineVoxel``), a viewer that asks for them (``"fine": true``) gets each
chunk as its coarse cells (LOD 0 or 1) with the fine octants' cells left out,
plus those octants as LOD -1 messages (the rules are in
:mod:`almond_axol.scene.protocol`). A viewer that doesn't ask gets the stream
it always got. Fine cells count against the viewer's point budget and byte
rate like any other. For one chunk, new or changed octants go out before the
coarse cells that leave them out, and dropped octants after the coarse cells
that fill them back in, so the viewer never shows a hole there.

Chunk versions are the hub's own revisions, increasing per chunk across both
kinds of viewer, so a viewer that turns the fine level on or off never gets a
version older than one it holds.

Live view
─────────
A viewer that asks for it (``"live": true``, or ``?live=1``) also gets the
head camera's newest depth frame as a live view (``LVS1`` setup and ``LVF1``
frame messages, :mod:`almond_axol.scene.live`): first the camera's setup,
then each new frame. Frames are never queued. A viewer holds at most one
waiting frame, a newer one replaces it, and a frame older than
``LIVE_STALE_S`` when its turn comes is dropped. Frames go ahead of chunks but
may use only ``LIVE_SHARE`` of the viewer's byte rate, so chunks keep at
least the rest; a headset takes at most one frame every ``LIVE_INTERVAL_S``.
A viewer that doesn't ask never sees these messages.

Live point clouds
─────────────────
A viewer that asks for them (``"clouds": true``, or ``?clouds=1``) also gets
every depth camera's newest frame as a point cloud (``LPC1``,
:mod:`almond_axol.scene.clouds`). As with the live view, frames are never
queued: a viewer holds at most one waiting frame per camera, a newer one
replaces it, and one older than ``CLOUD_STALE_S`` when its turn comes is
dropped. Frames go ahead of chunks but may use only ``CLOUD_SHARE`` of the
viewer's byte rate, unless the viewer acknowledges them: a viewer that sends
``{"type": "ack", "bytes": n}`` for each cloud it receives gets clouds as
fast as its link takes them, with at most ``CLOUD_WINDOW`` bytes of them
unacknowledged, and their bytes don't hold up its chunks. The first ack
switches the viewer over. The camera whose last frame went out longest ago goes
first, so with the head camera at 10 frames a second the wrist cameras still
get their turns. A viewer that doesn't ask never sees these messages.

The hub tells the worker (``set_outputs``) whether anyone watches the live
view or the clouds, so it makes neither for nobody.

Captured views
──────────────
A viewer that asks for them (``"views": true``, or ``?views=1``) also gets
the worker's captured views (``CVW1`` views and ``CVU1`` tile updates, drops
and clears, :mod:`almond_axol.scene.views`). The hub keeps every view the
worker holds and its newest tile states. A viewer gets the newest views
first, each followed by its tile states when they changed since it was
captured, then each later change. New views may use only ``VIEW_SHARE`` of
the viewer's byte rate, so chunks keep the rest; updates and drops are small
and go as soon as they are due. A new epoch drops every view. A viewer that
doesn't ask never sees these messages.

Client to server
────────────────
* ``{"type": "view", "lod": 0|1, "budget": points, "focus": [x, y, z],
  "fine": bool, "live": bool, "clouds": bool, "views": bool}``. Any field may be left out to keep its value. A new LOD
  resends each chunk at that LOD (each chunk message replaces the chunk, so
  there is no gap).
* ``{"type": "pick", "seq", "origin": [3], "dir": [3]}``. One pick runs at a
  time per viewer; a newer pick waiting behind it replaces an older waiting
  one, which gets no reply.
* ``{"type": "ack", "bytes": n}`` after each point cloud (``LPC1``) the
  viewer received: ``n`` is its length. Paces the clouds to the link.
* ``{"type": "reset"}`` clears the scene for every viewer.
* ``{"type": "pause", "on": bool}`` pauses fusion (panel socket only; the VR
  socket ignores it).

Anything else (bad JSON, unknown types, wrong field types, binary) is ignored
and the socket stays open.

Backpressure
────────────
Chunks are never queued per viewer. Each viewer has a list of chunk keys it
still needs, and its socket takes the newest bytes for the next key only when
the previous send has finished and its byte-rate allowance (panel 2 MB/s,
VR 1 MB/s) has room. A chunk that changed five times while a slow viewer was
busy is sent once. JSON messages go ahead of chunks; a newer status or camera
message replaces one still waiting.

Epoch
─────
The hub owns the scene epoch (it restamps every chunk). It starts at 1 and
goes up on a reset, when the lidar map's epoch changes (including the map
starting), and when the worker restarts. ``mapEpoch`` in the status is the
lidar map's epoch, or null without a running map.

The worker handle
─────────────────
The hub drives the worker through this interface (:class:`SceneWorker`). WS3's
:class:`almond_axol.scene.worker.SceneWorkerHandle` is expected to provide it;
an adapter fits the two if they differ. The hub calls every method from its
own thread, one call at a time (``pick`` comes from a pool thread but is
serialized with the rest by a lock).

``start(sources: list[DepthSourceSpec]) -> None``
    Start fusing these cameras. Called again on a running handle when the
    camera list changes: keep the fused scene and switch cameras. When the
    list empties (the operation stopped) the hub stops the worker instead:
    the scene belongs to one session.
``stop() -> None``
    Stop the worker and free its memory. The handle is not used again.
``feed(batch: FeedBatch) -> None``
    Joint and base samples published since the last call (about 10 Hz), as
    :func:`almond_axol.scene.feed.read_batch` returns them.
``take_updates() -> list[bytes]``
    SCN1 messages at LOD 0 for chunks that changed since the last call,
    oldest first, and LOD -1 messages for the fine octants shown (an LOD -1
    delete withdraws one). Must not block. An LOD 0 message with
    ``FLAG_DELETE_CHUNK`` drops its chunk's coarse cells, and
    :func:`~almond_axol.scene.protocol.encode_clear` drops all. The epoch
    and version fields are ignored (the hub restamps them). A worker whose
    ``lods`` attribute includes 1 also sends each chunk's LOD 1 copy when it
    changes, after the chunk's LOD 0 message; the hub then keeps those
    instead of making them (see :meth:`SceneHub._apply`).
``snapshot() -> list[bytes]``
    Every chunk now, LOD 0, then the fine octants shown (and the LOD 1
    copies from a worker that sends them). Called once after ``start``.
``pick(origin, direction) -> PickHit | None``
    Cast a ray (scene frame, unit ``direction``) into the full-resolution
    scene.
``reset() -> None``
    Drop every voxel. After it returns, ``take_updates`` must not return
    chunks fused before the reset.
``set_paused(paused: bool) -> None``
    Stop or resume fusing (the scene stays).
``take_live() -> list[bytes]`` (optional)
    Live view messages since the last call (:mod:`almond_axol.scene.live`).
``take_clouds() -> list[bytes]`` (optional)
    Each depth camera's newest point cloud since the last call
    (:mod:`almond_axol.scene.clouds`).
``set_outputs(live: bool, clouds: bool) -> None`` (optional)
    Whether any viewer watches the live view and the point clouds.
``status() -> dict``
    Polled twice a second. Any of these keys, all optional: ``state``
    (``"starting"|"live"|"paused"|"error"``), ``message``, ``frame``
    (``"map"|"base"``), ``voxels``, ``memoryMB``, ``pose`` (``{"source",
    "quality"}``), ``cameras`` (the status's per-camera list),
    ``cameraPoses`` (the ``items`` of the ``cameras`` message:
    ``[{"slot", "m": [12], "fov": [h, v]}]``), ``voxel`` and ``fineVoxel``
    (the fine level's cell size, or None without one).

The pick reply's ``T_torso_scene`` comes from ``torso_from_scene`` (a hub
argument): by default the latest base pose in the feed (for the ``map``
frame) and the lift height through the robot's URDF.

Arm planning
────────────
:meth:`SceneHub.obstacles` hands the Teleop page's arm planner the scene's
cells within :data:`OBSTACLE_RANGE_M` of the torso, in the torso frame (the
same ``T_torso_scene`` as picks, so a picked point and the obstacles line
up), as :class:`~almond_axol.kinematics.arm_ik.Obstacles`. They come from
the coarse cells the hub holds (the shown, confirmed cells at 2 cm), and the
snapshot is reused until the scene or the torso pose changes.

``obstacles(under_arm=True)`` also says which of those points are things in
the room for certain (``Obstacles.solid``: the worker saw them with the robot
away from them), so a plan that starts with the arm over or inside something
keeps clear of it on the way out instead of dropping it as the arm's own
outline. The worker keeps such cells while the arm hides them
(:mod:`almond_axol.scene.worker`).

:meth:`SceneHub.support_problem` answers whether the scene holds the surface
around a point the overhead camera sees (the robot agent asks before a pick).
It compares the two column by column, so a table the scene holds several
cells thick still counts. Where the scene holds nothing yet, the hub takes
the surface from the camera's newest depth and plans with it
(:data:`LIVE_PATCH_S`).
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import math
import struct
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Literal, Protocol

import numpy as np

from ..scene import clouds as live_clouds
from ..scene import feed as scene_feed
from ..scene import live as live_view
from ..scene import protocol as scn
from ..scene import views as captured
from ..scene.types import HEAD_SLOT
from ..scene.urdf_chain import LIFT_JOINT

if TYPE_CHECKING:
    from ..scene.feed import FeedBatch
    from ..scene.types import DepthSourceSpec, PickHit
    from .lidar_link import LidarHub, LidarSubscriber

_logger = logging.getLogger(__name__)

Client = Literal["panel", "vr"]

TICK_S = 0.1
# How often (s) the pump looks for a new live view frame between steps while
# a viewer watches it: frames come at the depth rate (15 Hz on Thor), and a
# frame that waited for the next step would arrive up to a step late, or be
# replaced by the next one.
LIVE_POLL_S = 0.01
STATUS_PERIOD_S = 1.0
CAMERAS_PERIOD_S = 0.5
WORKER_STATUS_PERIOD_S = 0.5
# Seconds to keep the worker (and the fused scene) after the last viewer
# leaves, so a page reload or a headset taking a break keeps the scene.
LINGER_S = 30.0
# How often to check whether a lidar appeared or went away.
LIDAR_CHECK_S = 5.0
# Arm planning keeps clear of the scene's cells this close to the torso (m):
# past both arms' reach.
OBSTACLE_RANGE_M = 1.5
# The surface around a pick (SceneHub.support_problem): the ring of points
# looked at, from this far outside the object (m) and this wide (m), from
# this far below its top to this far above it (m).
SUPPORT_CLEAR_M = 0.02
SUPPORT_RING_M = 0.12
SUPPORT_BAND_M = (-0.25, 0.03)
# The scene holds the surface the overhead camera sees when a cell lies
# within this of it (m, each way) ...
SUPPORT_AGREE_M = 0.03
# ... under this share of the 2 cm columns the camera sees there, of at
# least this many.
SUPPORT_SHARE = 0.7
SUPPORT_MIN_COLUMNS = 10
# The overhead camera's depth image stands in for cells the scene lacks
# when it is at most this old (s) ...
LIVE_DEPTH_FRESH_S = 2.0
# ... and its points stay obstacles this long (s): fusion confirms a cell
# in three frames, so the scene has them long before.
LIVE_PATCH_S = 20.0
# About this many depth points of the overhead camera are read for it.
HEAD_POINTS = 150_000

# Byte rate each viewer may use, and the burst it may run ahead.
# The panel's covers three live point clouds (about 130 KB a frame each) at
# a few frames a second, beside the chunks and captured views.
BYTE_RATE = {"panel": 4_000_000, "vr": 1_000_000}
BURST_S = 0.5
# Default point budget and LOD by client (Quest 3: about 300 k scene points).
DEFAULT_BUDGET = {"panel": 2_000_000, "vr": 300_000}
DEFAULT_LOD = {"panel": 0, "vr": 1}
MIN_BUDGET = 1_000
MAX_BUDGET = 4_000_000
# JSON messages waiting for a viewer beyond which more are dropped.
CONTROL_LIMIT = 64
# Chunks updated this recently go ahead of older ones at the same distance.
RECENT_S = 2.0
# Distance bands (m) for ordering chunks: nearer bands first, newer first
# within a band.
_BAND_M = scn.CHUNK * scn.VOXEL * 2

# Live view: a frame older than this when its turn comes is dropped (s), the
# share of a viewer's byte rate frames may use, and the least time between
# two frames to a viewer (s).
LIVE_STALE_S = 0.5
LIVE_SHARE = 0.5
LIVE_INTERVAL_S = {"panel": 0.0, "vr": 0.1}
# Live point clouds: as the live view (one frame waiting per camera).
CLOUD_STALE_S = 1.0
CLOUD_SHARE = 0.6
# A viewer that acknowledges clouds may have this many bytes of them on the
# way: about two and a half frames from each of three cameras (a 640 x 400
# cloud is 100 to 200 KB), so the next frame goes out while the viewer
# decodes the last, and a slow link never holds seconds of old frames.
CLOUD_WINDOW = 1_000_000
# While a viewer is owed chunks, clouds and chunks take turns by bytes: a
# cloud goes first only while the clouds have sent no more than the rest.
# Clouds come out faster than a remote link carries them (3 cameras, about
# 1 MB/s); taking every turn they could, they left the chunks almost none
# (87 chunks in 10 s over Tailscale, against 1,100 without clouds), so a
# fresh scene took minutes to reach the page and clicks found no points.
# The lead the chunks may build up is capped, so a burst of chunks can't
# hold the clouds back for long after.
CLOUD_CHUNK_LEAD = 500_000
# Captured views: the share of a viewer's byte rate new views may use.
VIEW_SHARE = 0.3

_HEADER = struct.Struct("<4sIIhhhbBII")
_EPOCH = struct.Struct("<I")
_EPOCH_AT = 4
_FLAGS_AT = 8
_VERSION_AT = 20

# No depth camera is streaming. The page says to start Teleop while Teleop
# is off, and shows this once Teleop runs.
OFF_MESSAGE = "The scene needs a camera with depth, such as the ZED X Mini head camera."
NO_ENGINE_MESSAGE = "The scene engine isn't installed. Update Axol."
PAUSED_MESSAGE = "Scene paused."
# Why an arm move can't be planned on the scene now (SceneHub.planning_problem).
SCENE_NOT_LIVE = (
    "The 3D scene isn't up to date, so a move can't keep clear of what is "
    "around the robot. Ask the operator to start Teleop and show the 3D "
    "scene, then look again."
)
HEAD_CAMERA_DOWN = (
    "The overhead camera stopped sending depth, so the 3D scene is out of "
    "date. Ask the operator to check the cameras, then look again."
)
POSE_LOST = (
    "The robot lost its place on the map, so the 3D scene is out of date. "
    "Ask the operator to check the map, then look again."
)
RETRY_HINT = "Restart Teleop to try again."


def surface_missing(share: float, age_s: float, wait_s: float) -> str:
    """What the agent is told when the scene lacks the surface under an
    object and the overhead camera's depth is too old to stand in for it."""
    seen = f"only {round(share * 100)}% of" if share >= 0.005 else "none of"
    return (
        f"The 3D scene shows {seen} the surface around that object, and the "
        f"overhead camera's newest depth image is {round(age_s)} s old. Wait "
        f"{max(1, round(wait_s))} seconds with the overhead camera on, then "
        "look again."
    )


def ring_points(
    points: np.ndarray, top: np.ndarray, axis: np.ndarray, width: float
) -> np.ndarray:
    """The points around an object for :meth:`SceneHub.support_problem`, as
    ``(n, 3)``: two coordinates across ``axis`` and the height along it, all
    from ``top`` (m). The ring starts :data:`SUPPORT_CLEAR_M` outside the
    object's ``width``."""
    pts = np.asarray(points, np.float64).reshape(-1, 3)
    if not len(pts):
        return np.zeros((0, 3))
    axis = np.asarray(axis, np.float64)
    axis = axis / (np.linalg.norm(axis) or 1.0)
    helper = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(axis, helper)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis, e1)
    rel = pts - np.asarray(top, np.float64)
    h = rel @ axis
    a, b = rel @ e1, rel @ e2
    r = np.hypot(a, b)
    inner = max(width / 2.0 + SUPPORT_CLEAR_M, 0.03)
    low, high = SUPPORT_BAND_M
    near = (r >= inner) & (r <= inner + SUPPORT_RING_M) & (h > low) & (h < high)
    return np.c_[a[near], b[near], h[near]]


def surface_share(seen: np.ndarray, held: np.ndarray) -> tuple[float, int]:
    """``(share, columns)``: of the 2 cm columns in which the overhead
    camera sees a surface (``seen``, from :func:`ring_points`), the share
    under which the scene holds a cell within :data:`SUPPORT_AGREE_M`
    (``held``), and how many columns there are. A scene that holds the
    surface several cells thick, or a little off, still counts: what
    matters is that the arm finds something there."""
    if not len(seen):
        return 1.0, 0
    cols = np.floor(seen[:, :2] / scn.VOXEL).astype(np.int64)
    order = np.lexsort((seen[:, 2], cols[:, 1], cols[:, 0]))
    cols, heights = cols[order], seen[order, 2]
    first = np.r_[True, np.any(cols[1:] != cols[:-1], axis=1)]
    starts = np.flatnonzero(first)
    counts = np.diff(np.r_[starts, len(cols)])
    # Each column's surface: its median height.
    surface = heights[starts + counts // 2]
    columns = np.c_[(cols[starts] + 0.5) * scn.VOXEL, surface]
    if not len(held):
        return 0.0, len(columns)
    from scipy.spatial import cKDTree

    gap, _ = cKDTree(held).query(
        columns, k=1, p=np.inf, distance_upper_bound=SUPPORT_AGREE_M
    )
    return float(np.mean(np.isfinite(gap))), len(columns)


class SceneWorker(Protocol):
    """What the hub needs from the scene worker (see the module docstring)."""

    def start(self, sources: list[DepthSourceSpec]) -> None: ...
    def stop(self) -> None: ...
    def feed(self, batch: FeedBatch) -> None: ...
    def take_updates(self) -> list[bytes]: ...
    def snapshot(self) -> list[bytes]: ...
    def pick(self, origin: np.ndarray, direction: np.ndarray) -> PickHit | None: ...
    def reset(self) -> None: ...
    def set_paused(self, paused: bool) -> None: ...
    def status(self) -> dict[str, Any]: ...


def default_worker_factory() -> SceneWorker:
    """WS3's worker handle. Raises ImportError until it is installed.

    The worker sends LOD 1 copies too: making them is NumPy work per changed
    chunk, which belongs in the worker's process, away from this one's
    control loop.
    """
    from ..scene.worker import SceneWorkerHandle  # type: ignore[attr-defined]

    return SceneWorkerHandle(lods=(0, 1))


# -- chunks -------------------------------------------------------------------


@dataclasses.dataclass(eq=False, slots=True)
class _Fine:
    """One fine octant (LOD -1 message, restamped)."""

    rev: int
    msg: bytes
    n: int


@dataclasses.dataclass(eq=False, slots=True)
class _Chunk:
    """The newest copy of one chunk: its coarse cells and its fine octants."""

    rev: int
    """Hub-wide revision; bumped each time anything in the chunk changes."""
    updated: float
    lod0: bytes | None
    """The coarse cells at LOD 0, or None when the chunk has fine cells only."""
    n0: int
    crev: int = 0
    """Revision of the coarse cells."""
    vrev: int = 0
    """Revision of what a fine viewer sees of the coarse cells: bumped when
    they change or an octant starts or stops being fine. Every coarse message
    carries it as its version."""
    lod1: bytes | None = None
    n1: int = 0
    fine: dict[int, _Fine] = dataclasses.field(default_factory=dict)
    # Coarse messages ready to send, by (lod, with the fine octants left out),
    # stamped with ``vrev``; and per-octant cell counts by lod.
    out: dict[tuple[int, bool], tuple[bytes, int]] = dataclasses.field(
        default_factory=dict
    )
    octs: dict[int, np.ndarray] = dataclasses.field(default_factory=dict)

    def count(self, lod: int) -> int:
        """Coarse cells at ``lod``."""
        if self.lod0 is None:
            return 0
        return self.n0 if lod == 0 or self.lod1 is None else self.n1

    @property
    def mask(self) -> int:
        """Bits of the octants with fine cells."""
        m = 0
        for s in self.fine:
            m |= 1 << s
        return m


@dataclasses.dataclass(eq=False, slots=True)
class _View:
    """One captured view as the hub holds it (restamped)."""

    msg: bytes
    t: float
    """Capture time (session seconds): newer views go out first."""
    update: bytes | None = None
    rev: int = 0
    """Revision of ``update``: bumped on each new tile state."""


@dataclasses.dataclass(eq=False, slots=True)
class _Sent:
    """What one viewer holds of one chunk."""

    coarse: tuple[int, int, int]
    """(revision, lod, octants left out) of its coarse cells."""
    version: int = 0
    """The version its coarse cells came with."""
    fine: dict[int, int] = dataclasses.field(default_factory=dict)
    """Fine octant -> revision."""


def restamp(msg: bytes, epoch: int, version: int | None = None) -> bytes:
    """``msg`` with its epoch (and version) field set."""
    out = msg[:_EPOCH_AT] + _EPOCH.pack(epoch & 0xFFFFFFFF)
    if version is None:
        return out + msg[_EPOCH_AT + 4 :]
    return (
        out
        + msg[_EPOCH_AT + 4 : _VERSION_AT]
        + _EPOCH.pack(version & 0xFFFFFFFF)
        + msg[_VERSION_AT + 4 :]
    )


def _stored(msg: bytes, epoch: int) -> bytes:
    """A worker's coarse chunk message as the hub keeps it: restamped with
    the hub's epoch, and without the replace-all flag (the hub applies that
    flag itself; on a kept chunk it would clear a viewer's scene each time
    the chunk goes out)."""
    out = restamp(msg, epoch)
    (flags,) = _EPOCH.unpack_from(out, _FLAGS_AT)
    if flags & scn.FLAG_REPLACE_ALL:
        out = (
            out[:_FLAGS_AT]
            + _EPOCH.pack(flags & ~scn.FLAG_REPLACE_ALL)
            + out[_FLAGS_AT + 4 :]
        )
    return out


def octants_of(msg: bytes) -> np.ndarray:
    """The octant (0..7) of each cell of a coarse (LOD 0 or 1) message."""
    chunk = scn.decode_chunk(msg)
    if not chunk.n:
        return np.zeros(0, np.int64)
    half = scn.side(chunk.lod) // 2
    xyz = scn.idx_to_xyz(chunk.idx, chunk.lod) // half
    return xyz[:, 0] + 2 * xyz[:, 1] + 4 * xyz[:, 2]


def without_octants(msg: bytes, mask: int, version: int) -> tuple[bytes, int]:
    """A coarse message with the cells of the octants in ``mask`` left out,
    and its cell count."""
    chunk = scn.decode_chunk(msg)
    keep = np.ones(chunk.n, bool)
    if chunk.n and mask:
        keep = ((mask >> octants_of(msg)) & 1) == 0
    out = scn.encode_chunk(
        chunk.epoch,
        chunk.key,
        chunk.lod,
        version,
        chunk.idx[keep],
        chunk.rgb[keep],
        chunk.seen[keep],
        flags=chunk.flags & ~(scn.FLAG_REPLACE_ALL | scn.FLAG_DELETE_CHUNK),
    )
    return out, int(keep.sum())


def downsample(msg: bytes) -> tuple[bytes, int]:
    """An LOD-1 copy of an LOD-0 chunk message and its cell count.

    Each 2x2x2 block of cells becomes one: the mean color and the newest
    ``seen``.
    """
    chunk = scn.decode_chunk(msg)
    if chunk.lod != 0:
        raise ValueError("downsample needs an LOD-0 chunk")
    if chunk.n == 0:
        return (
            scn.encode_chunk(
                chunk.epoch,
                chunk.key,
                1,
                chunk.version,
                chunk.idx,
                chunk.rgb,
                chunk.seen,
                flags=chunk.flags,
            ),
            0,
        )
    xyz = scn.idx_to_xyz(chunk.idx, 0) // 2
    fine = xyz[:, 0] + 16 * xyz[:, 1] + 256 * xyz[:, 2]
    cells, inverse, counts = np.unique(fine, return_inverse=True, return_counts=True)
    rgb = np.empty((len(cells), 3), np.uint8)
    for c in range(3):
        total = np.bincount(inverse, weights=chunk.rgb[:, c], minlength=len(cells))
        rgb[:, c] = np.round(total / counts).astype(np.uint8)
    seen = np.zeros(len(cells), np.int64)
    np.maximum.at(seen, inverse, chunk.seen.astype(np.int64))
    out = scn.encode_chunk(
        chunk.epoch,
        chunk.key,
        1,
        chunk.version,
        cells.astype(np.uint16),
        rgb,
        seen,
        flags=chunk.flags & ~scn.FLAG_REPLACE_ALL,
    )
    return out, len(cells)


def _header(msg: bytes) -> tuple[int, tuple[int, int, int], int, int, int] | None:
    """``(flags, key, lod, n, sub)`` of an SCN1 message, or None if malformed."""
    if len(msg) < scn.HEADER_SIZE:
        return None
    magic, _epoch, flags, cx, cy, cz, lod, sub, _ver, n = _HEADER.unpack_from(msg)
    if magic != scn.MAGIC or len(msg) != scn.HEADER_SIZE + 7 * n:
        return None
    if sub >= scn.SUBS or (sub and lod != scn.FINE_LOD):
        return None
    return flags, (cx, cy, cz), lod, n, sub


# -- viewers ------------------------------------------------------------------


@dataclasses.dataclass(eq=False)
class SceneSubscriber:
    """One viewer of the scene. Fields are guarded by the hub's lock."""

    loop: asyncio.AbstractEventLoop
    wake: asyncio.Event
    client: Client
    lod: int
    budget: int
    focus: np.ndarray
    byte_rate: float
    # Whether it takes the fine level (LOD -1 octants).
    fine: bool = False
    # JSON dicts and control bytes (clears) to send before any chunk.
    control: deque[Any] = dataclasses.field(default_factory=deque)
    # The rest of one chunk's messages, after the first went out.
    pending: deque[bytes] = dataclasses.field(default_factory=deque)
    # What the viewer holds, by chunk key.
    sent: dict[tuple[int, int, int], _Sent] = dataclasses.field(default_factory=dict)
    # Chunks it should hold, best first, and the deletes it is owed.
    order: list[tuple[int, int, int]] = dataclasses.field(default_factory=list)
    want: set[tuple[int, int, int]] = dataclasses.field(default_factory=set)
    deletes: deque[tuple[int, int, int]] = dataclasses.field(default_factory=deque)
    cursor: int = 0
    replan: bool = True
    # A pick waiting behind the one running: (seq, origin, direction).
    pick_next: tuple[int, np.ndarray, np.ndarray] | None = None
    picking: bool = False
    # Byte allowance (token bucket).
    tokens: float = 0.0
    tokens_at: float = 0.0
    bytes_sent: int = 0
    chunks_sent: int = 0
    # Live view: whether it takes it, the setup it holds and the last frame
    # it got by camera slot, its own byte allowance, and counters.
    live: bool = False
    live_setup: dict[str, int] = dataclasses.field(default_factory=dict)
    live_frame: dict[str, int] = dataclasses.field(default_factory=dict)
    live_at: float = -math.inf
    live_tokens: float = 0.0
    live_tokens_at: float = 0.0
    live_sent: int = 0
    live_dropped: int = 0
    # Live point clouds: whether it takes them, the last frame it got and
    # when, by camera slot, its own byte allowance, and counters.
    clouds: bool = False
    cloud_frame: dict[str, int] = dataclasses.field(default_factory=dict)
    cloud_at: dict[str, float] = dataclasses.field(default_factory=dict)
    cloud_tokens: float = 0.0
    cloud_tokens_at: float = 0.0
    cloud_sent: int = 0
    cloud_dropped: int = 0
    # Acknowledged clouds: whether it sends acks, the bytes on the way, and
    # the length of a cloud just handed out that charge() must not count.
    cloud_acked: bool = False
    cloud_inflight: int = 0
    cloud_free: int = 0
    # Cloud bytes sent less other bytes sent while chunks are owed: above
    # zero, the chunks go first (see CLOUD_CHUNK_LEAD).
    cloud_lead: float = 0.0
    # Captured views: whether it takes them, the tile revision it holds by
    # view id (0: the view as captured), its own allowance for new views.
    views: bool = False
    views_held: dict[int, int] = dataclasses.field(default_factory=dict)
    view_tokens: float = 0.0
    view_tokens_at: float = 0.0
    views_sent: int = 0


def _clamp_budget(value: int) -> int:
    return int(min(max(int(value), MIN_BUDGET), MAX_BUDGET))


# -- T_torso_scene ------------------------------------------------------------


class _TorsoPose:
    """``T_torso_scene`` from the feed's latest base pose and lift height."""

    TORSO_LINK = "root"

    def __init__(self) -> None:
        self._chain: Any = None
        self._base: str | None = None
        self._travel = 0.0
        self._failed = False
        self.body_fix: np.ndarray | None = None
        """The scene worker's correction of the torso over the base (4x4,
        base frame; None: as the URDF and the lift put it). See
        :mod:`almond_axol.scene.floor`."""

    def take_status(self, status: Any) -> None:
        """Keep the torso correction the scene worker reports
        (``status["floor"]["fix"]``, 12 numbers)."""
        fix = None
        floor = status.get("floor") if isinstance(status, dict) else None
        rows = floor.get("fix") if isinstance(floor, dict) else None
        if rows is not None:
            try:
                m = np.asarray(rows, np.float64).reshape(3, 4)
            except (TypeError, ValueError):
                m = None
            if m is not None and np.all(np.isfinite(m)):
                fix = np.eye(4)
                fix[:3, :4] = m
        self.body_fix = fix

    def _load(self) -> bool:
        if self._chain is not None:
            return True
        if self._failed:
            return False
        try:
            from pathlib import Path

            from ..scene.urdf_chain import BASE_LINKS, UrdfChain, lift_travel

            path = source_urdf(scene_feed.current_sources())
            if path is None:
                from ..constants import AxolModel, urdf_path
                from ..settings import (
                    resolve_gripper,
                    resolve_jelly_design,
                    resolve_robot_model,
                    resolve_wrist_camera,
                )

                model = resolve_robot_model()
                mobile = model is AxolModel.MOBILE
                path = urdf_path(
                    model,
                    gripper=resolve_gripper(None) if mobile else "parallel",
                    jelly=resolve_jelly_design(None) if mobile else "v1",
                    wrist_camera=resolve_wrist_camera(None)
                    if model is not AxolModel.CLASSIC
                    else "zed_x_one_s",
                )
            path = Path(path)
            chain = UrdfChain.load(path)
            # A robot without a floor link (on a fixed mount) uses the
            # URDF's own root frame as its base.
            base = next((b for b in BASE_LINKS if b in chain.links), None)
            if self.TORSO_LINK not in chain.links:
                raise LookupError("the URDF has no torso link")
            self._chain, self._base = chain, base
            self._travel = lift_travel(path)
            return True
        except Exception:  # noqa: BLE001 - fall back to the base frame
            _logger.exception("scene: can't place the torso; picks use the base frame")
            self._failed = True
            return False

    def __call__(self, frame: str) -> np.ndarray:
        T_scene_base = np.eye(4)
        sample = latest_base_in(frame)
        if sample is not None:
            T_scene_base = sample.T_world_base
        T_base_torso = np.eye(4)
        if self._load():
            joints = scene_feed.latest_joints()
            raised = joints.lift_raised if joints is not None else None
            r = 1.0 if raised is None else min(max(float(raised), 0.0), 1.0)
            q = {LIFT_JOINT: (1.0 - r) * self._travel}
            if self._base is None:
                T_base_torso = self._chain.world(self.TORSO_LINK, q)
            else:
                T_base_torso = self._chain.relative(self.TORSO_LINK, self._base, q)
            fix = self.body_fix
            if fix is not None:
                T_base_torso = fix @ T_base_torso
        return np.linalg.inv(T_scene_base @ T_base_torso)


# Camera states in the status that mean "no images now" (the video relay
# reconnects a camera that stopped; the worker says when one went quiet).
CAMERA_DOWN_STATES = ("reconnecting", "stalled", "failed")


def with_camera_health(
    cameras: list[dict[str, Any]], health: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    """The status's camera list with the video relay's camera states applied.

    A camera the relay reports as reconnecting (or failed) shows that state
    and its message, whatever the worker last saw. A camera that has no
    depth (``unavailable``) keeps saying why.
    """
    if not health:
        return cameras
    out = []
    for cam in cameras:
        h = health.get(str(cam.get("slot")))
        if h is not None and cam.get("state") != "unavailable":
            cam = {**cam, "state": h.get("state"), "message": h.get("message")}
        out.append(cam)
    return out


def source_urdf(sources: list[DepthSourceSpec]) -> str | None:
    """The robot URDF the running operation named in its depth sources, or None."""
    for spec in sources:
        urdf = (spec.shm_meta or {}).get("urdf")
        if urdf:
            return str(urdf)
    return None


def latest_base_in(frame: str) -> Any:
    """The newest base sample in the scene ``frame``: a lidar pose for
    ``"map"``, else an odometry or fixed pose.

    On a robot with a lidar both kinds are published, each in its own world
    frame, so the newest sample alone may be in the wrong one.
    """
    want_lidar = frame == "map"
    for sample in reversed(scene_feed.base_since(-math.inf)):
        if (sample.source == "lidar") == want_lidar:
            return sample
    return None


def _rows_in(rows: np.ndarray, among: np.ndarray) -> np.ndarray:
    """Which ``(n, 3)`` integer ``rows`` are among the ``(m, 3)`` rows
    ``among`` (cell coordinates within +-2^20)."""

    def pack(a: np.ndarray) -> np.ndarray:
        a = np.asarray(a, np.int64) + (1 << 20)
        return (a[:, 0] << 42) | (a[:, 1] << 21) | a[:, 2]

    return np.isin(pack(rows), pack(among))


def _pose12(T: np.ndarray) -> list[float]:
    return [round(float(v), 5) for v in np.asarray(T, float)[:3].ravel()]


def _vec3(value: Any) -> np.ndarray | None:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        return None
    if not all(
        isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
        for v in value
    ):
        return None
    return np.asarray(value, np.float64)


def _number(value: Any, fallback: float) -> float:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if math.isfinite(value):
            return float(value)
    return float(fallback)


def _int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


# -- the hub ------------------------------------------------------------------


class SceneHub:
    """Runs the scene worker on demand and fans its chunks out to viewers.

    Args:
        lidar: The panel's lidar hub. While the scene runs and a lidar is set
            up, the scene holds an internal map subscriber on it so the map
            pose keeps reaching the feed, and its map epoch drives the scene
            epoch.
        worker_factory: Builds a :class:`SceneWorker`.
        lidar_present: Whether a lidar is set up (real or simulated).
        torso_from_scene: ``frame -> T_torso_scene`` (4x4) for pick replies.
        linger: Seconds to keep the worker after the last viewer leaves.
        tick: Seconds between pump steps.
    """

    def __init__(
        self,
        *,
        lidar: LidarHub | None = None,
        worker_factory: Callable[[], SceneWorker] = default_worker_factory,
        lidar_present: Callable[[], bool] | None = None,
        torso_from_scene: Callable[[str], np.ndarray] | None = None,
        linger: float = LINGER_S,
        tick: float = TICK_S,
    ) -> None:
        self._lidar = lidar
        self._worker_factory = worker_factory
        if lidar_present is None:
            from .lidar_link import lidar_configured

            lidar_present = lidar_configured
        self._lidar_present = lidar_present
        self._torso = torso_from_scene or _TorsoPose()
        self._linger = linger
        self._tick = tick
        self._lock = threading.Lock()
        # Serializes calls into the worker (the pump thread and picks).
        self._worker_lock = threading.Lock()
        self._subs: list[SceneSubscriber] = []
        self._thread: threading.Thread | None = None
        self._wake = threading.Event()
        self._closed = False
        self._chunks: dict[tuple[int, int, int], _Chunk] = {}
        self._rev = 0
        self._epoch = 1
        self._map_epoch: int | None = None
        self._worker: SceneWorker | None = None
        self._sources: list[DepthSourceSpec] = []
        self._worker_status: dict[str, Any] = {}
        self._error: str | None = None
        self._paused = False
        self._pause_request: bool | None = None
        self._reset_request = False
        self._lidar_sub: LidarSubscriber | None = None
        # Live view by camera slot: its setup (id, message) and newest frame
        # (hub counter, message, capture time).
        self._live_setups: dict[str, tuple[int, bytes]] = {}
        self._live_frames: dict[str, tuple[int, bytes, float]] = {}
        self._live_n = 0
        # Live point clouds by camera slot: (hub counter, message, capture time).
        self._clouds: dict[str, tuple[int, bytes, float]] = {}
        # What the worker was last told anyone watches: (live, clouds).
        self._outputs: tuple[bool, bool] | None = None
        # Captured views by id.
        self._views: dict[int, _View] = {}
        # Feed cursor for the running worker (0: everything still in the rings).
        self._cursor = 0
        self._worker_polled = 0.0
        # The last obstacle snapshot: (revision, epoch, T_torso_scene, value).
        # obstacles(): (key, T_torso_scene, Obstacles, each point's cell).
        self._obstacles: tuple[Any, np.ndarray, Any, Any] | None = None
        # obstacles(under_arm=True): (the plain Obstacles, the marked one).
        self._solid: tuple[Any, Any] | None = None
        # The overhead camera's depth standing in for cells the scene lacks
        # (support_problem): (cells, epoch, expires, number).
        self._patch: tuple[np.ndarray, int, float, int] | None = None
        self._patch_n = 0

    # -- viewers -----------------------------------------------------------

    def subscribe(
        self,
        client: Client = "panel",
        *,
        lod: int | None = None,
        budget: int | None = None,
        focus: Any = None,
        fine: bool = False,
        live: bool = False,
        clouds: bool = False,
        views: bool = False,
    ) -> SceneSubscriber:
        """A new viewer on the running event loop. Sends the status, a clear
        and then the snapshot."""
        if client not in BYTE_RATE:
            raise ValueError(f"unknown scene client {client!r}")
        loop = asyncio.get_running_loop()
        f = _vec3(focus)
        sub = SceneSubscriber(
            loop=loop,
            wake=asyncio.Event(),
            client=client,
            lod=DEFAULT_LOD[client] if lod not in (0, 1) else int(lod),
            budget=_clamp_budget(DEFAULT_BUDGET[client] if budget is None else budget),
            focus=f if f is not None else np.zeros(3),
            byte_rate=float(BYTE_RATE[client]),
            fine=bool(fine),
            live=bool(live),
            clouds=bool(clouds),
            views=bool(views),
        )
        sub.tokens = sub.byte_rate * BURST_S
        sub.tokens_at = time.monotonic()
        sub.live_tokens = sub.byte_rate * LIVE_SHARE * BURST_S
        sub.live_tokens_at = sub.tokens_at
        sub.cloud_tokens = sub.byte_rate * CLOUD_SHARE * BURST_S
        sub.cloud_tokens_at = sub.tokens_at
        sub.view_tokens = sub.byte_rate * VIEW_SHARE * BURST_S
        sub.view_tokens_at = sub.tokens_at
        status = self.status()
        with self._lock:
            sub.control.append(status)
            sub.control.append(scn.encode_clear(self._epoch))
            self._subs.append(sub)
            self._plan(sub)
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(
                    target=self._pump, name="scene-hub", daemon=True
                )
                self._thread.start()
        sub.wake.set()
        self._wake.set()
        return sub

    def unsubscribe(self, sub: SceneSubscriber) -> None:
        with self._lock:
            if sub in self._subs:
                self._subs.remove(sub)
        self._wake.set()
        if sub.clouds or sub.cloud_sent:
            _logger.info(
                "scene: %s viewer left after %d clouds sent, %d dropped (%s)",
                sub.client,
                sub.cloud_sent,
                sub.cloud_dropped,
                "acked" if sub.cloud_acked else "fixed rate",
            )

    def viewers(self) -> int:
        with self._lock:
            return len(self._subs)

    def set_view(
        self,
        sub: SceneSubscriber,
        *,
        lod: int | None = None,
        budget: int | None = None,
        focus: np.ndarray | None = None,
        fine: bool | None = None,
        live: bool | None = None,
        clouds: bool | None = None,
        views: bool | None = None,
    ) -> None:
        """Change a viewer's LOD, point budget, focus, fine level, live view,
        live point clouds or captured views."""
        with self._lock:
            if lod in (0, 1) and lod != sub.lod:
                sub.lod = int(lod)
            if budget is not None:
                sub.budget = _clamp_budget(budget)
            if focus is not None:
                sub.focus = np.asarray(focus, np.float64)
            if fine is not None:
                sub.fine = bool(fine)
            if live is not None and bool(live) != sub.live:
                sub.live = bool(live)
                # Turned on again: the setup goes out first once more.
                sub.live_setup.clear()
                sub.live_frame.clear()
            if clouds is not None and bool(clouds) != sub.clouds:
                sub.clouds = bool(clouds)
                sub.cloud_frame.clear()
                sub.cloud_at.clear()
            if views is not None and bool(views) != sub.views:
                sub.views = bool(views)
                # Turned off, the viewer drops its views; on again, all go out.
                sub.views_held.clear()
            self._plan(sub)
        self._notify([sub])

    def next_message(self, sub: SceneSubscriber, *, chunks: bool = True) -> Any:
        """The next message for ``sub``, or None when there is nothing to send.

        JSON (dicts) and clears come first. With ``chunks``, then a live view
        message and a point cloud when the viewer takes them and one is due,
        then the deletes it
        is owed and the newest copy of the next chunk it needs (for a fine
        viewer, one message of that chunk at a time).
        """
        with self._lock:
            if sub.control:
                return sub.control.popleft()
            owed = bool(sub.pending or sub.deletes or sub.cursor < len(sub.order))
            if not owed:
                sub.cloud_lead = 0.0
            clouds_wait = owed and sub.cloud_lead > 0
            if not chunks:
                # Acknowledged clouds don't wait for the chunks' allowance,
                # but they don't run ahead of chunks that are owed either.
                if sub.clouds and sub.cloud_acked and self._clouds and not clouds_wait:
                    return self._cloud_next(sub)
                return None
            if sub.live and self._live_frames:
                msg = self._live_next(sub)
                if msg is not None:
                    return msg
            if sub.clouds and self._clouds and not clouds_wait:
                msg = self._cloud_next(sub)
                if msg is not None:
                    return msg
            if sub.pending:
                return sub.pending.popleft()
            if sub.views:
                msg = self._views_next(sub)
                if msg is not None:
                    return msg
            while sub.deletes:
                key = sub.deletes.popleft()
                if key in sub.sent and key not in sub.want:
                    del sub.sent[key]
                    return scn.encode_delete(self._epoch, key, sub.lod)
            while sub.cursor < len(sub.order):
                key = sub.order[sub.cursor]
                sub.cursor += 1
                entry = self._chunks.get(key)
                if entry is None:
                    if sub.sent.pop(key, None) is not None:
                        return scn.encode_delete(self._epoch, key, sub.lod)
                    continue
                messages = self._chunk_messages(sub, key, entry)
                if messages:
                    sub.pending.extend(messages[1:])
                    return messages[0]
            if clouds_wait and sub.clouds and self._clouds:
                # Nothing was owed after all: the clouds' turn.
                return self._cloud_next(sub)
            return None

    def _live_next(self, sub: SceneSubscriber) -> bytes | None:
        """The live view message ``sub`` should get now, if any (lock held)."""
        now = time.monotonic()
        clock = time.perf_counter()
        for slot, (n, msg, t) in self._live_frames.items():
            setup = self._live_setups.get(slot)
            if setup is None or sub.live_frame.get(slot, -1) >= n:
                continue
            if sub.live_setup.get(slot) != setup[0]:
                sub.live_setup[slot] = setup[0]
                return setup[1]
            if clock - t > LIVE_STALE_S:
                sub.live_frame[slot] = n
                sub.live_dropped += 1
                continue
            if now - sub.live_at < LIVE_INTERVAL_S.get(sub.client, 0.0):
                continue
            rate = sub.byte_rate * LIVE_SHARE
            sub.live_tokens = min(
                rate * BURST_S, sub.live_tokens + (now - sub.live_tokens_at) * rate
            )
            sub.live_tokens_at = now
            if sub.live_tokens <= 0:
                # No room: this frame waits, and a newer one replaces it.
                continue
            sub.live_tokens -= len(msg)
            sub.live_frame[slot] = n
            sub.live_at = now
            sub.live_sent += 1
            return msg
        return None

    def _cloud_next(self, sub: SceneSubscriber) -> bytes | None:
        """The point cloud ``sub`` should get now, if any (lock held): of the
        cameras with a frame it lacks, the one it got a frame from longest
        ago."""
        clock = time.perf_counter()
        due = []
        for slot, (n, msg, t) in self._clouds.items():
            if sub.cloud_frame.get(slot, -1) >= n:
                continue
            if clock - t > CLOUD_STALE_S:
                sub.cloud_frame[slot] = n
                sub.cloud_dropped += 1
                continue
            due.append((sub.cloud_at.get(slot, -math.inf), slot, n, msg))
        if not due:
            return None
        now = time.monotonic()
        if sub.cloud_acked:
            _at, slot, n, msg = min(due, key=lambda d: d[0])
            if sub.cloud_inflight and sub.cloud_inflight + len(msg) > CLOUD_WINDOW:
                # The link hasn't taken the last ones yet: this waits, and a
                # newer frame replaces it.
                return None
            sub.cloud_inflight += len(msg)
            sub.cloud_free = len(msg)
            sub.cloud_frame[slot] = n
            sub.cloud_at[slot] = now
            sub.cloud_sent += 1
            return msg
        rate = sub.byte_rate * CLOUD_SHARE
        sub.cloud_tokens = min(
            rate * BURST_S, sub.cloud_tokens + (now - sub.cloud_tokens_at) * rate
        )
        sub.cloud_tokens_at = now
        if sub.cloud_tokens <= 0:
            # No room: the frames wait, and newer ones replace them.
            return None
        _at, slot, n, msg = min(due, key=lambda d: d[0])
        sub.cloud_tokens -= len(msg)
        sub.cloud_frame[slot] = n
        sub.cloud_at[slot] = now
        sub.cloud_sent += 1
        return msg

    def _apply_clouds(self, messages: list[bytes]) -> bool:
        """Keep each camera's newest point cloud. True when one arrived."""
        changed = False
        with self._lock:
            for msg in messages:
                if not live_clouds.is_cloud(msg):
                    continue
                self._live_n += 1
                self._clouds[live_clouds.cloud_slot(msg)] = (
                    self._live_n,
                    live_clouds.restamp_epoch(msg, self._epoch),
                    live_clouds.cloud_time(msg),
                )
                changed = True
        return changed

    def _views_next(self, sub: SceneSubscriber) -> bytes | None:
        """The captured view message ``sub`` should get now, if any (lock
        held): drops, then tile updates, then the newest view it lacks."""
        held = sub.views_held
        for vid in list(held):
            if vid not in self._views:
                del held[vid]
                return captured.encode_update(
                    vid, self._epoch, flags=captured.FLAG_DROP
                )
        for vid, rev in held.items():
            entry = self._views[vid]
            if entry.update is not None and entry.rev > rev:
                held[vid] = entry.rev
                return entry.update
        if len(held) >= len(self._views):
            return None
        now = time.monotonic()
        rate = sub.byte_rate * VIEW_SHARE
        sub.view_tokens = min(
            rate * BURST_S, sub.view_tokens + (now - sub.view_tokens_at) * rate
        )
        sub.view_tokens_at = now
        if sub.view_tokens <= 0:
            return None
        vid, entry = max(
            ((k, v) for k, v in self._views.items() if k not in held),
            key=lambda kv: kv[1].t,
        )
        sub.view_tokens -= len(entry.msg)
        held[vid] = 0
        sub.views_sent += 1
        return entry.msg

    def _apply_views(self, messages: list[bytes]) -> bool:
        """Keep the worker's captured views and their newest tile states.
        True when anything changed."""
        changed = False
        with self._lock:
            for msg in messages:
                kind = captured.message_kind(msg)
                if kind is None:
                    continue
                msg = captured.restamp_epoch(msg, self._epoch)
                vid = captured.message_id(msg)
                if kind == "view":
                    self._views[vid] = _View(msg, captured.view_time(msg))
                    changed = True
                    continue
                flags = captured.update_flags(msg)
                if flags & captured.FLAG_CLEAR:
                    changed |= bool(self._views)
                    self._views.clear()
                elif flags & captured.FLAG_DROP:
                    changed |= self._views.pop(vid, None) is not None
                else:
                    entry = self._views.get(vid)
                    if entry is not None:
                        entry.update = msg
                        entry.rev += 1
                        changed = True
        return changed

    def _apply_live(self, messages: list[bytes]) -> bool:
        """Keep the worker's newest live view setup and frame per camera.
        True when a new frame arrived."""
        changed = False
        with self._lock:
            slots = {sid: slot for slot, (sid, _m) in self._live_setups.items()}
            for msg in messages:
                kind = live_view.message_kind(msg)
                if kind == "setup":
                    slot = live_view.setup_slot(msg)
                    self._live_setups[slot] = (live_view.setup_id(msg), msg)
                    self._live_frames.pop(slot, None)
                    slots = {sid: k for k, (sid, _m) in self._live_setups.items()}
                elif kind == "frame":
                    slot = slots.get(live_view.frame_setup(msg))
                    if slot is None:
                        continue
                    self._live_n += 1
                    self._live_frames[slot] = (
                        self._live_n,
                        live_view.restamp_epoch(msg, self._epoch),
                        live_view.frame_time(msg),
                    )
                    changed = True
        return changed

    def _chunk_messages(
        self, sub: SceneSubscriber, key: tuple[int, int, int], entry: _Chunk
    ) -> list[bytes]:
        """What ``sub`` needs of one chunk to be up to date (lock held)."""
        held = sub.sent.get(key)
        if not sub.fine:
            if entry.lod0 is None:
                if held is None:
                    return []
                del sub.sent[key]
                return [scn.encode_delete(self._epoch, key, sub.lod)]
            want = (entry.crev, sub.lod, 0)
            if held is not None and held.coarse == want and not held.fine:
                return []
            msg, version = self._newer(
                self._coarse(key, entry, sub.lod, masked=False), held
            )
            out = [msg]
            # A viewer that turned the fine level off drops its octants once
            # the whole chunk is back.
            if held is not None:
                out.extend(
                    scn.encode_delete(self._epoch, key, scn.FINE_LOD, sub=s)
                    for s in held.fine
                )
            sub.sent[key] = _Sent(want, version)
            return out
        held_fine = held.fine if held is not None else {}
        added = [f.msg for s, f in entry.fine.items() if held_fine.get(s) != f.rev]
        dropped = [
            scn.encode_delete(self._epoch, key, scn.FINE_LOD, sub=s)
            for s in held_fine
            if s not in entry.fine
        ]
        mask = entry.mask
        # Without fine octants a fine viewer holds what any viewer holds.
        want = (entry.vrev if mask else entry.crev, sub.lod, mask)
        coarse = []
        version = held.version if held is not None else 0
        if held is None or held.coarse != want:
            if entry.lod0 is not None or held is not None:
                msg, version = self._newer(
                    self._coarse(key, entry, sub.lod, masked=True), held
                )
                coarse = [msg]
        sub.sent[key] = _Sent(want, version, {s: f.rev for s, f in entry.fine.items()})
        # Octants in before the coarse cells that leave them out, octants out
        # after the coarse cells that fill them back in.
        return added + coarse + dropped

    def _newer(self, msg: bytes, held: _Sent | None) -> tuple[bytes, int]:
        """``msg`` and its version, restamped with a fresh revision when the
        viewer already holds that version or a newer one (a viewer switching
        the fine level gets the same chunk state with other cells)."""
        (version,) = _EPOCH.unpack_from(msg, _VERSION_AT)
        if held is None or version > held.version:
            return msg, version
        self._rev += 1
        return restamp(msg, self._epoch, self._rev), self._rev

    def _coarse(
        self, key: tuple[int, int, int], entry: _Chunk, lod: int, *, masked: bool
    ) -> bytes:
        """A chunk's coarse cells at ``lod`` (lock held), stamped with its
        ``vrev``; ``masked`` leaves out the fine octants."""
        masked = masked and bool(entry.fine)
        cached = entry.out.get((lod, masked))
        if cached is not None:
            return cached[0]
        if entry.lod0 is None:
            # Fine cells only: the chunk's coarse part is empty.
            empty = np.zeros(0, np.uint16)
            msg = scn.encode_chunk(
                self._epoch, key, lod, entry.vrev, empty, empty, empty
            )
            n = 0
        else:
            if lod == 1 and entry.lod1 is None:
                self._fill_lod1(entry)
            base = entry.lod0 if lod == 0 or entry.lod1 is None else entry.lod1
            if masked:
                msg, n = without_octants(base, entry.mask, entry.vrev)
            else:
                msg, n = restamp(base, self._epoch, entry.vrev), entry.count(lod)
        entry.out[(lod, masked)] = (msg, n)
        return msg

    def _fine_count(self, entry: _Chunk, lod: int) -> int:
        """Points a fine viewer holds for one chunk at ``lod`` (lock held)."""
        fine = sum(f.n for f in entry.fine.values())
        if entry.lod0 is None:
            return fine
        if not entry.fine:
            return entry.count(lod)
        octs = entry.octs.get(lod)
        if octs is None:
            if lod == 1 and entry.lod1 is None:
                self._fill_lod1(entry)
            base = entry.lod0 if lod == 0 or entry.lod1 is None else entry.lod1
            octs = entry.octs[lod] = np.bincount(octants_of(base), minlength=8)
        mask = entry.mask
        coarse = sum(int(octs[s]) for s in range(scn.SUBS) if not (mask >> s) & 1)
        return coarse + fine

    def charge(self, sub: SceneSubscriber, nbytes: int) -> float:
        """Spend ``nbytes`` of the viewer's allowance. Returns how long to
        wait before the next chunk (0 when there is room)."""
        now = time.monotonic()
        with self._lock:
            if sub.cloud_free and sub.cloud_free == nbytes:
                # An acknowledged cloud: paced by its acks, not this.
                sub.cloud_free = 0
                sub.bytes_sent += nbytes
                sub.cloud_lead += nbytes
                return 0.0
            sub.cloud_lead = max(-CLOUD_CHUNK_LEAD, sub.cloud_lead - nbytes)
            sub.tokens = min(
                sub.byte_rate * BURST_S,
                sub.tokens + (now - sub.tokens_at) * sub.byte_rate,
            )
            sub.tokens_at = now
            sub.tokens -= nbytes
            sub.bytes_sent += nbytes
            sub.chunks_sent += 1
            return 0.0 if sub.tokens > 0 else -sub.tokens / sub.byte_rate

    def ack_cloud(self, sub: SceneSubscriber, nbytes: int) -> None:
        """The viewer received a cloud of ``nbytes``: it may get more."""
        with self._lock:
            sub.cloud_acked = True
            sub.cloud_inflight = max(0, sub.cloud_inflight - int(nbytes))
        self._notify([sub])

    def post(self, sub: SceneSubscriber, message: Any) -> None:
        """Queue a JSON message for one viewer (from any thread)."""
        with self._lock:
            self._enqueue(sub, message)
        self._notify([sub])

    # -- requests ------------------------------------------------------------

    def request_pick(
        self, sub: SceneSubscriber, seq: int, origin: np.ndarray, direction: np.ndarray
    ) -> bool:
        """Queue a pick for ``sub``. Returns True when the caller should start
        running picks (none is running for it yet)."""
        with self._lock:
            sub.pick_next = (seq, origin, direction)
            if sub.picking:
                return False
            sub.picking = True
            return True

    def run_picks(self, sub: SceneSubscriber) -> None:
        """Run ``sub``'s waiting picks until none is left (blocking; call from
        a worker thread). Each reply goes to the viewer."""
        while True:
            with self._lock:
                job, sub.pick_next = sub.pick_next, None
                if job is None:
                    sub.picking = False
                    return
            seq, origin, direction = job
            reply = self.pick(origin, direction)
            reply["seq"] = seq
            self.post(sub, reply)

    def pick(self, origin: np.ndarray, direction: np.ndarray) -> dict[str, Any]:
        """A pick reply (without ``seq``) for a ray in the scene frame."""
        norm = float(np.linalg.norm(direction))
        hit = None
        worker = self._worker
        if worker is not None and norm > 1e-9:
            try:
                with self._worker_lock:
                    hit = worker.pick(
                        np.asarray(origin, np.float64),
                        np.asarray(direction, np.float64) / norm,
                    )
            except Exception:  # noqa: BLE001 - a failed pick is a miss
                _logger.exception("scene pick failed")
                hit = None
        frame = self._frame()
        try:
            T = self._torso(frame)
        except Exception:  # noqa: BLE001
            _logger.exception("scene: placing the torso failed")
            T = np.eye(4)
        hit_json = None
        if hit is not None:
            hit_json = {
                "point": [round(float(v), 5) for v in np.asarray(hit.point)[:3]],
                "normal": [round(float(v), 5) for v in np.asarray(hit.normal)[:3]],
            }
        return {"type": "pick", "hit": hit_json, "T_torso_scene": _pose12(T)}

    def latest_cloud(self, slot: str) -> bytes | None:
        """Camera ``slot``'s newest live point cloud (``LPC1``), or None.

        Clouds are made only while a viewer watches them (the Teleop page
        with the scene shown)."""
        with self._lock:
            held = self._clouds.get(slot)
        return None if held is None else held[1]

    def cloud_slots(self) -> list[str]:
        """The cameras with a live point cloud now."""
        with self._lock:
            return sorted(self._clouds)

    @property
    def epoch(self) -> int:
        """The scene epoch: it changes when the scene starts over."""
        with self._lock:
            return self._epoch

    def torso_from_scene(self) -> np.ndarray | None:
        """``T_torso_scene`` now (4x4), or None while the scene isn't running."""
        if self._worker is None:
            return None
        return np.array(self._torso(self._frame()), np.float64)

    def scene_from_base(self) -> np.ndarray | None:
        """``T_scene_base`` now (4x4): the base's place on the floor in the
        scene's frame. None while the scene isn't running."""
        if self._worker is None:
            return None
        sample = latest_base_in(self._frame())
        return (
            np.eye(4) if sample is None else np.array(sample.T_world_base, np.float64)
        )

    def obstacles(self, *, under_arm: bool = False) -> Any:
        """The scene's cells near the robot for arm planning, or None.

        An :class:`~almond_axol.kinematics.arm_ik.Obstacles` of the cells
        within :data:`OBSTACLE_RANGE_M` of the torso, in the torso frame.
        None while the scene isn't running (no viewer, no depth camera) or
        has no cells there. Thread-safe; cached until the scene or the
        torso pose changes.

        ``under_arm``: the points the scene saw with the robot away from
        them are marked ``solid``, so a plan keeps clear of what the arm now
        covers (a box it reached into) instead of dropping it as the arm's
        own outline. Blocks for a worker round trip when the scene changed.
        """
        if self._worker is None:
            return None
        try:
            T = np.array(self._torso(self._frame()), np.float64)
        except Exception:  # noqa: BLE001 - plan without the scene
            _logger.exception("scene: placing the torso failed")
            return None
        with self._lock:
            rev, epoch = self._rev, self._epoch
            patch = self._patch
            if patch is not None and (
                patch[1] != epoch or time.monotonic() >= patch[2]
            ):
                patch = self._patch = None
            key = (rev, epoch, None if patch is None else patch[3])
            cached = self._obstacles
            if (
                cached is not None
                and cached[0] == key
                and np.allclose(cached[1], T, atol=1e-4)
            ):
                value, cells = cached[2], cached[3]
            else:
                cached = None
                held = [e.lod0 for e in self._chunks.values() if e.lod0 is not None]
        if cached is None:
            value, cells = self._build_obstacles(
                held, T, None if patch is None else patch[0]
            )
            with self._lock:
                self._obstacles = (key, T, value, cells)
        if not under_arm or value is None:
            return value
        with self._lock:
            marked = self._solid
        if marked is not None and marked[0] is value:
            return marked[1]
        out = self._with_solid(value, cells, T)
        with self._lock:
            self._solid = (value, out)
        return out

    def _with_solid(self, value: Any, cells: np.ndarray, T: np.ndarray) -> Any:
        """``value`` with its proven points marked solid (see
        :meth:`obstacles`), or ``value`` when the worker can't say."""
        from ..kinematics.arm_ik import Obstacles

        ask = getattr(self._worker, "unproven", None)
        if ask is None:
            return value
        voxel = _number(self._worker_status.get("voxel"), scn.VOXEL)
        torso = -T[:3, :3].T @ T[:3, 3]
        try:
            with self._worker_lock:
                maybe = ask(torso, OBSTACLE_RANGE_M + 2.0 * voxel)
        except Exception:  # noqa: BLE001 - plan as without the marks
            _logger.exception("scene: asking for the unproven cells failed")
            return value
        if maybe is None:
            return value
        solid = cells[:, 3] == 0  # the scene's own cells, not the live patch's
        maybe = np.asarray(maybe, np.int64).reshape(-1, 3)
        if len(maybe):
            solid &= ~_rows_in(cells[:, :3], maybe)
        return Obstacles(
            value.points, radius=value.radius, margin=value.margin, solid=solid
        )

    def _build_obstacles(
        self, held: list[bytes], T: np.ndarray, patch: np.ndarray | None = None
    ) -> tuple[Any, np.ndarray | None]:
        """``(obstacles, cells)``: the planning points for the chunks
        ``held`` (and the live ``patch``'s cells), and each point's cell as
        ``(x, y, z, from_patch)`` integers."""
        from ..kinematics.arm_ik import Obstacles

        voxel = _number(self._worker_status.get("voxel"), scn.VOXEL)
        rotation, origin = T[:3, :3], T[:3, 3]
        # The torso in the scene frame, and the chunks that can hold a cell
        # within range of it.
        torso = -rotation.T @ origin
        size = scn.CHUNK * voxel
        reach = OBSTACLE_RANGE_M + size * math.sqrt(3.0) / 2.0
        parts = []
        for msg in held:
            head = _header(msg)
            if head is None or not head[3]:
                continue
            centre = (np.asarray(head[1], np.float64) + 0.5) * size
            if float(np.linalg.norm(centre - torso)) > reach:
                continue
            try:
                parts.append(scn.chunk_points(scn.decode_chunk(msg), voxel))
            except ValueError:
                _logger.warning("scene: skipping a malformed chunk for planning")
        index = [
            np.c_[np.floor(p / voxel).astype(np.int64), np.zeros(len(p), np.int64)]
            for p in parts
        ]
        if patch is not None and len(patch):
            # The overhead camera's newest depth where the scene held
            # nothing (support_problem): only the cells the scene lacks.
            extra = np.asarray(patch, np.int64).reshape(-1, 3)
            if index:
                extra = extra[~_rows_in(extra, np.concatenate(index)[:, :3])]
            if len(extra):
                parts.append(((extra + 0.5) * voxel).astype(np.float32))
                index.append(np.c_[extra, np.ones(len(extra), np.int64)])
        if not parts:
            return None, None
        cells = np.concatenate(parts).astype(np.float64)
        # Per axis, not a matrix product: nothing wakes the BLAS threads.
        points = (
            cells[:, :1] * rotation[:, 0]
            + cells[:, 1:2] * rotation[:, 1]
            + cells[:, 2:] * rotation[:, 2]
            + origin
        )
        near = (points * points).sum(1) <= OBSTACLE_RANGE_M * OBSTACLE_RANGE_M
        points = points[near]
        if not len(points):
            return None, None
        return Obstacles(points, radius=voxel / 2.0), np.concatenate(index)[near]

    def head_points(self) -> tuple[np.ndarray, float] | None:
        """The overhead camera's newest depth as torso-frame points (the
        robot cut out, about :data:`HEAD_POINTS` of them) and its age (s),
        or None when there is none."""
        with self._lock:
            held = self._clouds.get(HEAD_SLOT)
        if held is None or self._worker is None:
            return None
        try:
            frame = live_clouds.decode_cloud(held[1])
            depth = np.asarray(frame.depth, np.float32)
            step = max(1, int(math.sqrt(depth.size / HEAD_POINTS)))
            d = depth[::step, ::step]
            v, u = np.nonzero(np.isfinite(d) & (d > 0.05))
            z = d[v, u].astype(np.float64)
            fx, fy, cx, cy = (float(k) for k in frame.K)
            cam = np.c_[
                (u * step - cx) / fx * z, (v * step - cy) / fy * z, z, np.ones(len(z))
            ]
            T = np.asarray(self._torso(self._frame()), np.float64) @ np.asarray(
                frame.T_scene_cam, np.float64
            )
            return (cam @ T.T)[:, :3], max(0.0, scene_feed.now() - float(held[2]))
        except Exception:  # noqa: BLE001 - no depth to compare with
            _logger.debug("scene: reading the overhead depth failed", exc_info=True)
            return None

    def support_problem(
        self, top: np.ndarray, axis: np.ndarray, width: float
    ) -> str | None:
        """Why an arm can't keep clear of the surface around an object, or
        None when it can. ``top`` is the object's top and ``axis`` the way
        up from it (torso frame), ``width`` its width (m).

        The surface is what the overhead camera's newest depth shows in a
        ring around the object. The scene must hold a cell near it under
        most of that ring (:func:`surface_share`). Where it doesn't (the
        scene started over and is filling in), the camera's depth around
        the object is used as obstacles until the scene has them
        (:data:`LIVE_PATCH_S`). The answer is a refusal only when that depth
        is too old to use, and then says what is missing and how long to
        wait. None too when the camera sees no surface there: nothing to
        compare with.
        """
        top = np.asarray(top, np.float64).reshape(3)
        axis = np.asarray(axis, np.float64).reshape(3)
        axis = axis / (np.linalg.norm(axis) or 1.0)
        head = self.head_points()
        if head is None:
            return None
        points, age = head
        seen = ring_points(points, top, axis, width)
        obstacles = self.obstacles()
        held = (
            np.zeros((0, 3))
            if obstacles is None
            else ring_points(obstacles.points, top, axis, width)
        )
        share, columns = surface_share(seen, held)
        if columns < SUPPORT_MIN_COLUMNS or share >= SUPPORT_SHARE:
            return None
        if age > LIVE_DEPTH_FRESH_S:
            _logger.info(
                "scene: %.0f%% of the surface around a pick is in the scene, "
                "and the overhead depth is %.1f s old",
                share * 100.0,
                age,
            )
            return surface_missing(share, age, self._fill_wait_s())
        added = self._patch_from(points, top, axis, width)
        _logger.info(
            "scene: %.0f%% of the surface around a pick is in the scene; "
            "planning with %d cells of the overhead camera's depth",
            share * 100.0,
            added,
        )
        return None

    def _fill_wait_s(self) -> float:
        """About how long the scene takes to show a surface the overhead
        camera sees (s): three fused frames, and a second."""
        cameras = self._worker_status.get("cameras") or []
        head = next(
            (c for c in cameras if isinstance(c, dict) and c.get("slot") == HEAD_SLOT),
            None,
        )
        fps = _number(head.get("fps") if head else None, 0.0)
        return min(20.0, 3.0 / max(fps, 0.2) + 1.0)

    def _patch_from(
        self, points: np.ndarray, top: np.ndarray, axis: np.ndarray, width: float
    ) -> int:
        """Keep the overhead camera's points around ``top`` as obstacle
        cells for :data:`LIVE_PATCH_S`. Returns how many cells."""
        T = np.asarray(self._torso(self._frame()), np.float64)
        voxel = _number(self._worker_status.get("voxel"), scn.VOXEL)
        rel = np.asarray(points, np.float64) - top
        h = rel @ axis
        r = np.linalg.norm(rel - np.outer(h, axis), axis=1)
        reach = max(width / 2.0 + SUPPORT_CLEAR_M, 0.03) + SUPPORT_RING_M
        near = points[(r <= reach) & (h > SUPPORT_BAND_M[0]) & (h < 0.15)]
        if not len(near):
            return 0
        in_scene = (near - T[:3, 3]) @ T[:3, :3]  # R^T (p - t)
        cells = np.unique(np.floor(in_scene / voxel).astype(np.int64), axis=0)
        with self._lock:
            old = self._patch
            if old is not None and old[1] == self._epoch:
                cells = np.unique(np.concatenate([old[0], cells]), axis=0)
            self._patch_n += 1
            self._patch = (
                cells,
                self._epoch,
                time.monotonic() + LIVE_PATCH_S,
                self._patch_n,
            )
        return len(cells)

    def planning_problem(self) -> str | None:
        """Why an arm move can't trust the scene now, or None when it can.

        The scene must be live and the head camera fusing depth into it,
        with the base pose good: a scene that stopped filling in (the
        camera dropped out, or the scene started over and the camera died
        before it saw the table again) misses what is around the robot.
        """
        status = self.status()
        if status["state"] != "live":
            return SCENE_NOT_LIVE
        cameras = [c for c in status.get("cameras") or [] if isinstance(c, dict)]
        head = next((c for c in cameras if c.get("slot") == HEAD_SLOT), None)
        if head is not None and head.get("state") != "live":
            return HEAD_CAMERA_DOWN
        if head is None and not any(c.get("state") == "live" for c in cameras):
            return HEAD_CAMERA_DOWN
        pose = status.get("pose")
        if isinstance(pose, dict) and pose.get("quality") == "lost":
            return POSE_LOST
        return None

    def coverage(
        self, T_torso_box: np.ndarray, shape: tuple[int, int, int], cell: float
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Which cells of a box (torso frame) the cameras have seen, and
        ``T_scene_torso``, for the arm-camera scan
        (:mod:`almond_axol.scene.coverage`). None while the scene isn't
        running or keeps no coverage record. Blocks for a worker round trip.
        """
        worker = self._worker
        ask = getattr(worker, "coverage", None)
        if ask is None:
            return None
        T_torso_scene = np.asarray(self._torso(self._frame()), np.float64)
        T_scene_torso = np.linalg.inv(T_torso_scene)
        with self._worker_lock:
            states = ask(
                T_scene_torso @ np.asarray(T_torso_box, np.float64), shape, cell
            )
        if states is None:
            return None
        return np.asarray(states), T_scene_torso

    def wrist_cameras(self) -> list[dict[str, Any]]:
        """The wrist depth cameras streaming now: ``[{"slot", "fov"}]``
        (``fov``: horizontal and vertical, degrees), for the arm-camera scan."""
        if self._worker is None:
            return []
        status = self._worker_status
        fov = {
            p.get("slot"): p.get("fov")
            for p in status.get("cameraPoses") or []
            if isinstance(p, dict)
        }
        out = []
        for cam in status.get("cameras") or []:
            if not isinstance(cam, dict):
                continue
            slot = cam.get("slot")
            if slot not in ("left_arm", "right_arm") or not cam.get("depth"):
                continue
            if cam.get("state") != "live":
                continue
            f = fov.get(slot)
            ok = isinstance(f, (list, tuple)) and len(f) == 2
            out.append({"slot": slot, "fov": list(f) if ok else None})
        return out

    def reset(self) -> None:
        """Clear the scene for every viewer."""
        self._reset_request = True
        self._wake.set()

    def set_paused(self, paused: bool) -> None:
        """Pause or resume fusion."""
        self._pause_request = bool(paused)
        self._wake.set()

    # -- status --------------------------------------------------------------

    def _frame(self) -> str:
        frame = self._worker_status.get("frame")
        if frame in ("map", "base"):
            return frame
        sample = scene_feed.latest_base()
        return "map" if sample is not None and sample.source == "lidar" else "base"

    def status(self) -> dict[str, Any]:
        ws = self._worker_status
        running = self._worker is not None
        if self._error is not None:
            state, message = "error", self._error
        elif not running:
            state, message = "off", OFF_MESSAGE
        elif self._paused:
            state, message = "paused", PAUSED_MESSAGE
        else:
            state = ws.get("state", "starting")
            if state not in ("starting", "live", "paused", "error"):
                state = "starting"
            message = ws.get("message")
        with self._lock:
            voxels = sum(c.n0 for c in self._chunks.values())
            held = sum(
                len(c.lod0 or b"")
                + len(c.lod1 or b"")
                + sum(len(f.msg) for f in c.fine.values())
                for c in self._chunks.values()
            )
        fine_voxel = ws.get("fineVoxel") if running else None
        pose = ws.get("pose")
        if not isinstance(pose, dict):
            sample = scene_feed.latest_base()
            pose = {"source": sample.source if sample else "", "quality": "ok"}
        views = ws.get("views")
        floor = ws.get("floor")
        cameras = ws.get("cameras")
        if not isinstance(cameras, list):
            cameras = [
                {
                    "slot": s.slot,
                    "name": s.model_name,
                    "depth": True,
                    "state": "unavailable" if not running else "live",
                    "message": None,
                    "fps": 0.0,
                    "skipped": {"moving": 0, "stale": 0},
                }
                for s in self._sources
            ]
        cameras = with_camera_health(cameras, scene_feed.camera_health())
        if state in ("live", "starting"):
            down = [c for c in cameras if c.get("state") in CAMERA_DOWN_STATES]
            if down and not any(c.get("state") == "live" for c in cameras):
                # Every camera that could give depth stopped: say why.
                message = down[0].get("message") or message
        return {
            "type": "status",
            "state": state,
            "message": message,
            "frame": self._frame(),
            "epoch": self._epoch,
            "mapEpoch": self._map_epoch,
            "voxel": _number(ws.get("voxel"), scn.VOXEL),
            "chunk": scn.CHUNK,
            # The fine level's cell size when viewers can ask for it.
            "fineVoxel": _number(fine_voxel, 0.0) or None,
            "voxels": int(_number(ws.get("voxels"), voxels)),
            "memoryMB": round(_number(ws.get("memoryMB"), held / 1e6), 1),
            "pose": pose,
            "cameras": cameras,
            # The scene's clock, which chunk ``seen`` values count in.
            "sessionS": _number(ws.get("sessionS"), 0.0) if running else None,
            # The captured views the worker keeps ({count, bytes, ...}).
            "views": views if running and isinstance(views, dict) else None,
            # The floor fit: how far the torso sits off the lift's reading
            # ({offsetM, tiltDeg, fix}; None before the floor is seen).
            "floor": floor if running and isinstance(floor, dict) else None,
        }

    def shutdown(self) -> None:
        self._closed = True
        self._wake.set()
        thread = self._thread
        if thread is not None:
            thread.join(3.0)

    # -- internals -----------------------------------------------------------

    def _enqueue(self, sub: SceneSubscriber, message: Any) -> None:
        """Add to ``sub``'s control queue (lock held). A newer status or
        camera message replaces a waiting one."""
        kind = message.get("type") if isinstance(message, dict) else None
        if kind in ("status", "cameras"):
            for i, old in enumerate(sub.control):
                if isinstance(old, dict) and old.get("type") == kind:
                    sub.control[i] = message
                    return
        if len(sub.control) >= CONTROL_LIMIT and kind in ("status", "cameras"):
            return
        sub.control.append(message)

    def _notify(self, subs: list[SceneSubscriber]) -> None:
        for sub in subs:
            try:
                sub.loop.call_soon_threadsafe(sub.wake.set)
            except RuntimeError:
                pass  # the viewer's loop has closed

    def _broadcast(self, message: Any) -> None:
        with self._lock:
            subs = list(self._subs)
            for sub in subs:
                self._enqueue(sub, message)
        self._notify(subs)

    def _plan(self, sub: SceneSubscriber) -> None:
        """Pick the chunks ``sub`` should hold, best first (lock held)."""
        chunks = self._chunks
        now = time.monotonic()
        if chunks:
            keys = list(chunks)
            centres = (np.asarray(keys, np.float64) + 0.5) * (scn.CHUNK * scn.VOXEL)
            dist = np.linalg.norm(centres - sub.focus, axis=1)
            band = np.floor(dist / _BAND_M)
            recent = np.array(
                [now - chunks[k].updated < RECENT_S for k in keys], dtype=bool
            )
            ranked = [keys[i] for i in np.lexsort((dist, ~recent, band))]
        else:
            ranked = []
        order: list[tuple[int, int, int]] = []
        total = 0
        for key in ranked:
            entry = chunks[key]
            if sub.lod == 1 and entry.lod1 is None and entry.lod0 is not None:
                self._fill_lod1(entry)
            n = self._fine_count(entry, sub.lod) if sub.fine else entry.count(sub.lod)
            if order and total + n > sub.budget:
                break
            order.append(key)
            total += n
        sub.order = order
        sub.want = set(order)
        sub.deletes = deque(k for k in sub.sent if k not in sub.want)
        sub.cursor = 0
        sub.replan = False

    def _fill_lod1(self, entry: _Chunk) -> None:
        if entry.lod0 is None:
            return
        try:
            entry.lod1, entry.n1 = downsample(entry.lod0)
        except ValueError:
            _logger.exception("scene: downsampling a chunk failed")
            entry.lod1, entry.n1 = entry.lod0, entry.n0

    def _apply(self, messages: list[bytes]) -> bool:
        """Merge worker messages into the chunk cache. True if anything changed.

        The work on each message (checking it, restamping it, making the LOD 1
        copy when the worker doesn't send one) runs before the hub's lock is
        taken: every viewer's socket loop takes that lock for its next
        message, and the headset's loop is also the one its poses arrive on.
        """
        if not messages:
            return False
        with self._lock:
            need_lod1 = any(s.lod == 1 for s in self._subs)
        # Only the pump thread changes the epoch; restamped again below if not.
        epoch = self._epoch
        lod1_sent = self._worker_sends_lod1()
        ready: list[tuple[int, Any, int, int, int, bytes, Any]] = []
        for msg in messages:
            head = _header(msg)
            if head is None:
                _logger.warning("scene: dropping a malformed chunk from the worker")
                continue
            flags, key, lod, n, sub = head
            if lod not in (0, 1, scn.FINE_LOD):
                _logger.warning("scene: the worker sent an LOD-%d chunk", lod)
                continue
            drop = bool(flags & scn.FLAG_DELETE_CHUNK) or n == 0
            if lod == 1:
                # The worker's LOD 1 copy of a chunk; its LOD 0 message
                # decides whether the chunk exists.
                if not drop:
                    ready.append((flags, key, lod, n, sub, _stored(msg, epoch), None))
                continue
            if lod == scn.FINE_LOD or drop:
                ready.append((flags, key, lod, n, sub, msg, None))
                continue
            stored = _stored(msg, epoch)
            lod1 = None
            if need_lod1 and not lod1_sent:
                try:
                    lod1 = downsample(stored)
                except ValueError:
                    _logger.exception("scene: downsampling a chunk failed")
                    lod1 = (stored, n)
            ready.append((flags, key, lod, n, sub, stored, lod1))
        changed = False
        now = time.monotonic()
        with self._lock:
            for flags, key, lod, n, sub, msg, lod1 in ready:
                if self._epoch != epoch and lod != scn.FINE_LOD and n:
                    msg = restamp(msg, self._epoch)
                    if lod1 is not None:
                        lod1 = (restamp(lod1[0], self._epoch), lod1[1])
                if lod == 1:
                    changed |= self._set_lod1(key, msg, n, now)
                    continue
                if flags & scn.FLAG_REPLACE_ALL:
                    self._chunks.clear()
                    changed = True
                entry = self._chunks.get(key)
                drop = bool(flags & scn.FLAG_DELETE_CHUNK) or n == 0
                if lod == scn.FINE_LOD:
                    changed |= self._apply_fine(key, entry, sub, msg, n, drop, now)
                    continue
                if drop:
                    if entry is not None and entry.lod0 is not None:
                        changed = True
                        if entry.fine:
                            self._set_coarse(entry, None, 0, now)
                        else:
                            del self._chunks[key]
                    continue
                if entry is None:
                    entry = self._chunks[key] = _Chunk(0, now, None, 0)
                self._set_coarse(entry, msg, n, now, keep_lod1=lod1_sent)
                if lod1 is not None:
                    entry.lod1, entry.n1 = lod1
                changed = True
            if changed:
                for s in self._subs:
                    s.replan = True
        return changed

    def _worker_sends_lod1(self) -> bool:
        """Whether the worker sends each chunk at LOD 1 too (else the hub
        makes the LOD 1 copies)."""
        return 1 in tuple(getattr(self._worker, "lods", (0,)) or (0,))

    def _set_coarse(
        self,
        entry: _Chunk,
        msg: bytes | None,
        n: int,
        now: float,
        *,
        keep_lod1: bool = False,
    ) -> None:
        """New coarse cells (lock held). ``keep_lod1``: the worker sends the
        LOD 1 copy itself, when it changed, so the one held stays until then."""
        self._rev += 1
        entry.rev = entry.crev = entry.vrev = self._rev
        entry.updated = now
        entry.lod0, entry.n0 = msg, n
        if msg is None or not keep_lod1:
            entry.lod1, entry.n1 = None, 0
        entry.out.clear()
        entry.octs.clear()

    def _set_lod1(
        self, key: tuple[int, int, int], msg: bytes, n: int, now: float
    ) -> bool:
        """The worker's LOD 1 copy of a chunk (lock held). True if kept."""
        entry = self._chunks.get(key)
        if entry is None or entry.lod0 is None:
            return False
        self._rev += 1
        entry.rev = entry.crev = entry.vrev = self._rev
        entry.updated = now
        entry.lod1, entry.n1 = msg, n
        entry.out.clear()
        entry.octs.pop(1, None)
        return True

    def _apply_fine(
        self,
        key: tuple[int, int, int],
        entry: _Chunk | None,
        sub: int,
        msg: bytes,
        n: int,
        drop: bool,
        now: float,
    ) -> bool:
        """Merge one LOD -1 message (lock held). True if anything changed."""
        if drop:
            if entry is None or entry.fine.pop(sub, None) is None:
                return False
            if entry.lod0 is None and not entry.fine:
                del self._chunks[key]
                return True
            self._rev += 1
            entry.rev = entry.vrev = self._rev
            entry.updated = now
            entry.out.clear()
            return True
        if entry is None:
            entry = self._chunks[key] = _Chunk(0, now, None, 0)
        self._rev += 1
        new = sub not in entry.fine
        entry.fine[sub] = _Fine(self._rev, restamp(msg, self._epoch, self._rev), n)
        entry.rev = self._rev
        entry.updated = now
        if new:
            entry.vrev = self._rev
            entry.out.clear()
        return True

    def _new_epoch(self) -> None:
        """Wipe the cache and tell every viewer to drop what it holds."""
        with self._lock:
            self._epoch += 1
            self._chunks.clear()
            # The waiting frame was posed in the old scene frame.
            self._live_frames.clear()
            self._clouds.clear()
            self._views.clear()
            clear = scn.encode_clear(self._epoch)
            for sub in self._subs:
                sub.sent.clear()
                sub.pending.clear()
                # The clear drops the viewer's views too.
                sub.views_held.clear()
                sub.control.append(clear)
                self._plan(sub)
            subs = list(self._subs)
        self._notify(subs)

    def _call(self, name: str, *args: Any) -> Any:
        worker = self._worker
        if worker is None:
            return None
        with self._worker_lock:
            return getattr(worker, name)(*args)

    def _start_worker(self, sources: list[DepthSourceSpec]) -> None:
        try:
            worker = self._worker_factory()
        except ImportError:
            self._error = NO_ENGINE_MESSAGE
            return
        except Exception as exc:  # noqa: BLE001 - surfaced to the viewer
            _logger.exception("scene worker failed to build")
            self._error = f"The scene didn't start ({exc}). {RETRY_HINT}"
            return
        try:
            with self._worker_lock:
                worker.start(list(sources))
                snapshot = worker.snapshot()
                if self._paused:
                    worker.set_paused(True)
        except Exception as exc:  # noqa: BLE001
            _logger.exception("scene worker failed to start")
            self._error = f"The scene didn't start ({exc}). {RETRY_HINT}"
            try:
                worker.stop()
            except Exception:  # noqa: BLE001
                pass
            return
        self._error = None
        self._worker = worker
        self._outputs = None
        self._sources = list(sources)
        # Hand the new worker the history still in the feed (a fixed mount
        # publishes its base pose once).
        self._cursor = 0
        self._worker_polled = 0.0
        self._new_epoch()
        self._apply(list(snapshot))

    def _take_worker_status(self, status: Any) -> None:
        """Keep the worker's status, and its correction of the torso's pose
        for ``T_torso_scene`` (:meth:`_TorsoPose.take_status`)."""
        self._worker_status = status if isinstance(status, dict) else {}
        take = getattr(self._torso, "take_status", None)
        if take is not None:
            take(self._worker_status)

    def _stop_worker(self) -> None:
        worker, self._worker = self._worker, None
        self._take_worker_status({})
        if worker is not None:
            try:
                with self._worker_lock:
                    worker.stop()
            except Exception:  # noqa: BLE001
                _logger.exception("stopping the scene worker failed")
        with self._lock:
            self._chunks.clear()
            self._live_setups.clear()
            self._live_frames.clear()
            self._clouds.clear()
            self._views.clear()

    def _check_lidar(self) -> None:
        lidar = self._lidar
        if lidar is None:
            return
        try:
            present = bool(self._lidar_present())
        except Exception:  # noqa: BLE001
            present = False
        if present and self._lidar_sub is None:
            self._lidar_sub = lidar.subscribe_internal(map=True)
        elif not present and self._lidar_sub is not None:
            lidar.unsubscribe(self._lidar_sub)
            self._lidar_sub = None

    def _release_lidar(self) -> None:
        sub, self._lidar_sub = self._lidar_sub, None
        if sub is not None and self._lidar is not None:
            self._lidar.unsubscribe(sub)

    def _step(self) -> None:
        """One pump step: sources, requests, samples, updates, plans."""
        if self._reset_request and self._worker is None:
            # A reset also retries a worker that failed.
            self._error = None
        sources = scene_feed.current_sources()
        if self._worker is None:
            if sources and self._error is None:
                self._start_worker(sources)
            elif not sources:
                self._error = None
        elif not sources:
            # The operation stopped streaming (Teleop stopped): the scene
            # belongs to that session, so drop it with the worker.
            self._stop_worker()
            self._sources = []
            self._new_epoch()
            self._broadcast(self.status())
            return
        elif sources != self._sources:
            self._sources = list(sources)
            try:
                self._call("start", list(sources))
            except Exception:  # noqa: BLE001
                _logger.exception("scene worker: switching cameras failed")

        map_epoch = self._lidar.map_epoch if self._lidar is not None else None
        if map_epoch != self._map_epoch:
            had = self._map_epoch
            self._map_epoch = map_epoch
            # A new map (or the first one) puts poses in a new frame. A map
            # going away leaves the scene where it was.
            if map_epoch is not None:
                self._reset_worker()
                self._broadcast(self.status())
            elif had is not None:
                self._broadcast(self.status())

        if self._reset_request:
            self._reset_request = False
            self._reset_worker()
            self._broadcast(self.status())

        pause, self._pause_request = self._pause_request, None
        if pause is not None and pause != self._paused:
            self._paused = pause
            try:
                self._call("set_paused", pause)
            except Exception:  # noqa: BLE001
                _logger.exception("scene worker: pausing failed")
            self._broadcast(self.status())

        if self._worker is not None:
            batch, self._cursor = scene_feed.read_batch(self._cursor)
            try:
                if batch:
                    self._call("feed", batch)
                updates = self._call("take_updates") or []
            except Exception as exc:  # noqa: BLE001
                _logger.exception("scene worker failed")
                self._error = f"The scene stopped ({exc}). {RETRY_HINT}"
                self._stop_worker()
                self._new_epoch()
                self._broadcast(self.status())
                return
            self._apply(list(updates))
            self._tell_outputs()
            self._pump_live()
            self._pump_clouds()
            self._pump_views()
            now = time.monotonic()
            if now - self._worker_polled >= WORKER_STATUS_PERIOD_S:
                self._worker_polled = now
                try:
                    self._take_worker_status(self._call("status"))
                except Exception:  # noqa: BLE001
                    _logger.exception("scene worker: status failed")

        with self._lock:
            replan = [s for s in self._subs if s.replan]
            for sub in replan:
                self._plan(sub)
        if replan:
            self._notify(replan)

    def _wait(self) -> None:
        """Wait out a tick, handing on live view frames as they arrive."""
        deadline = time.monotonic() + self._tick
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                break
            live = self._worker is not None and self._watching_live()
            if self._wake.wait(min(LIVE_POLL_S, left) if live else left):
                break
            if live:
                self._pump_live()
                self._pump_clouds()
        self._wake.clear()

    def _watching_live(self) -> bool:
        with self._lock:
            return any(s.live or s.clouds for s in self._subs)

    def _tell_outputs(self) -> None:
        """Tell the worker whether anyone watches the live view or the
        clouds, when that changed."""
        set_outputs = getattr(self._worker, "set_outputs", None)
        if set_outputs is None:
            return
        with self._lock:
            want = (
                any(s.live for s in self._subs),
                any(s.clouds for s in self._subs),
            )
        if want == self._outputs:
            return
        try:
            with self._worker_lock:
                set_outputs(*want)
            self._outputs = want
        except Exception:  # noqa: BLE001 - the outputs are optional
            _logger.exception("scene worker: set_outputs failed")

    def _pump_clouds(self) -> None:
        """Take the worker's point clouds and wake the viewers of them."""
        take_clouds = getattr(self._worker, "take_clouds", None)
        if take_clouds is None:
            return
        try:
            with self._worker_lock:
                msgs = take_clouds() or []
        except Exception:  # noqa: BLE001 - the clouds are optional
            _logger.exception("scene worker: point clouds failed")
            return
        if msgs and self._apply_clouds(list(msgs)):
            with self._lock:
                watching = [s for s in self._subs if s.clouds]
            self._notify(watching)

    def _pump_live(self) -> None:
        """Take the worker's live view messages and wake the viewers of it."""
        take_live = getattr(self._worker, "take_live", None)
        if take_live is None:
            return
        try:
            with self._worker_lock:
                live = take_live() or []
        except Exception:  # noqa: BLE001 - the live view is optional
            _logger.exception("scene worker: live view failed")
            return
        if live and self._apply_live(list(live)):
            with self._lock:
                watching = [s for s in self._subs if s.live]
            self._notify(watching)

    def _pump_views(self) -> None:
        """Take the worker's captured view messages and wake their viewers."""
        take_views = getattr(self._worker, "take_views", None)
        if take_views is None:
            return
        try:
            with self._worker_lock:
                msgs = take_views() or []
        except Exception:  # noqa: BLE001 - views are optional
            _logger.exception("scene worker: captured views failed")
            return
        if msgs and self._apply_views(list(msgs)):
            with self._lock:
                watching = [s for s in self._subs if s.views]
            self._notify(watching)

    def _reset_worker(self) -> None:
        try:
            self._call("reset")
        except Exception:  # noqa: BLE001
            _logger.exception("scene worker: reset failed")
        self._new_epoch()

    def _pump(self) -> None:
        idle_since: float | None = None
        last_status = last_cameras = last_lidar = 0.0
        try:
            while not self._closed:
                now = time.monotonic()
                if self.viewers():
                    idle_since = None
                elif idle_since is None:
                    idle_since = now
                elif now - idle_since >= self._linger:
                    break
                if now - last_lidar >= LIDAR_CHECK_S:
                    last_lidar = now
                    self._check_lidar()
                self._step()
                if now - last_status >= STATUS_PERIOD_S:
                    last_status = now
                    self._broadcast(self.status())
                poses = self._worker_status.get("cameraPoses")
                if isinstance(poses, list) and now - last_cameras >= CAMERAS_PERIOD_S:
                    last_cameras = now
                    self._broadcast({"type": "cameras", "items": poses})
                self._wait()
        finally:
            self._stop_worker()
            self._release_lidar()
            self._error = None
            self._map_epoch = None
            with self._lock:
                self._epoch += 1
                self._thread = None
                if self._subs and not self._closed:
                    # A viewer arrived while this pump was stopping.
                    self._thread = threading.Thread(
                        target=self._pump, name="scene-hub", daemon=True
                    )
                    self._thread.start()
