"""Live lidar scans for the control panel.

:class:`LidarHub` reads the lidar while at least one browser watches it
(``/api/lidar/ws``), turns each frame into the robot's base frame (floor at
z = 0, +x forward), thins it and fans it out as a compact binary message.
It stops reading a few seconds after the last viewer leaves, unless another
program on this computer is reading the lidar through it (see
:mod:`almond_axol.lidar.stream`, which also lets this hub read a copy while
``nav.*`` or ``lidar.view`` has the lidar).

Two more things feed on it in this process:

- The 3D scene (:mod:`.scene_link`) holds an internal map subscriber
  (:meth:`LidarHub.subscribe_internal`) so the map keeps running while only
  the scene watches. Each good map pose is published to
  :mod:`almond_axol.scene.feed` as the base pose (``source="lidar"``, the map
  epoch), at the scan's time on the feed's clock.
- A simulated Teleop on a robot with a lidar registers a simulated lidar
  (:func:`set_sim_lidar`). While one is registered the hub reads
  :class:`SimLidarStream` (scans of a simulated room, cast from the sim
  base's pose) instead of the real lidar, and :func:`lidar_configured` says
  yes.

Messages on the socket:

- binary, one per lidar frame (~10 per second)::

    b"LDR1" | seq u32 | n u32 | xyz int16[n*3] (mm) | reflectivity u8[n]

  little-endian, points in the base frame.

- JSON, about once a second::

    {"type": "status", "state": "starting" | "streaming" | "error",
     "error": str | None, "shared": bool, "pointsPerSecond": float,
     "mount": {"x": .., "y": .., "z": .., "roll": .., "pitch": .., "yaw": ..},
     "map": None | {"source": str | None, "updating": bool, "epoch": int,
                    "error": str | None, "state": str, "points": int,
                    "distance": float, "full": bool, "canSave": bool,
                    "save": None | {...},
                    "found": None | {"name": str, "match": float}}}

A viewer that connects with ``?map=1`` also gets the live map
(:mod:`.lidar_map`), run while at least one such viewer is connected:

- binary map chunks, ``b"LDM1" | epoch u32 | flags u32 | n u32 |
  xyz int16[n*3] (cm)``. A chunk with the replace flag is the whole map;
  the others add voxels to it.
- ``{"type": "pose", "epoch", "m": [12 floats, T_map_base rows], "state",
  "match", "seq"}`` once per processed frame. ``seq`` is the scan's own, so
  a viewer can draw each scan where the robot was when it was taken.
- ``{"type": "trail", "epoch", "points": [[x, y, z], ...]}`` with each full
  map: where the robot has been.
- ``{"type": "obstacles", "epoch", "size", "cells": [x0, y0, x1, y1, ...]}``
  on a saved map, with each full map and whenever they change: obstacles
  that aren't on the map, which navigation remembers and plans around
  (:mod:`almond_axol.nav.obstacles`). Cell centres in centimetres, ``size``
  in metres.

and may send ``{"type": "map-source", "source": None | "<saved map>"}`` (a
live map, or localize on a saved one), ``{"type": "update-map", "update":
true | false, "tour": bool}`` (on a saved map: find the robot on it, then
add what it sees, see :mod:`.lidar_map`; with ``tour``, the robot also
drives a tour of the map once found, see :class:`~.nav_api.NavApi`),
``{"type": "reset-map"}`` and ``{"type": "save-map", "name": "office",
"overwrite": false}`` (save the live map, or the updated saved map, for
``axol nav.run``). Saving an update switches back to driving on the saved
map. The map is shared, so these change it for every viewer.

A live map that nobody chose (the map starts live) looks for the saved map
the robot is on: after its first second of scans, a thread searches each
saved map (:func:`~almond_axol.nav.localization.find_map`), and on a good
match (:data:`~almond_axol.nav.localization.MATCH_RATIO`) the hub switches to localizing on that map, starting from where the
match put the robot. The map status's ``"found"`` then names it. One second
of scans can fall short of a match the next second would make (someone
standing by the robot is enough), so a search that finds nothing is tried
again on fresh scans, with a growing wait between searches (at most
:data:`MATCH_WAIT_MAX_S`). After :data:`MATCH_TRIES` searches they go on only
while the robot has stayed where the live map started
(:data:`MATCH_STAY_M`), so a map being made in a new place is not swapped for
a saved one minutes in. Choosing a map (``map-source``,
live included) or resetting the map turns this off until the map stops.
:meth:`LidarHub.delete_map` deletes a saved map that isn't in use.

On a saved map, a running Jog session can drive the robot to goals
(:attr:`LiveMap.nav <.lidar_map.LiveMap.nav>`, steering through
:meth:`JogSession.set_autopilot <almond_axol.jog.session.JogSession.set_autopilot>`).
Every ``nav-*`` message (go to waypoints or points, preview a path, edit
waypoints, set the robot's position, stop, retry) goes to
:class:`~.nav_api.NavApi`, which documents them. The map status then carries
its ``"nav"`` part, sent again whenever the drive's state, message, path,
stop or remembered obstacles change.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import shutil
import struct
import threading
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from ..lidar.config import LidarConfig, LidarMount, config_path
from ..lidar.self_filter import SelfFilter
from ..lidar.stream import LidarFrame, LidarStream, StreamStats
from ..scene import feed as scene_feed
from .lidar_map import LiveMap, encode_map_chunk
from .nav_api import NavApi, _MapAutopilot  # noqa: F401 - imported from here too

_logger = logging.getLogger(__name__)

MAGIC = b"LDR1"
_HEADER = struct.Struct("<4sII")
DEFAULT_POINTS = 12_000
MAX_POINTS = 30_000
MIN_POINTS = 1_000
# Coordinates must fit int16 millimetres.
_LIMIT_M = 32.0
# Seconds to keep reading after the last viewer leaves, so a page reload
# doesn't restart the stream.
LINGER_S = 3.0
RETRY_S = 3.0
STATUS_PERIOD_S = 1.0
# Messages a slow viewer may have waiting before new scans are skipped.
QUEUE_LIMIT = 4
# The wait (s) after the first search for the saved map the robot is on finds
# none. It doubles each time, up to the longest.
MATCH_RETRY_S = 5.0
MATCH_WAIT_MAX_S = 40.0
# Searches a live map gets however far it is driven; after them, searches go on
# only while less than this (m) has been driven.
MATCH_TRIES = 5
MATCH_STAY_M = 3.0


def thin_frame(
    xyz_base: np.ndarray, reflectivity: np.ndarray, max_points: int
) -> tuple[np.ndarray, np.ndarray]:
    """The points a message carries: in int16 range, evenly thinned to ``max_points``."""
    keep = np.all(np.abs(xyz_base) < _LIMIT_M, axis=1)
    xyz = xyz_base[keep]
    refl = reflectivity[keep]
    n = len(xyz)
    if n > max_points:
        idx = (np.arange(max_points) * (n / max_points)).astype(np.int64)
        xyz, refl = xyz[idx], refl[idx]
    return xyz, refl


def _pack_points(xyz: np.ndarray, refl: np.ndarray) -> bytes:
    mm = np.round(xyz * 1000.0).astype("<i2")
    return mm.tobytes() + refl.astype(np.uint8).tobytes()


def encode_frame(
    seq: int, xyz_base: np.ndarray, reflectivity: np.ndarray, max_points: int
) -> bytes:
    """Pack one base-frame frame into the binary message, thinned to ``max_points``."""
    xyz, refl = thin_frame(xyz_base, reflectivity, max_points)
    return _HEADER.pack(MAGIC, seq & 0xFFFFFFFF, len(xyz)) + _pack_points(xyz, refl)


def decode_frame(buf: bytes) -> tuple[int, np.ndarray, np.ndarray]:
    """Inverse of :func:`encode_frame` (for tests and tools)."""
    magic, seq, n = _HEADER.unpack_from(buf)
    if magic != MAGIC:
        raise ValueError("not a lidar frame")
    off = _HEADER.size
    xyz = np.frombuffer(buf, "<i2", n * 3, off).reshape(n, 3).astype(np.float32) / 1000
    refl = np.frombuffer(buf, np.uint8, n, off + n * 6)
    return seq, xyz, refl


def lidar_configured(path: Any = None) -> bool:
    """Whether ``axol lidar.setup`` has run on this computer.

    Also true while a simulated lidar is registered (:func:`set_sim_lidar`),
    unless ``path`` names a config file to check.
    """
    if path is None and sim_lidar() is not None:
        return True
    p = path or config_path()
    if not p.exists():
        return False
    try:
        cfg = LidarConfig.load(p)
    except (OSError, ValueError):
        return False
    return bool(cfg.lidar_ip and cfg.host_ip)


# -- simulated lidar ----------------------------------------------------------

# Where the simulated lidar sits on the base: on a mast at the front, as
# ``axol nav.* --sim`` has it.
SIM_MOUNT = LidarMount(x=0.2, z=0.9)
# Where the sim base's start pose (0, 0, 0) is in the simulated room: clear
# floor in the first room of :func:`almond_axol.nav.sim.office_world`.
SIM_ORIGIN = (1.5, 3.5, 0.0)
SIM_PERIOD_S = 0.1
SIM_POINTS = 6000


@dataclasses.dataclass(eq=False)
class SimLidarSource:
    """A registered simulated lidar (see :func:`set_sim_lidar`)."""

    owner: object
    pose: Callable[[], Any]
    """The sim base's pose from its start: ``(x, y, yaw)``, a ``Pose2D`` or a
    4x4 ``T_start_base``."""
    world: Any
    """The :class:`almond_axol.nav.sim.World` to scan, or None for the default."""
    origin: tuple[float, float, float]
    mount: LidarMount

    def local_pose(self) -> np.ndarray:
        """``T_start_base``: the base's 4x4 pose from its start."""
        from ..nav.geometry import planar_matrix

        raw = self.pose()
        if raw is None:
            return np.eye(4)
        if hasattr(raw, "yaw"):
            return planar_matrix(float(raw.x), float(raw.y), float(raw.yaw))
        arr = np.asarray(raw, float)
        return arr if arr.shape == (4, 4) else planar_matrix(*arr.reshape(3))

    def world_pose(self) -> Any:
        """The base's ``Pose2D`` in the simulated room."""
        from ..nav.geometry import planar_matrix, pose2d

        return pose2d(planar_matrix(*self.origin) @ self.local_pose())


_sim_lock = threading.Lock()
_sim_source: SimLidarSource | None = None


def set_sim_lidar(
    owner: object,
    pose: Callable[[], Any],
    *,
    world: Any = None,
    origin: tuple[float, float, float] = SIM_ORIGIN,
    mount: LidarMount | None = None,
) -> None:
    """Read a simulated lidar posed by ``pose()`` instead of the real one.

    For a simulated Teleop on a robot with a lidar (Jelly v2 design);
    the caller decides that. ``pose`` is called on the lidar thread about ten
    times a second. A later call from any owner replaces the source.
    """
    global _sim_source
    source = SimLidarSource(
        owner, pose, world, tuple(origin), mount or dataclasses.replace(SIM_MOUNT)
    )
    with _sim_lock:
        _sim_source = source


def clear_sim_lidar(owner: object) -> None:
    """``owner``'s simulation ended. A newer owner's source is left alone."""
    global _sim_source
    with _sim_lock:
        if _sim_source is not None and _sim_source.owner is owner:
            _sim_source = None


def sim_lidar() -> SimLidarSource | None:
    """The registered simulated lidar, or None."""
    return _sim_source


class SimLidarStream:
    """A simulated Mid-360 that quacks like :class:`LidarStream` for the hub.

    Casts a scan of the simulated room from the source's pose every
    ``period`` seconds on its own thread and hands it to ``on_frame``.
    """

    def __init__(
        self,
        config: LidarConfig,
        *,
        on_frame: Callable[[LidarFrame], None],
        source: SimLidarSource,
        period: float = SIM_PERIOD_S,
        points_per_frame: int = SIM_POINTS,
        **_: Any,
    ) -> None:
        from ..nav.sim import SimLidar, office_world

        self.config = config
        self.shared = False
        self.error: str | None = None
        self._on_frame = on_frame
        self._source = source
        self._period = period
        world = source.world if source.world is not None else office_world()
        self._lidar = SimLidar(
            world, source.mount.matrix(), points_per_frame=points_per_frame
        )
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._last: float | None = None
        self._points = 0

    def start(self) -> SimLidarStream:
        self._thread = threading.Thread(target=self._run, name="sim-lidar", daemon=True)
        self._thread.start()
        return self

    def _run(self) -> None:
        next_t = time.monotonic()
        while not self._stop.is_set():
            try:
                frame = self._lidar.scan(self._source.world_pose(), time.monotonic())
            except Exception as exc:  # noqa: BLE001 - surfaced through the hub
                _logger.exception("simulated lidar failed")
                self.error = str(exc) or type(exc).__name__
                return
            self._last = time.monotonic()
            self._points = len(frame)
            self._on_frame(frame)
            next_t += self._period
            self._stop.wait(max(0.0, next_t - time.monotonic()))

    def stop(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(1.0)

    def tap_readers(self) -> int:
        return 0

    def imu_between(self, t0: float, t1: float) -> list:
        return []

    def stats(self) -> StreamStats:
        age = None if self._last is None else time.monotonic() - self._last
        rate = 1.0 / self._period
        return StreamStats(0.0, self._points * rate, 0.0, rate, 0, 0, age)


@dataclasses.dataclass(eq=False)
class LidarSubscriber:
    # None for an internal subscriber (see LidarHub.subscribe_internal),
    # which keeps the map running but gets no messages.
    loop: asyncio.AbstractEventLoop | None
    queue: asyncio.Queue[Any] | None
    max_points: int
    map: bool = False
    # Needs the whole map before the next update.
    fresh: bool = True

    @property
    def internal(self) -> bool:
        return self.loop is None


def _offer(queue: asyncio.Queue[Any], message: Any, droppable: bool = True) -> None:
    """Queue a message. A slow viewer skips scans and poses, never map updates."""
    if droppable and queue.qsize() >= QUEUE_LIMIT:
        return
    queue.put_nowait(message)


# How often the saved mount is compared with the one in use (s).
_MOUNT_CHECK_S = 2.0


def _jog_session() -> Any:
    from ..jog.session import active_session

    return active_session()


def _map_error(exc: BaseException, source: str | None) -> str:
    if isinstance(exc, FileNotFoundError) and source:
        return f"There is no saved map named {source}. Make one with `axol nav.map`."
    if isinstance(exc, ImportError):
        return "Mapping needs the small_gicp package. Reinstall Axol."
    return str(exc) or type(exc).__name__


class MapInUseError(RuntimeError):
    """The saved map can't be deleted: the robot is using it."""


class LidarHub:
    """Reads the lidar on demand and fans frames out to viewers."""

    def __init__(
        self,
        *,
        load_config: Callable[[], LidarConfig] = LidarConfig.load,
        stream_factory: Callable[..., LidarStream] = LidarStream,
        linger: float = LINGER_S,
        retry: float = RETRY_S,
        map_factory: Callable[..., LiveMap] = LiveMap,
        sim_stream_factory: Callable[..., Any] = SimLidarStream,
    ) -> None:
        self._load_config = load_config
        self._sim_stream_factory = sim_stream_factory
        # The simulated lidar the open stream reads, or None for the real one.
        self._stream_source: SimLidarSource | None = None
        # The scan seq of the last map pose published to the scene feed.
        self._fed_seq: int | None = None
        self._stream_factory = stream_factory
        self._map_factory = map_factory
        self._linger = linger
        self._retry = retry
        self._lock = threading.Lock()
        self._subs: list[LidarSubscriber] = []
        self._thread: threading.Thread | None = None
        self._wake = threading.Event()
        self._closed = False
        self._state = "starting"
        self._error: str | None = None
        self._stream: LidarStream | None = None
        self._mount = np.eye(4)
        self._self_filter = SelfFilter()
        self._mount_json: dict[str, float] = {}
        self._seq = 0
        # The live map (see .lidar_map), on its own thread.
        self._map: LiveMap | None = None
        self._map_source: str | None = None
        # Updating the saved map (see .lidar_map), rather than driving on it.
        self._map_update = False
        # Keep the last save's result through the next rebuild.
        self._keep_save = False
        self._map_epoch = 0
        self._map_error: str | None = None
        self._map_rebuild = True
        # The newest scan for the map, with the seq it was sent under.
        self._map_frame: tuple[int, LidarFrame] | None = None
        self._map_seq: int | None = None
        self._map_wake = threading.Event()
        self._map_thread: threading.Thread | None = None
        # A save the map thread should do, and how the last one went.
        self._map_save_request: tuple[str, bool] | None = None
        self._map_save: dict[str, Any] | None = None
        # Finding the saved map the robot is on (see the module docs): on
        # until someone chooses a map; the epoch being searched, how many
        # searches it has had and when the next may start; the thread and its
        # answer (epoch, match, odometry pose of the scans, every map's score).
        self._auto_match = True
        self._match_tried: int | None = None
        self._match_tries = 0
        self._match_after = 0.0
        # Maps tried since every one last was: a search has a time budget, so
        # the next one starts with those it didn't get to.
        self._match_seen: set[str] = set()
        self._match_thread: threading.Thread | None = None
        self._match_result: tuple[int, Any, np.ndarray, dict[str, float]] | None = None
        # Where the next saved map should look for the robot first, and the
        # map found automatically (shown in the status).
        self._map_guess: Any = None
        self._map_found: dict[str, Any] | None = None
        # Driving to goals on a saved map (see the module docs).
        self._nav = NavApi(lambda: _jog_session())
        self._obstacles_sent: int | None = None
        # The newest thinned scan (base frame) and when it came, for the agent.
        self._last_scan: tuple[float, np.ndarray] | None = None

    # -- viewers -----------------------------------------------------------

    def subscribe(
        self,
        max_points: int = DEFAULT_POINTS,
        *,
        map: bool = False,
    ) -> LidarSubscriber:
        sub = LidarSubscriber(
            asyncio.get_running_loop(),
            asyncio.Queue(),
            int(min(max(max_points, MIN_POINTS), MAX_POINTS)),
            map=map,
        )
        with self._lock:
            self._subs.append(sub)
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(
                    target=self._supervise, name="lidar-hub", daemon=True
                )
                self._thread.start()
        _offer(sub.queue, self.status(), droppable=False)
        self._wake.set()
        if map:
            self._map_wake.set()
        return sub

    def subscribe_internal(self, *, map: bool = True) -> LidarSubscriber:
        """Keep the lidar (and with ``map``, the live map) running for a user
        in this process that reads no messages, such as the 3D scene, which
        needs the map pose. Thread-safe; undo with :meth:`unsubscribe`."""
        sub = LidarSubscriber(None, None, MIN_POINTS, map=map, fresh=False)
        with self._lock:
            self._subs.append(sub)
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(
                    target=self._supervise, name="lidar-hub", daemon=True
                )
                self._thread.start()
        self._wake.set()
        if map:
            self._map_wake.set()
        return sub

    @property
    def map_epoch(self) -> int | None:
        """The live map's epoch while it runs, else None."""
        thread = self._map_thread
        if thread is None or not thread.is_alive():
            return None
        return self._map_epoch

    def unsubscribe(self, sub: LidarSubscriber) -> None:
        with self._lock:
            if sub in self._subs:
                self._subs.remove(sub)
        self._wake.set()

    def command(self, message: Any, sub: LidarSubscriber | None = None) -> None:
        """A viewer's request to change the shared map (see the module docs).

        ``sub`` is the viewer that sent it, for replies meant only for it.
        """
        if not isinstance(message, dict):
            return
        kind = message.get("type")
        if kind == "map-source":
            source = message.get("source")
            if source is not None and not isinstance(source, str):
                return
            if source == "":
                source = None
            if source is not None:
                from ..nav.mapping import map_path

                try:
                    map_path(source)
                except ValueError:
                    return
            # Someone chose a map: stop choosing one for them.
            self._auto_match = False
            if source == self._map_source:
                return
            self._map_source = source
            self._map_update = False
            self._map_guess = None
            self._map_found = None
            self._nav.cancel_tour()
        elif kind == "update-map":
            update = message.get("update") is True
            if update and self._map_source is None:
                return
            if update == self._map_update or self._map_save_request is not None:
                return
            self._map_update = update
            if update and message.get("tour") is True:
                # Checked on the map the robot is on now; it starts once the
                # update finds the robot (see .nav_api).
                self._nav.request_tour(self._map)
            else:
                self._nav.cancel_tour()
        elif kind == "save-map":
            self._request_save(message.get("name"), message.get("overwrite") is True)
            return
        elif isinstance(kind, str) and kind.startswith("nav-"):
            if self._nav_command(kind, message, sub):
                self._broadcast(self.status(), droppable=False)
            return
        elif kind != "reset-map":
            return
        else:
            # A new map from here: leave it live. Starting an update over
            # ends its tour.
            self._auto_match = False
            self._nav.cancel_tour()
        self._map_rebuild = True
        self._map_wake.set()

    # -- navigation --------------------------------------------------------

    def _nav_command(
        self, kind: str, message: dict[str, Any], sub: LidarSubscriber | None = None
    ) -> bool:
        """Run one nav request (see :mod:`.nav_api`). Returns whether the
        status should go out again."""
        reply = None
        if sub is not None:

            def reply(answer: dict[str, Any]) -> None:
                self._broadcast(answer, [sub], droppable=False)

        return self._nav.handle(self._map, message, reply)

    def nav_request(self, message: dict[str, Any]) -> str | None:
        """Run one nav request for a caller that isn't a viewer (the robot
        agent), as a viewer's ``nav-*`` message. Returns the problem, or None.
        Call it on the event loop, as viewers' requests are."""
        if self._nav.handle(self._map, message, None):
            self._broadcast(self.status(), droppable=False)
        return self._nav.error

    def nav_now(self) -> dict[str, Any] | None:
        """The drive's status (the map status's ``nav``), or None without a map."""
        return self._nav.status(self._map)

    def nav_pose(self) -> tuple[float, float, float] | None:
        """The robot's ``(x, y, yaw)`` on the saved map it drives on (m,
        rad), or None without one or while it isn't localized on it."""
        nav = getattr(self._map, "nav", None)
        if nav is None or not NavApi._on_map(nav):  # noqa: SLF001
            return None
        pose = nav.status().pose
        return float(pose.x), float(pose.y), float(pose.yaw)

    def map_snapshot(self, scan_age_s: float = 1.0) -> dict[str, Any] | None:
        """What the map shows now, for the agent's picture of it, or None
        while no map runs: ``points`` (map voxels), ``pose`` (``T_map_base``
        or None), ``state``, ``source`` (the saved map's name, None for a
        live map), ``scan`` (the newest scan in the base frame, or None),
        and on a saved map the ``nav`` status and the remembered
        ``obstacles`` (cell centres, m). Thread-safe."""
        live = self._map
        if live is None:
            return None
        points = np.zeros((0, 3), np.float32)
        for _ in range(5):
            try:
                points = live.all_points()
                break
            except (RuntimeError, ValueError):  # the map grew meanwhile
                continue
        pose = getattr(live, "pose", None)
        scan = None
        held = self._last_scan
        if held is not None and time.monotonic() - held[0] <= scan_age_s:
            scan = held[1]
        obstacles = None
        get = getattr(getattr(live, "nav", None), "obstacle_cells", None)
        if get is not None:
            try:
                obstacles = np.asarray(get(), float).reshape(-1, 2)
            except Exception:  # noqa: BLE001 - draw the map without them
                obstacles = None
        return {
            "points": points,
            "pose": None if pose is None else np.array(pose, np.float64),
            "state": getattr(live, "state", None),
            "source": self._map_source,
            "scan": scan,
            "nav": self.nav_now(),
            "obstacles": obstacles,
        }

    def _drop_autopilot(self, message: str) -> None:
        """Stop driving and let go of Jog's base (the map is going away)."""
        self._nav.drop(message)

    def _nav_status(self, live: LiveMap | None) -> dict[str, Any] | None:
        return self._nav.status(live)

    def _nav_changed(self, live: LiveMap) -> bool:
        """Whether the drive's state, message or path changed since last asked."""
        return self._nav.changed(live)

    def _request_save(self, name: Any, overwrite: bool) -> None:
        from ..nav.mapping import list_maps, map_path

        name = name.strip() if isinstance(name, str) else ""
        if not self._saveable() or self._map_save_request is not None:
            return
        try:
            map_path(name)
        except ValueError:
            self._finish_save(
                name,
                "error",
                "Name the map with letters, digits, '-', '_' or '.'.",
            )
            return
        if not overwrite and name in list_maps():
            self._finish_save(name, "exists", f"There is already a map named {name}.")
            return
        self._map_save_request = (name, overwrite)
        self._map_save = {"state": "saving", "name": name, "error": None}
        self._broadcast(self.status(), droppable=False)
        self._map_wake.set()

    def _saveable(self) -> bool:
        """A live map, or an update of a saved one."""
        return self._map_source is None or self._map_update

    def _finish_save(self, name: str, state: str, error: str | None = None) -> None:
        self._map_save = {"state": state, "name": name, "error": error}
        self._broadcast(self.status(), droppable=False)

    def _do_save(self, live: LiveMap | None) -> None:
        request, self._map_save_request = self._map_save_request, None
        if request is None:
            return
        name, _ = request
        if live is None or not self._saveable():
            self._finish_save(name, "error", "There is no live map to save.")
            return
        try:
            live.save(name)
        except Exception as exc:  # noqa: BLE001 - surfaced to the viewer
            _logger.exception("saving the live map failed")
            self._finish_save(name, "error", f"The map wasn't saved: {exc}")
            return
        _logger.info("saved the live map as %s", name)
        self._finish_save(name, "saved")
        if self._map_update:
            # Drive on the updated map.
            self._map_source = name
            self._map_update = False
            self._nav.cancel_tour()
            self._keep_save = True
            self._map_rebuild = True
            self._map_wake.set()

    def status(self) -> dict[str, Any]:
        stream = self._stream
        pps = 0.0
        if stream is not None and self._state == "streaming":
            pps = round(stream.stats().points_per_s)
        return {
            "type": "status",
            "state": self._state,
            "error": self._error,
            "shared": bool(stream is not None and stream.shared),
            "pointsPerSecond": pps,
            "mount": self._mount_json,
            "map": self._map_status(),
        }

    def _map_status(self) -> dict[str, Any] | None:
        thread = self._map_thread
        if thread is None or not thread.is_alive():
            return None
        live = self._map
        info: dict[str, Any] = {
            "source": self._map_source,
            "updating": self._map_update,
            "epoch": self._map_epoch,
            "error": self._map_error,
            "state": "starting",
            "points": 0,
            "distance": 0.0,
            "full": False,
            "canSave": False,
            "save": self._map_save,
            "found": self._found_status(),
        }
        if live is not None:
            info.update(live.summary())
            info["canSave"] = self._saveable() and live.can_save
            info["nav"] = self._nav_status(live)
        elif self._map_error:
            info["state"] = "error"
        return info

    def _found_status(self) -> dict[str, Any] | None:
        found = self._map_found
        if found is None or found.get("name") != self._map_source:
            return None
        return dict(found)

    def delete_map(self, name: str) -> None:
        """Delete saved map ``name``.

        Raises ``ValueError`` for a name that isn't a map name,
        ``FileNotFoundError`` when there is no such map and
        ``MapInUseError`` for the map the live map localizes on, updates or
        is saving to. The messages are for the operator.
        """
        from ..nav.mapping import list_maps, map_path

        try:
            path = map_path(name)
        except ValueError:
            raise ValueError("That isn't a map name.") from None
        if name not in list_maps():
            raise FileNotFoundError(f"There is no saved map named {name}.")
        thread = self._map_thread
        running = thread is not None and thread.is_alive()
        saving = self._map_save_request
        if (running and self._map_source == name) or (
            saving is not None and saving[0] == name
        ):
            raise MapInUseError(
                f"The robot is using the map {name}. "
                "Choose Live map in the map list, then delete it."
            )
        shutil.rmtree(path)
        _logger.info("deleted the saved map %s", name)

    def shutdown(self) -> None:
        self._closed = True
        self._wake.set()
        self._map_wake.set()
        for thread in (self._thread, self._map_thread):
            if thread is not None:
                thread.join(3.0)

    # -- worker ------------------------------------------------------------

    def _broadcast(
        self,
        message: Any,
        subs: list[LidarSubscriber] | None = None,
        droppable: bool = True,
    ) -> None:
        if subs is None:
            with self._lock:
                subs = list(self._subs)
        for sub in subs:
            if sub.loop is None:
                continue  # internal: reads no messages
            try:
                sub.loop.call_soon_threadsafe(_offer, sub.queue, message, droppable)
            except RuntimeError:
                pass  # the viewer's loop has closed

    def _set_state(self, state: str, error: str | None = None) -> None:
        changed = (state, error) != (self._state, self._error)
        self._state, self._error = state, error
        if changed:
            self._broadcast(self.status(), droppable=False)

    def _on_frame(self, frame: LidarFrame) -> None:
        with self._lock:
            if not self._subs:
                return
            cap = max(s.max_points for s in self._subs)
            mapping = any(s.map for s in self._subs)
            plain = [s for s in self._subs if not s.internal]
        rot, trans = self._mount[:3, :3], self._mount[:3, 3]
        xyz = frame.xyz @ rot.T.astype(np.float32) + trans.astype(np.float32)
        # The robot itself (Jelly, the lift, the arms where they are now)
        # out of the scan the page draws and the live map builds on.
        keep = self._self_filter.keep(xyz)
        if not keep.all():
            xyz = xyz[keep]
            frame = dataclasses.replace(
                frame,
                xyz=frame.xyz[keep],
                reflectivity=frame.reflectivity[keep],
                tag=frame.tag[keep],
                times=frame.times[keep],
            )
        self._seq += 1
        thin, refl = thin_frame(xyz, frame.reflectivity, cap)
        self._last_scan = (time.monotonic(), thin)
        if plain:
            message = _HEADER.pack(MAGIC, self._seq & 0xFFFFFFFF, len(thin))
            self._broadcast(message + _pack_points(thin, refl), plain)
        if mapping:
            self._map_frame = (self._seq, frame)
            with self._lock:
                if self._map_thread is None or not self._map_thread.is_alive():
                    self._map_thread = threading.Thread(
                        target=self._map_loop, name="lidar-map", daemon=True
                    )
                    self._map_thread.start()
            self._map_wake.set()

    # -- live map --------------------------------------------------------

    def _map_subs(self) -> list[LidarSubscriber]:
        with self._lock:
            return [s for s in self._subs if s.map]

    def _imu(self, t0: float, t1: float) -> list | None:
        imu_between = getattr(self._stream, "imu_between", None)
        return imu_between(t0, t1) if imu_between is not None else None

    def _map_loop(self) -> None:
        idle_since: float | None = None
        last_end: float | None = None
        try:
            while not self._closed:
                self._map_wake.wait(0.5)
                self._map_wake.clear()
                now = time.monotonic()
                if not self._map_subs():
                    if idle_since is None:
                        idle_since = now
                    elif now - idle_since >= self._linger:
                        break
                    continue
                idle_since = None
                if self._map_rebuild:
                    last_end = None
                    self._rebuild_map()
                live = self._map
                item, self._map_frame = self._map_frame, None
                if live is None:
                    continue
                if item is not None:
                    seq, frame = item
                    end = frame.stamp + frame.duration
                    imu = self._imu(
                        last_end if last_end is not None else end - 1.0, end + 0.005
                    )
                    last_end = end
                    try:
                        live.update(frame, imu)
                        self._map_seq = seq
                    except Exception as exc:  # noqa: BLE001 - surfaced to the viewer
                        _logger.exception("live map failed")
                        self._drop_autopilot("Stopped: the map stopped.")
                        self._map = None
                        self._map_error = f"The map stopped: {_map_error(exc, None)}"
                        self._broadcast(self.status(), droppable=False)
                        continue
                    self._nav.step_tour(live)
                    if self._nav_changed(live):
                        self._broadcast(self.status(), droppable=False)
                    self._find_map(live)
                self._send_map(live)
                if self._map_save_request is not None:
                    self._do_save(live)
        finally:
            self._match_result = None
            self._auto_match = True
            self._drop_autopilot("Stopped: nobody is watching the map.")
            if self._map_save_request is not None:
                self._do_save(None)
            self._close_map()
            self._map_error = None
            self._map_seq = None
            self._map_rebuild = True

    def _find_map(self, live: LiveMap) -> None:
        """On a live map nobody chose, find the saved map the robot is on
        (see the module docs). Runs on the map thread; the search runs on its
        own thread and its answer is taken here on a later frame."""
        result, self._match_result = self._match_result, None
        if result is not None:
            epoch, match, odom_pose, scores = result
            if match is None:
                self._missed_match(epoch, scores)
            else:
                self._take_match(live, epoch, match, odom_pose)
            return
        if (
            not self._auto_match
            or self._map_source is not None
            or (self._match_thread is not None and self._match_thread.is_alive())
        ):
            return
        if self._match_tried != self._map_epoch:
            # A new live map: its searches start over.
            self._match_tried = self._map_epoch
            self._match_tries = 0
            self._match_after = 0.0
            self._match_seen = set()
        if time.monotonic() < self._match_after or (
            self._match_tries >= MATCH_TRIES
            and getattr(live, "distance", 0.0) >= MATCH_STAY_M
        ):
            return
        scans = getattr(live, "match_scans", lambda: None)()
        if scans is None:
            return
        self._match_tries += 1
        # A search that ends without an answer waits like one that missed.
        self._match_after = time.monotonic() + self._match_wait()
        # Loaded here, on the map thread, not first on the search's own.
        from ..nav.localization import find_map, maps_by_use

        names = maps_by_use()
        if not names:
            return
        if self._match_seen.issuperset(names):
            self._match_seen = set()
        names = sorted(names, key=lambda name: name in self._match_seen)
        points, level, odom_pose = scans
        epoch = self._map_epoch
        mount = self._mount.copy()
        effort = self._match_tries - 1

        def search() -> None:
            scores: dict[str, float] = {}
            try:
                match = find_map(
                    points,
                    level,
                    mount,
                    names,
                    stop=lambda: self._closed or epoch != self._map_epoch,
                    scores=scores,
                    effort=effort,
                )
            except Exception:  # noqa: BLE001 - keep the live map
                _logger.exception("looking for a saved map failed")
                return
            self._match_result = (epoch, match, odom_pose, scores)
            self._map_wake.set()

        self._match_thread = threading.Thread(
            target=search, name="lidar-map-find", daemon=True
        )
        self._match_thread.start()

    def _match_wait(self) -> float:
        """How long (s) to wait after the search just started before the next."""
        return min(MATCH_RETRY_S * 2 ** (self._match_tries - 1), MATCH_WAIT_MAX_S)

    def _missed_match(self, epoch: int, scores: dict[str, float]) -> None:
        """A search found no saved map: wait, then look again on fresh scans.
        After :data:`MATCH_TRIES` searches, says in the log how close it came."""
        if epoch != self._map_epoch:
            return
        self._match_seen.update(scores)
        self._match_after = time.monotonic() + self._match_wait()
        if self._match_tries != MATCH_TRIES or not scores:
            return
        from ..nav.localization import MATCH_RATIO

        name = max(scores, key=lambda n: scores[n])
        _logger.warning(
            "No saved map matched the lidar scans. The closest was %s at %.0f%%, "
            "and a match needs %.0f%%. Choose the map on the map toolbar.",
            name,
            scores[name] * 100,
            MATCH_RATIO * 100,
        )

    def _take_match(
        self, live: LiveMap, epoch: int, match: Any, odom_pose: np.ndarray
    ) -> None:
        """Switch to the saved map the search found, if it still applies."""
        if (
            match is None
            or epoch != self._map_epoch
            or not self._auto_match
            or self._map_source is not None
            or self._map_save_request is not None
        ):
            return
        from ..nav.geometry import inverse, pose2d

        # Carry the match forward to where the robot is now.
        now = getattr(live, "odom_pose", None)
        pose = match.pose
        if now is not None:
            pose = pose @ inverse(odom_pose) @ now
        _logger.info(
            "the robot is on the saved map %s (match %.0f%%)",
            match.name,
            match.match * 100,
        )
        self._map_source = match.name
        self._map_update = False
        self._map_guess = pose2d(pose)
        self._map_found = {"name": match.name, "match": round(match.match, 3)}
        self._map_rebuild = True
        self._map_wake.set()

    def _rebuild_map(self) -> None:
        self._map_rebuild = False
        self._map_epoch += 1
        self._obstacles_sent = None
        self._drop_autopilot("Stopped: the map changed.")
        self._close_map()
        self._map_error = None
        if self._map_save_request is None and not self._keep_save:
            self._map_save = None
        self._keep_save = False
        with self._lock:
            for sub in self._subs:
                sub.fresh = True
        source = self._map_source
        guess, self._map_guess = self._map_guess, None
        try:
            if guess is not None and source is not None and not self._map_update:
                self._map = self._map_factory(self._mount.copy(), source, guess=guess)
            elif self._map_update and source is not None:
                self._map = self._map_factory(self._mount.copy(), source, update=True)
            elif source is None and self._stream_source is not None:
                # A simulated lidar: start the new map where the sim base is,
                # so the map frame is the sim's odometry frame (and lines up
                # with the simulated depth cameras).
                start = self._stream_source.local_pose()
                self._map = self._map_factory(self._mount.copy(), source, start=start)
            else:
                self._map = self._map_factory(self._mount.copy(), source)
        except Exception as exc:  # noqa: BLE001 - surfaced to the viewer
            _logger.info("live map: %s", exc)
            self._map_error = _map_error(exc, source)
        self._broadcast(self.status(), droppable=False)

    def _close_map(self) -> None:
        """Drop the live map, letting it finish keeping a saved map up to date."""
        live, self._map = self._map, None
        close = getattr(live, "close", None)
        if close is not None:
            close()

    def _send_map(self, live: LiveMap) -> None:
        epoch = self._map_epoch
        subs = self._map_subs()
        if getattr(live, "take_redraw", lambda: False)():
            # Navigation switched to an updated version of the saved map.
            with self._lock:
                for sub in self._subs:
                    sub.fresh = True
            self._broadcast(self.status(), droppable=False)
        new = live.take_new()
        fresh = [s for s in subs if s.fresh]
        if fresh:
            for sub in fresh:
                sub.fresh = False
            whole = encode_map_chunk(epoch, live.all_points(), replace=True)
            self._broadcast(whole, fresh, droppable=False)
            self._broadcast(live.trail_message(epoch), fresh, droppable=False)
        version = getattr(live, "obstacle_version", None)
        if version is not None and (fresh or version != self._obstacles_sent):
            changed = version != self._obstacles_sent
            self._obstacles_sent = version
            message = live.obstacles_message(epoch)
            self._broadcast(message, subs if changed else fresh, droppable=False)
        rest = [s for s in subs if s not in fresh]
        if len(new) and rest:
            chunk = encode_map_chunk(epoch, new, replace=False)
            self._broadcast(chunk, rest, droppable=False)
        pose = live.pose_message(epoch)
        if pose is not None:
            # The scan it is for, so viewers draw each scan where it was taken.
            pose["seq"] = self._map_seq
            self._broadcast(pose, subs)
        self._feed_scene(live, epoch)

    def _feed_scene(self, live: LiveMap, epoch: int) -> None:
        """Publish a new good map pose as the base pose for the 3D scene."""
        seq = self._map_seq
        if seq is None or seq == self._fed_seq or not getattr(live, "pose_good", False):
            return
        self._fed_seq = seq
        stamp = getattr(live, "stamp", None)
        # The scan's time is on time.monotonic(); the feed's clock is its own.
        now_mono = time.monotonic()
        t = scene_feed.now() - (now_mono - (stamp if stamp is not None else now_mono))
        try:
            shown = getattr(live, "shown_pose", None)
            scene_feed.publish_base(
                t, live.pose if shown is None else shown, "lidar", epoch
            )
        except ValueError:
            _logger.exception("publishing the map pose to the scene failed")

    def _wanted(self) -> bool:
        with self._lock:
            if self._subs:
                return True
        stream = self._stream
        return stream is not None and stream.tap_readers() > 0

    def _supervise(self) -> None:
        idle_since: float | None = None
        next_try = 0.0
        last_status = 0.0
        try:
            while not self._closed:
                now = time.monotonic()
                if self._wanted():
                    idle_since = None
                elif idle_since is None:
                    idle_since = now
                elif now - idle_since >= self._linger:
                    break
                if self._stream is None and now >= next_try and idle_since is None:
                    self._open()
                    if self._stream is None:
                        next_try = time.monotonic() + self._retry
                stream = self._stream
                if stream is not None and (
                    self._stream_source is not sim_lidar() or self._remounted(now)
                ):
                    # A simulated lidar came or went, or the lidar's mount was
                    # measured again: read the one there is now.
                    self._close_stream()
                    self._set_state("starting")
                    self._map_rebuild = True
                    self._map_wake.set()
                    next_try = 0.0
                    stream = None
                if stream is not None:
                    if stream.error is not None:
                        self._close_stream()
                        self._set_state(
                            "error", f"Lidar receive failed: {stream.error}"
                        )
                        next_try = time.monotonic() + self._retry
                    else:
                        stats = stream.stats()
                        age = stats.last_packet_age
                        if age is not None and age < 1.0:
                            self._set_state("streaming")
                        elif age is not None or now - self._opened_at > 3.0:
                            self._set_state(
                                "error",
                                "No data from the lidar. Check its power and cable.",
                            )
                if now - last_status >= STATUS_PERIOD_S:
                    last_status = now
                    self._broadcast(self.status(), droppable=False)
                self._wake.wait(0.25)
                self._wake.clear()
        finally:
            self._close_stream()
            self._state, self._error = "starting", None

    def _remounted(self, now: float) -> bool:
        """Whether the saved mount isn't the one the stream was opened with.
        Not while Teleop runs: its robot model keeps the old one until it
        starts again, and the map would jump under the operator."""
        if self._stream_source is not None or now < self._mount_check_at:
            return False
        self._mount_check_at = now + _MOUNT_CHECK_S
        if _jog_session() is not None:
            return False
        try:
            mount = self._load_config().mount
        except Exception:  # noqa: BLE001 - an unreadable file changes nothing
            return False
        return self._mount_json != {
            k: round(float(v), 4) for k, v in dataclasses.asdict(mount).items()
        }

    _mount_check_at = 0.0

    def _open(self) -> None:
        self._set_state("starting")
        source = sim_lidar()
        if source is not None:
            self._open_sim(source)
            return
        try:
            config = self._load_config()
            if not (config.lidar_ip and config.host_ip):
                raise RuntimeError("The lidar isn't set up. Run `axol lidar.setup`.")
            self._mount = config.mount.matrix()
            before = self._mount_json
            self._mount_json = {
                k: round(float(v), 4)
                for k, v in dataclasses.asdict(config.mount).items()
            }
            if self._map is not None and before != self._mount_json:
                # The map was made with the old mount.
                self._map_rebuild = True
                self._map_wake.set()
            stream = self._stream_factory(config, on_frame=self._on_frame, queue_size=1)
            stream.start()
        except Exception as exc:  # noqa: BLE001 - surfaced to the viewer
            _logger.info("lidar view: %s", exc)
            self._set_state("error", _friendly(exc))
            return
        self._stream = stream
        self._stream_source = None
        self._opened_at = time.monotonic()

    def _open_sim(self, source: SimLidarSource) -> None:
        config = LidarConfig(lidar_ip="sim", host_ip="sim", mount=source.mount)
        self._mount = config.mount.matrix()
        self._mount_json = {
            k: round(float(v), 4) for k, v in dataclasses.asdict(config.mount).items()
        }
        try:
            stream = self._sim_stream_factory(
                config, on_frame=self._on_frame, source=source
            )
            stream.start()
        except Exception as exc:  # noqa: BLE001 - surfaced to the viewer
            _logger.exception("simulated lidar failed to start")
            self._set_state("error", _friendly(exc))
            return
        self._stream = stream
        self._stream_source = source
        self._opened_at = time.monotonic()

    def _close_stream(self) -> None:
        stream, self._stream = self._stream, None
        self._stream_source = None
        if stream is not None:
            try:
                stream.stop()
            except Exception:  # noqa: BLE001
                _logger.exception("stopping the lidar stream failed")

    _opened_at = 0.0


def _friendly(exc: BaseException) -> str:
    text = str(exc)
    if isinstance(exc, TimeoutError) or "timed out" in text.lower():
        return "The lidar didn't answer. Check its power and cable."
    return text or type(exc).__name__
