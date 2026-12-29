"""What the running operation tells the scene worker, in this process.

The operation that owns the robot (Teleop) publishes here: the arm joints and
lift state every control tick, where the base is in the world, and which
cameras have depth. The scene side (:mod:`almond_axol.serve.scene_link`) reads
it to pose each depth frame at its capture time and to know when there are
cameras to fuse. One process-level state behind a lock, no dependencies
beyond numpy.

Publishers
──────────
* :func:`publish_joints` every control tick (cheap: one copy and an append).
* :func:`publish_base` whenever the base pose is known (lidar scan, odometry
  tick, or once for a fixed mount). Samples may arrive out of time order (a
  lidar pose lags the scan it came from).
* :func:`set_depth_sources` / :func:`clear` by the operation that streams the
  cameras, keyed by an owner object so a stale owner can't clear a newer one.
* :func:`set_camera_health` by the same owner: the cameras that stopped
  streaming and are being reconnected (the video relay's camera watch).
* :func:`clear_history` when a session ends, so the next one can't interpolate
  across the gap.

Readers
───────
* :func:`read_batch` with a cursor: every joint and base sample published
  since the last call, in publish order, and the next cursor. This is the way
  to forward samples to the worker (~10 Hz) without losing a late base pose.
* :func:`joints_since` / :func:`base_since`: samples with ``t`` after a time.
* :func:`latest_joints` / :func:`latest_base`: the newest sample or None.
* :func:`current_sources` and :func:`subscribe` for depth-source changes.
* :func:`camera_health`: ``{slot: {"state", "message"}}`` for cameras that
  aren't streaming normally.

The rings keep ``HISTORY_S`` (10 s) of samples behind the newest one, capped at
``MAX_SAMPLES`` each. Times are host ``time.perf_counter`` seconds (use
:func:`now`), the clock the video relay stamps frames with.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray

    from .types import DepthSourceSpec

_logger = logging.getLogger(__name__)

HISTORY_S = 10.0
MAX_SAMPLES = 10_000
JOINTS_PER_ARM = 8

BaseSource = Literal["lidar", "odometry", "fixed"]
_BASE_SOURCES = ("lidar", "odometry", "fixed")


def now() -> float:
    """The feed's clock: ``time.perf_counter`` (``CLOCK_MONOTONIC`` on Linux)."""
    return time.perf_counter()


@dataclass(frozen=True, slots=True, eq=False)
class JointSample:
    """Both arms and the lift at one control tick."""

    seq: int
    """Publish order across joint and base samples (starts at 1)."""
    t: float
    """Host ``perf_counter`` seconds when the joints were measured."""
    q_left: NDArray[np.float64]
    """``(8,)`` left arm: 7 joint angles (rad) then the gripper, as the robot reports."""
    q_right: NDArray[np.float64]
    """``(8,)`` right arm, same layout."""
    lift_raised: float | None
    """Lift height as a fraction of its travel (0 = lowest, 1 = fully raised),
    as :meth:`almond_axol.robot.jelly.Jelly.lift_raised` reports it. None
    without a lift or before it is homed."""
    head: tuple[float, float] | None = None
    """The motorized head's measured pan and tilt (rad), or None without one."""


@dataclass(frozen=True, slots=True, eq=False)
class BaseSample:
    """Where the robot's base was at one time."""

    seq: int
    t: float
    """Host ``perf_counter`` seconds the pose is valid at."""
    T_world_base: NDArray[np.float64]
    """``(4, 4)`` homogeneous transform, base frame to world (map) frame, metres.
    The base frame is Jelly's: origin on the floor under the base centre,
    +X forward, Z up."""
    source: BaseSource
    """``"lidar"`` (localized on the map), ``"odometry"`` (wheel commands,
    drifts) or ``"fixed"`` (Owl Mount, Ox Cart: identity, never moves)."""
    epoch: int
    """Map epoch the pose belongs to. A new epoch means poses before it are in
    a different world frame."""


@dataclass(frozen=True, slots=True)
class FeedBatch:
    """Samples published since a cursor, in publish order."""

    joints: tuple[JointSample, ...]
    base: tuple[BaseSample, ...]

    def __bool__(self) -> bool:
        return bool(self.joints or self.base)


SourcesCallback = Callable[[list["DepthSourceSpec"]], None]

_lock = threading.Lock()
_seq = 0
_joints: deque[JointSample] = deque(maxlen=MAX_SAMPLES)
_base: deque[BaseSample] = deque(maxlen=MAX_SAMPLES)
_base_newest_t = float("-inf")
_sources: tuple[DepthSourceSpec, ...] = ()
_sources_owner: object = None
_subscribers: list[SourcesCallback] = []
_health: dict[str, dict[str, str | None]] = {}


def _vec(q: ArrayLike, name: str) -> NDArray[np.float64]:
    a = np.array(q, dtype=np.float64).reshape(-1)
    if a.shape[0] != JOINTS_PER_ARM:
        raise ValueError(f"{name} needs {JOINTS_PER_ARM} values, got {a.shape[0]}")
    return a


def _trim(ring: deque, newest_t: float) -> None:
    cutoff = newest_t - HISTORY_S
    while ring and ring[0].t < cutoff:
        ring.popleft()


def publish_joints(
    t: float,
    q_left: ArrayLike,
    q_right: ArrayLike,
    lift_raised: float | None,
    head: tuple[float, float] | None = None,
) -> None:
    """Record both arms' joints (with the lift fraction and the motorized
    head's pan and tilt) measured at ``t``.

    Called from the control loop, in time order. Raises :class:`ValueError`
    if an arm does not have 8 values.
    """
    global _seq
    ql = _vec(q_left, "q_left")
    qr = _vec(q_right, "q_right")
    lift = None if lift_raised is None else float(lift_raised)
    look = None if head is None else (float(head[0]), float(head[1]))
    with _lock:
        _seq += 1
        _joints.append(JointSample(_seq, float(t), ql, qr, lift, look))
        _trim(_joints, float(t))


def publish_base(
    t: float, T_world_base: ArrayLike, source: BaseSource, epoch: int
) -> None:
    """Record the base pose valid at ``t``. May be called out of time order.

    Raises :class:`ValueError` for a pose that is not 4x4 or an unknown source.
    """
    global _seq, _base_newest_t
    T = np.array(T_world_base, dtype=np.float64)
    if T.shape != (4, 4):
        raise ValueError(f"T_world_base must be 4x4, got {T.shape}")
    if source not in _BASE_SOURCES:
        raise ValueError(f"unknown base pose source {source!r}")
    with _lock:
        _seq += 1
        _base.append(BaseSample(_seq, float(t), T, source, int(epoch)))
        _base_newest_t = max(_base_newest_t, float(t))
        _trim_unordered(_base, _base_newest_t)


def _trim_unordered(ring: deque[BaseSample], newest_t: float) -> None:
    cutoff = newest_t - HISTORY_S
    if ring and min(s.t for s in ring) < cutoff:
        kept = [s for s in ring if s.t >= cutoff]
        ring.clear()
        ring.extend(kept)


def read_batch(cursor: int = 0) -> tuple[FeedBatch, int]:
    """Samples with ``seq > cursor`` and the cursor to pass next time.

    Start with ``cursor=0``. Samples that aged out of the rings between calls
    are gone; the batch holds what is left.
    """
    with _lock:
        joints = tuple(s for s in _joints if s.seq > cursor)
        base = tuple(s for s in _base if s.seq > cursor)
        nxt = _seq
    return FeedBatch(joints, base), nxt


def joints_since(t: float) -> list[JointSample]:
    """Joint samples with ``sample.t > t``, oldest first."""
    with _lock:
        out = []
        for s in reversed(_joints):
            if s.t <= t:
                break
            out.append(s)
    out.reverse()
    return out


def base_since(t: float) -> list[BaseSample]:
    """Base samples with ``sample.t > t``, sorted by time."""
    with _lock:
        out = [s for s in _base if s.t > t]
    out.sort(key=lambda s: s.t)
    return out


def latest_joints() -> JointSample | None:
    with _lock:
        return _joints[-1] if _joints else None


def latest_base() -> BaseSample | None:
    """The base sample with the newest ``t``."""
    with _lock:
        return max(_base, key=lambda s: s.t) if _base else None


def clear_history() -> None:
    """Forget every joint and base sample (a session ended)."""
    global _base_newest_t
    with _lock:
        _joints.clear()
        _base.clear()
        _base_newest_t = float("-inf")


def set_depth_sources(owner: object, specs: Iterable[DepthSourceSpec]) -> None:
    """``owner`` streams these depth cameras (replaces any previous list)."""
    global _sources, _sources_owner
    new = tuple(specs)
    with _lock:
        changed = new != _sources
        _sources, _sources_owner = new, owner
        callbacks = list(_subscribers) if changed else []
    _notify(callbacks, list(new))


def clear(owner: object) -> None:
    """``owner`` stopped streaming. A newer owner's sources are left alone."""
    global _sources, _sources_owner, _health
    with _lock:
        if _sources_owner is not owner:
            return
        changed = bool(_sources)
        _sources, _sources_owner = (), None
        _health = {}
        callbacks = list(_subscribers) if changed else []
    _notify(callbacks, [])


def set_camera_health(owner: object, states: dict[str, dict]) -> None:
    """``owner``'s cameras that aren't streaming normally (replaces the last).

    ``states`` maps a camera slot to ``{"state", "message"}``, for instance
    ``{"left_arm": {"state": "reconnecting", "message": "..."}}``. A camera
    streaming normally has no entry. Ignored unless ``owner`` set the depth
    sources (so a stopped session can't report).
    """
    global _health
    new = {
        str(slot): {"state": str(v.get("state")), "message": v.get("message")}
        for slot, v in states.items()
    }
    with _lock:
        if _sources_owner is not owner:
            return
        _health = new


def camera_health() -> dict[str, dict[str, str | None]]:
    """``{slot: {"state", "message"}}`` for cameras not streaming normally."""
    with _lock:
        return {k: dict(v) for k, v in _health.items()}


def current_sources() -> list[DepthSourceSpec]:
    """The depth cameras streaming now (empty when none)."""
    return list(_sources)


def subscribe(callback: SourcesCallback) -> Callable[[], None]:
    """Call ``callback(sources)`` whenever the depth-source list changes.

    Runs on the publisher's thread, outside the feed's lock: keep it quick
    (set an event, schedule onto a loop). Exceptions are logged and dropped.
    Returns a function that unsubscribes.
    """
    with _lock:
        _subscribers.append(callback)

    def unsubscribe() -> None:
        with _lock:
            if callback in _subscribers:
                _subscribers.remove(callback)

    return unsubscribe


def _notify(callbacks: list[SourcesCallback], sources: list[DepthSourceSpec]) -> None:
    for cb in callbacks:
        try:
            cb(list(sources))
        except Exception:  # noqa: BLE001 - a subscriber must not break publishers
            _logger.exception("scene feed: depth-source subscriber failed")
