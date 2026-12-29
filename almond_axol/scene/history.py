"""The session's robot history on the scene side, and the scene's autosave.

:class:`RobotHistory` keeps the joint and base-pose samples the worker was fed
(:mod:`almond_axol.scene.feed` batches) so a depth frame can be posed at its
capture time, which is usually a little older than the newest sample:

* Joints are interpolated linearly between the two samples around ``t``. A gap
  wider than ``max_gap`` between them (a stalled control loop) gives no pose.
* Base poses may arrive late and out of order (a lidar pose lags its scan).
  They are kept sorted and interpolated (translation linearly, rotation along
  the shortest arc). Lidar poses are steadied first
  (:class:`~almond_axol.scene.base_filter.BasePoseFilter`); once the base is
  on the lidar, odometry samples only tell that filter how the base moves. Shortly past the newest base pose, the newest one is held
  if the base was standing still. A sample from a newer map epoch drops every
  older-epoch sample and raises :attr:`RobotHistory.epoch_changed` once.
* With no base sample at all the base is taken as fixed at the origin (an Owl
  Mount or Ox Cart before anyone publishes a pose).

Autosave: the accumulated scene can be written next to a saved lidar map and
loaded back when that map is used again (:func:`autosave_path`,
:func:`save_scene`, :func:`load_scene`). Scenes from another epoch or another
map are never mixed: the file is per map name.
"""

from __future__ import annotations

import bisect
import functools
import logging
import threading
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .base_filter import BasePoseFilter

if TYPE_CHECKING:
    from .feed import BaseSample, FeedBatch, JointSample
    from .voxels import ChunkedScene

_logger = logging.getLogger(__name__)

KEEP_S = 6.0
"""Seconds of samples kept behind the newest one."""

MAX_JOINT_GAP_S = 0.03
"""Widest gap between two joint samples a pose is interpolated across."""

BASE_HOLD_S = 0.25
"""How far past the newest base pose it is held while the base stands still."""

# base_predict carries the newest base pose forward at most this far (s).
PREDICT_MAX_S = 0.4
BASE_STILL_MPS = 0.02
BASE_STILL_RADPS = 0.05

Status = Literal["ok", "pending", "gap", "old", "none"]
BaseSource = Literal["lidar", "odometry", "fixed"]


@dataclass(frozen=True, slots=True)
class JointState:
    q_left: np.ndarray
    q_right: np.ndarray
    lift_raised: float | None
    head: tuple[float, float] | None = None


@dataclass(frozen=True, slots=True)
class BaseState:
    T_world_base: np.ndarray
    source: BaseSource
    epoch: int


def _locked(method):  # noqa: ANN001, ANN202
    """Run ``method`` holding the history's lock."""

    @functools.wraps(method)
    def run(self, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003, ANN202
        with self._lock:
            return method(self, *args, **kwargs)

    return run


class RobotHistory:
    """Joint and base samples, interpolated at any time inside the window.

    Safe to share between threads: the worker adds samples on its main
    thread while fusion reads poses on its own (every public method holds
    one re-entrant lock).
    """

    def __init__(
        self, keep_s: float = KEEP_S, max_gap: float = MAX_JOINT_GAP_S
    ) -> None:
        self._lock = threading.RLock()
        self.keep_s = keep_s
        self.max_gap = max_gap
        self._jt: list[float] = []
        self._jq: list[JointState] = []
        self._bt: list[float] = []
        self._bs: list[BaseSample] = []
        self.epoch: int | None = None
        self.epoch_changed = False
        self.steady = BasePoseFilter()

    # -- input ---------------------------------------------------------------

    @_locked
    def add(self, batch: FeedBatch) -> None:
        for s in batch.joints:
            self.add_joint(s)
        for b in batch.base:
            self.add_base(b)

    @_locked
    def add_joint(self, s: JointSample) -> None:
        t = float(s.t)
        item = JointState(
            np.asarray(s.q_left, float),
            np.asarray(s.q_right, float),
            s.lift_raised,
            s.head,
        )
        if not self._jt or t >= self._jt[-1]:
            self._jt.append(t)
            self._jq.append(item)
        else:
            i = bisect.bisect_right(self._jt, t)
            self._jt.insert(i, t)
            self._jq.insert(i, item)
        self._trim_joints()

    @_locked
    def add_base(self, s: BaseSample) -> None:
        if s.source == "odometry":
            self.steady.odometry(s.t, s.T_world_base)
            if self._bs and self._bs[-1].source == "lidar":
                # Another world frame: only its motion is used (above).
                return
        if self.epoch is not None and s.epoch < self.epoch:
            return
        on_lidar = bool(self._bs) and self._bs[-1].source == "lidar"
        if (
            self.epoch is None
            or s.epoch > self.epoch
            or (s.source == "lidar" and self._bs and not on_lidar)
        ):
            if self.epoch is not None:
                self.epoch_changed = True
            self.epoch = int(s.epoch)
            self._bt.clear()
            self._bs.clear()
            self.steady.reset()
        if s.source == "lidar":
            steadied = self.steady.update(s.t, s.T_world_base)
            if steadied is None:
                return  # older than the newest lidar pose
            s = replace(s, T_world_base=steadied)
        i = bisect.bisect_right(self._bt, float(s.t))
        self._bt.insert(i, float(s.t))
        self._bs.insert(i, s)
        cutoff = self._bt[-1] - self.keep_s
        if self._bt[0] < cutoff and self._bs[-1].source != "fixed":
            k = bisect.bisect_left(self._bt, cutoff)
            k = min(k, len(self._bt) - 1)
            del self._bt[:k]
            del self._bs[:k]

    @_locked
    def take_epoch_change(self) -> bool:
        """Whether the base moved to a new map epoch since the last call."""
        changed, self.epoch_changed = self.epoch_changed, False
        return changed

    @_locked
    def clear(self) -> None:
        self._jt.clear()
        self._jq.clear()
        self._bt.clear()
        self._bs.clear()
        self.epoch = None
        self.epoch_changed = False
        self.steady = BasePoseFilter()

    def _trim_joints(self) -> None:
        cutoff = self._jt[-1] - self.keep_s
        if self._jt[0] < cutoff:
            k = bisect.bisect_left(self._jt, cutoff)
            del self._jt[:k]
            del self._jq[:k]

    # -- queries -------------------------------------------------------------

    @property
    @_locked
    def newest_joint_t(self) -> float | None:
        return self._jt[-1] if self._jt else None

    @property
    @_locked
    def newest_base_t(self) -> float | None:
        return self._bt[-1] if self._bt else None

    @property
    @_locked
    def base_source(self) -> BaseSource:
        return self._bs[-1].source if self._bs else "fixed"

    @_locked
    def latest_joints(self) -> JointState | None:
        return self._jq[-1] if self._jq else None

    @_locked
    def joints_at(self, t: float) -> tuple[Status, JointState | None]:
        """Joints interpolated at ``t``.

        ``"pending"``: ``t`` is past the newest sample (wait for more).
        ``"old"``: before the oldest kept sample. ``"gap"``: the samples
        around ``t`` are too far apart. ``"none"``: no samples yet.
        """
        if not self._jt:
            return "none", None
        if t > self._jt[-1]:
            return "pending", None
        if t < self._jt[0]:
            return "old", None
        i = bisect.bisect_left(self._jt, t)
        if self._jt[i] == t or i == 0:
            return "ok", self._jq[i]
        t0, t1 = self._jt[i - 1], self._jt[i]
        if t1 - t0 > self.max_gap:
            return "gap", None
        f = (t - t0) / (t1 - t0)
        a, b = self._jq[i - 1], self._jq[i]
        head = b.head if f >= 0.5 else a.head
        if a.head is not None and b.head is not None:
            head = (
                a.head[0] + (b.head[0] - a.head[0]) * f,
                a.head[1] + (b.head[1] - a.head[1]) * f,
            )
        return "ok", JointState(
            a.q_left + (b.q_left - a.q_left) * f,
            a.q_right + (b.q_right - a.q_right) * f,
            _lerp_opt(a.lift_raised, b.lift_raised, f),
            head,
        )

    @_locked
    def base_at(self, t: float) -> tuple[Status, BaseState | None]:
        """The base pose at ``t`` (see the module docstring for the rules)."""
        if not self._bs:
            return "ok", BaseState(np.eye(4), "fixed", self.epoch or 0)
        newest = self._bs[-1]
        if newest.source == "fixed":
            return "ok", BaseState(newest.T_world_base, "fixed", newest.epoch)
        if len(self._bs) == 1:
            if abs(t - self._bt[0]) <= BASE_HOLD_S:
                return "ok", _state(newest)
            return ("pending" if t > self._bt[0] else "old"), None
        if t > self._bt[-1]:
            if t - self._bt[-1] <= BASE_HOLD_S and self._base_still():
                return "ok", _state(newest)
            return "pending", None
        if t < self._bt[0]:
            return "old", None
        i = bisect.bisect_left(self._bt, t)
        if self._bt[i] == t or i == 0:
            return "ok", _state(self._bs[i])
        a, b = self._bs[i - 1], self._bs[i]
        f = (t - a.t) / (b.t - a.t) if b.t > a.t else 1.0
        return "ok", BaseState(
            interpolate_pose(a.T_world_base, b.T_world_base, f), b.source, b.epoch
        )

    @_locked
    def base_predict(
        self, t: float, max_ahead: float = PREDICT_MAX_S
    ) -> BaseState | None:
        """The base pose at ``t`` without waiting: :meth:`base_at` when it has
        it, else the newest pose carried forward (at most ``max_ahead``
        seconds): held while the base stands still, moved by the base's
        odometry when there is some, else at its latest velocity. None with no
        base pose at all.

        For showing a frame now (the live view); fusion waits for the real pose.
        """
        status, base = self.base_at(t)
        if base is not None:
            return base
        if status != "pending" or not self._bs:
            return None
        b = self._bs[-1]
        if b.source == "lidar":
            # The base's odometry says at once when it starts and stops, where
            # the speed between two lidar poses would carry on past a stop.
            if self.steady.still(t):
                return _state(b)
            carried = self.steady.carry(b.T_world_base, b.t, min(t, b.t + max_ahead))
            if carried is not None:
                return BaseState(carried, b.source, b.epoch)
        if len(self._bs) < 2:
            return _state(b)
        a = self._bs[-2]
        dt = b.t - a.t
        ahead = min(t - b.t, max_ahead)
        if dt <= 1e-6 or ahead <= 0:
            return _state(b)
        delta = np.linalg.inv(a.T_world_base) @ b.T_world_base
        s = ahead / dt
        step = np.eye(4)
        step[:3, :3] = Rotation.from_rotvec(
            Rotation.from_matrix(delta[:3, :3]).as_rotvec() * s
        ).as_matrix()
        step[:3, 3] = delta[:3, 3] * s
        return BaseState(b.T_world_base @ step, b.source, b.epoch)

    @_locked
    def base_motion(self, t0: float, t1: float) -> tuple[float, float] | None:
        """``(metres, radians)`` the base moved over ``[t0, t1]``, or None."""
        s0, a = self.base_at(t0)
        s1, b = self.base_at(t1)
        if a is None or b is None:
            return None
        return pose_distance(a.T_world_base, b.T_world_base)

    def _base_still(self) -> bool:
        a, b = self._bs[-2], self._bs[-1]
        dt = b.t - a.t
        if dt <= 1e-6:
            return True
        lin, ang = pose_distance(a.T_world_base, b.T_world_base)
        return lin / dt < BASE_STILL_MPS and ang / dt < BASE_STILL_RADPS


def _state(s: BaseSample) -> BaseState:
    return BaseState(s.T_world_base, s.source, s.epoch)


def _lerp_opt(a: float | None, b: float | None, f: float) -> float | None:
    if a is None or b is None:
        return b if a is None else a
    return a + (b - a) * f


def interpolate_pose(a: np.ndarray, b: np.ndarray, f: float) -> np.ndarray:
    """4x4 pose ``f`` of the way from ``a`` to ``b`` (0 = a, 1 = b)."""
    out = np.eye(4)
    out[:3, 3] = a[:3, 3] + (b[:3, 3] - a[:3, 3]) * f
    rots = Rotation.from_matrix(np.stack([a[:3, :3], b[:3, :3]]))
    out[:3, :3] = Slerp([0.0, 1.0], rots)([min(max(f, 0.0), 1.0)]).as_matrix()[0]
    return out


def pose_distance(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """``(metres, radians)`` between two 4x4 poses."""
    lin = float(np.linalg.norm(b[:3, 3] - a[:3, 3]))
    r = a[:3, :3].T @ b[:3, :3]
    c = (np.trace(r) - 1.0) / 2.0
    return lin, float(np.arccos(min(1.0, max(-1.0, c))))


# -- autosave -----------------------------------------------------------------


def autosave_path(map_name: str, directory: Path | None = None) -> Path:
    """Where the scene for saved map ``map_name`` is autosaved: ``scene.npz``
    in the map's folder (``~/.almond/maps/<name>/``), or in ``directory``.

    Raises :class:`ValueError` for a map name the map store doesn't allow.
    """
    from ..nav.mapping import map_path  # noqa: PLC0415 - avoid import cost

    folder = map_path(map_name) if directory is None else Path(directory) / map_name
    return folder / "scene.npz"


def save_scene(scene: ChunkedScene, path: Path) -> None:
    """Write ``scene`` to ``path`` (atomically: a temporary file, then rename)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **scene.to_arrays())
    tmp.replace(path)


def load_scene(path: Path, scene: ChunkedScene) -> bool:
    """Load a saved scene into ``scene`` (replacing what it holds).

    Returns False (and leaves ``scene`` alone) when the file is missing or
    unreadable.
    """
    path = Path(path)
    if not path.exists():
        return False
    try:
        with np.load(path) as data:
            scene.from_arrays({k: data[k] for k in data.files})
    except Exception as exc:  # noqa: BLE001 - a bad file means no autosave
        _logger.warning("scene: can't load %s: %s", path, exc)
        return False
    return True
