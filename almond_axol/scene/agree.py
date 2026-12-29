"""Line a wrist camera's view up with the head camera's, for the 3D scene.

A wrist camera is placed through seven arm joints and its own mount, and its
depth has an error of its own, so it puts a surface up to a few centimetres
from where the head camera puts it. Fused or drawn as they come, the two show
one box twice. How far apart they are changes with the arm's pose and the
distance, so no fixed correction takes it out.

:func:`line_up` finds the small move that puts what a wrist camera sees now on
what the head camera sees (:func:`almond_axol.scene.align.register`), and only
accepts one the overlap really shows (:data:`MIN_MATCHED`, :data:`MOST_M`,
:data:`MOST_DEG`, and a better match than none). :class:`Agreement` keeps each
camera's correction steady from frame to frame.

The correction is for the picture and the fused scene. It is **not** in the
camera poses the agent and the servo measure with: a wrist camera and its
gripper hang on the same joints, so the uncorrected pose is the exact one for
what the gripper is about to touch.

A correction is a 4x4 in the camera's own frame: ``T_corrected = T_cam @ C``.
It holds however the base moves, and while the arm moves a little.

A direction the overlap doesn't show stays as it was: with the head camera
square to a box, nothing it sees says how far to the side the box is.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass

import numpy as np

from .align import Surface, register

# Points used of the wrist's view and of the head's (a grid sample of each).
WRIST_POINTS = 5000
HEAD_POINTS = 30000
# How far each camera's depth is trusted for this (m).
WRIST_RANGE_M = (0.12, 1.2)
HEAD_RANGE_M = (0.3, 2.5)
# Head points this far (m) round the wrist's view count.
AROUND_M = 0.08
# A fit needs this many matched points, may move what is seen this far (m) and
# turn it this much (deg), and must leave the surfaces this share closer.
MIN_MATCHED = 400
MOST_M = 0.045
MOST_DEG = 2.5
BETTER = 0.9
# Below this (m) the views already agree as well as the depth allows.
AGREES_M = 0.003
# How much of a new correction is taken at once, when it is near the one held
# (m, on what is seen); one farther off is taken whole after it shows twice.
BLEND = 0.35
NEAR_M = 0.012
# A correction holds while the camera is within this of where it was fitted
# (m, rad), and fades out from there to twice as far.
HOLD_M = 0.10
HOLD_RAD = 0.35


def grid_points(
    depth: np.ndarray,
    K: tuple[float, float, float, float] | np.ndarray,
    span: tuple[float, float],
    most: int,
) -> np.ndarray:
    """About ``most`` points (camera frame) of a depth map, evenly over it."""
    depth = np.asarray(depth)
    step = max(1, int(math.sqrt(depth.size / max(1, most))))
    d = depth[::step, ::step]
    v, u = np.nonzero(np.isfinite(d) & (d > span[0]) & (d < span[1]))
    z = d[v, u].astype(np.float64)
    fx, fy, cx, cy = (float(k) for k in np.asarray(K).ravel()[:4])
    return np.c_[(u * step - cx) / fx * z, (v * step - cy) / fy * z, z]


def _place(T: np.ndarray, points: np.ndarray) -> np.ndarray:
    T = np.asarray(T, np.float64)
    return points @ T[:3, :3].T + T[:3, 3]


def angle(R: np.ndarray) -> float:
    """How far a rotation turns (rad)."""
    return math.acos(float(np.clip((np.trace(R[:3, :3]) - 1.0) / 2.0, -1.0, 1.0)))


@dataclass
class LinedUp:
    """One accepted fit."""

    C: np.ndarray
    """The correction in the camera's frame."""
    before_mm: float
    after_mm: float
    moved_mm: float
    """How far it moves what the camera sees."""
    points: int


def line_up(
    wrist: np.ndarray, T_wrist: np.ndarray, head: np.ndarray, T_head: np.ndarray
) -> LinedUp | None:
    """The correction that puts ``wrist`` (points in the wrist camera's
    frame, the camera at ``T_wrist``) on ``head`` (likewise), or None when
    their overlap doesn't show one."""
    if len(wrist) < MIN_MATCHED or len(head) < MIN_MATCHED:
        return None
    seen = _place(T_wrist, wrist)
    target = _place(T_head, head)
    low, high = seen.min(axis=0) - AROUND_M, seen.max(axis=0) + AROUND_M
    target = target[np.all((target > low) & (target < high), axis=1)]
    if len(target) < MIN_MATCHED:
        return None
    T, info = register(seen, Surface.of(target), np.asarray(T_wrist)[:3, 3])
    if info["points"] < MIN_MATCHED or not math.isfinite(info["after_mm"]):
        return None
    pivot = np.asarray(info["pivot"])
    moved = float(np.linalg.norm(T[:3, :3] @ pivot + T[:3, 3] - pivot))
    if moved > MOST_M or math.degrees(angle(T)) > MOST_DEG:
        return None
    if info["after_mm"] > max(BETTER * info["before_mm"], 1e3 * AGREES_M):
        return None
    T_wrist = np.asarray(T_wrist, np.float64)
    return LinedUp(
        C=np.linalg.inv(T_wrist) @ T @ T_wrist,
        before_mm=info["before_mm"],
        after_mm=info["after_mm"],
        moved_mm=1e3 * moved,
        points=info["points"],
    )


def _faded(C: np.ndarray, share: float) -> np.ndarray:
    """``share`` (0 to 1) of the move ``C``."""
    from scipy.spatial.transform import Rotation

    out = np.eye(4)
    out[:3, :3] = Rotation.from_rotvec(
        share * Rotation.from_matrix(C[:3, :3]).as_rotvec()
    ).as_matrix()
    out[:3, 3] = share * C[:3, 3]
    return out


@dataclass
class _View:
    """What a camera saw at ``t``: points in its frame, and its poses."""

    t: float
    points: np.ndarray
    T_scene: np.ndarray
    T_base: np.ndarray


@dataclass
class _Held:
    """The correction in use for a camera."""

    C: np.ndarray
    T_base: np.ndarray
    """Where on the robot the camera was when it was fitted."""
    middle: np.ndarray
    """The middle of what it saw (camera frame): where moves are judged."""
    fit: LinedUp


# Two views are compared when they were taken within this of each other (s).
TOGETHER_S = 0.6
# The least time between fits (s), and the most of one core they may take.
EVERY_S = 1.0
LOAD = 0.2


class Agreement:
    """Each wrist camera's correction onto the head camera, kept steady.

    :meth:`see` takes what the cameras see (from the fusion thread),
    :meth:`step` fits one camera (slow: about 0.3 s, for a thread of its own)
    and :meth:`correction` gives the correction to use now. Thread-safe.
    """

    def __init__(self, head: str) -> None:
        self.head = head
        self._lock = threading.Lock()
        self._seen: dict[str, _View] = {}
        self._held: dict[str, _Held] = {}
        self._waiting: dict[str, _Held] = {}
        self._tried: dict[str, float] = {}

    def see(
        self,
        slot: str,
        t: float,
        depth: np.ndarray,
        K: tuple[float, float, float, float],
        T_scene: np.ndarray,
        T_base: np.ndarray,
    ) -> None:
        """A camera's newest frame: ``depth`` with the robot cut out, and the
        camera's uncorrected poses in the scene and on the robot's base."""
        head = slot == self.head
        points = grid_points(
            depth,
            K,
            HEAD_RANGE_M if head else WRIST_RANGE_M,
            HEAD_POINTS if head else WRIST_POINTS,
        )
        view = _View(t, points, np.array(T_scene, float), np.array(T_base, float))
        with self._lock:
            self._seen[slot] = view

    def step(self) -> bool:
        """Fit the wrist camera whose last fit is the oldest. False when no
        camera has a new view to fit."""
        with self._lock:
            head = self._seen.get(self.head)
            due = [
                slot
                for slot, view in self._seen.items()
                if slot != self.head
                and head is not None
                and view.t > self._tried.get(slot, -math.inf)
                and abs(view.t - head.t) <= TOGETHER_S
            ]
            if head is None or not due:
                return False
            slot = min(due, key=lambda s: self._tried.get(s, -math.inf))
            view = self._seen[slot]
            self._tried[slot] = view.t
        fit = line_up(view.points, view.T_scene, head.points, head.T_scene)
        if fit is not None:
            self._take(slot, view, fit)
        return True

    def _take(self, slot: str, view: _View, fit: LinedUp) -> None:
        new = _Held(fit.C, view.T_base, np.median(view.points, axis=0), fit)
        with self._lock:
            if slot not in self._seen:
                return  # forgotten while it was fitted
            now = self._at(slot, view.T_base)
            if _apart(new.C, now, new.middle) <= NEAR_M:
                self._waiting.pop(slot, None)
                step = np.linalg.inv(now) @ new.C
                new.C = now @ _faded(step, BLEND)
                self._held[slot] = new
                return
            before = self._waiting.get(slot)
            if before is not None and _apart(new.C, before.C, new.middle) <= NEAR_M:
                self._waiting.pop(slot, None)
                self._held[slot] = new
            else:
                self._waiting[slot] = new

    def _at(self, slot: str, T_base: np.ndarray) -> np.ndarray:
        held = self._held.get(slot)
        if held is None:
            return np.eye(4)
        moved = np.linalg.inv(held.T_base) @ np.asarray(T_base, float)
        far = max(float(np.linalg.norm(moved[:3, 3])) / HOLD_M, angle(moved) / HOLD_RAD)
        if far <= 1.0:
            return held.C
        return np.eye(4) if far >= 2.0 else _faded(held.C, 2.0 - far)

    def correction(self, slot: str, T_base: np.ndarray) -> np.ndarray | None:
        """The correction for ``slot``'s camera at ``T_base`` on the robot
        (``T_corrected = T_cam @ C``), or None for none."""
        with self._lock:
            if slot not in self._held:
                return None
            C = self._at(slot, T_base)
        return None if np.array_equal(C, np.eye(4)) else C

    def status(self, slot: str) -> dict[str, float] | None:
        """The last accepted fit's numbers, for the scene's status."""
        with self._lock:
            held = self._held.get(slot)
        if held is None:
            return None
        return {
            "movedMm": round(held.fit.moved_mm, 1),
            "beforeMm": round(held.fit.before_mm, 1),
            "afterMm": round(held.fit.after_mm, 1),
        }

    def forget(self, slot: str | None = None) -> None:
        """Drop a camera that went away, or (None) all of them."""
        with self._lock:
            for kept in (self._seen, self._held, self._waiting, self._tried):
                if slot is None:
                    kept.clear()
                else:
                    kept.pop(slot, None)


def _apart(a: np.ndarray, b: np.ndarray, at: np.ndarray) -> float:
    """How far apart two corrections put the point ``at`` (m)."""
    return float(np.linalg.norm(a[:3, :3] @ at + a[:3, 3] - b[:3, :3] @ at - b[:3, 3]))
