"""The arm-camera scan: move the wrist cameras to fill gaps in the 3D scene.

The head camera sees the work area from one place, so the backs of objects,
what's under an overhang and what one object hides behind another stay
unseen. A scan finds those places and moves a wrist camera to look at each,
along moves that keep clear of what the cameras already see.

Planning (:func:`plan_views`)
─────────────────────────────
1. **Gaps.** The scene worker's coverage record (:mod:`almond_axol.scene.coverage`)
   is read for a box of ``CELL`` cells in the torso frame around the arms'
   reach. A *gap* is an unknown cell with a free neighbour: the edge of what
   the cameras have seen through. Gaps below the floor, behind the front of
   the torso, near the arms (whose own pixels are cut from the depth) or out
   of the cameras' reach are left out.
2. **Clusters.** Gaps are binned into ``CLUSTER`` blocks. The fullest blocks
   (``MAX_CLUSTERS``) are where cameras are aimed.
3. **Candidates.** Around each block, wrist-camera positions on a half
   sphere (``DISTANCES`` away, from above and the sides facing the robot)
   look at the block's centre. Each must sit in space the cameras have seen
   to be free.
4. **Scores.** A candidate sees the gaps inside its field of view and depth
   range whose line of sight crosses no surface cell.
5. **Choice.** Greedy: the candidate that sees the most gaps not yet covered,
   if its arm can reach it (``reach``: IK with the scene as obstacles), then
   again for what is left, up to ``MAX_VIEWS`` and while a view adds at least
   ``MIN_GAIN`` of the gaps.

Each view becomes a gripper-tip target: the camera pose times the inverse of
the camera's mount on the tip (``WristCamera.T_tip_cam``).

Running (:class:`ScanJob`)
──────────────────────────
One arm at a time, nearest view first: plan the move with the scene as
obstacles, run it, hold still ``DWELL_S`` (frames taken while an arm moves
are not fused), and go on. After its last view the arm goes back to where it
started. A view whose plan falls short is skipped. Stop move (or
:meth:`ScanJob.stop`) ends the scan where the arms are.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from .planner import Arm, Pose

_logger = logging.getLogger(__name__)

# Coverage cell size the scan reads (m): the record's own.
CELL = 0.04
# How far from a shoulder a gap may be and still be looked at (m).
TARGET_REACH = 1.0
# How far from its shoulder a wrist camera can be placed (m).
CAMERA_REACH = 0.85
# Gaps closer than this to an arm's capsules are its own shadow (m).
ARM_CLEARANCE = 0.12
# Gaps behind this torso-frame x are behind the robot's front (m).
FRONT_X = 0.1
# Gaps lower than this above the scene floor are left out (m).
FLOOR_Z = 0.03
# Block size gaps are grouped into (cells).
CLUSTER = 3
MAX_CLUSTERS = 8
MIN_CLUSTER_GAPS = 3
# Camera distances from a block's centre (m).
DISTANCES = (0.32, 0.45)
# Elevations (deg above the horizontal) and azimuth step of candidate views.
ELEVATIONS = (25.0, 50.0, 75.0)
AZIMUTH_STEP = 45.0
# Share of each field-of-view half-angle a gap must sit inside.
FOV_MARGIN = 0.9
# Farthest a gap counts as seen by a wrist camera (m).
SEE_RANGE = 1.2
MAX_VIEWS = 6
# A view must add at least this share of the gaps (and MIN_GAIN_CELLS).
MIN_GAIN = 0.05
MIN_GAIN_CELLS = 6
# Largest tip error a reachable view may have (m, rad).
REACH_POSITION = 0.015
REACH_ORIENTATION = 0.15
# Seconds a camera holds still at a view.
DWELL_S = 1.5
# Longest a move of the scan may take before the scan gives up on it (s).
MOVE_TIMEOUT_S = 30.0


@dataclass(frozen=True)
class WristCamera:
    """A depth camera on a gripper."""

    arm: Arm
    T_tip_cam: np.ndarray
    """The camera's optical frame (+z ahead, +y down) in the tip frame."""
    fov: tuple[float, float] = (100.0, 70.0)
    """Horizontal and vertical field of view (degrees)."""
    min_range: float = 0.15


@dataclass(frozen=True)
class GapBox:
    """A box of coverage cells, axis-aligned in the torso frame."""

    lo: np.ndarray
    """The box's corner (torso frame, m)."""
    shape: tuple[int, int, int]
    cell: float = CELL

    @property
    def T_torso_box(self) -> np.ndarray:
        T = np.eye(4)
        T[:3, 3] = self.lo
        return T

    def centres(self) -> np.ndarray:
        """``shape + (3,)`` cell centres in the torso frame."""
        idx = np.stack(
            np.meshgrid(*(np.arange(n) for n in self.shape), indexing="ij"), axis=-1
        )
        return self.lo + (idx + 0.5) * self.cell


@dataclass(frozen=True)
class ScanView:
    arm: Arm
    target: Pose
    """The gripper tip's pose (torso frame)."""
    eye: np.ndarray
    look_at: np.ndarray
    gaps: int
    """Gaps this view adds."""


@dataclass
class ViewPlan:
    views: list[ScanView]
    gaps: int
    """Gaps found in the work area."""
    covered: int
    """Of those, the gaps the views see."""
    candidates: int = 0
    timings: dict[str, float] = field(default_factory=dict)


def work_box(shoulders: Sequence[np.ndarray], cell: float = CELL) -> GapBox:
    """The box around both shoulders' reach, ahead of the torso."""
    s = np.asarray(shoulders, np.float64).reshape(-1, 3)
    lo = np.array([FRONT_X, s[:, 1].min() - TARGET_REACH, s[:, 2].min() - TARGET_REACH])
    hi = np.array(
        [
            s[:, 0].max() + TARGET_REACH,
            s[:, 1].max() + TARGET_REACH,
            s[:, 2].max() + 0.4,
        ]
    )
    shape = tuple(int(n) for n in np.ceil((hi - lo) / cell))
    return GapBox(lo, shape, cell)  # type: ignore[arg-type]


def _segment_distance(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distance from each point ``p`` (n, 3) to the nearest of segments a-b (m, 3)."""
    ab = b - a
    ap = p[:, None, :] - a[None, :, :]
    t = np.clip(
        np.einsum("nmk,mk->nm", ap, ab) / np.maximum((ab * ab).sum(1), 1e-12), 0, 1
    )
    closest = a[None] + t[..., None] * ab[None]
    return np.linalg.norm(p[:, None, :] - closest, axis=2).min(axis=1)


def find_gaps(
    states: np.ndarray,
    box: GapBox,
    T_scene_torso: np.ndarray,
    shoulders: Sequence[np.ndarray],
    capsules: Sequence[tuple[np.ndarray, np.ndarray]] = (),
) -> np.ndarray:
    """``(n, 3)`` gap cell centres (torso frame): unknown cells with a free
    neighbour, in reach, above the floor and away from the arms."""
    from ..scene.coverage import FREE, UNKNOWN

    free = states == FREE
    near_free = np.zeros_like(free)
    for axis in range(3):
        for shift in (1, -1):
            rolled = np.roll(free, shift, axis=axis)
            edge = [slice(None)] * 3
            edge[axis] = 0 if shift == 1 else -1
            rolled[tuple(edge)] = False
            near_free |= rolled
    gap = (states == UNKNOWN) & near_free
    centres = box.centres()[gap]
    if centres.size == 0:
        return centres.reshape(0, 3)
    s = np.asarray(shoulders, np.float64).reshape(-1, 3)
    reach = np.linalg.norm(centres[:, None, :] - s[None], axis=2).min(axis=1)
    T = np.asarray(T_scene_torso, np.float64)
    scene_z = centres @ T[2, :3] + T[2, 3]
    keep = (reach <= TARGET_REACH) & (scene_z >= FLOOR_Z) & (centres[:, 0] >= FRONT_X)
    centres = centres[keep]
    if capsules and centres.size:
        a = np.concatenate([np.asarray(c[0]).reshape(-1, 3) for c in capsules])
        b = np.concatenate([np.asarray(c[1]).reshape(-1, 3) for c in capsules])
        centres = centres[_segment_distance(centres, a, b) >= ARM_CLEARANCE]
    return centres


def cluster_gaps(gaps: np.ndarray, cell: float = CELL) -> list[tuple[np.ndarray, int]]:
    """The fullest blocks of gaps: ``(centre, count)``, fullest first."""
    if len(gaps) == 0:
        return []
    block = np.floor(gaps / (cell * CLUSTER)).astype(np.int64)
    keys, inverse, counts = np.unique(
        block, axis=0, return_inverse=True, return_counts=True
    )
    order = np.argsort(-counts)
    out = []
    for i in order[:MAX_CLUSTERS]:
        if counts[i] < MIN_CLUSTER_GAPS:
            break
        out.append((gaps[inverse.ravel() == i].mean(axis=0), int(counts[i])))
    return out


def look_rotation(forward: np.ndarray, roll: float = 0.0) -> np.ndarray:
    """An optical frame (+z ``forward``, +y as close to torso down as it can)."""
    z = forward / np.linalg.norm(forward)
    down = np.array([0.0, 0.0, -1.0])
    y = down - z * float(z @ down)
    if np.linalg.norm(y) < 1e-3:
        # Looking straight up or down: the image's down is toward the robot.
        y = np.array([-1.0, 0.0, 0.0]) - z * float(z[0] * -1.0)
    y /= np.linalg.norm(y)
    x = np.cross(y, z)
    R = np.stack([x, y, z], axis=1)
    if roll:
        c, s = math.cos(roll), math.sin(roll)
        R = R @ np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return R


def _directions(toward_robot: np.ndarray) -> np.ndarray:
    """Unit directions from a block to candidate camera positions: from
    above, and from the sides that face the robot."""
    out = [np.array([0.0, 0.0, 1.0])]
    for el in ELEVATIONS:
        e = math.radians(el)
        for az in np.arange(0.0, 360.0, AZIMUTH_STEP):
            a = math.radians(az)
            d = np.array(
                [math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)]
            )
            if float(d[:2] @ toward_robot[:2]) >= -0.2:
                out.append(d)
    return np.array(out)


def visible(
    eye: np.ndarray,
    R_cam: np.ndarray,
    gaps: np.ndarray,
    states: np.ndarray,
    box: GapBox,
    camera: WristCamera,
) -> np.ndarray:
    """Which gaps a camera at ``eye`` with rotation ``R_cam`` (torso frame)
    sees: in its field of view and range, with no surface cell between."""
    from ..scene.coverage import HIT

    q = (gaps - eye) @ R_cam
    z = q[:, 2]
    tx = math.tan(math.radians(camera.fov[0] / 2)) * FOV_MARGIN
    ty = math.tan(math.radians(camera.fov[1] / 2)) * FOV_MARGIN
    with np.errstate(divide="ignore", invalid="ignore"):
        inside = (
            (z >= camera.min_range)
            & (z <= SEE_RANGE)
            & (np.abs(q[:, 0]) <= tx * z)
            & (np.abs(q[:, 1]) <= ty * z)
        )
    idx = np.flatnonzero(inside)
    if idx.size == 0:
        return inside
    seg = gaps[idx] - eye
    length = np.linalg.norm(seg, axis=1)
    step = box.cell / 2
    # Samples up to a cell and a half short of the gap: the gap's own
    # neighbours may be the surface it hides behind.
    n = int(np.ceil(float(length.max()) / step))
    t = np.arange(1, n + 1) * step
    use = t[None, :] <= (length - 1.5 * box.cell)[:, None]
    pts = eye + (t[None, :, None] / length[:, None, None]) * seg[:, None, :]
    cells = np.floor((pts - box.lo) / box.cell).astype(np.int64)
    in_box = use & np.all((cells >= 0) & (cells < np.array(box.shape)), axis=2)
    blocked = np.zeros(idx.size, dtype=bool)
    if np.any(in_box):
        c = cells[in_box]
        hit = states[c[:, 0], c[:, 1], c[:, 2]] == HIT
        rows = np.nonzero(in_box)[0]
        blocked[np.unique(rows[hit])] = True
    inside[idx[blocked]] = False
    return inside


def plan_views(
    states: np.ndarray,
    box: GapBox,
    T_scene_torso: np.ndarray,
    shoulders: dict[Arm, np.ndarray],
    cameras: Sequence[WristCamera],
    reach: Callable[[Arm, Pose], bool],
    *,
    capsules: Sequence[tuple[np.ndarray, np.ndarray]] = (),
    max_views: int = MAX_VIEWS,
) -> ViewPlan:
    """Choose wrist-camera views that see the most gaps (see the module docs)."""
    from ..scene.coverage import FREE

    started = time.perf_counter()
    gaps = find_gaps(states, box, T_scene_torso, list(shoulders.values()), capsules)
    clusters = cluster_gaps(gaps, box.cell)
    timings = {"gapsMs": (time.perf_counter() - started) * 1e3}
    if not clusters:
        return ViewPlan([], len(gaps), 0, 0, timings)
    shape = np.array(box.shape)

    def free_at(p: np.ndarray) -> bool:
        c = np.floor((p - box.lo) / box.cell).astype(np.int64)
        return bool(np.all((c >= 0) & (c < shape)) and states[tuple(c)] == FREE)

    # (camera, eye, rotation, look_at, seen mask) per candidate.
    candidates: list[
        tuple[WristCamera, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ] = []
    for centre, _count in clusters:
        for camera in cameras:
            shoulder = shoulders[camera.arm]
            toward = shoulder - centre
            for d in _directions(toward):
                for r in DISTANCES:
                    if r < camera.min_range + 0.05:
                        continue
                    eye = centre + r * d
                    if np.linalg.norm(eye - shoulder) > CAMERA_REACH or not free_at(
                        eye
                    ):
                        continue
                    R = look_rotation(centre - eye)
                    seen = visible(eye, R, gaps, states, box, camera)
                    if np.count_nonzero(seen) >= MIN_GAIN_CELLS:
                        candidates.append((camera, eye, R, centre, seen))
    timings["scoreMs"] = (time.perf_counter() - started) * 1e3 - timings["gapsMs"]

    covered = np.zeros(len(gaps), dtype=bool)
    views: list[ScanView] = []
    rejected: set[int] = set()
    need = max(MIN_GAIN_CELLS, int(MIN_GAIN * len(gaps)))
    while len(views) < max_views:
        gains = [
            -1 if i in rejected else int(np.count_nonzero(c[4] & ~covered))
            for i, c in enumerate(candidates)
        ]
        chosen = None
        for i in np.argsort(gains)[::-1]:
            if gains[i] < need:
                break
            camera, eye, R, centre, _seen = candidates[i]
            target = _tip_target(camera, eye, R)
            if reach(camera.arm, target[0]):
                chosen = (int(i), target[0])
                break
            if reach(camera.arm, target[1]):
                chosen = (int(i), target[1])
                break
            rejected.add(int(i))
        if chosen is None:
            break
        i, pose = chosen
        camera, eye, R, centre, seen = candidates[i]
        views.append(ScanView(camera.arm, pose, eye, centre, gains[i]))
        covered |= seen
        rejected.add(i)
    timings["totalMs"] = (time.perf_counter() - started) * 1e3
    return ViewPlan(
        views, len(gaps), int(np.count_nonzero(covered)), len(candidates), timings
    )


def _tip_target(
    camera: WristCamera, eye: np.ndarray, R: np.ndarray
) -> tuple[Pose, Pose]:
    """The tip pose that puts the camera at ``eye`` with rotation ``R``, and
    the same turned half a turn about the camera's axis (either sees the
    same, and one may be easier to reach)."""
    T_tip_cam = np.asarray(camera.T_tip_cam, np.float64)
    T_cam_tip = np.linalg.inv(T_tip_cam)
    out = []
    for roll in (0.0, math.pi):
        T = np.eye(4)
        T[:3, :3] = R if not roll else R @ np.diag([-1.0, -1.0, 1.0])
        T[:3, 3] = eye
        tip = T @ T_cam_tip
        out.append((tip[:3, 3].astype(np.float32), tip[:3, :3].astype(np.float32)))
    return out[0], out[1]


def order_views(
    views: Sequence[ScanView], tips: dict[Arm, np.ndarray]
) -> list[ScanView]:
    """One arm's views after the other's, each arm nearest view first."""
    out: list[ScanView] = []
    for arm in ("left", "right"):
        left = [v for v in views if v.arm == arm]
        at = np.asarray(tips.get(arm, np.zeros(3)), np.float64)
        while left:
            i = int(np.argmin([np.linalg.norm(v.target[0] - at) for v in left]))
            view = left.pop(i)
            out.append(view)
            at = np.asarray(view.target[0], np.float64)
    return out


# -- running -----------------------------------------------------------------


class ScanHost(Protocol):
    """What a scan needs from the page and the scene."""

    def view_plan(self) -> ViewPlan: ...
    def tips(self) -> dict[Arm, Pose]: ...
    def plan(self, arm: Arm, pose: Pose) -> dict[str, Any]: ...
    def execute(self, plan_id: int) -> dict[str, Any]: ...
    def last_execution(self) -> dict[str, Any] | None: ...
    def cancel(self) -> bool: ...


class ScanStopped(Exception):
    """The scan was stopped."""


class ScanJob:
    """Runs a scan on a thread of its own (see the module docs)."""

    def __init__(
        self,
        host: ScanHost,
        *,
        dwell_s: float = DWELL_S,
        move_timeout_s: float = MOVE_TIMEOUT_S,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._host = host
        self._dwell = dwell_s
        self._move_timeout = move_timeout_s
        self._clock = clock
        self._sleep = sleep
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._status: dict[str, Any] = {"state": "planning", "view": 0, "views": 0}
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="arm-scan", daemon=True)
        self._thread.start()

    def join(self, timeout: float | None = None) -> None:
        if self._thread is not None:
            self._thread.join(timeout)

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def stopping(self) -> bool:
        return self._stop.is_set()

    def stop(self) -> None:
        """End the scan; a running move stops where it is."""
        self._stop.set()
        self._host.cancel()

    def status(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._status)

    def _set(self, **fields: Any) -> None:
        with self._lock:
            self._status.update(fields)

    def _run(self) -> None:
        try:
            self._scan()
        except ScanStopped:
            self._set(state="stopped", message="Scan stopped.")
        except Exception as exc:  # noqa: BLE001 - reported to the page
            _logger.exception("scan failed")
            self._set(state="failed", message=str(exc) or "The scan failed.")

    def _check(self) -> None:
        if self._stop.is_set():
            raise ScanStopped

    def _scan(self) -> None:
        plan = self._host.view_plan()
        self._check()
        start = self._host.tips()
        views = order_views(plan.views, {a: p[0] for a, p in start.items()})
        self._set(
            state="moving" if views else "done",
            views=len(views),
            gaps=plan.gaps,
            covered=plan.covered,
            message=None if views else _nothing_message(plan),
        )
        if not views:
            return
        seen = 0
        for i, view in enumerate(views):
            self._check()
            self._set(state="moving", view=i + 1)
            if self._move(view.arm, view.target):
                self._set(state="looking")
                self._wait(self._dwell)
                seen += 1
            last_of_arm = i + 1 == len(views) or views[i + 1].arm != view.arm
            if last_of_arm:
                self._check()
                self._set(state="returning")
                self._move(view.arm, start[view.arm])
        self._set(
            state="done",
            seen=seen,
            message=None if seen else "The arms couldn't reach any of the views.",
        )

    def _move(self, arm: Arm, pose: Pose) -> bool:
        """Plan and run one move; False when the plan falls short."""
        plan = self._host.plan(arm, pose)
        self._check()
        result = plan.get("arms", {}).get(arm, plan)
        if result.get("blocked") or float(result.get("positionError", 0.0)) > 0.03:
            return False
        self._host.execute(int(plan["id"]))
        end = self._clock() + self._move_timeout
        while True:
            self._check()
            last = self._host.last_execution()
            if last is not None and last.get("id") == plan["id"]:
                if last.get("status") != "done":
                    raise ScanStopped
                return True
            if self._clock() > end:
                self._host.cancel()
                raise RuntimeError("A scan move took too long and was stopped.")
            self._sleep(0.05)

    def _wait(self, seconds: float) -> None:
        if self._stop.wait(seconds):
            raise ScanStopped


def _nothing_message(plan: ViewPlan) -> str:
    if plan.gaps == 0:
        return "No gaps to fill within reach of the arms."
    return "The wrist cameras can't reach a view of the gaps."
