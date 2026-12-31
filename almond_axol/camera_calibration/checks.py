"""The calibration procedure's pass/fail checks.

Recording A is fitted; its values are locked; Recording B is checked with
them held fixed. The lens intrinsics and the head stereo transform are the
cameras' factory values (each camera is calibrated individually at the
factory); the fit finds where each camera sits on the robot.

On Recording B, every corner's error is the distance (native image pixels)
between where it was found and where the locked values put it:

- a view of the board lying on the table (or taped on the wall, with the
  wall step): the board's place is found from B's wrist views with A's
  camera mounts held fixed, then every camera's view of it is predicted
  through the robot's joints and A's mounts (the head's right eye through
  the factory stereo transform);
- a view of the board held in front of the head: the board's pose is found
  from that one image with the factory lens, so the error tests the lens.

The head pair's cross-camera error predicts each eye's corners from the
other eye's view through the factory stereo transform. The repeatability
check fits Recording B on its own and compares it with A; A's values are
never replaced.

The arm accuracy check (:func:`arm_accuracy`) compares each arm's tool
point from its joints with where it is measured on Recording B: the head
camera's two eyes place the board, and each wrist view of it places the wrist
camera and, through its fitted mount, the tool point.

The factory intrinsics check (:func:`intrinsics_validation`) tests each
lens on its own: the board's pose is fitted to each of Recording B's views
separately with the factory lens held fixed, so its errors include no joint
angle or camera mount. With the head pair's cross-camera error it gives the
factory values their own PASS or FAIL.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, fields
from typing import Any

import numpy as np

from .board import Board
from .head import CAD_LIMITS, mount_pose
from .held import HELD
from .optics import Lens
from .poses import Coverage, distinct, in_edge, tilted_views
from .recording import PLACED, Frame, Recording

# The cameras on the arms: their views are predicted through the joints.
WRIST_CAMERAS = ("left_wrist", "right_wrist")


@dataclass
class ProcedureLimits:
    """The procedure's limits (all on Recording B unless named A)."""

    median_px: float = 0.5
    p95_px: float = 2.0
    within_3px: float = 0.95
    edge_p95_px: float = 5.0
    # Anything placed through the arm joints carries the arm's pose error
    # (millimetres, not a fraction of a pixel's worth), so the arm accuracy
    # limits below judge it, and its pixel errors are reported:
    # - the wrist cameras' views: their median and p95 are judged only when
    #   these limits are set; corners within 3 px and edge-region p95 are
    #   always reported;
    # - the head camera's views of the board on the table, which the arms
    #   place: the head's pixel limits above judge only the views of the
    #   board held in front of it, unless head_table_views is set.
    # The factory intrinsics check holds each lens to the limits above.
    wrist_median_px: float | None = None
    wrist_p95_px: float | None = None
    head_table_views: bool = False
    cross_median_px: float = 1.5
    cross_p95_px: float = 5.0
    # Distinct wrist views each arm needs in A (the fit) and B (the check).
    # Refitting a run's A from random subsets of its wrist views moved the
    # wrist cameras' mounts at most 3.6 mm and the joint offsets at most 0.9
    # degrees from the full fit with 14 views; with 10, up to 9.5 mm. The
    # session aims above these (RobotPlan's margins), and a camera still under
    # them is guided by hand, so a run doesn't end short.
    distinct_a: int = 14
    distinct_b: int = 10
    simultaneous_a: int = 10
    simultaneous_b: int = 10
    tilted: int = 4
    coverage_cells: int = 12
    # Each camera mount fitted on A against B fitted on its own. Every mount
    # is placed through the arms (the head's through the board the arms
    # place), so this is reported, and judged only when these are set.
    repeat_deg: float | None = None
    repeat_mm: float | None = None
    # The head camera pair: the right eye's pose in the left, fitted on A's
    # and on B's simultaneous views separately (see fit_stereo), compared
    # with each other. No arm is involved. Episodes keep the factory value.
    stereo_repeat_deg: float = 0.5
    stereo_repeat_mm: float = 2.5
    repeat_baseline_pct: float = 2.0
    # A sanity bound on the fit (not in the procedure): far from CAD means a
    # loose mount or a bad view, not a real offset.
    max_cad_mm: float = 25.0
    max_cad_deg: float = 6.0
    # A sanity bound on each fitted joint offset (not in the procedure): this
    # far means the joint was zeroed at the wrong place.
    max_joint_offset_deg: float = 5.0
    # The same for each arm's turn on the shoulder bar. It holds the arm's
    # shoulder 1 offset and how its mounting sits, and a bracket or a bar a
    # few degrees off is real, so it gets more room than a zero.
    max_arm_mount_deg: float = 8.0
    # The same for each fitted joint axis tilt: this far is a bent arm.
    max_axis_tilt_deg: float = 3.0
    # Arm accuracy (see arm_accuracy): the RMS distance between each arm's
    # tool point from its joints and where the head camera measures it.
    # None reports it without judging; arm_samples is the fewest wrist views
    # a judged arm needs.
    arm_translation_rmse_mm: float | None = 10.0
    arm_rotation_rmse_deg: float | None = 5.0
    arm_samples: int = 10
    # The head camera against its own IMU on Recording B (see level_and_reach):
    # how far the fitted head camera is tilted from level. The torso stands
    # straight, so a tilt this large means the fit is wrong. None reports it.
    head_level_deg: float | None = 0.75


def changed_limits(limits: ProcedureLimits) -> dict[str, dict[str, Any]]:
    """``{name: {"value", "standard"}}`` for every limit that differs from
    the standard :class:`ProcedureLimits`, in declaration order."""
    standard = ProcedureLimits()
    return {
        f.name: {
            "value": getattr(limits, f.name),
            "standard": getattr(standard, f.name),
        }
        for f in fields(ProcedureLimits)
        if getattr(limits, f.name) != getattr(standard, f.name)
    }


@dataclass
class Check:
    name: str
    camera: str
    value: str
    limit: str
    passed: bool | None  # None: reported, not judged

    def as_dict(self) -> dict[str, Any]:
        return {
            "check": self.name,
            "camera": self.camera,
            "value": self.value,
            "limit": self.limit,
            "result": "report"
            if self.passed is None
            else ("pass" if self.passed else "fail"),
        }


@dataclass
class Outcome:
    checks: list[Check] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        judged = [c for c in self.checks if c.passed is not None]
        return bool(judged) and all(c.passed for c in judged)

    def add(
        self, name: str, camera: str, value: str, limit: str, passed: bool | None
    ) -> None:
        self.checks.append(Check(name, camera, value, limit, passed))


def _stats(errors: np.ndarray) -> dict[str, float]:
    if len(errors) == 0:
        return {
            "corners": 0,
            "median_px": math.nan,
            "p95_px": math.nan,
            "rms_px": math.nan,
            "within_3px": math.nan,
        }
    return {
        "corners": int(len(errors)),
        "median_px": float(np.median(errors)),
        "p95_px": float(np.percentile(errors, 95)),
        "rms_px": float(np.sqrt(np.mean(errors**2))),
        "within_3px": float(np.mean(errors <= 3.0)),
    }


def board_pose(lens: Lens, board: Board, frame: Frame) -> np.ndarray | None:
    return lens.board_pose(board.points[frame.detection.ids], frame.detection.pixels)


def _project(
    lens: Lens, camera_in_root: np.ndarray, board_in_root: np.ndarray, pts: np.ndarray
) -> np.ndarray:
    board_in_camera = np.linalg.inv(camera_in_root) @ board_in_root
    return lens.project(pts @ board_in_camera[:3, :3].T + board_in_camera[:3, 3])


def _average(poses: list[np.ndarray]) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    out = np.eye(4)
    out[:3, :3] = (
        Rotation.from_matrix(np.array([p[:3, :3] for p in poses])).mean().as_matrix()
    )
    out[:3, 3] = np.median(np.array([p[:3, 3] for p in poses]), axis=0)
    return out


class Rig:
    """Camera poses in ``root`` from the joints and the locked values."""

    def __init__(
        self,
        tree: Any,
        mounts: Mapping[str, np.ndarray],
        stereo: np.ndarray,
        offsets: Mapping[str, float] | None = None,
        arm_mounts: Mapping[str, np.ndarray] | None = None,
        joint_axes: Mapping[str, np.ndarray] | None = None,
    ) -> None:
        self.tree = tree
        self.mounts = dict(mounts)  # head, left_wrist, right_wrist (camera in mount)
        self.stereo = stereo
        # Joint offsets (rad): corrected position = reading + offset.
        self.offsets = dict(offsets or {})
        # Each arm's rotation on the shoulder bar, by its first joint.
        self.arm_mounts = dict(arm_mounts or {})
        # Joint axes as fitted (unit, in each joint's frame).
        self.joint_axes = dict(joint_axes or {})

    def camera(self, key: str, joints: Mapping[str, float]) -> np.ndarray:
        if key.startswith("head"):
            head = mount_pose(self.tree, joints) @ self.mounts["head"]
            return head @ self.stereo if key == "head_right" else head
        side = key.split("_", 1)[0]
        if self.offsets:
            joints = {n: v + self.offsets.get(n, 0.0) for n, v in joints.items()}
        from .solve import fk_turned

        return (
            fk_turned(
                self.tree,
                "root",
                f"{side}_w2",
                joints,
                self.arm_mounts,
                self.joint_axes,
            )
            @ self.mounts[key]
        )


def placements(
    rig: Rig,
    recording: Recording,
    board: Board,
    cameras: Iterable[str] = ("left_wrist", "right_wrist"),
) -> dict[int, np.ndarray]:
    """Each placement's board pose in root (on the table or the wall), from
    ``cameras``' views with the locked values (refined by least squares over
    all their corners).

    The default, the wrist views, places the board through the arms. The
    head's two eyes place it with no arm involved.
    """
    from scipy.optimize import least_squares

    from .solve import _exp

    out: dict[int, np.ndarray] = {}
    groups: dict[int, list[Frame]] = {}
    for key in cameras:
        for frame in recording.frames.get(key, []):
            if frame.phase in PLACED:
                groups.setdefault(frame.placement, []).append(frame)
    for placement, seen in groups.items():
        # A view whose camera pose isn't finite (a joint reading missing)
        # places the board nowhere: it would turn the average and the fit
        # into NaNs.
        frames = [
            f for f in seen if np.all(np.isfinite(rig.camera(f.camera, f.joints)))
        ]
        guesses = []
        for frame in frames:
            pose = board_pose(recording.lenses[frame.camera], board, frame)
            if pose is not None:
                guesses.append(rig.camera(frame.camera, frame.joints) @ pose)
        if not guesses:
            continue
        start = _average(guesses)

        def residuals(
            x: np.ndarray, frames: list[Frame] = frames, start: np.ndarray = start
        ) -> np.ndarray:
            pose = start.copy()
            pose[:3, :3] = start[:3, :3] @ _exp(x[:3])
            pose[:3, 3] = start[:3, 3] + x[3:]
            res = []
            for frame in frames:
                pts = board.points[frame.detection.ids]
                px = _project(
                    recording.lenses[frame.camera],
                    rig.camera(frame.camera, frame.joints),
                    pose,
                    pts,
                )
                res.append((px - frame.detection.pixels).reshape(-1))
            return np.concatenate(res)

        fit = least_squares(residuals, np.zeros(6), loss="huber", f_scale=1.0)
        pose = start.copy()
        pose[:3, :3] = start[:3, :3] @ _exp(fit.x[:3])
        pose[:3, 3] = start[:3, 3] + fit.x[3:]
        out[placement] = pose
    return out


def camera_errors(
    rig: Rig, recording: Recording, board: Board, places: Mapping[int, np.ndarray]
) -> dict[str, dict[str, Any]]:
    """Per camera: corner errors on this recording with the locked values,
    over all its views and, under ``by_phase``, over each kind of view
    (``table``: the board on the table; ``head``: the board held in front of
    the head; ``wall``: the board on the wall, only when there are such
    views)."""
    out: dict[str, dict[str, Any]] = {}
    for key, frames in recording.frames.items():
        lens = recording.lenses.get(key)
        if lens is None:
            continue
        errors: list[np.ndarray] = []
        edge: list[np.ndarray] = []
        kinds = {"table": 0, "head": 0, "wall": 0}
        phase_errors: dict[str, list[np.ndarray]] = {k: [] for k in kinds}
        phase_edge: dict[str, list[np.ndarray]] = {k: [] for k in kinds}
        for frame in frames:
            if frame.phase in HELD:
                continue  # judged by held.agreement
            pts = board.points[frame.detection.ids]
            if frame.phase in PLACED:
                place = places.get(frame.placement)
                if place is None:
                    continue
                px = _project(lens, rig.camera(key, frame.joints), place, pts)
            else:
                pose = board_pose(lens, board, frame)
                if pose is None:
                    continue
                px = lens.project(pts @ pose[:3, :3].T + pose[:3, 3])
            e = np.linalg.norm(px - frame.detection.pixels, axis=1)
            on_edge = e[in_edge(frame.detection.pixels, lens.width, lens.height)]
            errors.append(e)
            edge.append(on_edge)
            kinds[frame.phase] += 1
            phase_errors[frame.phase].append(e)
            phase_edge[frame.phase].append(on_edge)
        stats = _error_stats(errors, edge)
        stats["table_views"] = kinds["table"]
        stats["head_views"] = kinds["head"]
        # A recording without the wall step reads as it always has.
        shown = ("head", "table", "wall") if kinds["wall"] else ("head", "table")
        if kinds["wall"]:
            stats["wall_views"] = kinds["wall"]
        stats["by_phase"] = {
            phase: {
                **_error_stats(phase_errors[phase], phase_edge[phase]),
                "views": kinds[phase],
            }
            for phase in shown
        }
        out[key] = stats
    return out


def _error_stats(
    errors: list[np.ndarray], edge: list[np.ndarray]
) -> dict[str, float | int]:
    """:func:`_stats` over a list of per-view errors, plus edge-region p95."""
    all_e = np.concatenate(errors) if errors else np.zeros(0)
    edge_e = np.concatenate(edge) if edge else np.zeros(0)
    stats: dict[str, float | int] = dict(_stats(all_e))
    stats["edge_corners"] = int(len(edge_e))
    stats["edge_p95_px"] = float(np.percentile(edge_e, 95)) if len(edge_e) else math.nan
    return stats


def view_pose(lens: Lens, points: np.ndarray, pixels: np.ndarray) -> np.ndarray | None:
    """The board's pose in one view with the lens held fixed: the pose whose
    projection best fits the view's corners, in image pixels."""
    from scipy.optimize import least_squares

    from .solve import _exp

    start = lens.board_pose(points, pixels)
    if start is None or len(pixels) < 4:
        return None

    def pose_of(x: np.ndarray) -> np.ndarray:
        pose = start.copy()
        pose[:3, :3] = start[:3, :3] @ _exp(x[:3])
        pose[:3, 3] = start[:3, 3] + x[3:]
        return pose

    def residuals(x: np.ndarray) -> np.ndarray:
        pose = pose_of(x)
        px = lens.project(points @ pose[:3, :3].T + pose[:3, 3])
        return (px - pixels).reshape(-1)

    fit = least_squares(residuals, np.zeros(6), method="lm")
    return pose_of(fit.x)


def lens_errors(recording: Recording, board: Board) -> dict[str, dict[str, Any]]:
    """Per camera: corner errors with the factory lens held fixed and the
    board's pose fitted to each view on its own."""
    out: dict[str, dict[str, Any]] = {}
    for key, frames in recording.frames.items():
        lens = recording.lenses.get(key)
        if lens is None:
            continue
        errors: list[np.ndarray] = []
        edge: list[np.ndarray] = []
        for frame in frames:
            pts = board.points[frame.detection.ids]
            pose = view_pose(lens, pts, frame.detection.pixels)
            if pose is None:
                continue
            px = lens.project(pts @ pose[:3, :3].T + pose[:3, 3])
            e = np.linalg.norm(px - frame.detection.pixels, axis=1)
            errors.append(e)
            edge.append(e[in_edge(frame.detection.pixels, lens.width, lens.height)])
        all_e = np.concatenate(errors) if errors else np.zeros(0)
        edge_e = np.concatenate(edge) if edge else np.zeros(0)
        stats = _stats(all_e)
        stats["views"] = len(errors)
        stats["edge_corners"] = int(len(edge_e))
        stats["edge_p95_px"] = (
            float(np.percentile(edge_e, 95)) if len(edge_e) else math.nan
        )
        out[key] = stats
    return out


def view_counts(recording: Recording, board: Board) -> dict[str, dict[str, Any]]:
    """Per camera: distinct poses, tilted views, image coverage, distances."""
    out: dict[str, dict[str, Any]] = {}
    for key, frames in recording.frames.items():
        lens = recording.lenses.get(key)
        if lens is None:
            continue
        poses = []
        cov = Coverage(lens.width, lens.height)
        for frame in frames:
            pose = board_pose(lens, board, frame)
            if pose is None:
                continue
            poses.append(np.linalg.inv(pose))
            cov.add(frame.detection.pixels)
        distances = [float(np.linalg.norm(p[:3, 3])) for p in poses]
        out[key] = {
            "usable_views": len(frames),
            "distinct_poses": len(distinct(poses)),
            "tilted_views": tilted_views(poses),
            "coverage_cells": len(cov.cells),
            "quadrants": cov.quadrants,
            "centre": cov.centre,
            "edge": cov.edge,
            "nearest_m": min(distances) if distances else math.nan,
            "farthest_m": max(distances) if distances else math.nan,
        }
    return out


def _pairs(
    recording: Recording, within_ns: int = 2_000_000
) -> list[tuple[Frame, Frame]]:
    """Left and right head views of the same moment (stamps within 2 ms)."""
    right = recording.frames.get("head_right", [])
    stamps = np.array([f.stamp_ns for f in right], dtype=np.int64)
    out = []
    for frame in recording.frames.get("head_left", []):
        if not len(stamps):
            break
        i = int(np.argmin(np.abs(stamps - frame.stamp_ns)))
        if abs(int(stamps[i]) - frame.stamp_ns) <= within_ns:
            out.append((frame, right[i]))
    return out


def cross_camera(
    recording: Recording, board: Board, stereo: np.ndarray
) -> dict[str, Any]:
    """Each head eye's corners predicted from the other eye's view, and the
    epipolar residual of the matched corners."""
    left_lens = recording.lenses["head_left"]
    right_lens = recording.lenses["head_right"]
    errors: list[np.ndarray] = []
    epipolar: list[np.ndarray] = []
    pairs = _pairs(recording)
    r, t = stereo[:3, :3], stereo[:3, 3]
    tx = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
    essential = r.T @ tx
    for left, right in pairs:
        for src, dst, src_lens, dst_lens, transform in (
            (left, right, left_lens, right_lens, np.linalg.inv(stereo)),
            (right, left, right_lens, left_lens, stereo),
        ):
            pose = board_pose(src_lens, board, src)
            if pose is None:
                continue
            common, _i, j = np.intersect1d(
                src.detection.ids, dst.detection.ids, return_indices=True
            )
            if len(common) == 0:
                continue
            in_dst = transform @ pose
            pts = board.points[common]
            px = dst_lens.project(pts @ in_dst[:3, :3].T + in_dst[:3, 3])
            errors.append(np.linalg.norm(px - dst.detection.pixels[j], axis=1))
        common, i, j = np.intersect1d(
            left.detection.ids, right.detection.ids, return_indices=True
        )
        if len(common):
            xl = np.c_[left_lens.normalized(left.detection.pixels[i]), np.ones(len(i))]
            xr = np.c_[
                right_lens.normalized(right.detection.pixels[j]), np.ones(len(j))
            ]
            lines = xl @ essential.T
            d = np.abs(np.sum(lines * xr, axis=1)) / np.linalg.norm(
                lines[:, :2], axis=1
            )
            epipolar.append(d * float(right_lens.k[0, 0]))
    e = np.concatenate(errors) if errors else np.zeros(0)
    ep = np.concatenate(epipolar) if epipolar else np.zeros(0)
    return {
        "simultaneous_views": len(pairs),
        "cross_median_px": float(np.median(e)) if len(e) else math.nan,
        "cross_p95_px": float(np.percentile(e, 95)) if len(e) else math.nan,
        "epipolar_median_px": float(np.median(ep)) if len(ep) else math.nan,
        "epipolar_p95_px": float(np.percentile(ep, 95)) if len(ep) else math.nan,
    }


def fit_stereo(
    recording: Recording, board: Board, start: np.ndarray
) -> np.ndarray | None:
    """The right head eye's pose in the left, fitted to this recording's
    simultaneous views of the board with the factory lenses held fixed.

    Each pair's board pose is fitted to each eye's view alone; the transform
    is the one that best predicts each eye's corners from the other eye's
    pose of the board (the cross-camera error, both directions). ``start``
    is the factory value. ``None`` with fewer than 3 usable pairs.
    """
    from scipy.optimize import least_squares

    from .solve import _exp

    left_lens = recording.lenses.get("head_left")
    right_lens = recording.lenses.get("head_right")
    if left_lens is None or right_lens is None:
        return None
    data = []
    for left, right in _pairs(recording):
        common, i, j = np.intersect1d(
            left.detection.ids, right.detection.ids, return_indices=True
        )
        if len(common) < 6:
            continue
        in_left = view_pose(
            left_lens, board.points[left.detection.ids], left.detection.pixels
        )
        in_right = view_pose(
            right_lens, board.points[right.detection.ids], right.detection.pixels
        )
        if in_left is None or in_right is None:
            continue
        data.append(
            (
                board.points[common],
                in_left,
                in_right,
                left.detection.pixels[i],
                right.detection.pixels[j],
            )
        )
    if len(data) < 3:
        return None

    def stereo_of(x: np.ndarray) -> np.ndarray:
        out = start.copy()
        out[:3, :3] = start[:3, :3] @ _exp(x[:3])
        out[:3, 3] = start[:3, 3] + x[3:]
        return out

    def residuals(x: np.ndarray) -> np.ndarray:
        stereo = stereo_of(x)
        inverse = np.linalg.inv(stereo)
        res = []
        for pts, in_left, in_right, left_px, right_px in data:
            seen = inverse @ in_left
            res.append(
                (
                    right_lens.project(pts @ seen[:3, :3].T + seen[:3, 3]) - right_px
                ).reshape(-1)
            )
            seen = stereo @ in_right
            res.append(
                (
                    left_lens.project(pts @ seen[:3, :3].T + seen[:3, 3]) - left_px
                ).reshape(-1)
            )
        return np.concatenate(res)

    fit = least_squares(
        residuals, np.zeros(6), loss="huber", f_scale=1.0, x_scale="jac"
    )
    return stereo_of(fit.x)


def stereo_change(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """Two eye-to-eye transforms compared: mm, degrees and baseline change (%
    of ``a``'s baseline)."""
    mm, deg = change(a, b)
    base_a = 1000.0 * float(np.linalg.norm(a[:3, 3]))
    base_b = 1000.0 * float(np.linalg.norm(b[:3, 3]))
    return {
        "translation_mm": mm,
        "rotation_deg": deg,
        "baseline_mm_a": base_a,
        "baseline_mm_b": base_b,
        "baseline_change_pct": 100.0 * abs(base_b - base_a) / base_a
        if base_a
        else math.nan,
    }


def change(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """``(mm, degrees)`` between two poses."""
    r = a[:3, :3].T @ b[:3, :3]
    deg = math.degrees(math.acos(min(1.0, max(-1.0, (np.trace(r) - 1) / 2))))
    return 1000.0 * float(np.linalg.norm(a[:3, 3] - b[:3, 3])), deg


def judge(
    limits: ProcedureLimits,
    *,
    errors_b: Mapping[str, Mapping[str, Any]],
    counts_a: Mapping[str, Mapping[str, Any]],
    counts_b: Mapping[str, Mapping[str, Any]],
    cross_a: Mapping[str, Any],
    cross_b: Mapping[str, Any],
    mounts_a: Mapping[str, np.ndarray],
    mounts_b: Mapping[str, np.ndarray],
    cad: Mapping[str, np.ndarray],
    cameras: Iterable[str],
    offsets_a: Mapping[str, float] | None = None,
    offsets_b: Mapping[str, float] | None = None,
    joint_labels: Mapping[str, tuple[str, str]] | None = None,
    stereo: Mapping[str, np.ndarray | None] | None = None,
    arm_mounts_a: Mapping[str, np.ndarray] | None = None,
    arm_mounts_b: Mapping[str, np.ndarray] | None = None,
    joint_axes_a: Mapping[str, np.ndarray] | None = None,
    joint_axes_b: Mapping[str, np.ndarray] | None = None,
    nominal_axes: Mapping[str, np.ndarray] | None = None,
    motorized_head: bool = False,
) -> Outcome:
    """Every check on Recording B. ``stereo`` holds the head eye-to-eye
    transform: ``factory``, and ``A`` and ``B`` from :func:`fit_stereo`
    (``None`` where it couldn't be fitted). Without it, the head pair's
    transform is the factory value and isn't checked for repeatability."""
    out = Outcome()
    L = limits
    for key in cameras:
        e = errors_b.get(key, {})
        a = counts_a.get(key, {})
        b = counts_b.get(key, {})

        # Views placed through the arm joints are reported, not judged by the
        # pixel limits (see ProcedureLimits.wrist_median_px).
        wrist = key in WRIST_CAMERAS
        phases = e.get("by_phase") or {}
        held_only = not wrist and not L.head_table_views and bool(phases)
        judged = phases.get("head", {}) if held_only else e
        med, p95, w3, edge, rms = (
            _num(judged.get(k))
            for k in ("median_px", "p95_px", "within_3px", "edge_p95_px", "rms_px")
        )
        basis = f" ({judged.get('views', 0)} hand-held views)" if held_only else ""
        max_median = L.wrist_median_px if wrist else L.median_px
        max_p95 = L.wrist_p95_px if wrist else L.p95_px
        out.add(
            "reprojection median",
            key,
            f"{med:.3f} px{basis}",
            "report" if max_median is None else f"<= {max_median} px",
            None if max_median is None else med <= max_median,
        )
        out.add(
            "reprojection p95",
            key,
            f"{p95:.3f} px{basis}",
            "report" if max_p95 is None else f"<= {max_p95} px",
            None if max_p95 is None else p95 <= max_p95,
        )
        out.add(
            "corners within 3 px",
            key,
            f"{100 * w3:.1f}%",
            "report" if wrist else f">= {100 * L.within_3px:g}%",
            None if wrist else w3 >= L.within_3px,
        )
        out.add(
            "edge-region p95",
            key,
            f"{edge:.3f} px ({judged.get('edge_corners', 0)} corners)",
            "report" if wrist else f"<= {L.edge_p95_px} px",
            None
            if wrist
            else bool(judged.get("edge_corners")) and edge <= L.edge_p95_px,
        )
        out.add("reprojection RMS", key, f"{rms:.3f} px", "report", None)
        for phase, where in (("table", "on the table"), ("wall", "on the wall")):
            placed = phases.get(phase, {})
            if held_only and placed.get("views"):
                out.add(
                    f"reprojection {where}, through the arms",
                    key,
                    f"median {_num(placed.get('median_px')):.3f} px, "
                    f"p95 {_num(placed.get('p95_px')):.3f} px "
                    f"({placed['views']} views)",
                    "report",
                    None,
                )
        da, db = int(a.get("distinct_poses", 0)), int(b.get("distinct_poses", 0))
        out.add(
            "distinct poses A / B",
            key,
            f"{da} / {db}",
            f">= {L.distinct_a} / >= {L.distinct_b}",
            da >= L.distinct_a and db >= L.distinct_b,
        )
        tilted = min(int(a.get("tilted_views", 0)), int(b.get("tilted_views", 0)))
        out.add(
            "tilted views",
            key,
            f"{a.get('tilted_views', 0)} / {b.get('tilted_views', 0)}",
            f">= {L.tilted} in each",
            tilted >= L.tilted,
        )
        cells = int(a.get("coverage_cells", 0))
        quads = int(a.get("quadrants", 0))
        out.add(
            "image coverage (A)",
            key,
            f"{cells} of 16 cells, {quads} quadrants",
            f">= {L.coverage_cells} cells, all 4 quadrants",
            cells >= L.coverage_cells and quads == 4,
        )
    for name, data in (("A", cross_a), ("B", cross_b)):
        n = int(data.get("simultaneous_views", 0))
        need = L.simultaneous_a if name == "A" else L.simultaneous_b
        out.add(
            f"simultaneous views ({name})", "head pair", str(n), f">= {need}", n >= need
        )
    cm, cp = (
        cross_b.get("cross_median_px", math.nan),
        cross_b.get("cross_p95_px", math.nan),
    )
    out.add(
        "cross-camera median",
        "head pair",
        f"{cm:.3f} px",
        f"<= {L.cross_median_px} px",
        cm <= L.cross_median_px,
    )
    out.add(
        "cross-camera p95",
        "head pair",
        f"{cp:.3f} px",
        f"<= {L.cross_p95_px} px",
        cp <= L.cross_p95_px,
    )
    out.add(
        "epipolar residual",
        "head pair",
        f"median {cross_b.get('epipolar_median_px', math.nan):.3f} px, p95 {cross_b.get('epipolar_p95_px', math.nan):.3f} px",
        "report",
        None,
    )
    for key in ("head", "left_wrist", "right_wrist"):
        if key not in mounts_a:
            continue
        label = "head camera" if key == "head" else key
        if key in mounts_b:
            mm, deg = change(mounts_a[key], mounts_b[key])
            out.add(
                "repeatability: rotation",
                label,
                f"{deg:.3f} deg",
                "report" if L.repeat_deg is None else f"<= {L.repeat_deg} deg",
                None if L.repeat_deg is None else deg <= L.repeat_deg,
            )
            out.add(
                "repeatability: translation",
                label,
                f"{mm:.2f} mm",
                "report" if L.repeat_mm is None else f"<= {L.repeat_mm} mm",
                None if L.repeat_mm is None else mm <= L.repeat_mm,
            )
        else:
            out.add(
                "repeatability",
                label,
                "B could not be fitted on its own",
                "fit B",
                False,
            )
        mm, deg = change(cad[key], mounts_a[key])
        max_mm, max_deg = L.max_cad_mm, L.max_cad_deg
        if key == "head" and motorized_head:
            # The model's place for this camera is an estimate.
            max_mm, max_deg = max(max_mm, CAD_LIMITS[0]), max(max_deg, CAD_LIMITS[1])
        out.add(
            "distance from CAD",
            label,
            f"{mm:.1f} mm, {deg:.2f} deg",
            f"<= {max_mm} mm, {max_deg} deg",
            mm <= max_mm and deg <= max_deg,
        )
    if stereo is None:
        out.add(
            "repeatability: baseline",
            "head pair",
            "0.00% (factory value, not fitted)",
            f"<= {L.repeat_baseline_pct}%",
            True,
        )
    elif stereo.get("A") is None or stereo.get("B") is None:
        missing = " and ".join(k for k in ("A", "B") if stereo.get(k) is None)
        out.add(
            "repeatability",
            "head pair",
            f"the eye-to-eye transform could not be fitted on {missing}",
            "fit A and B",
            False,
        )
    else:
        d = stereo_change(stereo["A"], stereo["B"])
        out.add(
            "repeatability: rotation",
            "head pair",
            f"{d['rotation_deg']:.3f} deg",
            f"<= {L.stereo_repeat_deg} deg",
            d["rotation_deg"] <= L.stereo_repeat_deg,
        )
        out.add(
            "repeatability: translation",
            "head pair",
            f"{d['translation_mm']:.2f} mm",
            f"<= {L.stereo_repeat_mm} mm",
            d["translation_mm"] <= L.stereo_repeat_mm,
        )
        out.add(
            "repeatability: baseline",
            "head pair",
            f"{d['baseline_change_pct']:.2f}% "
            f"({d['baseline_mm_a']:.2f} mm in A, {d['baseline_mm_b']:.2f} mm in B)",
            f"<= {L.repeat_baseline_pct}%",
            d["baseline_change_pct"] <= L.repeat_baseline_pct,
        )
        factory = stereo.get("factory")
        if factory is not None:
            f = stereo_change(factory, stereo["A"])
            out.add(
                "fitted on A against the factory value",
                "head pair",
                f"{f['translation_mm']:.2f} mm, {f['rotation_deg']:.3f} deg, "
                f"baseline {f['baseline_change_pct']:.2f}%",
                "report",
                None,
            )
    labels = joint_labels or {}
    for name, value in (offsets_a or {}).items():
        side, label = labels.get(name, ("", name))
        deg = math.degrees(value)
        alone = (offsets_b or {}).get(name)
        text = f"{deg:+.2f} deg" + (
            f", {math.degrees(alone):+.2f} deg from B alone"
            if alone is not None
            else ""
        )
        out.add(
            f"joint offset: {label}",
            f"{side} arm" if side else "arm",
            text,
            f"<= {L.max_joint_offset_deg} deg",
            abs(deg) <= L.max_joint_offset_deg,
        )
    for name, rotation in (arm_mounts_a or {}).items():
        side, _label = labels.get(name, ("", name))
        deg = _turn_deg(rotation)
        alone = (arm_mounts_b or {}).get(name)
        text = f"turned {deg:.2f} deg" + (
            f", {_turn_deg(alone):.2f} deg from B alone" if alone is not None else ""
        )
        out.add(
            "arm mount",
            f"{side} arm" if side else "arm",
            text,
            f"<= {L.max_arm_mount_deg} deg",
            deg <= L.max_arm_mount_deg,
        )
    for name, axis in (joint_axes_a or {}).items():
        nominal = (nominal_axes or {}).get(name)
        if nominal is None:
            continue
        side, label = labels.get(name, ("", name))
        deg = _angle_deg(nominal, axis)
        alone = (joint_axes_b or {}).get(name)
        text = f"tilted {deg:.2f} deg" + (
            f", {_angle_deg(nominal, alone):.2f} deg from B alone"
            if alone is not None
            else ""
        )
        out.add(
            f"joint axis: {label}",
            f"{side} arm" if side else "arm",
            text,
            f"<= {L.max_axis_tilt_deg} deg",
            deg <= L.max_axis_tilt_deg,
        )
    return out


def _angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    """The angle between two directions (degrees)."""
    a = np.asarray(a, np.float64) / np.linalg.norm(a)
    b = np.asarray(b, np.float64) / np.linalg.norm(b)
    return math.degrees(math.acos(max(-1.0, min(1.0, float(a @ b)))))


def _turn_deg(rotation: np.ndarray) -> float:
    """How far a rotation turns (degrees)."""
    r = np.asarray(rotation, np.float64)
    return math.degrees(
        math.acos(max(-1.0, min(1.0, (float(np.trace(r)) - 1.0) / 2.0)))
    )


def _num(x: Any) -> float:
    return float(x) if x is not None else math.nan


def _finite(value: Any, digits: int = 4) -> float | None:
    """A JSON-safe number: rounded, or ``None`` for a missing one."""
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return round(out, digits) if math.isfinite(out) else None


def intrinsics_validation(
    limits: ProcedureLimits,
    *,
    lens_b: Mapping[str, Mapping[str, Any]],
    counts_b: Mapping[str, Mapping[str, Any]],
    cross_b: Mapping[str, Any],
    cameras: Iterable[str],
) -> tuple[list[Check], dict[str, Any]]:
    """The factory intrinsics and head stereo check, on Recording B.

    Per camera: the lens on its own (:func:`lens_errors`) against the
    reprojection limits, and B's views (distinct poses, tilted views, image
    coverage). The head pair: the cross-camera error through the factory
    stereo transform. Returns the per-camera checks (the head pair's are
    already among :func:`judge`'s) and the block saved with the calibration.
    """
    L = limits
    checks: list[Check] = []
    per_camera: dict[str, Any] = {}
    for key in cameras:
        e = lens_b.get(key, {})
        b = counts_b.get(key, {})

        def num(name: str, e: Mapping[str, Any] = e) -> float:
            value = e.get(name)
            return float(value) if value is not None else math.nan

        med, p95, w3, edge = (
            num(k) for k in ("median_px", "p95_px", "within_3px", "edge_p95_px")
        )
        edge_n = int(e.get("edge_corners", 0))
        poses = int(b.get("distinct_poses", 0))
        tilted = int(b.get("tilted_views", 0))
        cells, quads = int(b.get("coverage_cells", 0)), int(b.get("quadrants", 0))
        own = [
            Check(
                "factory intrinsics: reprojection median",
                key,
                f"{med:.3f} px",
                f"<= {L.median_px} px",
                med <= L.median_px,
            ),
            Check(
                "factory intrinsics: reprojection p95",
                key,
                f"{p95:.3f} px",
                f"<= {L.p95_px} px",
                p95 <= L.p95_px,
            ),
            Check(
                "factory intrinsics: corners within 3 px",
                key,
                f"{100 * w3:.1f}%",
                f">= {100 * L.within_3px:g}%",
                w3 >= L.within_3px,
            ),
            Check(
                "factory intrinsics: edge-region p95",
                key,
                f"{edge:.3f} px ({edge_n} corners)",
                f"<= {L.edge_p95_px} px",
                bool(edge_n) and edge <= L.edge_p95_px,
            ),
            Check(
                "factory intrinsics: distinct poses (B)",
                key,
                str(poses),
                f">= {L.distinct_b}",
                poses >= L.distinct_b,
            ),
            Check(
                "factory intrinsics: tilted views (B)",
                key,
                str(tilted),
                f">= {L.tilted}",
                tilted >= L.tilted,
            ),
            Check(
                "factory intrinsics: image coverage (B)",
                key,
                f"{cells} of 16 cells, {quads} quadrants",
                f">= {L.coverage_cells} cells, all 4 quadrants",
                cells >= L.coverage_cells and quads == 4,
            ),
        ]
        checks += own
        per_camera[key] = {
            "views": int(e.get("views", 0)),
            "distinct_poses": poses,
            "tilted_views": tilted,
            "coverage_cells": cells,
            "quadrants": quads,
            "corners": int(e.get("corners", 0)),
            "median_px": _finite(med),
            "p95_px": _finite(p95),
            "rms_px": _finite(e.get("rms_px")),
            "within_3px": _finite(w3),
            "edge_corners": edge_n,
            "edge_p95_px": _finite(edge),
            "result": "PASS" if all(c.passed for c in own) else "FAIL",
        }
    results = [c["result"] for c in per_camera.values()]
    head_pair: dict[str, Any] | None = None
    if cross_b:
        n = int(cross_b.get("simultaneous_views", 0))
        cm = float(cross_b.get("cross_median_px", math.nan))
        cp = float(cross_b.get("cross_p95_px", math.nan))
        ok = n >= L.simultaneous_b and cm <= L.cross_median_px and cp <= L.cross_p95_px
        head_pair = {
            "simultaneous_views": n,
            "cross_median_px": _finite(cm),
            "cross_p95_px": _finite(cp),
            "epipolar_median_px": _finite(cross_b.get("epipolar_median_px")),
            "epipolar_p95_px": _finite(cross_b.get("epipolar_p95_px")),
            "result": "PASS" if ok else "FAIL",
        }
        results.append(head_pair["result"])
    block: dict[str, Any] = {
        "result": "PASS" if results and all(r == "PASS" for r in results) else "FAIL",
        "recording": "B",
        "method": (
            "The factory intrinsics and head stereo transform are held fixed. "
            "The board's pose is fitted to each view of Recording B on its own, "
            "so each camera's errors test its lens alone. The head pair's error "
            "predicts each eye's corners from the other eye's view of the same "
            "moment through the factory stereo transform."
        ),
        "limits": {
            "median_px": L.median_px,
            "p95_px": L.p95_px,
            "within_3px": L.within_3px,
            "edge_p95_px": L.edge_p95_px,
            "edge_region": "outer 20% of the image",
            "distinct_poses": L.distinct_b,
            "tilted_views": L.tilted,
            "coverage_cells": L.coverage_cells,
            "simultaneous_views": L.simultaneous_b,
            "cross_median_px": L.cross_median_px,
            "cross_p95_px": L.cross_p95_px,
        },
        "cameras": per_camera,
        **({"head_pair": head_pair} if head_pair is not None else {}),
    }
    return checks, block


def arm_accuracy(
    limits: ProcedureLimits,
    rig: Rig,
    recording: Recording,
    board: Board,
    tools: Mapping[str, tuple[str, np.ndarray]],
) -> tuple[list[Check], dict[str, Any]]:
    """Each arm's tool point from its joints against where it is measured,
    on Recording B with A's values held fixed.

    The head camera's two eyes place the board on the table, and on the wall
    when the recording has the wall step and the head camera sees it there,
    with no arm involved (:func:`placements`). Each wrist view's board pose,
    fitted with the factory lens alone (:func:`view_pose`), then gives where
    the wrist camera is, and the camera's fitted mount carries that to the
    tool point. The joints give the other tool pose: the readings plus the
    joint offsets, through the URDF. ``tools`` is ``{side: (frame name, tool
    point in <side>_w2)}``. Every view counts toward the judged numbers; the
    views of the board on the wall (the arm reaching forward) are also given
    on their own, as ``wall``. Returns the per-arm checks and the block saved
    with the calibration (:func:`arm_accuracy_report`).
    """
    places = placements(rig, recording, board, cameras=("head_left", "head_right"))
    stats: dict[str, dict[str, Any]] = {}
    for side, (point, tool) in tools.items():
        key = f"{side}_wrist"
        mount = rig.mounts.get(key)
        lens = recording.lenses.get(key)
        if mount is None or lens is None:
            continue
        # The tool point in the wrist camera's frame.
        in_camera = np.linalg.inv(mount) @ tool
        mm: list[float] = []
        deg: list[float] = []
        wall_mm: list[float] = []
        wall_deg: list[float] = []
        for frame in recording.frames.get(key, []):
            place = places.get(frame.placement)
            if frame.phase not in PLACED or place is None:
                continue
            seen = view_pose(
                lens, board.points[frame.detection.ids], frame.detection.pixels
            )
            if seen is None:
                continue
            measured = place @ np.linalg.inv(seen) @ in_camera
            predicted = rig.camera(key, frame.joints) @ in_camera
            d_mm, d_deg = change(predicted, measured)
            mm.append(d_mm)
            deg.append(d_deg)
            if frame.phase == "wall":
                wall_mm.append(d_mm)
                wall_deg.append(d_deg)
        stats[side] = arm_stats(point, mm, deg)
        if wall_mm:
            stats[side]["wall"] = arm_stats(point, wall_mm, wall_deg)
    return arm_accuracy_report(limits, stats)


def arm_stats(point: str, mm: Iterable[float], deg: Iterable[float]) -> dict[str, Any]:
    """One arm's numbers for :func:`arm_accuracy_report` from its per-view tool
    point errors (mm and degrees)."""
    t = np.asarray(list(mm), dtype=float)
    r = np.asarray(list(deg), dtype=float)
    n = len(t)
    return {
        "measurement_point": point,
        "sample_count": n,
        "translation_rmse_mm": float(np.sqrt(np.mean(t**2))) if n else math.nan,
        "rotation_rmse_deg": float(np.sqrt(np.mean(r**2))) if n else math.nan,
        "translation_p95_mm": float(np.percentile(t, 95)) if n else math.nan,
        "translation_max_mm": float(t.max()) if n else math.nan,
        "rotation_max_deg": float(r.max()) if n else math.nan,
    }


def arm_accuracy_report(
    limits: ProcedureLimits, stats: Mapping[str, Mapping[str, Any]]
) -> tuple[list[Check], dict[str, Any]]:
    """The arm accuracy checks and the ``arm_accuracy`` block, from each
    arm's :func:`arm_stats`.

    Each error is judged only when its limit is set
    (``arm_translation_rmse_mm`` / ``arm_rotation_rmse_deg``); otherwise it is
    reported, and the result is ``MEASURED`` rather than ``PASS`` or ``FAIL``.
    """
    L = limits
    checks: list[Check] = []
    results: dict[str, Any] = {}

    def check(
        name: str,
        side: str,
        value: str,
        unit: str,
        error: float,
        n: int,
        limit: float | None,
    ) -> Check:
        if limit is None:
            return Check(name, f"{side} arm", value, "report", None)
        return Check(
            name,
            f"{side} arm",
            value,
            f"<= {limit} {unit}, >= {L.arm_samples} views",
            n >= L.arm_samples and error <= limit,
        )

    for side, s in stats.items():
        n = int(s["sample_count"])
        t_rmse = float(s["translation_rmse_mm"])
        r_rmse = float(s["rotation_rmse_deg"])
        own = [
            check(
                "arm accuracy: translation RMSE",
                side,
                f"{t_rmse:.2f} mm over {n} views",
                "mm",
                t_rmse,
                n,
                L.arm_translation_rmse_mm,
            ),
            check(
                "arm accuracy: rotation RMSE",
                side,
                f"{r_rmse:.3f} deg over {n} views",
                "deg",
                r_rmse,
                n,
                L.arm_rotation_rmse_deg,
            ),
        ]
        checks += own
        wall = s.get("wall")
        if wall:
            checks.append(
                Check(
                    "arm accuracy on the wall: translation RMSE",
                    f"{side} arm",
                    f"{float(wall['translation_rmse_mm']):.2f} mm, "
                    f"{float(wall['rotation_rmse_deg']):.3f} deg over "
                    f"{int(wall['sample_count'])} views",
                    "report",
                    None,
                )
            )
        results[side] = {
            "coordinate_frame": "root",
            "measurement_point": s["measurement_point"],
            "reference": (
                "The calibration board on the table, placed by the head camera's "
                "two eyes and seen by the wrist camera."
                if not wall
                else "The calibration board on the table and on the wall, placed "
                "by the head camera's two eyes and seen by the wrist camera."
            ),
            "sample_count": n,
            "translation_rmse_mm": _finite(t_rmse, 3),
            "rotation_rmse_deg": _finite(r_rmse, 3),
            "translation_p95_mm": _finite(s.get("translation_p95_mm"), 3),
            "translation_max_mm": _finite(s.get("translation_max_mm"), 3),
            "rotation_max_deg": _finite(s.get("rotation_max_deg"), 3),
            "result": _result(own),
        }
        if wall:
            # The views of the board on the wall alone: the arm reaching
            # forward. Reported, not judged.
            results[side]["wall"] = {
                "sample_count": int(wall["sample_count"]),
                "translation_rmse_mm": _finite(wall["translation_rmse_mm"], 3),
                "rotation_rmse_deg": _finite(wall["rotation_rmse_deg"], 3),
                "translation_max_mm": _finite(wall.get("translation_max_mm"), 3),
            }
    block: dict[str, Any] = {
        # No arm measured: a set limit fails; with none there is no result.
        "result": _result(checks)
        if results
        else (
            "FAIL"
            if L.arm_translation_rmse_mm is not None
            or L.arm_rotation_rmse_deg is not None
            else ""
        ),
        "recording": "B",
        "method": (
            "Wrist camera pose measured from the calibration board, carried to "
            "the tool point by the fitted camera mount, compared with the tool "
            "point from the joints. The joints are the readings plus the joint "
            "offsets, through the URDF. The values were fitted on Recording A "
            "and are checked on Recording B."
        ),
        "limits": {
            "translation_rmse_mm": L.arm_translation_rmse_mm,
            "rotation_rmse_deg": L.arm_rotation_rmse_deg,
            "sample_count": L.arm_samples,
        },
        "results": results,
    }
    return checks, block


def _result(checks: Iterable[Check]) -> str:
    """``PASS`` or ``FAIL`` over the judged checks; ``MEASURED`` when none is
    judged."""
    judged = [c.passed for c in checks if c.passed is not None]
    if not judged:
        return "MEASURED"
    return "PASS" if all(judged) else "FAIL"


# The range (m) at which the head camera's tilt is given as a height: about
# where its view meets the floor on Axol on Jelly with the lift raised.
FLOOR_RANGE_M = 1.5
# The arm poses the reach check looks from (radians, shoulder 1 to wrist 3):
# the Teleop rest pose (teleop/config.py), wrist cameras looking down ...
REST_POSE = {
    "left": (-0.05 * math.pi, 0.0, 0.0, 0.1 * math.pi, 0.0, 0.0, -0.05 * math.pi),
    "right": (0.05 * math.pi, 0.0, 0.0, -0.1 * math.pi, 0.0, 0.0, 0.05 * math.pi),
}
# ... and a forward reach: a point this far ahead of root, out to the arm's
# side and below the shoulder bar (about a 55 cm shelf for Axol on Jelly with
# the lift raised), seen by the wrist camera from this far behind and above.
REACH_POINT = (0.60, 0.12, -0.75)
REACH_CAMERA = (-0.17, 0.0, 0.10)
# A rest pose's shared point: this far along the wrist camera's view.
REST_RANGE_M = 0.5
# The forward reach may miss its camera pose by this much (m); its shared
# point is then on the camera's view as the arm reached it.
REACH_MISS_M = 0.03


def _level_tilt(rotation: np.ndarray, ups: list[np.ndarray]) -> np.ndarray | None:
    """Where root's up is (unit, in root) by a camera's IMU readings, with the
    camera turned by ``rotation`` in root; None without readings."""
    if not ups:
        return None
    mean = np.mean([rotation @ (u / np.linalg.norm(u)) for u in ups], axis=0)
    return mean / np.linalg.norm(mean)


def _angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    return math.degrees(math.acos(float(np.clip(a @ b, -1.0, 1.0))))


def _leveled(up: np.ndarray) -> np.ndarray:
    """The smallest rotation (3x3) that turns ``up`` onto root's z."""
    from scipy.spatial.transform import Rotation

    z = np.array([0.0, 0.0, 1.0])
    axis = np.cross(up, z)
    norm = float(np.linalg.norm(axis))
    if norm < 1e-12:
        return np.eye(3)
    angle = math.atan2(norm, float(up @ z))
    return Rotation.from_rotvec(axis / norm * angle).as_matrix()


def head_floor_offset_mm(head: np.ndarray, up: np.ndarray) -> float:
    """How far up (mm) the head camera at ``head`` (in root) puts the point
    on its optical axis :data:`FLOOR_RANGE_M` away, against where it is when
    the camera is turned level with its IMU's ``up`` (in root)."""
    centre = head[:3, 3]
    point = centre + FLOOR_RANGE_M * head[:3, 2]
    level = centre + _leveled(up) @ (point - centre)
    return 1000.0 * float(point[2] - level[2])


def reach_poses(tree: Any, sides: Iterable[str]) -> dict[str, dict[str, Any]]:
    """``{"<side> <pose>": {"side", "joints", "point"}}``: the rest pose and a
    forward reach for each arm, with the point its wrist camera looks at (in
    root, through the drawing). A reach the arm can't make is left out."""
    from ..synthetic.episode import READY
    from ..synthetic.motion import ArmKinematics
    from .poses import look_at

    kin = ArmKinematics(tree)
    out: dict[str, dict[str, Any]] = {}
    for side in sides:
        names = list(kin.joints.get(side, ()))
        optical = f"{side}_wrist_camera_optical"
        if len(names) != 7 or not tree.has_link(optical):
            continue
        rest = dict(zip(names, REST_POSE[side], strict=True))
        camera = tree.fk("root", optical, rest)
        out[f"{side} rest"] = {
            "side": side,
            "joints": rest,
            "point": camera[:3, 3] + REST_RANGE_M * camera[:3, 2],
        }
        sign = 1.0 if side == "left" else -1.0
        shoulder = tree.fk("root", tree.joints[names[0]].child, {})[:3, 3]
        point = np.array(
            [REACH_POINT[0], sign * REACH_POINT[1], shoulder[2] + REACH_POINT[2]]
        )
        seed = dict(zip(names, READY[side], strict=True))
        tcp_camera = np.linalg.inv(kin.tcp(side, seed)) @ tree.fk("root", optical, seed)
        # The camera's roll about its view is free: the one the arm reaches
        # best.
        best: tuple[float, dict[str, float]] | None = None
        for hint in ((0.0, 1.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0)):
            want = look_at(point + np.asarray(REACH_CAMERA), point, np.array(hint))
            q, err = kin.solve(
                side, want @ np.linalg.inv(tcp_camera), seed, iterations=300
            )
            if best is None or err < best[0]:
                best = (err, q)
        if best is None or best[0] > REACH_MISS_M:
            continue
        q = best[1]
        camera = tree.fk("root", optical, q)
        reach = float(np.linalg.norm(np.asarray(REACH_CAMERA)))
        out[f"{side} forward reach"] = {
            "side": side,
            "joints": q,
            "point": camera[:3, 3] + reach * camera[:3, 2],
        }
    return out


def level_and_reach(
    limits: ProcedureLimits,
    rig: Rig,
    recording: Recording,
    nominal: Rig,
    poses: Mapping[str, Mapping[str, Any]],
    other: Rig | None = None,
    stance: np.ndarray | None = None,
) -> tuple[list[Check], dict[str, Any]]:
    """Whether the fit holds where Recording A didn't look, on Recording B
    with A's values held fixed.

    - **Head camera level.** The fitted head camera should agree with its
      own IMU on where up is: root's ``z`` when the robot stands straight,
      ``stance`` (up in root) when it leans. A tilt shows as a
      floor offset: how far the head camera puts the floor
      :data:`FLOOR_RANGE_M` away up or down (:func:`head_floor_offset_mm`).
      Judged on ``limits.head_level_deg``.
    - **Wrist camera level.** The same for each wrist camera through its arm
      (reported): a wrist IMU that sits turned in its camera, or an arm that
      sags, shows here.
    - **Reach.** For each of ``poses`` (:func:`reach_poses`), a point the
      wrist camera looks at: where the wrist camera puts it against where the
      head camera puts it, with the fitted values, when the robot is as
      drawn (``nominal``). This is how far the calibration moves what the arm
      sees against what the head sees there (reported). With ``other`` (B
      fitted on its own), how far apart the two fits put it.
    """
    checks: list[Check] = []
    block: dict[str, Any] = {"recording": "B", "floor_range_m": FLOOR_RANGE_M}
    # Judged in root turned so the stance's up is z.
    lean = np.eye(3) if stance is None else _leveled(np.asarray(stance, np.float64))
    if stance is not None:
        block["stance_up"] = [round(float(v), 6) for v in stance]

    def ups(key: str) -> list[tuple[Frame, np.ndarray]]:
        return [
            (f, f.up)
            for f in recording.frames.get(key, [])
            if f.phase in PLACED and f.up is not None
        ]

    seen = ups("head_left")
    # Where the motorized head looked (a fixed head ignores it).
    gaze: Mapping[str, float] = seen[0][0].joints if seen else {}
    head = up = None
    if "head" in rig.mounts:
        head = rig.camera("head_left", gaze)
        head[:3, :] = lean @ head[:3, :]
        up = _level_tilt(
            lean,
            [
                rig.camera("head_left", f.joints)[:3, :3] @ (u / np.linalg.norm(u))
                for f, u in seen
            ],
        )
    if up is None or head is None:
        checks.append(
            Check("head camera level", "head_left", "no IMU readings", "report", None)
        )
    else:
        tilt = _angle_deg(up, np.array([0.0, 0.0, 1.0]))
        floor = head_floor_offset_mm(head, up)
        limit = limits.head_level_deg
        checks.append(
            Check(
                "head camera level",
                "head_left",
                f"{tilt:.2f} deg from its IMU, floor {floor:+.0f} mm "
                f"at {FLOOR_RANGE_M:g} m",
                "report" if limit is None else f"<= {limit:g} deg",
                None if limit is None else tilt <= limit,
            )
        )
        block["head"] = {
            "views": len(seen),
            "tilt_deg": round(tilt, 3),
            "floor_offset_mm": round(floor, 1),
        }
    for key in WRIST_CAMERAS:
        if key not in rig.mounts:
            continue
        angles = [
            _angle_deg(
                lean @ rig.camera(key, f.joints)[:3, :3] @ (u / np.linalg.norm(u)),
                np.array([0.0, 0.0, 1.0]),
            )
            for f, u in ups(key)
        ]
        if not angles:
            continue
        median = float(np.median(angles))
        checks.append(
            Check(
                "wrist camera level",
                key,
                f"{median:.2f} deg from its IMU (median of {len(angles)} views)",
                "report",
                None,
            )
        )
        block[key] = {"views": len(angles), "median_tilt_deg": round(median, 3)}

    reach: dict[str, Any] = {}
    for name, pose in poses.items():
        side, q = str(pose["side"]), pose["joints"]
        key = f"{side}_wrist"
        if key not in rig.mounts or "head" not in rig.mounts:
            continue
        point = np.append(np.asarray(pose["point"], np.float64), 1.0)
        in_wrist = np.linalg.inv(nominal.camera(key, q)) @ point
        in_head = np.linalg.inv(nominal.camera("head_left", gaze)) @ point

        def apart(r: Rig, in_wrist=in_wrist, in_head=in_head, key=key, q=q):
            return (
                r.camera(key, q) @ in_wrist - r.camera("head_left", gaze) @ in_head
            )[:3]

        moved = apart(rig)
        row = {
            "point_in_root_m": [round(float(v), 3) for v in point[:3]],
            "wrist_against_head_mm": [round(1000.0 * float(v), 1) for v in moved],
            "distance_mm": round(1000.0 * float(np.linalg.norm(moved)), 1),
        }
        value = f"the calibration moves it {row['distance_mm']:.0f} mm"
        if other is not None and key in other.mounts and "head" in other.mounts:
            spread = 1000.0 * float(np.linalg.norm(moved - apart(other)))
            row["a_and_b_apart_mm"] = round(spread, 1)
            value += f", A and B fitted alone {spread:.0f} mm apart"
        reach[name] = row
        checks.append(
            Check(
                f"wrist view against head camera, {name.split(' ', 1)[1]}",
                f"{side} arm",
                value,
                "report",
                None,
            )
        )
    block["reach"] = reach
    return checks, block


def level_lines(block: Mapping[str, Any]) -> list[str]:
    """The :func:`level_and_reach` numbers as lines for the operator."""
    lines: list[str] = []
    head = block.get("head")
    if head:
        lines.append(
            f"Head camera: {head['tilt_deg']:.2f} degrees from level by its IMU. "
            f"That moves the floor {abs(head['floor_offset_mm']):.0f} mm at "
            f"{block.get('floor_range_m', FLOOR_RANGE_M):g} m."
        )
    for key, label in (("left_wrist", "Left"), ("right_wrist", "Right")):
        wrist = block.get(key)
        if wrist:
            lines.append(
                f"{label} wrist camera: {wrist['median_tilt_deg']:.2f} degrees from "
                "level by its IMU."
            )
    for name, row in block.get("reach", {}).items():
        side, pose = name.split(" ", 1)
        text = (
            f"{side.capitalize()} arm, {pose}: the calibration moves what the wrist "
            f"camera sees {row['distance_mm']:.0f} mm against the head camera."
        )
        if "a_and_b_apart_mm" in row:
            text += f" Recordings A and B agree to {row['a_and_b_apart_mm']:.0f} mm."
        lines.append(text)
    return lines
