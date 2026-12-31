"""The calibration procedure, from two recordings to a package and a file.

1. Fit Recording A: each camera's pose on the robot (the head camera's left
   eye in ``root``, each wrist camera in its arm's last link) and a zero
   offset for each arm joint the views can measure (see :data:`OFFSET_JOINTS`).
2. Lock the fitted values (``locked_A.json``, with A's SHA-256) before
   Recording B is examined.
3. Check Recording B with A's values held fixed (:mod:`.checks`), and fit B
   on its own for the repeatability check.
4. Check the factory intrinsics and head stereo on Recording B, each view
   fitted on its own with the factory values held fixed.
5. Check each arm's accuracy on Recording B: its tool point from the joints
   against where the head camera measures it (:func:`.checks.arm_accuracy`).
6. Write the evidence package; on PASS, the calibration file. Both carry
   the factory intrinsics check's and the arm accuracy check's numbers and
   their PASS or FAIL.

The same code runs on recordings from a robot and from the sim, and on
recordings with or without the wall step (views of the board taped on a wall
in front of the robot): a wall placement enters the fit and the checks as one
more board placement, so the fit sees the arms reaching forward too.
"""

from __future__ import annotations

import dataclasses
import json
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from ..constants import GRIPPER_TIP_OFFSET, is_parcel_gripper
from ..zed import stereo_fit
from .board import Board
from .checks import (
    Outcome,
    ProcedureLimits,
    Rig,
    arm_accuracy,
    camera_errors,
    changed_limits,
    cross_camera,
    fit_stereo,
    intrinsics_validation,
    judge,
    lens_errors,
    level_and_reach,
    level_lines,
    placements,
    reach_poses,
    stereo_change,
    view_counts,
)
from .file import VALID_DAYS, document, due_after, transform_entry, utc_text, write
from .head import CAD_LIMITS, has_angles, head_mount, motorized, mount_pose
from .held import HELD, MIN_VIEWS, agreement, held_views
from .package import PACKAGE_FORMAT, next_id, store_recording, write_json
from .recording import PLACED, Frame, Recording, read
from .solve import CameraSpec, JointFit, Limits, View, solve
from .stance import describe as describe_stance
from .stance import from_metadata as stance_from_metadata

_logger = logging.getLogger(__name__)

# Recording camera -> solver camera (the head is fitted through its left eye).
_SPEC_OF = {
    "head_left": "head",
    "left_wrist": "left_wrist",
    "right_wrist": "right_wrist",
}
_FRAMES = {
    "head": "head_camera_left_optical",
    "left_wrist": "left_wrist_camera_optical",
    "right_wrist": "right_wrist_camera_optical",
}
_WRIST_MOUNTS = {"left_wrist": "left_w2", "right_wrist": "right_w2"}
# How far the head camera may tilt from its own IMU with the gripper step.
HELD_HEAD_LEVEL_DEG = 1.5
# The first placement number of each arm's held boards (held.py).
_HELD_PLACEMENT = {"held_left": 1000, "held_right": 2000}
_LABELS = {
    "head": "Head camera",
    "left_wrist": "Left wrist camera",
    "right_wrist": "Right wrist camera",
}
_CAMERA_OF = {
    "head": "head_left",
    "left_wrist": "left_wrist",
    "right_wrist": "right_wrist",
}
# The arm joints whose zero offset is fitted, by their place in the arm
# (0 is shoulder 1): shoulder 2, shoulder 3, the elbow, wrist 1 and wrist 2.
# Wrist 3 is left out: it turns the wrist camera as a different camera mount
# would.
OFFSET_JOINTS = (1, 2, 3, 4, 5)
# Shoulder 1 is fitted only with both arms. They turn it about one shared
# line, so turning both the same way moves the arms as turning the board and
# the head camera the other way would: the views can't see that part. How far
# the arms are turned from each other they do see: it is fitted as one number
# and split between the arms (_shoulder_1_sign). Left out, it is forced into
# every other joint and the head camera. On a robot freshly zeroed at its end
# stops the arms were 2.5 degrees apart, and fitting it took their error on
# Recording B from 17 and 12 mm to 6.4 mm each.
_SHOULDER_1 = 0
# With a level, each arm's whole turn on the shoulder bar is fitted instead
# of shoulder 1's shared offset (it holds that offset, and the two other ways
# the arm can sit turned), and the axes of the joints with offsets are tilted
# a little: see solve.py. The level is the head camera's IMU when the head
# camera has this many views of the board lying still (on the table or the
# wall) with an IMU reading ...
_MIN_HEAD_LEVEL_VIEWS = 3
# A head camera IMU whose up is this far (degrees) from the drawing's head
# camera is read in the wrong frame (or the robot stands on a slope), so it
# doesn't level the fit.
_MAX_HEAD_IMU_DEG = 10.0
# ... or else both wrist cameras' IMUs, when each has this many.
_MIN_LEVEL_VIEWS = 8
# Head camera views of each board placement the fit uses. The board lies
# still, but one view's noise (and the body's sway as an arm reaches) moves
# the head camera by a centimetre, since it trades sideways shift against
# tilt: on one robot's recordings the arms' error went from 6.8 to 9.2 mm on
# the choice of a single view. Every view would outweigh the wrists' instead.
_HEAD_VIEWS = 5
# Each arm joint's name, by its place in the arm.
_JOINT_LABELS = (
    "shoulder 1",
    "shoulder 2",
    "shoulder 3",
    "elbow",
    "wrist 1",
    "wrist 2",
    "wrist 3",
)


class WrongHeadError(RuntimeError):
    """A recording was made with another head than the robot model has. The
    text is for the operator."""


def mounts_for(tree: Any) -> dict[str, str]:
    """``{solver camera: the link it is fixed to}`` on this robot model."""
    return {"head": head_mount(tree), **_WRIST_MOUNTS}


def _check_head(recording: Recording, tree: Any, label: str) -> None:
    """Refuse a recording that doesn't say where the motorized head looked,
    or one made with it for a robot without it."""
    views = [
        f
        for camera in ("head_left", "head_right")
        for f in recording.frames.get(camera, [])
    ]
    if motorized(tree):
        if not all(has_angles(f.joints) for f in views):
            raise WrongHeadError(
                f"Recording {label} doesn't say where the motorized head looked. "
                "Run Calibrate cameras again."
            )
    elif any(has_angles(f.joints) for f in views):
        raise WrongHeadError(
            f"Recording {label} was made with the motorized head, and it doesn't "
            "answer now. Check the head's power and cable, then try again."
        )


@dataclass
class SessionResult:
    passed: bool
    calibration_id: str
    package: Path
    outcome: Outcome
    mounts: dict[str, np.ndarray]
    file: Path | None
    notes: list[str] = field(default_factory=list)
    # The factory intrinsics check's block (see checks.intrinsics_validation).
    intrinsics: dict[str, Any] = field(default_factory=dict)
    # Fitted joint offsets (rad) by joint name: corrected = reading + offset.
    joint_offsets: dict[str, float] = field(default_factory=dict)
    # The arm accuracy check's block (see checks.arm_accuracy).
    arm_accuracy: dict[str, Any] = field(default_factory=dict)
    # A failed run that replaced a saved passing calibration: that one's ID.
    replaced: str | None = None
    # A failed run that left a saved passing calibration in use: that one's ID.
    kept: str | None = None


def tool_points(tree: Any, gripper: str) -> dict[str, tuple[str, np.ndarray]]:
    """``{side: (frame name, tool point in <side>_w2)}``: the TCP the Axol
    SDK and the recorder use, or the gripper mount for a parcel gripper,
    which has no TCP."""
    out: dict[str, tuple[str, np.ndarray]] = {}
    for side in ("left", "right"):
        mount = f"{side}_gripper"
        if not tree.has_link(mount):
            continue
        pose = tree.fk(f"{side}_w2", mount, {})
        if is_parcel_gripper(gripper):
            out[side] = (mount, pose)
            continue
        tip = np.eye(4)
        tip[:3, 3] = GRIPPER_TIP_OFFSET
        out[side] = (f"{side}_tcp", pose @ tip)
    return out


def specs_for(recording: Recording, tree: Any) -> dict[str, CameraSpec]:
    """The cameras to fit, with the recording's lenses and CAD mounts."""
    specs = {}
    for camera, key in _SPEC_OF.items():
        lens = recording.lenses.get(camera)
        if lens is None or not recording.frames.get(camera):
            continue
        frame, mount = _FRAMES[key], mounts_for(tree)[key]
        specs[key] = CameraSpec(
            key=key,
            label=_LABELS[key],
            frame=frame,
            mount=mount,
            cad=tree.fk(mount, frame, {}),
            lens=lens,
            moves=key != "head",
            cad_limits=CAD_LIMITS if key == "head" and motorized(tree) else None,
        )
    return specs


def joint_labels(
    arm_joints: Mapping[str, Sequence[str]],
) -> dict[str, tuple[str, str]]:
    """``{joint name: (side, "shoulder 2")}`` for every arm joint."""
    return {
        name: (side, _JOINT_LABELS[i])
        for side, names in arm_joints.items()
        for i, name in enumerate(names)
        if i < len(_JOINT_LABELS)
    }


def offset_joints(
    arm_joints: Mapping[str, Sequence[str]],
    sides: Sequence[str],
    mounted: bool = False,
) -> tuple[str, ...]:
    """The joints of ``sides`` whose zero offset is fitted (``mounted``: the
    arms' mount rotations are fitted, and hold shoulder 1's)."""
    arms = [side for side in sides if side in arm_joints]
    joints = (
        (_SHOULDER_1, *OFFSET_JOINTS)
        if len(arms) > 1 and not mounted
        else OFFSET_JOINTS
    )
    return tuple(
        arm_joints[side][i]
        for side in arms
        for i in joints
        if i < len(arm_joints[side])
    )


def _spread_views(frames: Sequence[Frame]) -> list[Frame]:
    """:data:`_HEAD_VIEWS` of a fixed camera's views of each placement, spread
    over the time the board lay there."""
    by_placement: dict[int, list[Frame]] = {}
    for frame in frames:
        by_placement.setdefault(frame.placement, []).append(frame)
    out: list[Frame] = []
    for seen in by_placement.values():
        count = min(_HEAD_VIEWS, len(seen))
        out += [seen[i] for i in np.linspace(0, len(seen) - 1, count).astype(int)]
    return out


def _shoulder_1_sign(tree: Any, pair: Sequence[str]) -> float:
    """The second arm's shoulder 1 offset for each unit of the first's, so
    the two turn the arms apart by as much each: 1 when the joints' axes point
    opposite ways, -1 when they point the same way."""

    def axis(name: str) -> np.ndarray:
        child = next(j.child for j in tree.path("root", _tip(name)) if j.name == name)
        turned = tree.fk("root", child, {name: 0.1})[:3, :3]
        step = turned @ tree.fk("root", child, {name: 0.0})[:3, :3].T
        return np.array(
            [step[2, 1] - step[1, 2], step[0, 2] - step[2, 0], step[1, 0] - step[0, 1]]
        )

    def _tip(name: str) -> str:
        return "left_w2" if name.startswith("left_") else "right_w2"

    return -1.0 if float(axis(pair[0]) @ axis(pair[1])) > 0.0 else 1.0


def head_imu_usable(recording: Recording, tree: Any) -> bool:
    """Whether the head camera's IMU readings in ``recording`` can level the
    fit: there are enough, and up is near where the drawing puts it."""
    seen = [
        f
        for f in recording.frames.get("head_left", [])
        if f.phase in PLACED and f.up is not None
    ]
    if len(seen) < _MIN_HEAD_LEVEL_VIEWS:
        return False
    cad = tree.fk(head_mount(tree), _FRAMES["head"], {})
    mean = np.mean(
        [
            (mount_pose(tree, f.joints) @ cad)[:3, :3] @ (f.up / np.linalg.norm(f.up))
            for f in seen
        ],
        axis=0,
    )
    off = float(np.degrees(np.arccos(np.clip(mean[2] / np.linalg.norm(mean), -1, 1))))
    if off > (CAD_LIMITS[1] if motorized(tree) else _MAX_HEAD_IMU_DEG):
        _logger.warning(
            "The head camera's IMU puts up %.0f degrees from the drawing's; "
            "leveling on the wrist cameras' IMUs instead",
            off,
        )
        return False
    return True


def fit(
    recording: Recording,
    board: Board,
    tree: Any,
    arm_joints: Mapping[str, Sequence[str]] | None = None,
    stance: np.ndarray | None = None,
    held: Sequence[Frame] = (),
) -> tuple[dict[str, np.ndarray], Any]:
    """Each camera's pose in its mount from one recording's views of the
    board lying still: on the table, and on the wall when the recording has
    the wall step. Each placement is a board pose of its own in the fit.

    With ``arm_joints``, the joint offsets of each arm with a wrist camera are
    fitted too (``solution.joint_offsets``). ``stance`` is up in root as the
    robot stood (``stance.py``); None takes the robot as standing straight.

    ``held`` are the head camera's views of the board clamped in a gripper
    (phase ``held_left`` or ``held_right``, the arm's readings in ``joints``;
    one placement per grip, numbered per arm). With them the head camera is held at its CAD
    pose, and they measure each arm's turn on the shoulder bar against it.
    """
    specs = specs_for(recording, tree)
    held = [f for f in held if f.phase in HELD]
    head_up = "head" in specs and head_imu_usable(recording, tree)
    joints = None
    if arm_joints:
        sides = [s for s in ("left", "right") if f"{s}_wrist" in specs]

        def level_views(camera: str) -> int:
            return sum(
                1
                for f in recording.frames.get(camera, [])
                if f.phase in PLACED and f.up is not None
            )

        leveled = len(sides) == 2 and (
            head_up or all(level_views(f"{s}_wrist") >= _MIN_LEVEL_VIEWS for s in sides)
        )
        names = offset_joints(arm_joints, sides, mounted=leveled)
        pair = tuple(arm_joints[s][_SHOULDER_1] for s in sides)
        at_cad = bool(held) and "head" in specs
        if leveled:
            joints = JointFit(
                tree,
                names,
                mounts=pair,
                level=True,
                axes=names,
                stance=stance,
                head_at_cad=at_cad,
            )
        elif names and len(pair) == 2 and all(n in names for n in pair):
            joints = JointFit(
                tree,
                names,
                shared=pair,
                shared_sign=_shoulder_1_sign(tree, pair),
                head_at_cad=at_cad,
            )
        else:
            joints = JointFit(tree, names, head_at_cad=at_cad) if names else None
    views: list[View] = []
    for camera, key in _SPEC_OF.items():
        if key not in specs:
            continue
        mount = mounts_for(tree)[key]
        still = [f for f in recording.frames.get(camera, []) if f.phase in PLACED]
        if key == "head":
            for frame in _spread_views(still):
                views.append(
                    View(
                        key,
                        frame.placement,
                        mount_pose(tree, frame.joints),
                        frame.detection,
                        up=frame.up if head_up else None,
                    )
                )
            continue
        for frame in still:
            pose = tree.fk("root", mount, frame.joints)
            views.append(
                View(
                    key,
                    frame.placement,
                    pose,
                    frame.detection,
                    joints=frame.joints,
                    up=frame.up,
                )
            )
    if joints is not None and "head" in specs:
        for frame in held:
            link = HELD[frame.phase]
            views.append(
                View(
                    "head",
                    # Apart from the table's placements and the other arm's.
                    _HELD_PLACEMENT[frame.phase] + frame.placement,
                    mount_pose(tree, frame.joints),
                    frame.detection,
                    joints=frame.joints,
                    held=link,
                    held_pose=tree.fk("root", link, frame.joints),
                )
            )
    loose = Limits(
        min_wrist_views=1,
        min_head_views=1,
        min_head_placements=1,
        max_rms_px=1e9,
        max_change_mm=1e9,
        max_change_deg=1e9,
        min_turn_deg=0.0,
    )
    solution = solve(specs, views, board, loose, joints)
    mounts = {
        key: result.transform
        for key, result in solution.cameras.items()
        if result.transform is not None
    }
    return mounts, solution


def _stance(
    recording: Recording,
    fallback: np.ndarray | None,
    label: str,
    progress: Callable[[str], None],
) -> np.ndarray | None:
    """Up in root as the robot stood for ``recording``: the one saved with
    it, else ``fallback``; None takes the robot as standing straight."""
    up = stance_from_metadata(recording.metadata)
    if up is None:
        up = fallback
    if up is not None:
        progress(f"Recording {label}: the robot leans {describe_stance(up)}")
    return up


def board_places(recording: Recording) -> dict[str, int]:
    """``{"table": n, "wall": m}``: how many board placements of each kind
    a recording's views saw (``wall`` only when it has the wall step)."""
    seen: dict[str, set[int]] = {}
    for frames in recording.frames.values():
        for frame in frames:
            if frame.phase in PLACED:
                seen.setdefault(frame.phase, set()).add(frame.placement)
    return {kind: len(seen[kind]) for kind in PLACED if kind in seen}


def _level_limits(limits: ProcedureLimits, held: bool) -> ProcedureLimits:
    """``limits`` for the head camera's level check.

    With the gripper step (``held``) the head camera isn't leveled on its IMU:
    its place comes from the model. The IMU can sit a degree off in the camera,
    so it only has to show that the mount isn't bent. A limit someone set for
    the run stays.
    """
    if not held or limits.head_level_deg != ProcedureLimits.head_level_deg:
        return limits
    return dataclasses.replace(limits, head_level_deg=HELD_HEAD_LEVEL_DEG)


def _gripper_step(recording: Recording) -> bool:
    """Whether the recording has the gripper step."""
    return any(p.kind in HELD for p in recording.phases)


def board_size_check(recording: Recording) -> dict[str, Any] | None:
    """The head camera's board size check saved with ``recording`` (``None``:
    not measured)."""
    text = recording.metadata.get("episode", {}).get("board_size_check")
    if not text:
        return None
    try:
        value = json.loads(text)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def joint_zero_ids(recording: Recording) -> dict[str, str]:
    """``{side: zero ID}``: the joint zeroing each arm was on in a recording
    (empty IDs when the robot had no zeroing record)."""
    meta = recording.metadata.get("joint_zero", {})
    return {side: str(meta.get(f"{side}.zero_id", "")) for side in ("left", "right")}


def run(
    path_a: Path,
    path_b: Path,
    *,
    board: Board,
    tree: Any,
    arm_joints: Mapping[str, list[str]],
    robot_serial: str,
    packages: Path,
    calibration_path: Path | None,
    limits: ProcedureLimits | None = None,
    valid_days: float = VALID_DAYS,
    identity: Mapping[str, Any] | None = None,
    truth: Mapping[str, np.ndarray] | None = None,
    progress: Callable[[str], None] = print,
    keep_recordings: bool = False,
    stance: np.ndarray | None = None,
    measured: tuple[str, str] | None = None,
    keep_passing: bool = False,
) -> SessionResult:
    """Fit A, lock it, check B, write the package and the calibration file.

    A failed calibration is written too (its file says ``fail``). With
    ``keep_passing`` it isn't when the file at ``calibration_path`` already
    holds a usable passing calibration for this robot.

    ``keep_recordings`` leaves the recordings where they are (they belong to
    another package); otherwise they are moved into this one.

    Each recording is leveled on the stance saved with it (``stance.py``);
    ``stance`` stands in for a recording saved without one.

    ``measured`` is ``(calibrated_at, due_at)`` of the calibration these
    recordings were made for, when it is calculated again. The date says which
    arm zeroing the calibration belongs to, so it stays the measurement's.
    """
    limits = limits or ProcedureLimits()
    now = datetime.now(UTC).replace(microsecond=0)
    calibration_id = next_id(robot_serial, now, packages)
    folder = packages / calibration_id
    folder.mkdir(parents=True, exist_ok=False)
    calibrated_at = utc_text(now)
    due_at = due_after(calibrated_at, valid_days)
    if measured is not None:
        calibrated_at = measured[0] or calibrated_at
        due_at = measured[1]

    progress("Reading Recording A")
    rec_a = read(path_a, board, arm_joints=dict(arm_joints), progress=progress)
    _check_head(rec_a, tree, "A")
    link_of = mounts_for(tree)
    stance_a = _stance(rec_a, stance, "A", progress)
    held_a = held_views(rec_a)
    progress("Fitting Recording A")
    mounts_a, solution_a = fit(rec_a, board, tree, arm_joints, stance_a, held=held_a)
    offsets_a = dict(solution_a.joint_offsets)
    arms_a = dict(solution_a.arm_mounts)
    axes_a = dict(solution_a.joint_axes)
    locked = {
        "calibration_id": calibration_id,
        "locked_at": utc_text(datetime.now(UTC)),
        "recording_a_sha256": rec_a.sha256,
        "board": _board_identity(board),
        "mounts": {
            key: transform_entry(link_of[key], _FRAMES[key], value)
            for key, value in mounts_a.items()
        },
        "joint_offsets_rad": offsets_a,
        "arm_mounts": arm_mount_entries(arms_a),
        "joint_axes": axis_entries(axes_a),
        "intrinsics": rec_a.intrinsics,
        "stereo": None if rec_a.stereo is None else rec_a.stereo.tolist(),
        "stance_up": None if stance_a is None else stance_a.tolist(),
        "views_in_gripper": len(held_a),
    }
    locked_sha = write_json(folder / "locked_A.json", locked)
    progress(f"Locked Recording A's values (SHA-256 {locked_sha[:16]})")

    progress("Reading Recording B")
    rec_b = read(path_b, board, arm_joints=dict(arm_joints), progress=progress)
    _check_head(rec_b, tree, "B")
    stereo = rec_a.stereo if rec_a.stereo is not None else np.eye(4)
    rig = Rig(tree, mounts_a, stereo, offsets_a, arms_a, axes_a)
    places = placements(rig, rec_b, board)
    errors_b = camera_errors(rig, rec_b, board, places)
    counts_a = view_counts(rec_a, board)
    counts_b = view_counts(rec_b, board)
    cross_a = cross_camera(rec_a, board, stereo) if "head_right" in rec_a.lenses else {}
    cross_b = cross_camera(rec_b, board, stereo) if "head_right" in rec_b.lenses else {}
    head_pair = "head_right" in rec_a.lenses and "head_right" in rec_b.lenses
    stereo_fits = (
        {
            "factory": stereo,
            "A": fit_stereo(rec_a, board, stereo),
            "B": fit_stereo(rec_b, board, stereo),
        }
        if head_pair
        else None
    )
    progress("Fitting Recording B on its own, for the repeatability check")
    stance_b = _stance(rec_b, stance, "B", progress)
    # Fitted the way Recording A was: with the head camera held at its place in
    # the model or not, the two aren't comparable.
    held_b = held_views(rec_b)
    mounts_b, solution_b = fit(
        rec_b, board, tree, arm_joints, stance_b, held=held_b if held_a else ()
    )
    offsets_b = dict(solution_b.joint_offsets)
    arms_b = dict(solution_b.arm_mounts)
    axes_b = dict(solution_b.joint_axes)
    cad = {key: tree.fk(link_of[key], _FRAMES[key], {}) for key in _FRAMES}
    cameras = [
        c
        for c in ("head_left", "head_right", "left_wrist", "right_wrist")
        if c in rec_b.lenses
    ]
    outcome = judge(
        limits,
        errors_b=errors_b,
        counts_a=counts_a,
        counts_b=counts_b,
        cross_a=cross_a,
        cross_b=cross_b,
        mounts_a=mounts_a,
        mounts_b=mounts_b,
        cad=cad,
        cameras=cameras,
        offsets_a=offsets_a,
        offsets_b=offsets_b,
        joint_labels=joint_labels(arm_joints),
        stereo=stereo_fits,
        arm_mounts_a=arms_a,
        arm_mounts_b=arms_b,
        joint_axes_a=axes_a,
        joint_axes_b=axes_b,
        nominal_axes={n: tree.joints[n].axis for n in axes_a},
        motorized_head=motorized(tree),
    )
    if held_a:
        # Without it B is fitted another way, and the two can't be compared.
        outcome.add(
            "gripper step",
            "all",
            "in A and B" if held_b else "too few views in Recording B",
            f"at least {MIN_VIEWS} views in each gripper, in A and B",
            bool(held_b),
        )
    progress("Checking the factory intrinsics on Recording B")
    lens_b = lens_errors(rec_b, board)
    intrinsics_checks, validation = intrinsics_validation(
        limits, lens_b=lens_b, counts_b=counts_b, cross_b=cross_b, cameras=cameras
    )
    outcome.checks.extend(intrinsics_checks)
    progress("Checking each arm's accuracy on Recording B")
    gripper = str(rec_a.metadata.get("robot", {}).get("gripper") or "")
    arm_checks, accuracy = arm_accuracy(
        limits, rig, rec_b, board, tool_points(tree, gripper)
    )
    outcome.checks.extend(arm_checks)
    progress("Checking the head camera's level and each arm's reach on Recording B")
    level_checks, level = level_and_reach(
        _level_limits(limits, bool(held_a)),
        rig,
        rec_b,
        Rig(tree, cad, stereo),
        reach_poses(tree, [s for s in ("left", "right") if f"{s}_wrist" in mounts_a]),
        other=Rig(tree, mounts_b, stereo, offsets_b, arms_b, axes_b),
        stance=stance_b,
    )
    outcome.checks.extend(level_checks)
    for line in level_lines(level):
        progress(line)
    # The board in each gripper in Recording B: the values from A against
    # what the head camera saw, and the robot model's own for comparison.
    in_gripper = {
        "calibrated": agreement(rig, rec_b, board, held_b),
        "model": agreement(Rig(tree, cad, stereo), rec_b, board, held_b),
    }
    same_mode = rec_a.intrinsics == rec_b.intrinsics
    outcome.add(
        "image mode",
        "all",
        "A and B match" if same_mode else "A and B differ",
        "same as production, same in A and B",
        same_mode,
    )
    missing = [k for k in _FRAMES if k not in mounts_a]
    outcome.add(
        "cameras linked",
        "all",
        "every camera fitted" if not missing else f"not fitted: {', '.join(missing)}",
        "all",
        not missing,
    )
    passed = outcome.passed
    status = "pass" if passed else "fail"

    # The package.
    stored_a = store_recording(
        Path(path_a), folder, "recording_A.mcap", keep=keep_recordings
    )
    stored_b = store_recording(
        Path(path_b), folder, "recording_B.mcap", keep=keep_recordings
    )
    write_json(folder / "corners_A.json", {"recording": "A", "frames": rec_a.corners})
    write_json(folder / "corners_B.json", {"recording": "B", "frames": rec_b.corners})
    entries = [
        transform_entry(
            link_of[key], _FRAMES[key], mounts_a[key], camera_serial=_serial(rec_a, key)
        )
        for key in _FRAMES
        if key in mounts_a
    ]
    zero = joint_zero_ids(rec_a)
    doc = document(
        robot_serial=robot_serial,
        calibration_id=calibration_id,
        calibrated_at=calibrated_at,
        due_at=due_at,
        status=status,
        transforms=entries,
        board=_board_identity(board),
        package=str(folder),
        joint_zero=zero,
        joint_offsets_rad=offsets_a,
        **({"arm_mounts": arm_mount_entries(arms_a)} if arms_a else {}),
        **({"joint_axes": axis_entries(axes_a)} if axes_a else {}),
        intrinsics_validation=validation,
        arm_accuracy=accuracy,
    )
    # A session that fitted nothing has no transforms, so no file to write.
    file_in_package = (
        write(doc, folder / "camera_calibration.json") if entries else None
    )
    notes: list[str] = []
    if truth:
        for key, value in mounts_a.items():
            if key in truth:
                from .checks import change

                mm, deg = change(truth[key], value)
                notes.append(
                    f"{_LABELS[key]}: {mm:.2f} mm and {deg:.3f} degrees from the sim's true mount"
                )
    head_depth = _measure_head_depth(rec_a, rec_b, board, stereo, head_pair, progress)
    size_check = board_size_check(rec_a)
    if size_check and size_check.get("kept"):
        notes.append(
            f"The head camera measured the board's squares at "
            f"{size_check['measured_square_mm']:g} mm. The operator checked the "
            f"board and kept {size_check['square_mm']:g} mm."
        )
    walls = (board_places(rec_a).get("wall", 0), board_places(rec_b).get("wall", 0))
    if any(walls):
        notes.append(
            f"Board places on the wall: {walls[0]} in Recording A, {walls[1]} in "
            "Recording B."
        )
    if held_a:
        notes.append(
            "The board in each gripper measured the arms against the head camera, "
            "with the head camera at its place in the robot model."
        )
        notes += [
            f"Board in the {side} gripper, Recording B: {row['rms_mm']:.1f} mm from "
            f"where the head camera sees it ({in_gripper['model'][side]['rms_mm']:.1f} "
            "mm without the calibration)."
            for side, row in in_gripper["calibrated"].items()
        ]
    elif _gripper_step(rec_a) or _gripper_step(rec_b):
        notes.append(
            "The gripper step has too few views in Recording A, so the calibration "
            "doesn't use it."
        )
    changed = changed_limits(limits)
    if changed:
        notes.append(
            "Changed limits for this run: "
            + ", ".join(
                f"{name} {c['value']} (standard {c['standard']})"
                for name, c in changed.items()
            )
            + "."
        )
    package = {
        "format": PACKAGE_FORMAT,
        "version": 1,
        "result": "PASS" if passed else "FAIL",
        "identity": {
            "robot_serial": robot_serial,
            "calibration_id": calibration_id,
            "calibrated_at": calibrated_at,
            "due_at": due_at,
            "board": _board_identity(board),
            "cameras": _cameras(rec_a),
            "imu": {
                "camera_serial": rec_a.metadata.get("recording", {}).get(
                    "head_imu.serial", ""
                ),
                "frame_id": rec_a.metadata.get("recording", {}).get(
                    "head_imu.frame_id", ""
                ),
            },
            "software_version": rec_a.metadata.get("robot", {}).get(
                "software_version", ""
            ),
            "image_mode": _image_mode(rec_a),
            "joint_zero": {
                **zero,
                "record_sha256": rec_a.metadata.get("joint_zero", {}).get(
                    "file_sha256", ""
                ),
            },
            # Each part's hardware ID and firmware, as Recording A names them.
            "hardware": rec_a.metadata.get("hardware", {}),
            **dict(identity or {}),
        },
        "intrinsics": {
            camera: {
                **data,
                "source": "factory calibration",
                "crop": "none",
                "resize": "none",
                "rotation": "none",
                "binning": "none",
            }
            for camera, data in rec_a.intrinsics.items()
        },
        "intrinsics_validation": validation,
        "arm_accuracy": accuracy,
        "transforms": {
            "convention": (
                "child pose in parent: translation in metres, unit quaternion "
                "x, y, z, w; right-handed; optical frames z forward, x right, y down"
            ),
            "calibrated": entries,
            "verified_factory": [
                transform_entry(
                    "head_camera_left_optical", "head_camera_right_optical", stereo
                )
            ],
            "head_stereo_baseline_mm": float(1000.0 * np.linalg.norm(stereo[:3, 3])),
        },
        "joint_offsets": {
            "convention": (
                "corrected position = reported position + offset, in radians, "
                "by /joint_states name"
            ),
            "fitted": offsets_a,
            "recording_b_alone": offsets_b,
        },
        "arm_mounts": {
            "convention": (
                "each arm's rotation on the shoulder bar, applied after its first "
                "joint's origin (origin @ rotation), by that joint's name; "
                "measured with the board in each gripper when the recordings have "
                "the gripper step; otherwise leveled on the head camera's IMU, or "
                "on the wrist cameras' IMUs when the head camera has none"
            ),
            "fitted": arm_mount_entries(arms_a),
            "recording_b_alone": arm_mount_entries(arms_b),
        },
        "joint_axes": {
            "convention": (
                "each joint's axis as fitted, a unit vector in the joint's own "
                "frame (the URDF's <axis>), by joint name"
            ),
            "fitted": axis_entries(axes_a),
            "recording_b_alone": axis_entries(axes_b),
        },
        "recordings": {
            "A": {
                "file": stored_a.name,
                "recording_id": rec_a.recording_id,
                "sha256": rec_a.sha256,
                "used_for": "fitting",
            },
            "B": {
                "file": stored_b.name,
                "recording_id": rec_b.recording_id,
                "sha256": rec_b.sha256,
                "used_for": (
                    "checking, the factory intrinsics check, the arm accuracy "
                    "check and the repeatability fit"
                ),
            },
        },
        "detected_corners": {"A": "corners_A.json", "B": "corners_B.json"},
        "imu_samples": "the /head/imu topic of each recording",
        "metrics": {
            "per_camera_B": errors_b,
            "lens_only_B": lens_b,
            "views_A": counts_a,
            "views_B": counts_b,
            "board_places_A": board_places(rec_a),
            "board_places_B": board_places(rec_b),
            "level_and_reach_B": level,
            "board_in_gripper_B": in_gripper,
            "views_in_gripper": {"A": len(held_a), "B": len(held_b)},
            "head_pair_A": cross_a,
            "head_pair_B": cross_b,
            "head_stereo": _stereo_metrics(stereo_fits),
            # The correction the 3D scene's depth uses (zed/stereo_fit.py).
            "head_depth": None if head_depth is None else head_depth[1].as_dict(),
            "repeatability": {
                key: dict(
                    zip(
                        ("translation_mm", "rotation_deg"),
                        _change(mounts_a[key], mounts_b[key]),
                        strict=True,
                    )
                )
                for key in mounts_a
                if key in mounts_b
            },
            "arm_mounts_deg": {
                name: {
                    "A": [float(v) for v in np.degrees(_rotvec(value))],
                    "B": [float(v) for v in np.degrees(_rotvec(arms_b[name]))]
                    if name in arms_b
                    else None,
                }
                for name, value in arms_a.items()
            },
            "joint_offsets_deg": {
                name: {
                    "A": float(np.degrees(value)),
                    "B": float(np.degrees(offsets_b[name]))
                    if name in offsets_b
                    else None,
                }
                for name, value in offsets_a.items()
            },
        },
        "checks": [c.as_dict() for c in outcome.checks],
        # Every limit this run changed from the standard ones (empty: none).
        "changed_limits": changed,
        # The head camera's board size check in Recording A (None: not
        # measured): the square size measured, the one set, and whether the
        # operator kept the setting although it didn't match.
        "board_size_check": size_check,
        "statement": (
            f"The calibrated values were fitted on Recording A only and locked at "
            f"{locked['locked_at']} (locked_A.json, SHA-256 {locked_sha}) before "
            "Recording B was examined. Recording B was used only to check them, "
            "to check the factory intrinsics and head stereo with those values "
            "held fixed, to check each arm's accuracy, and for the separate "
            "repeatability fit; its values replace nothing."
        ),
        "calibration_file": file_in_package.name if file_in_package else None,
        "notes": notes,
    }
    write_json(folder / "package.json", package)
    written = None
    replaced = None
    kept = None
    if keep_passing and not passed and calibration_path is not None:
        kept = _saved_pass(calibration_path, robot_serial)
    if entries and calibration_path is not None and kept is None:
        replaced = None if passed else _saved_pass(calibration_path, robot_serial)
        written = write(doc, calibration_path)
        if passed and head_depth is not None:
            stereo_fit.save(
                *head_depth,
                source=calibration_id,
                directory=calibration_path.parent / stereo_fit.DEFAULT_DIR.name,
            )
    return SessionResult(
        passed,
        calibration_id,
        folder,
        outcome,
        mounts_a,
        written,
        notes,
        validation,
        offsets_a,
        accuracy,
        replaced,
        kept,
    )


def _measure_head_depth(
    rec_a: Recording,
    rec_b: Recording,
    board: Board,
    stereo: np.ndarray,
    head_pair: bool,
    progress: Callable[[str], None],
) -> tuple[stereo_fit.Pair, stereo_fit.Result] | None:
    """The head camera's depth correction from both recordings, or None when
    it can't be measured (its factory calibration then stays in use)."""
    serial = _serial(rec_a, "head")
    lenses = [rec_a.lenses.get(k) for k in ("head_left", "head_right")]
    if not head_pair or serial is None or None in lenses:
        return None
    if any((e.width, e.height) != stereo_fit.SIZE or e.fisheye for e in lenses):
        return None
    pair = stereo_fit.Pair(
        int(serial), *(stereo_fit.Eye(e.k, e.d) for e in lenses), stereo
    )
    try:
        result = stereo_fit.measure_corners(
            pair,
            rec_a.corners,
            rec_b.corners,
            board.config.squares_x,
            board.config.square_mm / 1000.0,
        )
    except stereo_fit.StereoFitError as exc:
        progress(f"Head camera depth not corrected: {exc}")
        return None
    progress(
        f"Head camera depth: {100 * result.before.distance_error:+.2f}% off with the "
        f"factory calibration, {100 * result.after.distance_error:+.2f}% corrected"
    )
    return pair, result


def _rotvec(rotation: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return Rotation.from_matrix(np.asarray(rotation)).as_rotvec()


def arm_mount_entries(arms: Mapping[str, np.ndarray]) -> dict[str, dict[str, Any]]:
    """The calibration file's ``arm_mounts``: ``{joint: {"rotation_xyzw"}}``."""
    from ..recording.mcap.urdf_tree import quaternion_xyzw

    return {
        name: {"rotation_xyzw": [float(v) for v in quaternion_xyzw(np.asarray(r))]}
        for name, r in sorted(arms.items())
    }


def axis_entries(axes: Mapping[str, np.ndarray]) -> dict[str, list[float]]:
    """The calibration file's ``joint_axes``: ``{joint: [x, y, z]}``."""
    return {
        name: [float(v) for v in np.asarray(a, np.float64)]
        for name, a in sorted(axes.items())
    }


def _saved_pass(path: Path, robot_serial: str) -> str | None:
    """The ID of the passing calibration saved at ``path`` that this robot can
    still use, or ``None`` when there is none."""
    from .file import CalibrationFileError, load

    try:
        saved = load(path)
    except CalibrationFileError:
        return None
    if saved is None or saved.status != "pass":
        return None
    if saved.problem_for(robot_serial or None) is not None:
        return None
    return saved.calibration_id


def _change(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    from .checks import change

    return change(a, b)


def _stereo_metrics(fits: dict[str, np.ndarray | None] | None) -> dict[str, Any]:
    """The head eye-to-eye transforms fitted on A and B, for the package."""
    if fits is None:
        return {}
    out: dict[str, Any] = {
        key: None if value is None else np.asarray(value).tolist()
        for key, value in fits.items()
    }
    a, b, factory = fits.get("A"), fits.get("B"), fits.get("factory")
    if a is not None and b is not None:
        out["A_vs_B"] = stereo_change(a, b)
    if a is not None and factory is not None:
        out["factory_vs_A"] = stereo_change(factory, a)
    return out


def _serial(recording: Recording, key: str) -> int | None:
    meta = recording.metadata.get("recording", {})
    prefix = {
        "head": "head_left",
        "left_wrist": "wrist_left",
        "right_wrist": "wrist_right",
    }[key]
    value = meta.get(f"{prefix}.serial")
    try:
        return int(value) if value not in (None, "") else None
    except ValueError:
        return None


def _cameras(recording: Recording) -> dict[str, Any]:
    meta = recording.metadata.get("recording", {})
    out = {}
    for camera, prefix in (
        ("head_left", "head_left"),
        ("head_right", "head_right"),
        ("left_wrist", "wrist_left"),
        ("right_wrist", "wrist_right"),
    ):
        if f"{prefix}.serial" in meta:
            out[camera] = {
                "serial": meta.get(f"{prefix}.serial"),
                "frame_id": meta.get(f"{prefix}.frame_id"),
            }
    return out


def _image_mode(recording: Recording) -> dict[str, Any]:
    meta = recording.metadata.get("recording", {})
    out = {}
    for prefix in ("head_left", "head_right", "wrist_left", "wrist_right"):
        if f"{prefix}.width" in meta:
            out[prefix] = {
                "width": meta.get(f"{prefix}.width"),
                "height": meta.get(f"{prefix}.height"),
                "fps": meta.get(f"{prefix}.fps"),
                "codec": meta.get("video_codec"),
                "images": meta.get("images"),
                "timestamps": meta.get("clock"),
            }
    return out


def _board_identity(board: Board) -> dict[str, Any]:
    c = board.config
    return {
        "id": c.id,
        "squares": [c.squares_x, c.squares_y],
        "square_mm": c.square_mm,
        "marker_mm": c.marker_mm,
        "dictionary": c.dictionary,
    }


def report(result: SessionResult) -> list[str]:
    """Lines for the operator."""
    lines = [
        f"Calibration {result.calibration_id}: {'PASS' if result.passed else 'FAIL'}.",
    ]
    for check in result.outcome.checks:
        mark = {True: "PASS", False: "FAIL", None: "    "}[check.passed]
        lines.append(
            f"  {mark}  {check.camera}: {check.name}: {check.value} ({check.limit})"
        )
    lines += [f"  {note}" for note in result.notes]
    if result.intrinsics:
        lines.append(
            f"Factory intrinsics and head stereo on Recording B: "
            f"{result.intrinsics.get('result', 'FAIL')}."
        )
    lines.append(f"Evidence package: {result.package}")
    if result.kept is not None:
        lines.append(f"The passing calibration {result.kept} stays in use.")
    if result.file is not None and result.passed:
        lines.append(f"Saved the calibration to {result.file}.")
    elif result.file is not None:
        lines.append(
            f"Saved the failed calibration to {result.file}. To record with it, "
            "turn on Allow failed camera calibration in the recording settings."
        )
        if result.replaced is not None:
            lines.append(
                f"It replaces the passing calibration {result.replaced}. Until a "
                "calibration passes, recordings place the cameras from CAD unless "
                "Allow failed camera calibration is on."
            )
    return lines
