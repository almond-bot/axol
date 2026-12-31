"""Where each camera sits, from views of a board that stays still.

The board lies somewhere on the table (a **placement**) while the arms move.
Each view is one camera's detection of the board at one moment, with the pose
of the link the camera is fixed to (its **mount**) at that moment, in the
robot's ``root`` frame:

- a wrist camera's mount is the arm's last link (``<side>_w2``), whose pose
  comes from the joint readings and the URDF;
- the head camera's mount is ``root`` itself, or the last link of the
  motorized head, posed by the head's own readings (``head.py``).

The unknowns are each camera's pose in its mount and each placement's pose in
``root``. One least-squares solve over every view finds them all by
minimising the reprojection error of the board corners, with a robust loss
and one round of rejecting views that disagree with the rest. A placement is
tied to the robot only through wrist views, so the head camera is solved from
placements a wrist camera also saw.

A placement can also be **held**: the board clamped in a gripper while the
head camera watches the arm move it (``View.held``, the link that holds it).
The placement is then the board's pose in that link, and each view puts it
in ``root`` through the arm's readings. These views see the arm itself, not
a camera on it, so they measure what the wrist views can't tell apart: how
the whole arm sits against the head camera, and so where the fingertips are.

With a :class:`JointFit`, the solve also finds a zero offset for some arm
joints (corrected position = reading + offset). A joint that reads a fixed
angle off moves the wrist camera differently in every pose, so without the
offsets no single camera mount fits every view.

It can also find how each arm sits on the shoulder bar: a small rotation of
the whole arm at its first joint (``JointFit.mounts``). The board can't tell
the two arms turned together from the head camera and the board turned the
other way, so that part needs a level: a camera's IMU says where up is in
each view (``View.up``), and with ``JointFit.level`` the solve keeps
``root``'s up on it. Up is ``root``'s ``z`` when the robot stands straight,
or ``JointFit.stance`` when the robot leans and something bolted to its base
measured by how much (the lidar's IMU: see ``stance.py``). A lean taken for
straight turns both arms by the lean. Without the level, only
the shared shoulder 1 offset is fitted (``JointFit.shared``) and the head
camera takes the arms' common tilt.

The head camera's IMU is the level when its views carry one
(``_HEAD_LEVEL_DEG``). The head camera is bolted to the torso, so its IMU
reads root's tilt with nothing in between. A wrist IMU reads it through the
whole arm, and through how the IMU sits in its camera: an error there that
every view shares turns the arms and the head camera together, which the
board can't see. Leveled on the wrist IMUs alone, the head camera takes
most of that turn (a degree of IMU error tilts it most of a degree), and
everything it sees sits tilted against the floor. So with the head camera's
level each wrist IMU's turn in its camera is fitted too (``_IMU_PRIOR_DEG``),
and the wrist IMUs only tell the arms' poses apart. Without a head IMU the
wrist IMUs level the solve on their own.

With the mounts it can also tilt some joints' axes (``JointFit.axes``): an
arm whose joint turns about a line a little off the drawing's moves the
wrist camera differently in each pose, as an offset does. Each tilt is held
close to none (``_AXIS_PRIOR_DEG``): the views only tell some combinations
of them apart, and a small tilt that fits as well is the likelier one. In
this fit the pixels count through a Huber loss and the pulls toward none
count in full, so a strong pull stays strong.

A camera passes when it has enough views, small reprojection error, enough
variety in how its mount turned (wrist cameras), and a result close to CAD
(a result far from CAD means a bad view or a loose mount, not a real offset).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .board import Board, Detection
from .optics import Lens

# A view whose error is this many times the median (or more than the floor)
# is dropped before the final solve.
_OUTLIER_FACTOR = 3.0
_OUTLIER_FLOOR_PX = 2.0
_HUBER_PX = 1.0
# A weak pull of each joint offset toward zero: one pixel of error per degree.
# A joint seen in many views moves hundreds of corners by pixels per degree,
# so this only settles offsets the views barely constrain.
_OFFSET_PRIOR_DEG = 1.0
# A weak pull of each arm's mount rotation toward none, as for the offsets.
_MOUNT_PRIOR_DEG = 1.0
# The pull of each axis tilt toward none: one pixel per this many degrees. A
# wrist view's corners are off by several pixels at the shoulder bar's
# end of the arm, so this keeps a tilt to a few tenths of a degree unless
# many views ask for more.
_AXIS_PRIOR_DEG = 0.05
# Each view's level: one pixel of error per this many degrees between where
# its IMU says up is and root's z. A wrist IMU reads to a few tenths of a
# degree, and the arm's own play moves the camera about as much.
_LEVEL_DEG = 0.5
# The head camera's level, per view. The head camera is bolted to the torso,
# so nothing between its IMU and root bends or reads off: its level is the
# one that holds root's z (see the module docs).
_HEAD_LEVEL_DEG = 0.05
# With the head camera's level, each wrist camera's IMU may sit a little
# turned in its camera: that turn is fitted, held close to none by one pixel
# per this many degrees. Each view's level counts far more, so a turn every
# view agrees on is found.
_IMU_PRIOR_DEG = 1.0
# With JointFit.head_at_cad, the pull of each fixed camera toward its CAD
# pose: one pixel per this many degrees and millimetres. Strong: the head
# camera's place is then taken as known, and held boards measure the arms
# against it.
_HEAD_CAD_DEG = 0.05
_HEAD_CAD_MM = 0.5
# Mount poses kept per set of joint offsets tried (the solver's Jacobian tries
# one offset at a time, so this covers a whole step).
_MOUNT_CACHE = 64


@dataclass(frozen=True)
class CameraSpec:
    """One camera to calibrate."""

    key: str  # "head", "left_wrist", "right_wrist"
    label: str  # "Head camera", for the operator
    frame: str  # its optical frame (the file's child)
    mount: str  # the link it is fixed to (the file's parent)
    cad: np.ndarray  # CAD pose of ``frame`` in ``mount`` (4x4)
    lens: Lens
    serial: int | None = None
    # False for the head camera: no arm carries it.
    moves: bool = True
    # How far (mm, degrees) the result may be from ``cad``, when Limits'
    # numbers don't fit this camera.
    cad_limits: tuple[float, float] | None = None


@dataclass
class View:
    """One camera's detection of the board at one moment."""

    camera: str  # CameraSpec.key
    placement: int
    mount_pose: np.ndarray  # the camera's mount in root (4x4), from the readings
    detection: Detection
    capture: int = -1
    # The joint readings behind ``mount_pose`` (a wrist camera's view), for a
    # solve that fits joint offsets.
    joints: Mapping[str, float] | None = None
    # Up (unit, from gravity) in the camera's optical frame, from its IMU
    # while the view held still; None when it wasn't measured.
    up: np.ndarray | None = None
    # The link holding the board (a held placement: see the module docs),
    # with ``joints`` the readings that place it; None for a board lying
    # still in root.
    held: str | None = None
    # ``held``'s pose in root from the readings (4x4).
    held_pose: np.ndarray | None = None


@dataclass(frozen=True)
class JointFit:
    """Joints whose zero offset the solve fits with the camera mounts.

    ``tree.fk(base, tip, joints)`` gives a link's pose (the URDF). Leave out
    a joint whose offset the views can't tell from something else: the last
    joint before a camera turns it as a different camera mount would.

    ``shared`` names two joints the views only tell apart from each other:
    they are fitted as one number, the first's offset, with the second's that
    number times ``shared_sign``.
    """

    tree: Any
    names: tuple[str, ...]
    shared: tuple[str, str] | None = None
    shared_sign: float = 1.0
    # The arms' first joints whose origin turns as a whole (3 numbers each:
    # the arm's rotation on the shoulder bar, after the joint's origin).
    mounts: tuple[str, ...] = ()
    # Level ``root`` on the views' IMU up (see the module docs).
    level: bool = False
    # Where up is in ``root`` as the robot stands (unit; see the module
    # docs). None: the robot stands straight (root's z).
    stance: np.ndarray | None = None
    # Joints whose axis tilt is fitted (2 numbers each).
    axes: tuple[str, ...] = ()
    # Hold each fixed camera (the head) at its CAD pose, by _HEAD_CAD_DEG and
    # _HEAD_CAD_MM, instead of leveling it on its IMU. Its CAD pose is then
    # the level, and each wrist IMU's turn in its camera is fitted.
    head_at_cad: bool = False


@dataclass
class Limits:
    """What a camera must reach to pass."""

    min_wrist_views: int = 10
    min_head_views: int = 3
    # Board positions the head camera saw (each also seen by a wrist camera).
    # A camera far from the board needs several to pin down sideways shift
    # against tilt.
    min_head_placements: int = 3
    max_rms_px: float = 3.0
    max_change_mm: float = 25.0
    max_change_deg: float = 6.0
    # How far the wrist must turn about its second most varied axis (degrees,
    # standard deviation). Turning about one axis only leaves the mount
    # undetermined along it.
    min_turn_deg: float = 7.0


@dataclass
class CameraResult:
    spec: CameraSpec
    transform: np.ndarray | None
    views: int = 0
    rejected: int = 0
    rms_px: float = float("nan")
    change_mm: float = float("nan")
    change_deg: float = float("nan")
    turn_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    problems: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return self.transform is not None and not self.problems


@dataclass
class Solution:
    cameras: dict[str, CameraResult]
    placements: dict[int, np.ndarray]
    # Per input view: its RMS error (px), NaN if it wasn't used.
    view_rms: list[float]
    # Fitted joint offsets (rad), by joint name; empty without a JointFit.
    joint_offsets: dict[str, float] = field(default_factory=dict)
    # Fitted arm mount rotations (3x3, after the joint's origin), by the
    # arm's first joint; empty unless JointFit.mounts.
    arm_mounts: dict[str, np.ndarray] = field(default_factory=dict)
    # Fitted joint axes (unit, in the joint's frame), by joint; empty unless
    # JointFit.axes.
    joint_axes: dict[str, np.ndarray] = field(default_factory=dict)
    # How each wrist camera's IMU sits turned in its camera (3x3), by camera
    # key; empty unless the head camera's IMU leveled the fit.
    imu_turns: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return bool(self.cameras) and all(c.passed for c in self.cameras.values())


def _exp(rotvec: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return Rotation.from_rotvec(rotvec).as_matrix()


def _log(rotation: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return Rotation.from_matrix(rotation).as_rotvec()


def fk_turned(
    tree: Any,
    base: str,
    tip: str,
    q: Mapping[str, float],
    turns: Mapping[str, np.ndarray] | None = None,
    axes: Mapping[str, np.ndarray] | None = None,
) -> np.ndarray:
    """``tree.fk(base, tip, q)`` with each joint in ``turns`` turned by that
    rotation (3x3) after its origin (``origin @ turn``, then its motion) and
    each revolute joint in ``axes`` turning about that axis (unit, in the
    joint's frame) instead of its own.
    :func:`almond_axol.kinematics.calibrated.offset_origin` bakes the same
    turn into the joint's origin, and the calibrated model writes the axis."""
    if not turns and not axes:
        return tree.fk(base, tip, q)
    from ..recording.mcap.urdf_tree import axis_angle_matrix

    turns, axes = turns or {}, axes or {}
    out = np.eye(4)
    for joint in tree.path(base, tip):
        value = tree.value(joint, q)
        axis = axes.get(joint.name)
        if axis is not None and joint.type in ("revolute", "continuous"):
            step = joint.origin.copy()
            step[:3, :3] = joint.origin[:3, :3] @ axis_angle_matrix(axis, value)
        else:
            step = joint.transform(value)
        turn = turns.get(joint.name)
        if turn is not None:
            extra = np.eye(4)
            extra[:3, :3] = turn
            # transform = origin @ motion: put the turn between them.
            step = joint.origin @ extra @ np.linalg.inv(joint.origin) @ step
        out = out @ step
    return out


def axis_basis(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two unit directions square to ``axis`` and to each other: the two
    ways an axis tilt is measured."""
    a = np.asarray(axis, np.float64) / np.linalg.norm(axis)
    helper = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(a, helper)
    u /= np.linalg.norm(u)
    return u, np.cross(a, u)


def tilted_axis(axis: np.ndarray, tilt: np.ndarray) -> np.ndarray:
    """``axis`` tilted by ``tilt`` (rad, along :func:`axis_basis`)."""
    u, v = axis_basis(axis)
    a = np.asarray(axis, np.float64) / np.linalg.norm(axis)
    out = a + float(tilt[0]) * u + float(tilt[1]) * v
    return out / np.linalg.norm(out)


def rotation_spread(rotations: list[np.ndarray]) -> tuple[float, float, float]:
    """Standard deviation (degrees) of ``rotations`` about their three
    principal axes, largest first."""
    from scipy.spatial.transform import Rotation

    if len(rotations) < 2:
        return (0.0, 0.0, 0.0)
    rot = Rotation.from_matrix(np.asarray(rotations))
    mean = rot.mean()
    vecs = (mean.inv() * rot).as_rotvec()
    cov = vecs.T @ vecs / len(vecs)
    values = np.sqrt(np.clip(np.linalg.eigvalsh(cov), 0.0, None))
    out = np.degrees(np.sort(values)[::-1])
    return (float(out[0]), float(out[1]), float(out[2]))


def _average_pose(poses: list[np.ndarray]) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    out = np.eye(4)
    out[:3, :3] = (
        Rotation.from_matrix(np.asarray([p[:3, :3] for p in poses])).mean().as_matrix()
    )
    out[:3, 3] = np.mean([p[:3, 3] for p in poses], axis=0)
    return out


def _difference(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Translation (mm) and rotation (degrees) between two poses."""
    dt = float(np.linalg.norm(a[:3, 3] - b[:3, 3])) * 1000.0
    r = a[:3, :3].T @ b[:3, :3]
    angle = np.arccos(np.clip((np.trace(r) - 1.0) / 2.0, -1.0, 1.0))
    return dt, float(np.degrees(angle))


@dataclass
class _State:
    """One point of the solve: camera mounts, placements, joint offsets and
    each view's mount pose with those offsets."""

    cams: dict[str, np.ndarray]
    places: dict[int, np.ndarray]
    offsets: dict[str, float]
    mounts: list[np.ndarray]
    turns: dict[str, np.ndarray] = field(default_factory=dict)
    # Axis tilts (rad, along axis_basis of the nominal axis), by joint.
    tilts: dict[str, np.ndarray] = field(default_factory=dict)
    # Each wrist IMU's turn in its camera, by camera key.
    imus: dict[str, np.ndarray] = field(default_factory=dict)
    # Each view's holding link in root (held views), else None.
    holders: list[np.ndarray | None] = field(default_factory=list)


class _Problem:
    """The least-squares problem over the cameras, placements and joint
    offsets in use."""

    def __init__(
        self,
        specs: dict[str, CameraSpec],
        views: list[View],
        board: Board,
        cameras: dict[str, np.ndarray],
        placements: dict[int, np.ndarray],
        joints: JointFit | None = None,
        offsets: Mapping[str, float] | None = None,
        turns: Mapping[str, np.ndarray] | None = None,
        tilts: Mapping[str, np.ndarray] | None = None,
        imus: Mapping[str, np.ndarray] | None = None,
    ) -> None:
        self.specs = specs
        self.views = views
        self.cam_keys = sorted(cameras)
        self.place_keys = sorted(placements)
        self.cam0 = cameras
        self.place0 = placements
        self.points = [board.points[v.detection.ids] for v in views]
        self.joints = joints
        self.joint_keys = tuple(joints.names) if joints is not None else ()
        offsets = offsets or {}
        self.offset0 = np.array([float(offsets.get(n, 0.0)) for n in self.joint_keys])
        # Each joint's offset from the solve's own numbers: one each, but for
        # the two that share one.
        self.spread = np.eye(len(self.joint_keys))
        shared = joints.shared if joints is not None else None
        if joints is not None and shared is not None:
            first, second = (self.joint_keys.index(n) for n in shared)
            self.spread[second, first] = joints.shared_sign
            self.spread = np.delete(self.spread, second, axis=1)
        self.turn_keys = tuple(joints.mounts) if joints is not None else ()
        turns = turns or {}
        self.turn0 = {
            n: np.asarray(turns.get(n, np.eye(3)), np.float64) for n in self.turn_keys
        }
        self.axis_keys = tuple(joints.axes) if joints is not None else ()
        tilts = tilts or {}
        self.tilt0 = {
            n: np.asarray(tilts.get(n, np.zeros(2)), np.float64) for n in self.axis_keys
        }
        self.nominal_axes = {
            n: joints.tree.joints[n].axis for n in self.axis_keys if joints is not None
        }
        # Robust pixels and full-weight pulls (see the module docs), for the
        # fits that turn or tilt the arms.
        self.robust_views = bool(self.turn_keys or self.axis_keys)
        # The views whose mount moves with the fitted joints.
        fitted = set(self.joint_keys) | set(self.turn_keys) | set(self.axis_keys)
        self.moving = [
            i
            for i, v in enumerate(views)
            if joints is not None
            and v.joints is not None
            and specs[v.camera].moves
            and any(n in v.joints for n in fitted)
        ]
        # The held views, whose board rides on the arm's readings.
        self.holding = [
            i
            for i, v in enumerate(views)
            if v.held is not None and v.joints is not None
        ]
        head_at_cad = joints is not None and joints.head_at_cad
        self.level = [
            i
            for i, v in enumerate(views)
            if joints is not None
            and joints.level
            and v.up is not None
            and not (head_at_cad and not specs[v.camera].moves)
        ]
        # The head camera's IMU (or its CAD pose) holds root's z; each wrist
        # IMU's turn in its camera is then fitted (see _IMU_PRIOR_DEG).
        anchored = head_at_cad or any(
            not specs[views[i].camera].moves for i in self.level
        )
        wrists = {views[i].camera for i in self.level if specs[views[i].camera].moves}
        self.imu_keys = tuple(sorted(wrists)) if anchored else ()
        imus = imus or {}
        self.imu0 = {
            k: np.asarray(imus.get(k, np.eye(3)), np.float64) for k in self.imu_keys
        }
        stance = None if joints is None else joints.stance
        self.stance = (
            np.array([0.0, 0.0, 1.0])
            if stance is None
            else np.asarray(stance, np.float64) / np.linalg.norm(stance)
        )
        self._mounts: dict[bytes, tuple[list[np.ndarray], list[np.ndarray | None]]] = {}

    def n_params(self) -> int:
        return (
            6 * (len(self.cam_keys) + len(self.place_keys))
            + self.spread.shape[1]
            + 3 * len(self.turn_keys)
            + 2 * len(self.axis_keys)
            + 3 * len(self.imu_keys)
        )

    def _mount_poses(
        self,
        offsets: np.ndarray,
        turns: Mapping[str, np.ndarray],
        tilts: Mapping[str, np.ndarray] | None = None,
    ) -> tuple[list[np.ndarray], list[np.ndarray | None]]:
        """Each view's mount pose, and each held view's holding link, with
        ``offsets`` added to its readings, the arms turned by ``turns`` on the
        shoulder bar and the axes tilted by ``tilts``."""
        tilts = tilts or {}
        key = (
            offsets.tobytes()
            + b"".join(turns[n].tobytes() for n in self.turn_keys)
            + b"".join(tilts[n].tobytes() for n in self.axis_keys if n in tilts)
        )
        cached = self._mounts.get(key)
        if cached is not None:
            return cached
        out = [v.mount_pose for v in self.views]
        holders: list[np.ndarray | None] = [v.held_pose for v in self.views]
        turned = any(not np.array_equal(t, np.eye(3)) for t in turns.values())
        tilted = any(np.any(t != 0.0) for t in tilts.values())
        axes = {
            n: tilted_axis(self.nominal_axes[n], t)
            for n, t in tilts.items()
            if np.any(t != 0.0)
        }
        if self.joints is not None and (np.any(offsets != 0.0) or turned or tilted):
            add = dict(zip(self.joint_keys, offsets.tolist(), strict=True))
            for i in self.moving:
                view = self.views[i]
                assert view.joints is not None
                q = {n: v + add.get(n, 0.0) for n, v in view.joints.items()}
                out[i] = fk_turned(
                    self.joints.tree,
                    "root",
                    self.specs[view.camera].mount,
                    q,
                    turns,
                    axes,
                )
            for i in self.holding:
                view = self.views[i]
                assert view.joints is not None and view.held is not None
                q = {n: v + add.get(n, 0.0) for n, v in view.joints.items()}
                holders[i] = fk_turned(
                    self.joints.tree, "root", view.held, q, turns, axes
                )
        if len(self._mounts) >= _MOUNT_CACHE:
            self._mounts.clear()
        self._mounts[key] = (out, holders)
        return out, holders

    def unpack(self, x: np.ndarray) -> _State:
        def pose(base: np.ndarray, block: np.ndarray) -> np.ndarray:
            out = base.copy()
            out[:3, :3] = base[:3, :3] @ _exp(block[:3])
            out[:3, 3] = base[:3, 3] + block[3:]
            return out

        cams = {
            key: pose(self.cam0[key], x[6 * i : 6 * i + 6])
            for i, key in enumerate(self.cam_keys)
        }
        n = len(self.cam_keys)
        places = {
            key: pose(self.place0[key], x[6 * (n + j) : 6 * (n + j) + 6])
            for j, key in enumerate(self.place_keys)
        }
        first = 6 * (n + len(self.place_keys))
        last = first + self.spread.shape[1]
        offsets = self.offset0 + self.spread @ x[first:last]
        turns = {
            name: self.turn0[name] @ _exp(x[last + 3 * k : last + 3 * k + 3])
            for k, name in enumerate(self.turn_keys)
        }
        last += 3 * len(self.turn_keys)
        tilts = {
            name: self.tilt0[name] + x[last + 2 * k : last + 2 * k + 2]
            for k, name in enumerate(self.axis_keys)
        }
        last += 2 * len(self.axis_keys)
        imus = {
            key: self.imu0[key] @ _exp(x[last + 3 * k : last + 3 * k + 3])
            for k, key in enumerate(self.imu_keys)
        }
        mounts, holders = self._mount_poses(offsets, turns, tilts)
        return _State(
            cams,
            places,
            dict(zip(self.joint_keys, offsets.tolist(), strict=True)),
            mounts,
            turns,
            tilts,
            imus,
            holders,
        )

    def view_residuals(self, state: _State, i: int) -> np.ndarray:
        view = self.views[i]
        root_cam = state.mounts[i] @ state.cams[view.camera]
        place = state.places[view.placement]
        holder = state.holders[i] if state.holders else None
        if holder is not None:
            place = holder @ place
        cam_board = np.linalg.inv(root_cam) @ place
        pts = self.points[i] @ cam_board[:3, :3].T + cam_board[:3, 3]
        projected = self.specs[view.camera].lens.project(pts)
        return (projected - view.detection.pixels).reshape(-1)

    def residuals(self, x: np.ndarray) -> np.ndarray:
        state = self.unpack(x)
        prior = np.degrees(np.array([state.offsets[n] for n in self.joint_keys])) * (
            _HUBER_PX / _OFFSET_PRIOR_DEG
        )
        turned = [
            np.degrees(_log(state.turns[n])) * (_HUBER_PX / _MOUNT_PRIOR_DEG)
            for n in self.turn_keys
        ]
        tilted = [
            np.degrees(state.tilts[n]) * (_HUBER_PX / _AXIS_PRIOR_DEG)
            for n in self.axis_keys
        ]
        imus = [
            np.degrees(_log(state.imus[k])) * (_HUBER_PX / _IMU_PRIOR_DEG)
            for k in self.imu_keys
        ]
        views = [self.view_residuals(state, i) for i in range(len(self.views))]
        if self.robust_views:
            views = [_huber(r) for r in views]
        return np.concatenate(
            views
            + [prior, *turned, *tilted, *imus, self.level_residuals(state)]
            + self.cad_residuals(state)
        )

    def cad_residuals(self, state: _State) -> list[np.ndarray]:
        """With ``JointFit.head_at_cad``, each fixed camera off its CAD pose
        (degrees and millimetres, scaled to pixels)."""
        if self.joints is None or not self.joints.head_at_cad:
            return []
        out = []
        for key in self.cam_keys:
            spec = self.specs[key]
            if spec.moves:
                continue
            pose = state.cams[key]
            turn = np.degrees(_log(spec.cad[:3, :3].T @ pose[:3, :3]))
            move = (pose[:3, 3] - spec.cad[:3, 3]) * 1000.0
            out.append(turn * (_HUBER_PX / _HEAD_CAD_DEG))
            out.append(move * (_HUBER_PX / _HEAD_CAD_MM))
        return out

    def level_residuals(self, state: _State) -> np.ndarray:
        """Each leveled view's up, in ``root``, off the stance's up (x and y,
        scaled to pixels: see ``_LEVEL_DEG``)."""
        out = []
        for i in self.level:
            view = self.views[i]
            assert view.up is not None
            rotation = (state.mounts[i] @ state.cams[view.camera])[:3, :3]
            up = rotation @ state.imus.get(view.camera, np.eye(3)) @ view.up
            scale = _LEVEL_DEG if self.specs[view.camera].moves else _HEAD_LEVEL_DEG
            out.append(np.degrees(up[:2] - self.stance[:2]) * (_HUBER_PX / scale))
        return np.concatenate(out) if out else np.zeros(0)

    def solve(self) -> _State:
        from scipy.optimize import least_squares

        # The fits that turn or tilt the arms put the Huber loss on the pixels
        # themselves (see the module docs).
        loss = "linear" if self.robust_views else "huber"
        result = least_squares(
            self.residuals,
            np.zeros(self.n_params()),
            loss=loss,
            f_scale=_HUBER_PX,
            x_scale="jac",
            method="trf",
            tr_solver="exact",
            max_nfev=100,
        )
        return self.unpack(result.x)


def _huber(r: np.ndarray) -> np.ndarray:
    """Residuals whose squares are the Huber loss of ``r`` (``_HUBER_PX``)."""
    a = np.abs(r)
    big = np.sign(r) * np.sqrt(np.maximum(2.0 * _HUBER_PX * a - _HUBER_PX**2, 0.0))
    return np.where(a <= _HUBER_PX, r, big)


def _initial(
    specs: dict[str, CameraSpec],
    views: list[View],
    board: Board,
    cameras: dict[str, np.ndarray],
) -> tuple[list[View], dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Views with a board pose, each placement's first estimate, and each
    view's board pose in the camera (by ``id``).

    A placement is estimated from its wrist views (CAD mounts), and a held
    one from the fixed camera's views of it (CAD mount, in the holding link);
    views of a placement neither gave are dropped.
    """
    estimates: dict[int, list[np.ndarray]] = {}
    posed: list[View] = []
    board_in_camera: dict[int, np.ndarray] = {}
    for view in views:
        spec = specs.get(view.camera)
        if spec is None:
            continue
        pose = spec.lens.board_pose(
            board.points[view.detection.ids], view.detection.pixels
        )
        if pose is None:
            continue
        posed.append(view)
        board_in_camera[id(view)] = pose
        if view.held_pose is not None:
            estimates.setdefault(view.placement, []).append(
                np.linalg.inv(view.held_pose)
                @ view.mount_pose
                @ cameras[view.camera]
                @ pose
            )
        elif spec.moves:
            estimates.setdefault(view.placement, []).append(
                view.mount_pose @ cameras[view.camera] @ pose
            )
    placements = {k: _average_pose(v) for k, v in estimates.items()}
    kept = [view for view in posed if view.placement in placements]
    return kept, placements, board_in_camera


def _refine(
    specs: dict[str, CameraSpec],
    views: list[View],
    board: Board,
    cameras: dict[str, np.ndarray],
    placements: dict[int, np.ndarray],
    joints: JointFit | None = None,
    offsets: Mapping[str, float] | None = None,
    turns: Mapping[str, np.ndarray] | None = None,
    tilts: Mapping[str, np.ndarray] | None = None,
    imus: Mapping[str, np.ndarray] | None = None,
) -> tuple[_Problem, _State]:
    """One least-squares solve over ``views``; returns the solved state."""
    problem = _Problem(
        specs,
        views,
        board,
        {k: cameras[k] for k in {v.camera for v in views}},
        {k: placements[k] for k in {v.placement for v in views}},
        joints,
        offsets,
        turns,
        tilts,
        imus,
    )
    return problem, problem.solve()


def solve(
    specs: dict[str, CameraSpec],
    views: list[View],
    board: Board,
    limits: Limits | None = None,
    joints: JointFit | None = None,
) -> Solution:
    """Each camera's pose in its mount, with the pass/fail checks.

    With ``joints``, the named joints' zero offsets are fitted too.
    """
    limits = limits or Limits()
    cameras = {key: spec.cad.copy() for key, spec in specs.items()}
    used, placements, board_in_camera = _initial(specs, views, board, cameras)
    rejected: list[View] = []
    view_rms = {id(v): float("nan") for v in views}
    offsets: dict[str, float] = {n: 0.0 for n in joints.names} if joints else {}
    turns: dict[str, np.ndarray] = (
        {n: np.eye(3) for n in joints.mounts} if joints else {}
    )
    tilts: dict[str, np.ndarray] = (
        {n: np.zeros(2) for n in joints.axes} if joints else {}
    )
    imus: dict[str, np.ndarray] = {}

    # The wrist cameras and placements first; then each fixed camera starts
    # from its own view of those placements. A fixed camera far from the
    # board trades sideways shift against tilt almost freely, so it needs
    # this close start.
    wrist = [v for v in used if specs[v.camera].moves]
    if wrist:
        _problem, state = _refine(
            specs, wrist, board, cameras, placements, joints, offsets, turns, tilts
        )
        cameras.update(state.cams)
        placements.update(state.places)
        offsets.update(state.offsets)
        turns.update(state.turns)
        tilts.update(state.tilts)
    for key, spec in specs.items():
        seen = [
            np.linalg.inv(v.mount_pose)
            @ placements[v.placement]
            @ np.linalg.inv(board_in_camera[id(v)])
            for v in used
            if v.camera == key and not spec.moves and v.held is None
        ]
        if seen:
            cameras[key] = _average_pose(seen)

    for _round in range(2):
        if not used or not placements:
            break
        problem, state = _refine(
            specs, used, board, cameras, placements, joints, offsets, turns, tilts, imus
        )
        cameras.update(state.cams)
        placements.update(state.places)
        offsets.update(state.offsets)
        turns.update(state.turns)
        tilts.update(state.tilts)
        imus.update(state.imus)
        rms = []
        for i, _view in enumerate(used):
            r = problem.view_residuals(state, i).reshape(-1, 2)
            rms.append(float(np.sqrt(np.mean(np.sum(r * r, axis=1)))))
        for view, value in zip(used, rms, strict=True):
            view_rms[id(view)] = value

        # Each camera's views against its own: the head camera's fit to a pixel
        # while an arm's play leaves a wrist camera's at ten, and one cutoff
        # for all would throw the wrist views out. A held board rides on an
        # arm too, so the head camera's views of one are a group of their own.
        def group(view: View) -> tuple[str, bool]:
            return view.camera, view.held is not None

        cutoff = {
            key: max(
                _OUTLIER_FACTOR
                * float(
                    np.median(
                        [r for v, r in zip(used, rms, strict=True) if group(v) == key]
                    )
                ),
                _OUTLIER_FLOOR_PX,
            )
            for key in {group(v) for v in used}
        }
        bad = [
            v for v, value in zip(used, rms, strict=True) if value > cutoff[group(v)]
        ]
        if not bad or _round == 1:
            break
        rejected += bad
        for view in bad:
            view_rms[id(view)] = float("nan")
        dropped = {id(v) for v in bad}
        used = [v for v in used if id(v) not in dropped]

    results: dict[str, CameraResult] = {}
    for key, spec in specs.items():
        mine = [v for v in used if v.camera == key]
        result = CameraResult(
            spec=spec,
            transform=cameras[key] if mine else None,
            views=len(mine),
            rejected=sum(1 for v in rejected if v.camera == key),
        )
        need = limits.min_wrist_views if spec.moves else limits.min_head_views
        if not mine:
            result.problems.append(
                "no usable views of the board"
                if spec.moves
                else "no usable views of the board where a wrist camera also saw it"
            )
            results[key] = result
            continue
        values = [view_rms[id(v)] for v in mine]
        result.rms_px = float(np.sqrt(np.mean(np.square(values))))
        result.change_mm, result.change_deg = _difference(spec.cad, cameras[key])
        if len(mine) < need:
            result.problems.append(f"{len(mine)} views; capture at least {need}")
        places = len({v.placement for v in mine})
        if not spec.moves and places < limits.min_head_placements:
            result.problems.append(
                f"saw the board in {places} place(s); move it to at least "
                f"{limits.min_head_placements} places"
            )
        if result.rms_px > limits.max_rms_px:
            result.problems.append(
                f"reprojection error {result.rms_px:.2f} px is above "
                f"{limits.max_rms_px:g} px"
            )
        max_mm, max_deg = spec.cad_limits or (
            limits.max_change_mm,
            limits.max_change_deg,
        )
        if result.change_mm > max_mm or result.change_deg > max_deg:
            result.problems.append(
                f"{result.change_mm:.0f} mm and {result.change_deg:.1f} degrees from "
                f"CAD, more than {max_mm:g} mm or "
                f"{max_deg:g} degrees. Check the camera mount is tight"
            )
        if spec.moves:
            result.turn_deg = rotation_spread([v.mount_pose[:3, :3] for v in mine])
            if result.turn_deg[1] < limits.min_turn_deg:
                result.problems.append(
                    "the wrist turned too little between views; tilt the camera "
                    "toward the board from more directions"
                )
        results[key] = result
    return Solution(
        cameras=results,
        placements=placements,
        view_rms=[view_rms[id(v)] for v in views],
        joint_offsets=offsets,
        arm_mounts=turns,
        joint_axes={
            n: tilted_axis(joints.tree.joints[n].axis, t)
            for n, t in tilts.items()
            if joints is not None
        },
        imu_turns=imus,
    )


def reprojection(
    solution: Solution, spec: CameraSpec, view: View, board: Board
) -> np.ndarray | None:
    """Where the solved calibration puts the board corners in ``view`` (px)."""
    result = solution.cameras.get(spec.key)
    place = solution.placements.get(view.placement)
    if result is None or result.transform is None or place is None:
        return None
    root_cam = view.mount_pose @ result.transform
    if view.held_pose is not None:
        place = view.held_pose @ place
    cam_board = np.linalg.inv(root_cam) @ place
    pts = board.points[view.detection.ids] @ cam_board[:3, :3].T + cam_board[:3, 3]
    return spec.lens.project(pts)
