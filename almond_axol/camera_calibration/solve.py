"""Where each camera sits, from views of a board that stays still.

The board lies somewhere on the table (a **placement**) while the arms move.
Each view is one camera's detection of the board at one moment, with the pose
of the link the camera is fixed to (its **mount**) at that moment, in the
robot's ``root`` frame:

- a wrist camera's mount is the arm's last link (``<side>_w2``), whose pose
  comes from the joint readings and the URDF;
- the head camera's mount is ``root`` itself.

The unknowns are each camera's pose in its mount and each placement's pose in
``root``. One least-squares solve over every view finds them all by
minimising the reprojection error of the board corners, with a robust loss
and one round of rejecting views that disagree with the rest. A placement is
tied to the robot only through wrist views, so the head camera is solved from
placements a wrist camera also saw.

With a :class:`JointFit`, the solve also finds a zero offset for some arm
joints (corrected position = reading + offset). A joint that reads a fixed
angle off moves the wrist camera differently in every pose, so without the
offsets no single camera mount fits every view.

It can also find how each arm sits on the shoulder bar: a small rotation of
the whole arm at its first joint (``JointFit.mounts``). The board can't tell
the two arms turned together from the head camera and the board turned the
other way, so that part needs a level: each wrist camera's IMU says where
up is in every view (``View.up``), and with ``JointFit.level`` the solve
keeps ``root``'s ``z`` on it (the torso stands straight). Without the level,
only the shared shoulder 1 offset is fitted (``JointFit.shared``) and the
head camera takes the arms' common tilt.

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
# Each view's level: one pixel of error per this many degrees between where
# its IMU says up is and root's z. A wrist IMU reads to a few tenths of a
# degree, and the arm's own play moves the camera about as much.
_LEVEL_DEG = 0.5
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
    moves: bool = True  # False for a camera fixed to root (the head)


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
) -> np.ndarray:
    """``tree.fk(base, tip, q)`` with each joint in ``turns`` turned by that
    rotation (3x3) after its origin: ``origin @ turn``, then its motion.
    :func:`almond_axol.kinematics.calibrated.offset_origin` bakes the same
    turn into the joint's origin."""
    if not turns:
        return tree.fk(base, tip, q)
    out = np.eye(4)
    for joint in tree.path(base, tip):
        step = joint.transform(tree.value(joint, q))
        turn = turns.get(joint.name)
        if turn is not None:
            extra = np.eye(4)
            extra[:3, :3] = turn
            # transform = origin @ motion: put the turn between them.
            step = joint.origin @ extra @ np.linalg.inv(joint.origin) @ step
        out = out @ step
    return out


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
        # The views whose mount moves with the fitted joints.
        fitted = set(self.joint_keys) | set(self.turn_keys)
        self.moving = [
            i
            for i, v in enumerate(views)
            if joints is not None
            and v.joints is not None
            and specs[v.camera].moves
            and any(n in v.joints for n in fitted)
        ]
        self.level = [
            i
            for i, v in enumerate(views)
            if joints is not None
            and joints.level
            and v.up is not None
            and specs[v.camera].moves
        ]
        self._mounts: dict[bytes, list[np.ndarray]] = {}

    def n_params(self) -> int:
        return (
            6 * (len(self.cam_keys) + len(self.place_keys))
            + self.spread.shape[1]
            + 3 * len(self.turn_keys)
        )

    def _mount_poses(
        self, offsets: np.ndarray, turns: Mapping[str, np.ndarray]
    ) -> list[np.ndarray]:
        """Each view's mount pose with ``offsets`` added to its readings and
        the arms turned by ``turns`` on the shoulder bar."""
        key = offsets.tobytes() + b"".join(turns[n].tobytes() for n in self.turn_keys)
        cached = self._mounts.get(key)
        if cached is not None:
            return cached
        out = [v.mount_pose for v in self.views]
        turned = any(not np.array_equal(t, np.eye(3)) for t in turns.values())
        if self.joints is not None and (np.any(offsets != 0.0) or turned):
            add = dict(zip(self.joint_keys, offsets.tolist(), strict=True))
            for i in self.moving:
                view = self.views[i]
                assert view.joints is not None
                q = {n: v + add.get(n, 0.0) for n, v in view.joints.items()}
                out[i] = fk_turned(
                    self.joints.tree, "root", self.specs[view.camera].mount, q, turns
                )
        if len(self._mounts) >= _MOUNT_CACHE:
            self._mounts.clear()
        self._mounts[key] = out
        return out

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
        return _State(
            cams,
            places,
            dict(zip(self.joint_keys, offsets.tolist(), strict=True)),
            self._mount_poses(offsets, turns),
            turns,
        )

    def view_residuals(self, state: _State, i: int) -> np.ndarray:
        view = self.views[i]
        root_cam = state.mounts[i] @ state.cams[view.camera]
        cam_board = np.linalg.inv(root_cam) @ state.places[view.placement]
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
        return np.concatenate(
            [self.view_residuals(state, i) for i in range(len(self.views))]
            + [prior, *turned, self.level_residuals(state)]
        )

    def level_residuals(self, state: _State) -> np.ndarray:
        """Each leveled view's up, in ``root``, off ``z`` (x and y, scaled to
        pixels: see ``_LEVEL_DEG``)."""
        out = []
        for i in self.level:
            view = self.views[i]
            assert view.up is not None
            rotation = (state.mounts[i] @ state.cams[view.camera])[:3, :3]
            up = rotation @ view.up
            out.append(np.degrees(up[:2]) * (_HUBER_PX / _LEVEL_DEG))
        return np.concatenate(out) if out else np.zeros(0)

    def solve(self) -> _State:
        from scipy.optimize import least_squares

        result = least_squares(
            self.residuals,
            np.zeros(self.n_params()),
            loss="huber",
            f_scale=_HUBER_PX,
            x_scale="jac",
            method="trf",
            tr_solver="exact",
            max_nfev=100,
        )
        return self.unpack(result.x)


def _initial(
    specs: dict[str, CameraSpec],
    views: list[View],
    board: Board,
    cameras: dict[str, np.ndarray],
) -> tuple[list[View], dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Views with a board pose, each placement's first estimate, and each
    view's board pose in the camera (by ``id``).

    A placement is estimated from its wrist views (CAD mounts); views of a
    placement no wrist camera saw are dropped.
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
        if spec.moves:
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

    # The wrist cameras and placements first; then each fixed camera starts
    # from its own view of those placements. A fixed camera far from the
    # board trades sideways shift against tilt almost freely, so it needs
    # this close start.
    wrist = [v for v in used if specs[v.camera].moves]
    if wrist:
        _problem, state = _refine(
            specs, wrist, board, cameras, placements, joints, offsets, turns
        )
        cameras.update(state.cams)
        placements.update(state.places)
        offsets.update(state.offsets)
        turns.update(state.turns)
    for key, spec in specs.items():
        seen = [
            placements[v.placement] @ np.linalg.inv(board_in_camera[id(v)])
            for v in used
            if v.camera == key and not spec.moves
        ]
        if seen:
            cameras[key] = _average_pose(seen)

    for _round in range(2):
        if not used or not placements:
            break
        problem, state = _refine(
            specs, used, board, cameras, placements, joints, offsets, turns
        )
        cameras.update(state.cams)
        placements.update(state.places)
        offsets.update(state.offsets)
        turns.update(state.turns)
        rms = []
        for i, _view in enumerate(used):
            r = problem.view_residuals(state, i).reshape(-1, 2)
            rms.append(float(np.sqrt(np.mean(np.sum(r * r, axis=1)))))
        for view, value in zip(used, rms, strict=True):
            view_rms[id(view)] = value
        # Each camera's views against its own: the head camera's fit to a pixel
        # while an arm's play leaves a wrist camera's at ten, and one cutoff
        # for all would throw the wrist views out.
        cutoff = {
            key: max(
                _OUTLIER_FACTOR
                * float(
                    np.median(
                        [r for v, r in zip(used, rms, strict=True) if v.camera == key]
                    )
                ),
                _OUTLIER_FLOOR_PX,
            )
            for key in {v.camera for v in used}
        }
        bad = [
            v for v, value in zip(used, rms, strict=True) if value > cutoff[v.camera]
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
        if (
            result.change_mm > limits.max_change_mm
            or result.change_deg > limits.max_change_deg
        ):
            result.problems.append(
                f"{result.change_mm:.0f} mm and {result.change_deg:.1f} degrees from "
                f"CAD, more than {limits.max_change_mm:g} mm or "
                f"{limits.max_change_deg:g} degrees. Check the camera mount is tight"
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
    cam_board = np.linalg.inv(root_cam) @ place
    pts = board.points[view.detection.ids] @ cam_board[:3, :3].T + cam_board[:3, 3]
    return spec.lens.project(pts)
