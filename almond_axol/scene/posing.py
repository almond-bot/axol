"""Where a depth camera was when it captured a frame.

``T_world_cam(t) = T_world_base(t) @ T_base_cam(q(t), lift(t))``, all on the
host's ``perf_counter`` clock:

* ``T_base_cam`` comes from the robot's URDF (:class:`RobotPoser`, built on
  :class:`~almond_axol.scene.urdf_chain.UrdfChain`), with the arm joints and
  lift interpolated at ``t`` from :class:`~almond_axol.scene.history.RobotHistory`.
  The base frame is the URDF's ``floor`` link (Jelly: on the floor under the
  base centre), else ``jelly`` or ``cart``, else the tree's root link.
* ``T_world_base`` is the interpolated base pose (lidar, odometry or fixed).

The part that rides the lift (the lift's sections, the torso, the head camera,
the arms, the wrist cameras) can sit a little off where the URDF and the
lift's reading put it over the base. :attr:`RobotPoser.body_fix` carries that
correction (the head camera's floor fit, :mod:`almond_axol.scene.floor`): it
moves every link on the lift together, so the cameras stay where the URDF
mounts them on the arms' frame, and it tilts about
:attr:`RobotPoser.lean_pivot`, where the column leaves the base.

:func:`pose_frame` also decides whether a frame is usable: the camera must
not move faster than ``MAX_SPEED_MPS`` / ``MAX_SPEED_RADPS`` over +-``WINDOW_S``
around ``t`` (that also catches a moving lift), the joint samples must not have
a gap, and the frame must not be older than ``STALE_S`` when it is processed.
When the samples around ``t`` haven't arrived yet the answer is "wait".

Camera links by slot (the camera settings' slot names):

====================  ================================================
``overhead``          ``head_camera_left_optical`` (ZED X Mini, left lens)
``left_arm``          ``left_wrist_nano_left_optical`` (ZED X Nano)
``right_arm``         ``right_wrist_nano_left_optical``
====================  ================================================

Only the models with a ZED X Nano on each wrist have the Nano links (the
parallel gripper's Nano models, ``AxolConfig.wrist_camera = zed_x_nano``, and
the parcel gripper on Jelly v2), so wrist depth stays off on every other
model. On the One S models, ``*_wrist_camera_optical`` is the One S lens.
The simulator, which renders from those frames, passes them explicitly.
"""

from __future__ import annotations

import logging
import threading
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from ..constants import urdf_arm_joint_names
from ..kinematics.gripper_joints import GripperJoints, gripper_joints
from ..lidar.config import pose_matrix
from .history import RobotHistory, pose_distance
from .types import HEAD_SLOT
from .urdf_chain import BASE_LINKS, LIFT_JOINT, UrdfChain, lift_travel

SLOT_LINKS: dict[str, str] = {
    HEAD_SLOT: "head_camera_left_optical",
    "left_arm": "left_wrist_nano_left_optical",
    "right_arm": "right_wrist_nano_left_optical",
}
SIM_WRIST_LINKS: dict[str, str] = {
    "left_arm": "left_wrist_camera_optical",
    "right_arm": "right_wrist_camera_optical",
}
TORSO_LINK = "root"
# "The poser's body_fix as it stands", for calls that can also take a copy
# of it read earlier (so a pose and the mask made for it use the same one).
CURRENT_FIX: Any = object()

WINDOW_S = 0.05
# Faster than this, a frame is skipped. Jelly drives at up to 0.7 m/s.
MAX_SPEED_MPS = 0.8
MAX_SPEED_RADPS = 1.0
# Up to this speed a frame is fused at the camera's full range; faster, the
# worker shortens the range so a small timing error stays a small error.
STEADY_MPS = 0.15
STEADY_RADPS = 0.3
STALE_S = 0.5

NO_WRIST_LINK = "Depth from wrist cameras isn't available on this robot model."
NO_CAMERA_LINK = "This robot model doesn't say where this camera is mounted."

_LEFT = urdf_arm_joint_names(is_left=True)
_RIGHT = urdf_arm_joint_names(is_left=False)

_logger = logging.getLogger(__name__)


def _grip(q: np.ndarray | None) -> float | None:
    """The gripper opening an ``(8,)`` arm sample carries, or None."""
    if q is None or len(q) < 8:
        return None
    return float(q[7])


# Extra room around the robot's collision shapes when masking it out of depth
# (m): covers the fingers, cables and the stereo edge noise around the arm,
# which neural depth smears several centimetres out from its outline.
MASK_MARGIN_M = 0.06
# The same for a wrist camera's own point cloud, which only people and the
# agent read (the fused scene keeps the band above). The gripper is rigid with
# the camera and 10 cm from it, so its outline is known to a few millimetres.
# The wide band took the table away as soon as the fingers were within 6 cm of
# it, and the rim of the box they were over.
WRIST_CLOUD_MARGIN_M = 0.015
# A depth sample this far from the robot's shapes (m) shows a thing in the
# room, not the robot: past the mask's band and the smear the depth leaves
# around the arm's outline. Cells such samples fill count as proven
# (:data:`~almond_axol.scene.voxels.PROVEN`).
ROBOT_AWAY_M = 0.12


@dataclass(frozen=True, slots=True)
class Shape:
    """One collision shape on a link: a box or a capsule (URDF ``<ik_collision>``)."""

    link: str
    T_link_shape: np.ndarray
    kind: Literal["box", "capsule"]
    half: np.ndarray
    """Box half-extents ``(3,)``; for a capsule ``(radius, half_length, 0)``
    with the straight section along the shape's z."""


def collision_shapes(xml: str) -> list[Shape]:
    """The ``<ik_collision>`` boxes and cylinders (capsules) of every link."""
    root = ET.fromstring(xml)
    out: list[Shape] = []
    for link in root.findall("link"):
        name = str(link.get("name"))
        for el in link.findall("ik_collision"):
            origin = el.find("origin")
            xyz = [
                float(v)
                for v in (origin.get("xyz") if origin is not None else "0 0 0").split()
            ]
            rpy = [
                float(v)
                for v in (origin.get("rpy") if origin is not None else "0 0 0").split()
            ]
            T = pose_matrix(*xyz, *rpy)
            geom = el.find("geometry")
            if geom is None:
                continue
            box = geom.find("box")
            cyl = geom.find("cylinder")
            if box is not None:
                size = np.array([float(v) for v in str(box.get("size")).split()])
                out.append(Shape(name, T, "box", size / 2.0))
            elif cyl is not None:
                r = float(cyl.get("radius", "0"))
                length = float(cyl.get("length", "0"))
                out.append(Shape(name, T, "capsule", np.array([r, length / 2.0, 0.0])))
    return out


class RobotPoser:
    """Link poses in the robot's base frame for given joints and lift height."""

    def __init__(
        self,
        chain: UrdfChain,
        travel: float,
        base: str | None = None,
        shapes: list[Shape] | None = None,
        grippers: GripperJoints | None = None,
    ) -> None:
        self.chain = chain
        # How each gripper's joints follow its opening (None: kept closed).
        self.grippers = grippers
        self.shapes = [s for s in (shapes or []) if s.link in chain.links]
        self.travel = travel if LIFT_JOINT in chain.joints else 0.0
        self.base = base or next((b for b in BASE_LINKS if b in chain.links), None)
        if self.base is None:
            children = {j.child for j in chain.joints.values()}
            roots = sorted(chain.links - children)
            if not roots:
                raise LookupError("the URDF has no root link")
            self.base = roots[0]
        self._static: dict[str, bool] = {}
        lift = chain.joints.get(LIFT_JOINT)
        self.lean_link = lift.child if lift is not None else TORSO_LINK
        """The link the lift carries (the torso without a lift): it and
        every link on it take :attr:`body_fix`."""
        self._body = self._links_on(self.lean_link)
        self.lean_pivot = self._column_top()
        """Where the lift column leaves the base (base frame, or None): the
        floor fit tilts the lifted part about it, so the drawn column stays
        on the base."""
        self.body_fix: np.ndarray | None = None
        """Where the lifted part really is over the base: a 4x4 in the base
        frame applied to the pose of every link on the lift (None: as the
        URDF and the lift put it). Set by the scene's floor fit."""
        # The shapes' poses at the last few joint states (shape_poses).
        self._shape_poses: dict[tuple, list[np.ndarray]] = {}
        self._shape_lock = threading.Lock()

    @classmethod
    def from_urdf(cls, path: Path | str) -> RobotPoser:
        path = Path(path)
        xml = path.read_text()
        try:
            grippers = gripper_joints(path)
        except Exception:  # noqa: BLE001 - the mask keeps the grippers closed
            _logger.exception(
                "scene: couldn't read the gripper joints of %s", path.name
            )
            grippers = None
        return cls(
            UrdfChain(xml),
            lift_travel(path),
            shapes=collision_shapes(xml),
            grippers=grippers,
        )

    @classmethod
    def for_robot(cls) -> RobotPoser:
        """The poser for this host's robot model (from the settings)."""
        from ..constants import AxolModel, urdf_path  # noqa: PLC0415
        from ..settings import (  # noqa: PLC0415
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
        from ..kinematics.calibrated import live_urdf  # noqa: PLC0415

        # With this robot's camera calibration, as Teleop's model has it.
        return cls.from_urdf(live_urdf(path))

    def has_link(self, link: str) -> bool:
        return link in self.chain.links

    def q(
        self,
        q_left: np.ndarray | None,
        q_right: np.ndarray | None,
        lift_raised: float | None,
    ) -> dict[str, float]:
        """URDF joint values: arm joints (rad), the grippers and the lift
        (fraction to metres).

        An arm given as ``(8,)`` carries its gripper opening last (0 closed,
        1 open), which poses its fingers or the parcel gripper's plate. An
        unknown lift height (None) is taken as fully raised, as the 3D view
        draws it.
        """
        out: dict[str, float] = {}
        if q_left is not None:
            out.update(zip(_LEFT, (float(v) for v in q_left[:7]), strict=True))
        if q_right is not None:
            out.update(zip(_RIGHT, (float(v) for v in q_right[:7]), strict=True))
        if self.grippers is not None:
            out.update(self.grippers.values(_grip(q_left), _grip(q_right)))
        r = 1.0 if lift_raised is None else min(max(float(lift_raised), 0.0), 1.0)
        out[LIFT_JOINT] = (1.0 - r) * self.travel
        return out

    def base_from(
        self,
        link: str,
        q_left: np.ndarray | None = None,
        q_right: np.ndarray | None = None,
        lift_raised: float | None = None,
        *,
        raw: bool = False,
    ) -> np.ndarray:
        """4x4 pose of ``link`` in the base frame, with :attr:`body_fix`
        applied to a link on the torso (``raw``: without it)."""
        T = self.chain.relative(link, self.base, self.q(q_left, q_right, lift_raised))
        return T if raw else self.fixed(link, T)

    def on_body(self, link: str) -> bool:
        """Whether ``link`` rides the lift (so the lift and :attr:`body_fix`
        move it): the torso and everything on it, and the lift's sections."""
        return link in self._body

    def fixed(
        self, link: str, T_base_link: np.ndarray, fix: Any = CURRENT_FIX
    ) -> np.ndarray:
        """``T_base_link`` (from the URDF) with :attr:`body_fix` applied when
        ``link`` is on the torso (``fix``: a copy of it read earlier)."""
        if fix is CURRENT_FIX:
            fix = self.body_fix
        if fix is None or link not in self._body:
            return T_base_link
        return fix @ T_base_link

    def _column_top(self) -> np.ndarray | None:
        """The top middle of the highest box on the link the lift stands on
        (the base's column), in the base frame. None without a lift or a
        box there: the floor fit then tilts about the floor under the
        camera."""
        lift = self.chain.joints.get(LIFT_JOINT)
        if lift is None or lift.parent not in self.chain.links:
            return None
        T_base_parent = self.chain.relative(lift.parent, self.base, {})
        corners = np.array(
            [[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float
        )
        best: np.ndarray | None = None
        for shape in self.shapes:
            if shape.link != lift.parent or shape.kind != "box":
                continue
            T = T_base_parent @ shape.T_link_shape
            top = float(((corners * shape.half) @ T[:3, :3].T + T[:3, 3])[:, 2].max())
            if best is None or top > best[2]:
                best = np.array([T[0, 3], T[1, 3], top])
        return best

    def _links_on(self, torso: str) -> frozenset[str]:
        """``torso`` and every link below it in the tree. A URDF without
        that link moves as one piece: every link."""
        if torso not in self.chain.links:
            return frozenset(self.chain.links)
        by_child = self.chain._by_child  # noqa: SLF001
        out = set()
        for link in self.chain.links:
            cur, seen = link, set()
            while cur != torso and cur in by_child and cur not in seen:
                seen.add(cur)
                cur = by_child[cur].parent
            if cur == torso:
                out.add(link)
        return frozenset(out)

    def shape_poses(
        self,
        q_left: np.ndarray | None,
        q_right: np.ndarray | None,
        lift_raised: float | None,
        fix: Any = CURRENT_FIX,
    ) -> list[np.ndarray]:
        """``T_base_shape`` of every collision shape at these joints (with
        :attr:`body_fix`, or the copy of it ``fix``). The last few answers
        are kept: one frame's mask, its wider mask and its carve guard all
        ask for the same joints."""
        if fix is CURRENT_FIX:
            fix = self.body_fix
        key = (
            None if q_left is None else np.asarray(q_left, np.float64).tobytes(),
            None if q_right is None else np.asarray(q_right, np.float64).tobytes(),
            None if lift_raised is None else float(lift_raised),
            None if fix is None else np.asarray(fix, np.float64).tobytes(),
        )
        held = self._shape_poses.get(key)
        if held is not None:
            return held
        q = self.q(q_left, q_right, lift_raised)
        links: dict[str, np.ndarray] = {}
        out = []
        for shape in self.shapes:
            T_base_link = links.get(shape.link)
            if T_base_link is None:
                T_base_link = self.fixed(
                    shape.link, self.chain.relative(shape.link, self.base, q), fix
                )
                links[shape.link] = T_base_link
            out.append(T_base_link @ shape.T_link_shape)
        # Camera threads and the fusion thread share this.
        with self._shape_lock:
            if len(self._shape_poses) >= 8:
                self._shape_poses.pop(next(iter(self._shape_poses)), None)
            self._shape_poses[key] = out
        return out

    def robot_mask(
        self,
        depth: np.ndarray,
        K: tuple[float, float, float, float],
        T_base_cam: np.ndarray,
        q_left: np.ndarray | None,
        q_right: np.ndarray | None,
        lift_raised: float | None,
        *,
        margin: float = MASK_MARGIN_M,
        step: int = 1,
        fix: Any = CURRENT_FIX,
        wide: float | None = None,
    ) -> Any:
        """Pixels of ``depth`` that land on the robot itself (arms, body).
        ``T_base_cam`` is the camera's pose as :meth:`base_from` gives it
        (with :attr:`body_fix`, like the links it is tested against);
        ``fix`` is the ``body_fix`` that pose was made with, when it was
        read earlier.

        Each valid pixel is lifted to 3D in the camera frame and tested
        against the collision shapes posed at these joints, grown by
        ``margin``. Returns a bool array shaped like ``depth``. With
        ``wide`` (a larger margin), returns ``(mask, wide_mask)`` from the
        one pass: the second marks the pixels within ``wide`` of the robot.

        Only the pixels inside each shape's bounding sphere, projected into
        the image and limited to the sphere's depth band, are lifted. With
        ``step`` n, every n-th pixel each way is tested and the answer covers
        its n x n block, grown by one block all round so that the robot's
        outline (where a block's tested pixel can miss the robot) is covered
        too. A few pixels at 1 m are a few millimetres, well inside
        ``margin``.
        """
        h, w = depth.shape
        if not self.shapes:
            mask = np.zeros((h, w), dtype=bool)
            return mask if wide is None else (mask, mask.copy())
        step = max(1, int(step))
        d = np.asarray(depth, np.float32)[::step, ::step]
        sh, sw = d.shape
        fx, fy, cx, cy = (float(v) for v in K)
        # Intrinsics of the strided grid.
        fx, fy, cx, cy = fx / step, fy / step, cx / step, cy / step
        rx = ((np.arange(sw) - cx) / fx).astype(np.float32)
        ry = ((np.arange(sh) - cy) / fy).astype(np.float32)
        T_cam_base = np.linalg.inv(np.asarray(T_base_cam, float))
        poses = self.shape_poses(q_left, q_right, lift_raised, fix)
        reach = margin if wide is None else max(margin, wide)
        small = np.zeros((sh, sw), dtype=bool)
        near = np.zeros((sh, sw), dtype=bool) if wide is not None else None
        for shape, T_base_shape in zip(self.shapes, poses, strict=True):
            T_cam_shape = T_cam_base @ T_base_shape
            # A sphere around the shape bounds the points that can hit it.
            if shape.kind == "box":
                radius = float(np.linalg.norm(shape.half)) + reach
            else:
                radius = float(shape.half[0] + shape.half[1]) + reach
            c = T_cam_shape[:3, 3]
            box = _sphere_box(c, radius, fx, fy, cx, cy, sw, sh)
            if box is None:
                continue
            u0, u1, v0, v1 = box
            z = d[v0:v1, u0:u1]
            band = (z >= max(c[2] - radius, 1e-3)) & (z <= c[2] + radius)
            vv, uu = np.nonzero(band)
            if not vv.size:
                continue
            zz = z[vv, uu]
            x = rx[uu + u0] * zz
            y = ry[vv + v0] * zz
            # Camera points in the shape's frame.
            T = np.linalg.inv(T_cam_shape)
            px = T[0, 0] * x + T[0, 1] * y + T[0, 2] * zz + T[0, 3]
            py = T[1, 0] * x + T[1, 1] * y + T[1, 2] * zz + T[1, 3]
            pz = T[2, 0] * x + T[2, 1] * y + T[2, 2] * zz + T[2, 3]
            inside = _inside(shape, px, py, pz, margin)
            small[vv[inside] + v0, uu[inside] + u0] = True
            if near is not None:
                inside = _inside(shape, px, py, pz, wide)
                near[vv[inside] + v0, uu[inside] + u0] = True
        valid = np.asarray(depth) > 0
        mask = _full_size(small, step, h, w) & valid
        if near is None:
            return mask
        return mask, _full_size(near, step, h, w) & valid

    def points_on_robot(
        self,
        points: np.ndarray,
        q_left: np.ndarray | None,
        q_right: np.ndarray | None,
        lift_raised: float | None,
        *,
        margin: float = MASK_MARGIN_M,
    ) -> np.ndarray:
        """Which of ``points`` (``(n, 3)``, base frame) are on the robot
        itself: inside a collision shape posed at these joints, grown by
        ``margin``. The lidar's answer to :meth:`robot_mask`."""
        pts = np.asarray(points, np.float64).reshape(-1, 3)
        out = np.zeros(len(pts), dtype=bool)
        if not len(pts) or not self.shapes:
            return out
        poses = self.shape_poses(q_left, q_right, lift_raised)
        for shape, T in zip(self.shapes, poses, strict=True):
            if shape.kind == "box":
                radius = float(np.linalg.norm(shape.half)) + margin
            else:
                radius = float(shape.half[0] + shape.half[1]) + margin
            c = T[:3, 3]
            d = pts - c
            idx = np.nonzero((np.einsum("ij,ij->i", d, d) <= radius * radius) & ~out)[0]
            if not idx.size:
                continue
            local = d[idx] @ T[:3, :3]
            inside = _inside(shape, local[:, 0], local[:, 1], local[:, 2], margin)
            out[idx[inside]] = True
        return out

    def spheres(
        self,
        q_left: np.ndarray | None,
        q_right: np.ndarray | None,
        lift_raised: float | None,
        *,
        raw: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """The collision shapes at these joints as spheres: ``(centres (n, 3)
        in the base frame, radii (n,))``, for the simulator to draw the robot
        in a camera's depth. A capsule is a row of spheres along its axis, a
        box a grid of spheres as thick as its thinnest side. ``raw``: as the
        URDF and the lift put the links (without :attr:`body_fix`)."""
        q = self.q(q_left, q_right, lift_raised)
        centres: list[np.ndarray] = []
        radii: list[np.ndarray] = []
        for shape in self.shapes:
            T = self.chain.relative(shape.link, self.base, q)
            if not raw:
                T = self.fixed(shape.link, T)
            T = T @ shape.T_link_shape
            if shape.kind == "box":
                r = float(max(np.min(shape.half), 0.01))
                axes = [
                    np.linspace(-(h - r), h - r, max(1, int(np.ceil(h / r))))
                    if h > r
                    else np.zeros(1)
                    for h in (float(v) for v in shape.half)
                ]
                local = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
            else:
                r, half = float(shape.half[0]), float(shape.half[1])
                n = max(2, int(np.ceil(2 * half / max(r / 2, 0.005))) + 1)
                local = np.zeros((n, 3))
                local[:, 2] = np.linspace(-half, half, n)
            centres.append(local @ T[:3, :3].T + T[:3, 3])
            radii.append(np.full(len(local), r))
        if not centres:
            return np.zeros((0, 3)), np.zeros(0)
        return np.concatenate(centres), np.concatenate(radii)

    def is_static(self, link: str) -> bool:
        """Whether ``link`` never moves relative to the base (no moving joint
        between them)."""
        if link not in self._static:
            self._static[link] = not self._moving_joints(link)
        return self._static[link]

    def _moving_joints(self, link: str) -> list[str]:
        moving: list[str] = []
        for end in (link, self.base):
            cur, seen = end, set()
            while cur in self.chain._by_child and cur not in seen:  # noqa: SLF001
                seen.add(cur)
                j = self.chain._by_child[cur]  # noqa: SLF001
                if j.kind != "fixed":
                    moving.append(j.name)
                cur = j.parent
        # Joints on both paths cancel (above the common ancestor).
        return [n for n in moving if moving.count(n) == 1]


def camera_link(
    poser: RobotPoser, slot: str, override: str | None = None
) -> tuple[str | None, str | None]:
    """``(link, None)`` for a slot's camera, or ``(None, message)`` when the
    model has no frame for it."""
    link = override or SLOT_LINKS.get(slot)
    if link is not None and poser.has_link(link):
        return link, None
    if slot in SLOT_LINKS and slot != HEAD_SLOT:
        return None, NO_WRIST_LINK
    return None, NO_CAMERA_LINK


Verdict = Literal["ok", "wait", "moving", "stale", "gap"]


@dataclass(frozen=True, slots=True)
class FramePose:
    verdict: Verdict
    T_world_cam: np.ndarray | None = None
    base_source: str = "fixed"
    speed: tuple[float, float] = (0.0, 0.0)
    """The camera's ``(m/s, rad/s)`` around the frame."""


def pose_at(
    poser: RobotPoser,
    history: RobotHistory,
    link: str,
    t: float,
    *,
    raw: bool = False,
) -> tuple[str, np.ndarray | None, str]:
    """``(status, T_world_link, base_source)`` at ``t`` (status as
    :meth:`RobotHistory.joints_at`). ``raw``: without the poser's
    ``body_fix``."""
    if poser.is_static(link):
        T_base_link = poser.base_from(link, raw=raw)
    else:
        status, joints = history.joints_at(t)
        if joints is None:
            return status, None, history.base_source
        T_base_link = poser.base_from(
            link, joints.q_left, joints.q_right, joints.lift_raised, raw=raw
        )
    status, base = history.base_at(t)
    if base is None:
        return status, None, history.base_source
    return "ok", base.T_world_base @ T_base_link, base.source


def pose_frame(
    poser: RobotPoser,
    history: RobotHistory,
    link: str,
    t: float,
    now: float,
    *,
    window: float = WINDOW_S,
    stale_s: float = STALE_S,
    raw: bool = False,
) -> FramePose:
    """Pose a frame captured at ``t`` and judge whether to fuse it (see the
    module docstring). ``raw``: the pose without the poser's ``body_fix``."""
    if now - t > stale_s:
        return FramePose("stale", base_source=history.base_source)
    poses = []
    source = history.base_source
    for tt in (t - window, t, t + window):
        status, T, source = pose_at(poser, history, link, tt, raw=raw)
        if T is None:
            if status in ("pending", "none"):
                return FramePose("wait", base_source=source)
            if status == "gap":
                return FramePose("gap", base_source=source)
            return FramePose("stale", base_source=source)
        poses.append(T)
    lin, ang = pose_distance(poses[0], poses[2])
    speed = (lin / (2 * window), ang / (2 * window))
    if speed[0] > MAX_SPEED_MPS or speed[1] > MAX_SPEED_RADPS:
        return FramePose("moving", base_source=source, speed=speed)
    return FramePose("ok", poses[1], source, speed)


def _full_size(small: np.ndarray, step: int, h: int, w: int) -> np.ndarray:
    """A mask made on every ``step``-th pixel as a full ``(h, w)`` one: each
    tested pixel covers its block, grown by one block all round."""
    if step == 1:
        return small
    grown = small.copy()
    grown[1:] |= small[:-1]
    grown[:-1] |= small[1:]
    rows = grown.copy()
    grown[:, 1:] |= rows[:, :-1]
    grown[:, :-1] |= rows[:, 1:]
    big = np.repeat(np.repeat(grown, step, axis=0), step, axis=1)[:h, :w]
    out = np.zeros((h, w), dtype=bool)
    out[: big.shape[0], : big.shape[1]] = big
    return out


def _inside(
    shape: Shape, px: np.ndarray, py: np.ndarray, pz: np.ndarray, margin: float
) -> np.ndarray:
    """Which points (in ``shape``'s own frame) are inside it, grown by
    ``margin``."""
    if shape.kind == "box":
        hx, hy, hz = (float(v) + margin for v in shape.half)
        return (np.abs(px) <= hx) & (np.abs(py) <= hy) & (np.abs(pz) <= hz)
    r, half_len = float(shape.half[0]), float(shape.half[1])
    zc = np.clip(pz, -half_len, half_len)
    return px * px + py * py + (pz - zc) ** 2 <= (r + margin) ** 2


def _sphere_box(
    c: np.ndarray,
    r: float,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    w: int,
    h: int,
) -> tuple[int, int, int, int] | None:
    """``(u0, u1, v0, v1)``: the pixels a sphere (camera frame) can cover, or
    None when it is wholly behind the camera or outside the image."""
    x, y, z = (float(v) for v in c)
    if z + r <= 1e-3:
        return None
    if z - r <= 1e-3:
        # The sphere reaches the camera's plane: it can be anywhere.
        return 0, w, 0, h
    # A sphere's projection lies inside the projection of its bounding box.
    zn, zf = z - r, z + r
    us = [cx + fx * (x + sx * r) / zz for sx in (-1, 1) for zz in (zn, zf)]
    vs = [cy + fy * (y + sy * r) / zz for sy in (-1, 1) for zz in (zn, zf)]
    u0 = max(0, int(np.floor(min(us))))
    u1 = min(w, int(np.ceil(max(us))) + 1)
    v0 = max(0, int(np.floor(min(vs))))
    v1 = min(h, int(np.ceil(max(vs))) + 1)
    if u0 >= u1 or v0 >= v1:
        return None
    return u0, u1, v0, v1
