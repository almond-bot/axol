"""Where a depth camera was when it captured a frame.

``T_world_cam(t) = T_world_base(t) @ T_base_cam(q(t), lift(t))``, all on the
host's ``perf_counter`` clock:

* ``T_base_cam`` comes from the robot's URDF (:class:`RobotPoser`, built on
  :class:`~almond_axol.serve.lidar_color.UrdfChain`), with the arm joints and
  lift interpolated at ``t`` from :class:`~almond_axol.scene.history.RobotHistory`.
  The base frame is the URDF's ``floor`` link (Jelly: on the floor under the
  base centre), else ``jelly`` or ``cart``, else the tree's root link.
* ``T_world_base`` is the interpolated base pose (lidar, odometry or fixed).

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

The URDFs' ``*_wrist_camera_optical`` frames are the ZED X One S lens, not a
Nano's, so wrist depth stays off until a model has the Nano links. The
simulator, which renders from those frames, passes them explicitly.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from ..constants import urdf_arm_joint_names
from ..serve.lidar_color import BASE_LINKS, LIFT_JOINT, UrdfChain, _travel_from_xml
from .history import RobotHistory, pose_distance

HEAD_SLOT = "overhead"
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

WINDOW_S = 0.05
MAX_SPEED_MPS = 0.15
MAX_SPEED_RADPS = 0.5
STALE_S = 0.3

NO_WRIST_LINK = "Depth from wrist cameras isn't available on this robot model."
NO_CAMERA_LINK = "This robot model doesn't say where this camera is mounted."

_LEFT = urdf_arm_joint_names(is_left=True)
_RIGHT = urdf_arm_joint_names(is_left=False)


class RobotPoser:
    """Link poses in the robot's base frame for given joints and lift height."""

    def __init__(
        self, chain: UrdfChain, travel: float, base: str | None = None
    ) -> None:
        self.chain = chain
        self.travel = travel if LIFT_JOINT in chain.joints else 0.0
        self.base = base or next((b for b in BASE_LINKS if b in chain.links), None)
        if self.base is None:
            children = {j.child for j in chain.joints.values()}
            roots = sorted(chain.links - children)
            if not roots:
                raise LookupError("the URDF has no root link")
            self.base = roots[0]
        self._static: dict[str, bool] = {}

    @classmethod
    def from_urdf(cls, path: Path | str) -> RobotPoser:
        path = Path(path)
        return cls(UrdfChain.load(path), _travel_from_xml(path))

    @classmethod
    def for_robot(cls) -> RobotPoser:
        """The poser for this host's robot model (from the settings)."""
        from ..constants import AxolModel, urdf_path  # noqa: PLC0415
        from ..settings import (  # noqa: PLC0415
            resolve_gripper,
            resolve_jelly_design,
            resolve_robot_model,
        )

        model = resolve_robot_model()
        mobile = model is AxolModel.MOBILE
        path = urdf_path(
            model,
            gripper=resolve_gripper(None) if mobile else "parallel",
            jelly=resolve_jelly_design(None) if mobile else "standard",
        )
        return cls.from_urdf(path)

    def has_link(self, link: str) -> bool:
        return link in self.chain.links

    def q(
        self,
        q_left: np.ndarray | None,
        q_right: np.ndarray | None,
        lift_raised: float | None,
    ) -> dict[str, float]:
        """URDF joint values: arm joints (rad) and the lift (fraction to metres).

        An unknown lift height (None) is taken as fully raised, as the 3D view
        draws it.
        """
        out: dict[str, float] = {}
        if q_left is not None:
            out.update(zip(_LEFT, (float(v) for v in q_left[:7]), strict=True))
        if q_right is not None:
            out.update(zip(_RIGHT, (float(v) for v in q_right[:7]), strict=True))
        r = 1.0 if lift_raised is None else min(max(float(lift_raised), 0.0), 1.0)
        out[LIFT_JOINT] = (1.0 - r) * self.travel
        return out

    def base_from(
        self,
        link: str,
        q_left: np.ndarray | None = None,
        q_right: np.ndarray | None = None,
        lift_raised: float | None = None,
    ) -> np.ndarray:
        """4x4 pose of ``link`` in the base frame."""
        return self.chain.relative(
            link, self.base, self.q(q_left, q_right, lift_raised)
        )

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


def pose_at(
    poser: RobotPoser, history: RobotHistory, link: str, t: float
) -> tuple[str, np.ndarray | None, str]:
    """``(status, T_world_link, base_source)`` at ``t`` (status as
    :meth:`RobotHistory.joints_at`)."""
    if poser.is_static(link):
        T_base_link = poser.base_from(link)
    else:
        status, joints = history.joints_at(t)
        if joints is None:
            return status, None, history.base_source
        T_base_link = poser.base_from(
            link, joints.q_left, joints.q_right, joints.lift_raised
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
) -> FramePose:
    """Pose a frame captured at ``t`` and judge whether to fuse it (see the
    module docstring)."""
    if now - t > stale_s:
        return FramePose("stale", base_source=history.base_source)
    poses = []
    source = history.base_source
    for tt in (t - window, t, t + window):
        status, T, source = pose_at(poser, history, link, tt)
        if T is None:
            if status in ("pending", "none"):
                return FramePose("wait", base_source=source)
            if status == "gap":
                return FramePose("gap", base_source=source)
            return FramePose("stale", base_source=source)
        poses.append(T)
    lin, ang = pose_distance(poses[0], poses[2])
    if lin / (2 * window) > MAX_SPEED_MPS or ang / (2 * window) > MAX_SPEED_RADPS:
        return FramePose("moving", base_source=source)
    return FramePose("ok", poses[1], source)
