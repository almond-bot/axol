"""Connects the arm-camera scan (:mod:`almond_axol.jog.scan`) to the page.

:class:`PageScanHost` gives a :class:`~almond_axol.jog.scan.ScanJob` what it
needs from a running Jog or Teleop page (its controller: joints, the arm
planner, moves) and from the scene hub (the coverage record, the live wrist
cameras and the scene as obstacles). :func:`start_scan` starts one.

Each wrist camera's mount on the gripper tip comes from the robot's URDF:
the camera's optical link and the ``<arm>_gripper`` link are fixed to each
other, and the IK tip is the gripper link moved by the tool offset (same
rotation), so ``T_tip_cam = T(-offset) · T_gripper⁻¹ · T_cam`` at any pose.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from ..jog.planner import Arm, Pose
from ..jog.scan import (
    REACH_ORIENTATION,
    REACH_POSITION,
    ScanJob,
    ViewPlan,
    WristCamera,
    plan_views,
    work_box,
)
from ..jog.session import JogError

_logger = logging.getLogger(__name__)

ARMS: tuple[Arm, Arm] = ("left", "right")
_SLOT_ARM: dict[str, Arm] = {"left_arm": "left", "right_arm": "right"}

# Messages the page shows.
NO_SCENE = "Turn on the scene, then scan again."
NO_WRIST_CAMERA = "No wrist camera with depth is streaming."
PLANNER_LOADING = "The arm planner is still loading. Try again in a moment."


def _pose_lists(pose: Pose) -> tuple[list[float], list[float]]:
    position = [float(v) for v in np.asarray(pose[0]).reshape(3)]
    quaternion = [float(v) for v in Rotation.from_matrix(np.asarray(pose[1])).as_quat()]
    return position, quaternion


def tip_camera_mounts(kinematics: Any, lift: float | None) -> dict[str, np.ndarray]:
    """``T_tip_cam`` per wrist camera slot the robot model has a frame for."""
    from ..constants import urdf_path
    from ..kinematics.arm_ik import GRIPPER_TIP_OFFSET
    from ..scene.posing import SIM_WRIST_LINKS, SLOT_LINKS, RobotPoser

    model = getattr(kinematics, "robot_model", None)
    if model is None:
        return {}
    # The session's calibrated model, when the planner solves with one.
    path = getattr(kinematics, "urdf", None) or urdf_path(
        model,
        gripper=getattr(kinematics, "gripper", "parallel"),
        jelly=getattr(kinematics, "jelly", "v1"),
        wrist_camera=getattr(kinematics, "wrist_camera", "zed_x_one_s"),
    )
    poser = RobotPoser.from_urdf(path)
    offset = np.asarray(
        getattr(kinematics, "_offset", GRIPPER_TIP_OFFSET), np.float64
    ).reshape(3)
    q = np.zeros(7)
    out: dict[str, np.ndarray] = {}
    for slot, arm in _SLOT_ARM.items():
        gripper = f"{arm}_gripper"
        links = [SLOT_LINKS.get(slot), SIM_WRIST_LINKS.get(slot)]
        link = next((lk for lk in links if lk and poser.has_link(lk)), None)
        if link is None or not poser.has_link(gripper):
            continue
        G = poser.base_from(gripper, q, q, lift)
        C = poser.base_from(link, q, q, lift)
        T = np.linalg.inv(G) @ C
        T[:3, 3] -= offset
        out[slot] = T
    return out


class PageScanHost:
    """A :class:`~almond_axol.jog.scan.ScanHost` over a page and the scene hub.

    ``page`` is a Jog session or the Teleop page's arbiter: it has
    ``controller``, ``plan_arms``, ``execute`` and ``cancel``.
    """

    def __init__(self, page: Any, hub: Any) -> None:
        self._page = page
        self._hub = hub
        self._mounts: dict[str, np.ndarray] | None = None

    @property
    def _controller(self) -> Any:
        return self._page.controller

    def _planner(self) -> Any:
        planner = self._controller.planner
        if planner is None:
            raise JogError(PLANNER_LOADING)
        return planner

    def _obstacles(self) -> Any:
        get = getattr(self._hub, "obstacles", None)
        return None if get is None else get()

    def cameras(self) -> list[WristCamera]:
        planner = self._planner()
        if self._mounts is None:
            self._mounts = tip_camera_mounts(
                planner.kinematics, self._controller.lift_raised()
            )
        out = []
        for cam in self._hub.wrist_cameras():
            T = self._mounts.get(cam["slot"])
            if T is None:
                continue
            fov = cam.get("fov") or (100.0, 70.0)
            out.append(
                WristCamera(_SLOT_ARM[cam["slot"]], T, (float(fov[0]), float(fov[1])))
            )
        return out

    def view_plan(self) -> ViewPlan:
        controller = self._controller
        planner = self._planner()
        cameras = self.cameras()
        if not cameras:
            raise JogError(NO_WRIST_CAMERA)
        q = controller.current_q()
        lift = controller.lift_raised()
        kin = planner.kinematics
        kin.set_lift(lift)
        frames = {arm: kin.frames(q[planner.indices(arm)], arm) for arm in ARMS}
        shoulders = {
            arm: np.asarray(f.origins[0], np.float64) for arm, f in frames.items()
        }
        capsules = [(f.cap_a, f.cap_b) for f in frames.values()]
        box = work_box(list(shoulders.values()))
        got = self._hub.coverage(box.T_torso_box, box.shape, box.cell)
        if got is None:
            raise JogError(NO_SCENE)
        states, T_scene_torso = got
        obstacles = self._obstacles()

        def reach(arm: Arm, pose: Pose) -> bool:
            position, quaternion = _pose_lists(pose)
            try:
                r = controller.preview(arm, position, quaternion, obstacles=obstacles)
            except JogError:
                return False
            return (
                bool(r.get("reachable", True))
                and not r.get("blocked")
                and r["positionError"] <= REACH_POSITION
                and r["orientationError"] <= REACH_ORIENTATION
            )

        plan = plan_views(
            states, box, T_scene_torso, shoulders, cameras, reach, capsules=capsules
        )
        _logger.info(
            "scan: %d gaps, %d views cover %d (%d candidates, %.0f ms)",
            plan.gaps,
            len(plan.views),
            plan.covered,
            plan.candidates,
            plan.timings.get("totalMs", 0.0),
        )
        return plan

    def tips(self) -> dict[Arm, Pose]:
        left, right = self._planner().tips(self._controller.current_q())
        return {"left": left, "right": right}

    def plan(self, arm: Arm, pose: Pose) -> dict[str, Any]:
        position, quaternion = _pose_lists(pose)
        return self._page.plan_arms(
            {arm: (position, quaternion)}, obstacles=self._obstacles()
        )

    def execute(self, plan_id: int) -> dict[str, Any]:
        return self._page.execute(plan_id)

    def last_execution(self) -> dict[str, Any] | None:
        return self._controller.last_execution()

    def cancel(self) -> bool:
        return self._page.cancel()


def start_scan(page: Any, hub: Any) -> dict[str, Any]:
    """Start a scan on ``page``; raises JogError when one can't start."""
    controller = page.controller
    if controller.planner is None:
        raise JogError(PLANNER_LOADING)
    host = PageScanHost(page, hub)
    if not host.cameras():
        raise JogError(NO_WRIST_CAMERA)
    job = ScanJob(host)
    controller.attach_scan(job)
    job.start()
    return {"started": True}
