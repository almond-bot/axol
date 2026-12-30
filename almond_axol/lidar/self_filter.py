"""Drop the lidar's points that land on the robot itself.

Odometry crops a fixed box around Jelly, the lift and Axol with its arms
at rest (:attr:`almond_axol.nav.odometry.OdometryConfig.self_box`). An arm
reached out leaves that box, and the lidar then sees it: in the page's live
scan, in the live map and in the obstacles the base keeps clear of. This
filter drops the box, and also every point inside the robot's collision
shapes posed at its newest joints (the arms, grippers and lift, as the 3D
scene cuts them out of the cameras' depth: :meth:`RobotPoser.points_on_robot`).
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from typing import Any

import numpy as np

_logger = logging.getLogger(__name__)

# Only points this close to the base's centre (m, across) and below this
# height (m) can be on the robot: the arms' reach, with room to spare.
_NEAR_M = 1.4
_TOP_M = 2.6


class SelfFilter:
    """Which base-frame lidar points to keep (False: on the robot)."""

    def __init__(
        self,
        box: tuple[float, float, float, float, float, float] | None = None,
        poser: Callable[[], Any] | None = None,
        joints: Callable[[], Any] | None = None,
    ) -> None:
        if box is None:
            from ..nav.odometry import OdometryConfig  # noqa: PLC0415

            box = OdometryConfig().self_box
        self.box = box
        self._make_poser = poser or _robot_poser
        self._joints = joints or _latest_joints
        self._poser: Any = None
        self._poser_failed = False
        self._lock = threading.Lock()

    def _get_poser(self) -> Any:
        with self._lock:
            if self._poser is None and not self._poser_failed:
                try:
                    self._poser = self._make_poser()
                except Exception:  # noqa: BLE001 - the box alone then
                    _logger.warning(
                        "lidar: can't load the robot model, so only the fixed box "
                        "around the robot is dropped from the scan",
                        exc_info=True,
                    )
                    self._poser_failed = True
            return self._poser

    def keep(self, xyz_base: np.ndarray) -> np.ndarray:
        pts = np.asarray(xyz_base)
        x0, x1, y0, y1, z0, z1 = self.box
        x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
        keep = ~((x > x0) & (x < x1) & (y > y0) & (y < y1) & (z > z0) & (z < z1))
        joints = self._joints()
        if joints is None:
            return keep
        poser = self._get_poser()
        if poser is None:
            return keep
        near = keep & (np.abs(x) < _NEAR_M) & (np.abs(y) < _NEAR_M) & (z < _TOP_M)
        idx = np.nonzero(near)[0]
        if not idx.size:
            return keep
        try:
            on = poser.points_on_robot(
                pts[idx],
                getattr(joints, "q_left", None),
                getattr(joints, "q_right", None),
                getattr(joints, "lift_raised", None),
            )
        except Exception:  # noqa: BLE001 - keep the points this time
            _logger.debug("lidar: posing the robot failed", exc_info=True)
            return keep
        keep[idx[on]] = False
        return keep


def _robot_poser() -> Any:
    from ..scene.posing import RobotPoser  # noqa: PLC0415

    return RobotPoser.for_robot()


def _latest_joints() -> Any:
    from ..scene import feed as scene_feed  # noqa: PLC0415

    return scene_feed.latest_joints()
