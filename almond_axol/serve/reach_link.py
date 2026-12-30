"""Connects reaching further (:mod:`almond_axol.jog.reach`) to the page.

:func:`plan_reach` plans a move of the lift and base when the arm can't reach
a target from where the robot stands. :func:`start_reach` runs one on
Execute. :class:`PageReachHost` gives the job what it needs from the page
(its controller and plans) and from the scene hub (the scene as obstacles,
the torso's pose in it), and steers the base on the lidar when it can.
"""

from __future__ import annotations

import logging
import math
import time
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from ..jog.planner import Arm
from ..jog.reach import ReachGoal, ReachJob
from ..scene import feed as scene_feed

_logger = logging.getLogger(__name__)

# A lidar pose older than this (s) is stale.
LIDAR_FRESH_S = 0.5


class BasePose:
    """The base's ``(x, y, yaw)`` for one drive, from one source.

    The first call picks the source: the lidar's pose when a fresh one is
    there, else ``estimate`` (the wheel commands). After that a lidar pose
    that goes stale or moves to a new map epoch gives None.
    """

    def __init__(self, estimate: Any, *, clock: Any = time.perf_counter) -> None:
        self._estimate = estimate
        self._clock = clock
        self._source: str | None = None
        self._epoch: int | None = None

    @property
    def source(self) -> str | None:
        return self._source

    def _lidar(self) -> Any:
        sample = scene_feed.latest_base()
        if sample is None or sample.source != "lidar":
            return None
        if self._clock() - sample.t > LIDAR_FRESH_S:
            return None
        return sample

    def __call__(self) -> tuple[float, float, float] | None:
        if self._source is None:
            sample = self._lidar()
            if sample is not None:
                self._source, self._epoch = "lidar", sample.epoch
            else:
                self._source = "estimate"
        if self._source == "estimate":
            return self._estimate()
        sample = self._lidar()
        if sample is None or sample.epoch != self._epoch:
            return None
        T = sample.T_world_base
        return float(T[0, 3]), float(T[1, 3]), math.atan2(T[1, 0], T[0, 0])


class PageReachHost:
    """A :class:`~almond_axol.jog.reach.ReachHost` over a page and the hub."""

    def __init__(self, page: Any, hub: Any, obstacles: Any = None) -> None:
        self._page = page
        self._hub = hub
        self._controller = page.controller
        # The scene the arm's plan keeps clear of (default: the hub's).
        self._obstacles = obstacles or hub.obstacles
        self.base_pose = BasePose(self._controller.base_pose)

    def lift_raised(self) -> float | None:
        return self._controller.lift_raised()

    def base_speed(self) -> tuple[float, float] | None:
        return self._controller.base_speed()

    def set_autopilot(self, autopilot: Any) -> None:
        self._controller.set_autopilot(autopilot)

    def clear_autopilot(self, autopilot: Any) -> None:
        self._controller.clear_autopilot(autopilot)

    def torso_from_scene(self) -> np.ndarray | None:
        return self._hub.torso_from_scene()

    def plan(
        self, arm: Arm, T_torso_target: np.ndarray, grips: dict[str, float] | None
    ) -> dict[str, Any]:
        T = np.asarray(T_torso_target, np.float64)
        position = [float(v) for v in T[:3, 3]]
        quaternion = [float(v) for v in Rotation.from_matrix(T[:3, :3]).as_quat()]
        targets = {arm: (position, quaternion)}
        obstacles = self._obstacles()
        reaching = getattr(self._page, "plan_reaching", None)
        if reaching is None:
            return self._page.plan_arms(targets, grips, obstacles=obstacles)
        # In whichever posture the search found the arm gets there.
        return reaching(targets, grips, obstacles=obstacles, turn=False)

    def execute(self, plan_id: int) -> dict[str, Any]:
        return self._page.execute(plan_id)

    def last_execution(self) -> dict[str, Any] | None:
        return self._controller.last_execution()

    def cancel(self) -> bool:
        return self._page.cancel()


def falls_short(plan: dict[str, Any]) -> bool:
    """Whether a one-arm plan ends short of its target."""
    arms = plan.get("arms") or {}
    if len(arms) != 1:
        return False
    result = next(iter(arms.values()))
    return bool(
        result.get("blocked")
        or not result.get("reachable", True)
        or float(result.get("positionError", 0.0)) > 0.01
    )


def plan_reach(
    page: Any,
    hub: Any,
    arm: str,
    position: list[float],
    quaternion: list[float],
    grips: dict[str, float] | None,
    obstacles: Any,
) -> dict[str, Any] | None:
    """A plan that moves the lift and base first, or None. Blocking."""
    controller = page.controller
    if controller.reach_blocker() is not None:
        return None
    try:
        T_torso_scene = hub.torso_from_scene()
    except Exception:  # noqa: BLE001 - plan without reaching further
        _logger.exception("reach: placing the torso failed")
        return None
    if T_torso_scene is None:
        return None
    return controller.plan_reach(
        arm,
        position,
        quaternion,
        grips,
        obstacles=obstacles,
        T_torso_scene=T_torso_scene,
    )


def start_reach(
    page: Any, hub: Any, plan_id: int, *, obstacles: Any = None
) -> dict[str, Any] | None:
    """Run reach plan ``plan_id``; None when it is an ordinary plan.
    ``obstacles`` gives the scene the arm's last plan keeps clear of
    (default: ``hub.obstacles``)."""
    controller = getattr(page, "controller", None)
    take = getattr(controller, "take_reach", None)
    goal: ReachGoal | None = None if take is None else take(plan_id)
    if goal is None:
        return None
    job = ReachJob(PageReachHost(page, hub, obstacles), goal)
    controller.attach_reach(job)
    job.start()
    return {"id": plan_id, "reach": True}
