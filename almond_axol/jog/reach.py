"""Reaching further: move the lift and the base, then the arm.

When the arm can't reach a target from where the robot stands, or only
awkwardly, :meth:`~almond_axol.jog.planner.JogPlanner.reach` finds the
smallest lift change and base move after which it can. The plan shows them,
and Execute runs a :class:`ReachJob`:

1. **Lift.** The lift drives to the planned height (``LIFT_TOLERANCE`` of
   travel).
2. **Base.** The base drives the planned move in its frame at the start,
   holding its heading (``BASE_TOLERANCE_M``). It steers on the lidar's
   pose when the robot has one at the start, else on the pose estimated
   from the wheel commands. A lidar pose that goes stale or moves to a new
   map stops the base.
3. **Arm.** After ``SETTLE_S`` (the scene catches up with the new pose), the
   arm is planned again from where the robot actually is, against the live
   scene, and runs. The target stays where it was in the scene, so a base
   that ended a little off still gets the arm there. A plan that falls short
   stops the job.

The lift and base move through a :class:`ReachAutopilot`, the controller's
:class:`~almond_axol.jog.controller.BaseAutopilot`: holding any control, Stop
move or the page going quiet stops them, as for navigation.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from .planner import Arm

_logger = logging.getLogger(__name__)

# The lift stops within this fraction of travel of its goal.
LIFT_TOLERANCE = 0.015
# The base stops within this distance of its goal (m).
BASE_TOLERANCE_M = 0.02
# Base speed toward the goal: a fraction of full speed per metre left, and
# the most it uses.
BASE_GAIN = 2.5
BASE_MAX = 0.35
BASE_MIN = 0.06
# Heading hold: a fraction of full turn rate per radian off.
TURN_GAIN = 2.0
# Seconds to wait after the base and lift stop, before planning the arm.
SETTLE_S = 0.8
# Longest the lift or base may take (s), and the longest arm move.
STAGE_TIMEOUT_S = 40.0
MOVE_TIMEOUT_S = 30.0
# The arm's new plan must end this close to the target (m).
REACH_POSITION_M = 0.01

STOPPED = "Stopped."
FELL_SHORT = "The arm can't reach the target from here. Plan the move again."
LOST = "Lost the robot's position while driving. Plan the move again."


@dataclass(frozen=True)
class ReachGoal:
    """What a reach plan asks for."""

    arm: Arm
    lift_raised: float | None
    """The lift height to drive to, or None to leave it."""
    base: tuple[float, float]
    """The base move (m) in its frame at the start: +x forward, +y left."""
    T_scene_target: np.ndarray
    """The target pose in the scene frame (4x4), where it stays."""
    grips: dict[str, float] | None = None


class ReachStopped(Exception):
    """The job was stopped, or the operator took over."""


class ReachHost(Protocol):
    def lift_raised(self) -> float | None: ...
    def base_pose(self) -> tuple[float, float, float] | None: ...
    def base_speed(self) -> tuple[float, float] | None: ...
    def set_autopilot(self, autopilot: Any) -> None: ...
    def clear_autopilot(self, autopilot: Any) -> None: ...
    def torso_from_scene(self) -> np.ndarray | None: ...
    def plan(
        self, arm: Arm, T_torso_target: np.ndarray, grips: dict[str, float] | None
    ) -> dict[str, Any]: ...
    def execute(self, plan_id: int) -> dict[str, Any]: ...
    def last_execution(self) -> dict[str, Any] | None: ...
    def cancel(self) -> bool: ...


class ReachAutopilot:
    """Drives the lift, then the base, to a goal (a ``BaseAutopilot``)."""

    def __init__(
        self,
        lift_goal: float | None,
        base_goal: tuple[float, float],
        lift_raised: Callable[[], float | None],
        base_pose: Callable[[], tuple[float, float, float] | None],
        base_speed: tuple[float, float] | None,
    ) -> None:
        self._lift_goal = lift_goal
        self._lift_raised = lift_raised
        self._base_pose = base_pose
        self._speed = base_speed or (0.5, 1.0)
        start = base_pose()
        self._start = start
        self._goal: tuple[float, float, float] | None = None
        if start is not None and (base_goal[0] or base_goal[1]):
            x, y, yaw = start
            c, s = math.cos(yaw), math.sin(yaw)
            gx, gy = base_goal
            self._goal = (x + c * gx - s * gy, y + s * gx + c * gy, yaw)
        self.stage = "lift" if lift_goal is not None else "base"
        self.stopped: str | None = None
        self._lock = threading.Lock()

    @property
    def done(self) -> bool:
        return self.stage == "done"

    def lift_command(self, now: float) -> int | None:  # noqa: ARG002
        """The lift direction to hold now (+1 up), or None when not lifting."""
        with self._lock:
            if self.stopped or self.stage != "lift":
                return None
            raised = self._lift_raised()
            if raised is None or self._lift_goal is None:
                self.stage = "base"
                return None
            error = self._lift_goal - raised
            if abs(error) <= LIFT_TOLERANCE:
                self.stage = "base"
                return 0
            return 1 if error > 0 else -1

    def base_command(self, now: float) -> tuple[float, float, float] | None:  # noqa: ARG002
        with self._lock:
            if self.stopped:
                return None
            if self.stage == "lift":
                return (0.0, 0.0, 0.0)
            if self.stage != "base":
                return None
            if self._goal is None:
                self.stage = "done"
                return (0.0, 0.0, 0.0)
            pose = self._base_pose()
            if pose is None:
                self.stopped = LOST
                return None
            x, y, yaw = pose
            gx, gy, gyaw = self._goal
            dx, dy = gx - x, gy - y
            dist = math.hypot(dx, dy)
            if dist <= BASE_TOLERANCE_M:
                self.stage = "done"
                return (0.0, 0.0, 0.0)
            # The error in the base's own frame, as the wheels take it.
            c, s = math.cos(yaw), math.sin(yaw)
            fx, fy = c * dx + s * dy, -s * dx + c * dy
            full, turn = self._speed
            speed = min(BASE_MAX * full, BASE_GAIN * BASE_MAX * full * dist)
            speed = max(speed, BASE_MIN * full)
            vx = speed * fx / dist / full
            vy = speed * fy / dist / full
            off = math.atan2(math.sin(gyaw - yaw), math.cos(gyaw - yaw))
            wz = max(-BASE_MAX, min(BASE_MAX, TURN_GAIN * off / max(turn, 1e-6)))
            return (vx, vy, wz)

    def take_over(self, message: str) -> None:
        with self._lock:
            self.stopped = message


class ReachJob:
    """Runs a reach plan on a thread of its own (see the module docs)."""

    def __init__(
        self,
        host: ReachHost,
        goal: ReachGoal,
        *,
        settle_s: float = SETTLE_S,
        stage_timeout_s: float = STAGE_TIMEOUT_S,
        move_timeout_s: float = MOVE_TIMEOUT_S,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._host = host
        self.goal = goal
        self._settle = settle_s
        self._stage_timeout = stage_timeout_s
        self._move_timeout = move_timeout_s
        self._clock = clock
        self._sleep = sleep
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._status: dict[str, Any] = {"state": "lift", "message": None}
        self._autopilot: ReachAutopilot | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="arm-reach", daemon=True)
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
        """End the job; the lift, base and arm stop where they are."""
        self._stop.set()
        autopilot = self._autopilot
        if autopilot is not None:
            autopilot.take_over(STOPPED)
        self._host.cancel()

    def status(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._status)

    def _set(self, **fields: Any) -> None:
        with self._lock:
            self._status.update(fields)

    def _run(self) -> None:
        try:
            self._reach()
        except ReachStopped as exc:
            self._set(state="stopped", message=str(exc) or STOPPED)
        except Exception as exc:  # noqa: BLE001 - reported to the page
            _logger.exception("reach failed")
            self._set(state="failed", message=str(exc) or "The move failed.")
        finally:
            autopilot = self._autopilot
            if autopilot is not None:
                self._host.clear_autopilot(autopilot)

    def _check(self) -> None:
        if self._stop.is_set():
            raise ReachStopped(STOPPED)

    def _reach(self) -> None:
        host, goal = self._host, self.goal
        moves_base = bool(goal.base[0] or goal.base[1])
        if goal.lift_raised is not None or moves_base:
            autopilot = ReachAutopilot(
                goal.lift_raised,
                goal.base,
                host.lift_raised,
                host.base_pose,
                host.base_speed(),
            )
            self._autopilot = autopilot
            self._set(state=autopilot.stage)
            host.set_autopilot(autopilot)
            end = self._clock() + self._stage_timeout
            while not autopilot.done:
                self._check()
                if autopilot.stopped:
                    raise ReachStopped(autopilot.stopped)
                if self._clock() > end:
                    autopilot.take_over("Took too long.")
                    raise RuntimeError(
                        "The lift or base took too long to get there and was stopped."
                    )
                self._set(state=autopilot.stage)
                self._sleep(0.05)
            host.clear_autopilot(autopilot)
            self._autopilot = None
            self._set(state="settling")
            if self._stop.wait(self._settle):
                raise ReachStopped(STOPPED)
        self._check()
        self._set(state="arm")
        T_torso_scene = host.torso_from_scene()
        if T_torso_scene is None:
            raise RuntimeError("Lost the robot's pose. Plan the move again.")
        T_torso_target = np.asarray(T_torso_scene) @ goal.T_scene_target
        plan = host.plan(goal.arm, T_torso_target, goal.grips)
        self._check()
        result = plan.get("arms", {}).get(goal.arm, plan)
        if (
            result.get("blocked")
            or not result.get("reachable", True)
            or float(result.get("positionError", 0.0)) > REACH_POSITION_M
        ):
            raise ReachStopped(FELL_SHORT)
        host.execute(int(plan["id"]))
        end = self._clock() + self._move_timeout
        while True:
            self._check()
            last = host.last_execution()
            if last is not None and last.get("id") == plan["id"]:
                if last.get("status") != "done":
                    raise ReachStopped(STOPPED)
                break
            if self._clock() > end:
                host.cancel()
                raise RuntimeError("The arm move took too long and was stopped.")
            self._sleep(0.05)
        self._set(state="done", message=None)


class LiftJob:
    """Moves only the lift to a height, on a thread of its own.

    It runs where a :class:`ReachJob` does (``JogController.attach_reach``),
    so the page shows it as a reach in its lift stage and Stop move stops
    it. The lift moves through a :class:`ReachAutopilot` with no base move.
    ``host`` is the page's session (``lift_raised``, ``set_autopilot`` and
    ``clear_autopilot``).
    """

    def __init__(
        self,
        host: Any,
        raised: float,
        *,
        timeout_s: float = STAGE_TIMEOUT_S,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._host = host
        self.raised = min(1.0, max(0.0, float(raised)))
        self._timeout = timeout_s
        self._clock = clock
        self._sleep = sleep
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._status: dict[str, Any] = {"state": "lift", "message": None}
        self._autopilot: ReachAutopilot | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="lift-move", daemon=True)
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
        """End the job; the lift stops where it is."""
        self._stop.set()
        autopilot = self._autopilot
        if autopilot is not None:
            autopilot.take_over(STOPPED)

    def status(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._status)

    def _set(self, **fields: Any) -> None:
        with self._lock:
            self._status.update(fields)

    def _run(self) -> None:
        host = self._host
        autopilot = ReachAutopilot(
            self.raised, (0.0, 0.0), host.lift_raised, lambda: None, None
        )
        try:
            self._autopilot = autopilot
            if self._stop.is_set():
                raise ReachStopped(STOPPED)
            host.set_autopilot(autopilot)
            end = self._clock() + self._timeout
            while not autopilot.done:
                if self._stop.is_set():
                    raise ReachStopped(STOPPED)
                if autopilot.stopped:
                    raise ReachStopped(autopilot.stopped)
                if self._clock() > end:
                    autopilot.take_over("Took too long.")
                    raise RuntimeError(
                        "The lift took too long to get there and was stopped."
                    )
                self._sleep(0.05)
            self._set(state="done", message=None)
        except ReachStopped as exc:
            self._set(state="stopped", message=str(exc) or STOPPED)
        except Exception as exc:  # noqa: BLE001 - reported to the page
            _logger.exception("lift move failed")
            self._set(state="failed", message=str(exc) or "The lift move failed.")
        finally:
            host.clear_autopilot(autopilot)
