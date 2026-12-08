"""The real robot, for the agent.

The agent drives the robot itself; no operation runs. It turns the robot on
with :meth:`LiveRobot.enable` (the ``robot_enable`` tool) and off with
:meth:`LiveRobot.disable`, through :class:`~.hardware.RobotDriver`: the
control panel lends it the CAN buses, the arms hold where they are, and the
cameras set to stream open with the head camera's depth. A robot the agent
turned on turns off again (parking the arms) when no chat has used it for
:data:`IDLE_OFF_S`, or when the last Robot chat goes back to sim.

Obstacles are part of every move:

- **Arms.** Before each planned move the head camera looks, and what it
  sees becomes boxes the planner keeps the arms clear of
  (:mod:`.obstacles`): the table, what stands on it, and anything else in
  reach. The robot's own body is masked out of the depth first. An object
  the gripper reaches into is not an obstacle for that move. Without depth
  the move avoids only the robot's own body, and its result says so.
- **Base.** Drives stop for anything the lidar sees in the way
  (:class:`~almond_axol.nav.safety.ObstacleMonitor`). They run at
  :data:`BASE_SPEED_SCALE` of full speed, and one ``go_to`` covers at most
  :data:`MAX_GO_TO_M`.

Every call checks the session's stop flag; Stop cancels the move.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from .hardware import HEAD_CAMERA, OFF, ON, STARTING, STOPPING, RobotDriver
from .obstacles import SceneBox, boxes_from_frame, to_obstacles
from .robot import (
    ARMS,
    Arm,
    CameraFrame,
    LidarScan,
    MoveResult,
    Pose,
    Robot,
    RobotError,
    Stopped,
    as_vector,
)

_logger = logging.getLogger(__name__)

BASE_SPEED_SCALE = 0.5
MAX_GO_TO_M = 2.0
HOLD_PERIOD_S = 0.08
MOVE_SLACK_S = 4.0
# The robot the agent turned on turns off after this long unused (s).
IDLE_OFF_S = 600.0
IDLE_CHECK_S = 15.0
# Obstacles seen this recently are reused when the camera can't look, as
# long as the base and the lift have not moved since.
SCENE_REUSE_S = 60.0

TURNING_ON = "Turning on the robot."
IS_OFF = "The robot is off. Turn it on with robot_enable, then try again."
IDLE = "The robot is off. The agent turns it on when a task needs it."
NO_HARDWARE = "This computer can't lend the robot to the agent."
BLIND = (
    "The head camera gave no depth, so this move avoided only the robot's own "
    "body: {reason}"
)

CAMERA_LINKS = {
    HEAD_CAMERA: "head_camera_left_optical",
    "left_arm": "left_wrist_nano_left_optical",
    "right_arm": "right_wrist_nano_left_optical",
}


class LiveRobot(Robot):
    mode = "robot"

    def __init__(
        self,
        *,
        settings: Any = None,
        lidar_hub: Any = None,
        hardware: Any = None,
        driver: Any = None,
        in_use: Callable[[], bool] | None = None,
        idle_off_s: float = IDLE_OFF_S,
        poser: Any = None,
        lidar_present: Callable[[], bool] | None = None,
    ) -> None:
        """
        Args:
            settings:      The control panel's settings store.
            lidar_hub:     The control panel's lidar hub, for scans.
            hardware:      Lends the robot (``robot_hardware`` in
                           :mod:`almond_axol.serve.app`).
            driver:        The :class:`~.hardware.RobotDriver` to use
                           (tests); built from ``hardware`` otherwise.
            in_use:        Whether a chat is using the robot right now.
            idle_off_s:    Turn the robot off after this long unused.
            poser:         Poses the robot's links (tests); built from the
                           robot's URDF otherwise.
            lidar_present: Whether this robot has a lidar set up.
        """
        super().__init__()
        self._settings = settings
        self._lidar_hub = lidar_hub
        if driver is None and hardware is not None:
            driver = RobotDriver(hardware)
        self.driver = driver
        self._in_use = in_use
        self._idle_off_s = float(idle_off_s)
        self._poser = poser
        self._lidar_present = lidar_present
        self._enable_lock = threading.Lock()
        self._last_used = time.monotonic()
        self._generation = 0
        self._scene: dict[str, Any] | None = None

    # -- on and off ----------------------------------------------------------------

    def _require_driver(self) -> Any:
        if self.driver is None:
            raise RobotError(NO_HARDWARE)
        return self.driver

    def is_on(self) -> bool:
        driver = self.driver
        return driver is not None and driver.state == ON

    def enable(
        self,
        *,
        cancel: threading.Event | None = None,
        notify: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        """Turn the robot on: the arms hold where they are and the cameras
        open. Blocks until the arms answer. Raises :class:`RobotError` with
        the reason, :class:`Stopped` when ``cancel`` is set."""
        driver = self._require_driver()
        with self._enable_lock:
            if driver.state == ON:
                self._last_used = time.monotonic()
                return self.status()
            if notify is not None:
                notify(TURNING_ON)
            driver.start(cancel=cancel)
            self._last_used = time.monotonic()
            self._scene = None
            self._generation += 1
            threading.Thread(
                target=self._watch_idle,
                args=(self._generation,),
                name="agent-robot-idle",
                daemon=True,
            ).start()
            _logger.info("agent: the robot is on")
        return self.status()

    def disable(self) -> dict[str, Any]:
        """Turn the robot off: park the arms at rest, motors off, cameras
        closed. Raises :class:`RobotError` when the motors could not be
        shown off (the robot then stays reserved)."""
        driver = self.driver
        if driver is None or driver.state == OFF:
            return self.status()
        self._generation += 1
        lockout = driver.stop()
        self._scene = None
        if lockout:
            raise RobotError(lockout)
        return self.status()

    def release(self) -> None:
        """Turn the robot off if it is on (no chat needs it)."""
        try:
            self.disable()
        except RobotError as exc:
            _logger.warning("agent: turning the robot off: %s", exc)

    def _watch_idle(self, generation: int) -> None:
        """Turn the robot off once no chat has used it for a while."""
        while self._generation == generation:
            time.sleep(IDLE_CHECK_S)
            if self._generation != generation or not self.is_on():
                return
            if self._in_use is not None and self._in_use():
                self._last_used = time.monotonic()
                continue
            if time.monotonic() - self._last_used >= self._idle_off_s:
                _logger.info("agent: turning the robot off after it sat unused")
                self.release()
                return

    def status(self) -> dict[str, Any]:
        driver = self.driver
        if driver is None:
            return {"on": False, "state": OFF, "message": NO_HARDWARE}
        state = driver.state
        out: dict[str, Any] = {"on": state == ON, "state": state}
        if state == STARTING:
            out["message"] = TURNING_ON
        elif state == STOPPING:
            out["message"] = "Turning off the robot."
        elif state == OFF:
            busy = driver.busy_reason()
            if busy:
                out["busy"] = busy
                out["message"] = busy
            elif driver.error:
                out["error"] = driver.error
                out["message"] = driver.error
            else:
                out["message"] = IDLE
        session = driver.session if state == ON else None
        if session is not None:
            try:
                snapshot = session.state()
                backend = session.backend
                out.update(
                    arms=bool(snapshot.get("hasArms")),
                    base=bool(backend.has_base),
                    lift=bool(backend.has_lift),
                )
            except Exception:  # noqa: BLE001 - turning off under us
                pass
            cameras = driver.cameras
            if cameras is not None:
                out["cameras"] = {
                    "open": cameras.opened,
                    "error": cameras.error,
                    "depth": cameras.opened and not cameras.depth_error(HEAD_CAMERA),
                }
        return out

    # -- the control loop ---------------------------------------------------------

    def _session(self) -> Any:
        driver = self.driver
        session = driver.session if driver is not None and driver.state == ON else None
        if session is None:
            if driver is None:
                raise RobotError(NO_HARDWARE)
            if driver.error and driver.state == OFF:
                raise RobotError(f"{driver.error} {IS_OFF}")
            raise RobotError(IS_OFF)
        self._last_used = time.monotonic()
        return session

    def require_connection(self) -> None:
        self._session()

    def _state(self) -> dict[str, Any]:
        return self._session().state()

    def _ctl(self, fn: Any, *args: Any) -> Any:
        from ..jog.controller import JogError

        try:
            return fn(*args)
        except JogError as exc:
            raise RobotError(str(exc)) from None

    # -- description and state ------------------------------------------------------

    def info(self) -> dict[str, Any]:
        model = None
        try:
            from ..settings import resolve_robot_model

            model = resolve_robot_model().value
        except Exception:  # noqa: BLE001 - a guess is fine for the description
            pass
        out: dict[str, Any] = {
            "mode": "robot",
            "model": model,
            "on": self.is_on(),
            "lidar": self._has_lidar(),
            "gripperMaxOpeningM": 0.095,
        }
        if self.is_on():
            status = self.status()
            out.update(
                arms=status.get("arms"),
                base=status.get("base"),
                lift=status.get("lift"),
                cameras=self.cameras(),
            )
        else:
            out["message"] = IS_OFF
        return out

    def state(self) -> dict[str, Any]:
        if not self.is_on():
            return {"mode": "robot", "on": False, **self.status()}
        state = self._state()
        arms = state.get("arms") or {}
        tips = state.get("tips") or {}
        out: dict[str, Any] = {
            "mode": "robot",
            "on": True,
            "joints": {a: [round(float(v), 4) for v in arms.get(a, [])] for a in ARMS},
            "grippers": {
                a: round(float(g), 3) for a, g in zip(ARMS, state.get("grip") or [0, 0])
            },
            "tips": {
                a: Pose(
                    np.asarray(t["position"]), np.asarray(t["quaternion"])
                ).to_dict()
                for a, t in tips.items()
                if isinstance(t, dict)
            }
            if isinstance(tips, dict)
            else None,
            "moving": state.get("execution") is not None,
            "base": None,
            "lift": None,
        }
        pose = self.base_pose()
        if pose is not None:
            out["base"] = {
                "x": round(pose[0], 3),
                "y": round(pose[1], 3),
                "yaw": round(pose[2], 4),
            }
        lift = state.get("lift")
        if isinstance(lift, dict):
            out["lift"] = lift.get("raised")
        return out

    # -- obstacles --------------------------------------------------------------------

    def _poser_for(self) -> Any:
        if self._poser is None:
            from ..scene.posing import RobotPoser

            self._poser = RobotPoser.for_robot()
        return self._poser

    def _where(self) -> tuple[tuple[float, float, float] | None, float | None]:
        session = self._session()
        return self.base_pose(), session.lift_raised()

    def scene_obstacles(self, refresh: bool = True) -> list[SceneBox]:
        """What the head camera sees, as obstacle boxes (torso frame).

        ``refresh`` looks again; otherwise the last look is returned.
        """
        if not refresh and self._scene is not None:
            return list(self._scene["boxes"])
        frame = self._head_frame(mask_robot=True)
        session = self._session()
        planner = getattr(session.controller, "planner", None)
        q = self._q()
        capsules = tips = None
        if planner is not None:
            capsules = planner.kinematics.capsules(q)
            left, right = planner.tips(q)
            tips = [np.asarray(left[0], float), np.asarray(right[0], float)]
        boxes = boxes_from_frame(frame, capsules=capsules, tips=tips)
        base, lift = self._where()
        self._scene = {
            "t": time.monotonic(),
            "boxes": boxes,
            "frame": frame,
            "base": base,
            "lift": lift,
        }
        return list(boxes)

    def scene_frame(self) -> CameraFrame | None:
        """The head camera frame of the last look for obstacles, or None."""
        scene = self._scene
        return None if scene is None else scene["frame"]

    def _recent_scene(self) -> list[SceneBox] | None:
        scene = self._scene
        if scene is None or time.monotonic() - scene["t"] > SCENE_REUSE_S:
            return None
        base, lift = self._where()
        moved_base = (
            base is not None
            and scene["base"] is not None
            and (
                math.hypot(base[0] - scene["base"][0], base[1] - scene["base"][1])
                > 0.01
                or abs(math.remainder(base[2] - scene["base"][2], 2 * math.pi)) > 0.01
            )
        )
        moved_lift = (
            lift is not None
            and scene["lift"] is not None
            and abs(lift - scene["lift"]) > 0.005
        )
        return None if moved_base or moved_lift else list(scene["boxes"])

    def _avoid(self, target: np.ndarray | None) -> str | None:
        """Point the planner at the obstacles in reach. Returns a note for the
        result when the head camera couldn't look."""
        controller = self._session().controller
        note = None
        try:
            boxes = self.scene_obstacles()
        except Stopped:
            raise
        except RobotError as exc:
            boxes = self._recent_scene()
            if boxes is None:
                controller.set_obstacles(None)
                return BLIND.format(reason=str(exc))
            note = (
                "The head camera couldn't look again, so this move used the last look."
            )
        controller.set_obstacles(to_obstacles(boxes, target))
        return note

    # -- arms -------------------------------------------------------------------------

    def _q(self) -> np.ndarray:
        return np.asarray(self._session().current_q(), float)

    def joints(self, arm: Arm) -> np.ndarray:
        q = self._q()
        return q[:7] if arm == "left" else q[7:14]

    def gripper(self, arm: Arm) -> float:
        grip = self._state().get("grip") or [0.0, 0.0]
        return float(grip[ARMS.index(arm)])

    def _planner(self) -> Any:
        planner = getattr(self._session().controller, "planner", None)
        if planner is None:
            raise RobotError(
                "The arm planner is still starting. Try again in a few seconds."
            )
        return planner

    def tip_pose(self, arm: Arm) -> Pose:
        left, right = self._planner().tips(self._q())
        tip = left if arm == "left" else right
        T = np.eye(4)
        T[:3, :3] = np.asarray(tip[1], float)
        T[:3, 3] = np.asarray(tip[0], float)
        return Pose.from_matrix(T)

    def _wait_move(self, start: dict[str, Any], what: str) -> MoveResult:
        session = self._session()
        move_id = start.get("id")
        duration = float(start.get("duration") or 0.0)
        t0 = time.monotonic()
        deadline = t0 + duration + MOVE_SLACK_S
        while True:
            if self.cancel.is_set():
                self._ctl(session.cancel)
                raise Stopped()
            state = session.state()
            execution = state.get("execution")
            if execution is None or execution.get("id") != move_id:
                last = state.get("lastExecution") or {}
                status = last.get("status", "done")
                return MoveResult(
                    "done" if status == "done" else "stopped",
                    duration=time.monotonic() - t0,
                    message="" if status == "done" else f"The move ended: {status}.",
                )
            if time.monotonic() > deadline:
                self._ctl(session.cancel)
                raise RobotError(f"Timed out waiting for {what}.")
            time.sleep(0.05)

    @staticmethod
    def _blocked_text(plan: dict[str, Any]) -> str:
        blocked = plan.get("blockedBy")
        if blocked:
            return (
                f"The target is inside {', '.join(blocked)}, so the arm went to the "
                "closest pose clear of it."
            )
        return (
            "The target is out of reach or blocked, so the arm went to the closest "
            "pose it can reach."
        )

    def move_tip(
        self,
        arm: Arm,
        position: Any,
        quaternion: Any | None = None,
        *,
        wait: bool = True,
    ) -> MoveResult:
        self.check()
        if arm not in ARMS:
            raise RobotError("Choose the left or right arm.")
        position = as_vector(position, 3, "A tip position")
        if quaternion is None:
            quaternion = self.tip_pose(arm).quaternion
        quaternion = as_vector(quaternion, 4, "A quaternion")
        note = self._avoid(position)
        session = self._session()
        plan = self._ctl(session.plan, arm, position.tolist(), quaternion.tolist())
        result = MoveResult(
            "done",
            position_error=float(plan["positionError"]),
            orientation_error=float(plan["orientationError"]),
            duration=float(plan["duration"]),
        )
        messages = [note] if note else []
        if not plan["reachable"]:
            result.status = "unreachable"
            messages.append(self._blocked_text(plan))
        start = self._ctl(session.execute, plan["id"])
        result.message = " ".join(messages)
        if not wait:
            return result
        done = self._wait_move(start, f"the {arm} arm")
        if done.status != "done":
            result.status = done.status
            result.message = " ".join([*messages, done.message])
        result.duration = done.duration
        return result

    def check_reach(
        self, arm: Arm, position: Any, quaternion: Any | None = None
    ) -> dict[str, Any]:
        position = as_vector(position, 3, "A tip position")
        if quaternion is None:
            quaternion = self.tip_pose(arm).quaternion
        quaternion = as_vector(quaternion, 4, "A quaternion")
        note = self._avoid(position)
        out = self._ctl(
            self._session().preview, arm, position.tolist(), quaternion.tolist()
        )
        result = {
            "reachable": bool(out["reachable"]),
            "positionErrorM": round(float(out["positionError"]), 4),
            "orientationErrorDeg": round(
                math.degrees(float(out["orientationError"])), 2
            ),
            "closestPosition": [round(float(v), 4) for v in out["reached"]["position"]],
        }
        if out.get("blockedBy"):
            result["blockedBy"] = list(out["blockedBy"])
        if note:
            result["note"] = note
        return result

    def move_joints(self, arm: Arm, joints: Any, *, wait: bool = True) -> MoveResult:
        self.check()
        if arm not in ARMS:
            raise RobotError("Choose the left or right arm.")
        target = as_vector(joints, 7, "Arm joints")
        q = self._q()
        if arm == "left":
            q[:7] = target
        else:
            q[7:14] = target
        tip = None
        try:
            left, right = self._planner().tips(q)
            tip = np.asarray((left if arm == "left" else right)[0], float)
        except RobotError:
            pass
        note = self._avoid(tip)
        start = self._ctl(self._session().go_to_joints, arm, target.tolist())
        result = MoveResult("done", duration=float(start.get("duration") or 0.0))
        messages = [note] if note else []
        if not start.get("reached", True):
            gap = float(np.max(np.abs(np.asarray(start["end"]) - target)))
            result.status = "unreachable"
            messages.append(
                "Going there would hit the robot or an obstacle, so the arm stops "
                f"short (up to {gap:.2f} rad from the angles asked for)."
            )
        result.message = " ".join(messages)
        if not wait:
            return result
        done = self._wait_move(start, f"the {arm} arm")
        if done.status != "done":
            result.status = done.status
            result.message = " ".join([*messages, done.message])
        result.duration = done.duration
        return result

    def rest(self, *, wait: bool = True) -> MoveResult:
        self.check()
        note = self._avoid(None)
        start = self._ctl(self._session().go_to_rest)
        if not wait:
            return MoveResult(
                "done", duration=float(start.get("duration") or 0.0), message=note or ""
            )
        result = self._wait_move(start, "the arms to reach rest")
        if note:
            result.message = " ".join(m for m in (note, result.message) if m)
        return result

    def set_gripper(self, arm: Arm, opening: float, *, wait: bool = True) -> None:
        self.check()
        session = self._session()
        self._ctl(session.set_gripper, arm, float(opening))
        if not wait:
            return
        i = ARMS.index(arm)
        deadline = time.monotonic() + 4.0
        while time.monotonic() < deadline:
            self.check()
            target = (session.state().get("gripTarget") or [None, None])[i]
            if target is None:
                return
            time.sleep(0.05)
        raise RobotError(f"Timed out waiting for the {arm} gripper.")

    def stop(self) -> None:
        driver = self.driver
        session = driver.session if driver is not None else None
        if session is None:
            return
        try:
            session.cancel()
        except Exception:  # noqa: BLE001
            _logger.debug("agent: cancel failed", exc_info=True)
        try:
            session.release("agent")
        except Exception:  # noqa: BLE001
            _logger.debug("agent: release failed", exc_info=True)

    # -- base and lift -------------------------------------------------------------------

    def has_base(self) -> bool:
        return bool(self._session().backend.has_base)

    def base_pose(self) -> tuple[float, float, float] | None:
        base = self._session().state().get("base")
        if isinstance(base, dict) and {"x", "y", "yaw"} <= set(base):
            return float(base["x"]), float(base["y"]), float(base["yaw"])
        return None

    def _speeds(self) -> tuple[float, float]:
        speed = self._session().base_speed()
        if speed is None:
            raise RobotError(
                "This robot has no wheeled base, or Jelly is not connected."
            )
        return float(speed[0]), float(speed[1])

    def _has_lidar(self) -> bool:
        if self._lidar_hub is None:
            return False
        present = self._lidar_present
        if present is None:
            try:
                from ..serve.lidar_link import lidar_configured

                present = lidar_configured
            except Exception:  # noqa: BLE001
                return False
        try:
            return bool(present())
        except Exception:  # noqa: BLE001
            return False

    def _guard(self) -> _BaseGuard:
        return _BaseGuard(self._lidar_hub if self._has_lidar() else None, self.cancel)

    def _hold_for(
        self,
        vx: float,
        vy: float,
        wz: float,
        lift: int,
        seconds: float,
        done: Any = None,
        guard: _BaseGuard | None = None,
        velocity: tuple[float, float] = (0.0, 0.0),
    ) -> str | None:
        """Hold a base and lift command for a while. Returns why the lidar
        stopped it, or None."""
        session = self._session()
        end = time.monotonic() + seconds
        try:
            while time.monotonic() < end:
                if self.cancel.is_set():
                    raise Stopped()
                if done is not None and done():
                    break
                if guard is not None:
                    blocked = guard.check(*velocity)
                    if blocked:
                        return blocked
                self._ctl(session.hold, vx, vy, wz, lift, "agent")
                time.sleep(HOLD_PERIOD_S)
        finally:
            try:
                session.release("agent")
            except Exception:  # noqa: BLE001
                pass
        return None

    def drive(self, vx: float, vy: float, wz: float, seconds: float) -> dict[str, Any]:
        self.check()
        linear, angular = self._speeds()
        cap = BASE_SPEED_SCALE
        cmd = (
            float(np.clip(vx / linear, -cap, cap)),
            float(np.clip(vy / linear, -cap, cap)),
            float(np.clip(wz / angular, -cap, cap)),
        )
        start = self.base_pose()
        with self._guard() as guard:
            blocked = self._hold_for(
                *cmd,
                0,
                float(min(max(seconds, 0.0), 10.0)),
                guard=guard,
                velocity=(cmd[0] * linear, cmd[1] * linear),
            )
        time.sleep(0.5)
        end = self.base_pose()
        out: dict[str, Any] = {
            "status": "blocked" if blocked else "done",
            "command": [round(c, 2) for c in cmd],
        }
        if blocked:
            out["message"] = blocked
        elif guard.note:
            out["note"] = guard.note
        if start is not None and end is not None:
            out["movedM"] = round(math.hypot(end[0] - start[0], end[1] - start[1]), 3)
            out["turnedDeg"] = round(
                math.degrees(math.remainder(end[2] - start[2], 2 * math.pi)), 1
            )
            out["end"] = [
                round(end[0], 3),
                round(end[1], 3),
                round(math.degrees(end[2]), 1),
            ]
        return out

    def go_to(
        self, x: float, y: float, yaw: float | None = None, *, tolerance: float = 0.05
    ) -> dict[str, Any]:
        self.check()
        start = self.base_pose()
        if start is None:
            raise RobotError("The base pose is unknown.")
        if math.hypot(x - start[0], y - start[1]) > MAX_GO_TO_M:
            raise RobotError(
                f"That goal is more than {MAX_GO_TO_M:.0f} m away. Drive there in "
                "shorter steps."
            )
        linear, angular = self._speeds()
        goal_yaw = start[2] if yaw is None else float(yaw)
        session = self._session()
        status = "done"
        message = None
        t0 = time.monotonic()
        with self._guard() as guard:
            try:
                while True:
                    if self.cancel.is_set():
                        raise Stopped()
                    pose = self.base_pose() or start
                    dx, dy = x - pose[0], y - pose[1]
                    dist = math.hypot(dx, dy)
                    dyaw = math.remainder(goal_yaw - pose[2], 2 * math.pi)
                    if dist <= tolerance and abs(dyaw) <= math.radians(3):
                        break
                    if time.monotonic() - t0 > 60.0:
                        status = "timeout"
                        break
                    c, s = math.cos(pose[2]), math.sin(pose[2])
                    ex, ey = c * dx + s * dy, -s * dx + c * dy
                    speed = min(linear * BASE_SPEED_SCALE, 1.0 * dist)
                    vx = ex / dist * speed if dist > tolerance / 2 else 0.0
                    vy = ey / dist * speed if dist > tolerance / 2 else 0.0
                    wz = float(
                        np.clip(
                            1.5 * dyaw,
                            -angular * BASE_SPEED_SCALE,
                            angular * BASE_SPEED_SCALE,
                        )
                    )
                    blocked = guard.check(vx, vy)
                    if blocked:
                        status, message = "blocked", blocked
                        break
                    self._ctl(
                        session.hold, vx / linear, vy / linear, wz / angular, 0, "agent"
                    )
                    time.sleep(HOLD_PERIOD_S)
            finally:
                try:
                    session.release("agent")
                except Exception:  # noqa: BLE001
                    pass
        end = self.base_pose() or start
        out: dict[str, Any] = {
            "status": status,
            "pose": [
                round(end[0], 3),
                round(end[1], 3),
                round(math.degrees(end[2]), 1),
            ],
            "distanceLeftM": round(math.hypot(x - end[0], y - end[1]), 3),
        }
        if message:
            out["message"] = message
        elif guard.note:
            out["note"] = guard.note
        return out

    def set_lift(self, raised: float) -> dict[str, Any]:
        self.check()
        session = self._session()
        if session.lift_raised() is None:
            raise RobotError("This robot has no lift, or the lift is not connected.")
        target = float(min(max(raised, 0.0), 1.0))

        def reached() -> bool:
            now = session.lift_raised()
            return now is None or abs(now - target) <= 0.01

        now = session.lift_raised() or 0.0
        direction = 1 if target > now else -1
        self._hold_for(0.0, 0.0, 0.0, direction, 40.0, done=reached)
        return {"raised": round(float(session.lift_raised() or 0.0), 3)}

    # -- sensors --------------------------------------------------------------------------

    def _cameras(self) -> Any:
        self._session()
        cameras = self.driver.cameras
        if cameras is None:
            raise RobotError(
                "No camera is open. Turn on Stream for the cameras under Settings, "
                "then Cameras, and turn the robot on again."
            )
        cameras.wait(cancel=self.cancel)
        return cameras

    def cameras(self) -> list[str]:
        driver = self.driver
        cameras = driver.cameras if driver is not None and driver.state == ON else None
        if cameras is None:
            return []
        out = []
        for slot in cameras.slots:
            if slot == HEAD_CAMERA or not cameras.depth_error(slot):
                out.append(slot)
        return out

    def _camera_pose(self, camera: str) -> np.ndarray | None:
        """The camera's optical frame in the torso frame, or None."""
        link = CAMERA_LINKS.get(camera)
        try:
            poser = self._poser_for()
            if link is None or not poser.has_link(link):
                return None
            q = self._q()
            lift = self._session().lift_raised()
            T_base_cam = poser.base_from(link, q[:7], q[7:14], lift)
            T_base_torso = poser.base_from("root", q[:7], q[7:14], lift)
            return np.linalg.inv(T_base_torso) @ T_base_cam
        except RobotError:
            raise
        except Exception:  # noqa: BLE001 - the picture still helps without a pose
            _logger.debug("agent: no pose for the %s camera", camera, exc_info=True)
            return None

    def _head_frame(self, *, mask_robot: bool) -> CameraFrame:
        """A fresh head camera frame with depth; the robot's own body masked
        out of the depth when ``mask_robot``."""
        cameras = self._cameras()
        depth, rgb, K = cameras.read_depth(HEAD_CAMERA, cancel=self.cancel)
        T_torso_cam = self._camera_pose(HEAD_CAMERA)
        if T_torso_cam is None:
            raise RobotError("This robot model doesn't say where the head camera is.")
        if mask_robot:
            depth = self._mask_robot(depth, K)
        return CameraFrame(
            camera=HEAD_CAMERA,
            rgb=np.ascontiguousarray(rgb[..., :3]).astype(np.uint8),
            K=K,
            depth=depth,
            T_torso_cam=T_torso_cam,
        )

    def _mask_robot(
        self, depth: np.ndarray, K: tuple[float, float, float, float]
    ) -> np.ndarray:
        try:
            poser = self._poser_for()
            q = self._q()
            lift = self._session().lift_raised()
            T_base_cam = poser.base_from(
                CAMERA_LINKS[HEAD_CAMERA], q[:7], q[7:14], lift
            )
            mask = poser.robot_mask(depth, K, T_base_cam, q[:7], q[7:14], lift, step=2)
        except RobotError:
            raise
        except Exception:  # noqa: BLE001 - the capsule filter still applies
            _logger.debug("agent: no robot mask", exc_info=True)
            return depth
        out = np.array(depth, dtype=np.float32, copy=True)
        out[mask] = 0.0
        return out

    def capture(self, camera: str) -> CameraFrame:
        self.check()
        cameras = self._cameras()
        if camera not in cameras.slots:
            raise RobotError(
                f"The {camera} camera is not streaming. Turn on Stream for it under "
                "Settings, then Cameras."
            )
        if not cameras.depth_error(camera):
            depth, rgb, K = cameras.read_depth(camera, cancel=self.cancel)
            return CameraFrame(
                camera=camera,
                rgb=np.ascontiguousarray(rgb[..., :3]).astype(np.uint8),
                K=K,
                depth=depth,
                T_torso_cam=self._camera_pose(camera),
            )
        if camera != HEAD_CAMERA:
            raise RobotError(
                cameras.depth_error(camera) or f"The {camera} camera gives no image."
            )
        return self._preview_frame(cameras)

    def _preview_frame(self, cameras: Any) -> CameraFrame:
        """The head camera's preview picture, without depth."""
        source = cameras.preview()
        if source is None:
            raise RobotError(
                cameras.depth_error(HEAD_CAMERA)
                or "The head camera gives no picture. Check it under Settings, then Cameras."
            )
        source.request()
        try:
            image = None
            deadline = time.monotonic() + 3.0
            asked = time.time()
            while time.monotonic() < deadline:
                try:
                    image, stamp = source.read_latest()
                except Exception:  # noqa: BLE001 - nothing yet
                    image = None
                if image is not None and stamp >= asked - 0.5:
                    break
                time.sleep(0.05)
            if image is None:
                raise RobotError("No picture came from the head camera. Try again.")
        finally:
            try:
                source.release()
            except Exception:  # noqa: BLE001
                pass
        rgb = np.ascontiguousarray(np.asarray(image)[..., :3]).astype(np.uint8)
        h, w = rgb.shape[:2]
        K = (w / 2.0, w / 2.0, w / 2.0, h / 2.0)
        try:
            from ..serve.lidar_color import read_zed_intrinsics

            lens = read_zed_intrinsics(
                source.serial, source.resolution, source.eye
            ).scaled(w, h)
            K = (lens.fx, lens.fy, lens.cx, lens.cy)
        except Exception:  # noqa: BLE001
            _logger.debug("agent: no camera calibration", exc_info=True)
        return CameraFrame(
            camera=HEAD_CAMERA,
            rgb=rgb,
            K=K,
            depth=None,
            T_torso_cam=self._camera_pose(HEAD_CAMERA),
        )

    def lidar(self) -> LidarScan:
        self.check()
        hub = self._lidar_hub
        if hub is None or not self._has_lidar():
            raise RobotError("No lidar is set up on this robot.")
        points = hub.latest_scan(3.0)
        if points is None:
            raise RobotError(
                "No scan came from the lidar. Check it on the Sensors page."
            )
        return LidarScan(points=points)


class _BaseGuard:
    """Stops a base move for something the lidar sees in the way.

    Each check looks at the newest scan with the navigation's obstacle
    monitor (the base's footprint plus a margin, stretched along the
    direction of travel). Without a lidar every check passes, and
    :attr:`note` says the move was not watched.
    """

    def __init__(self, hub: Any, cancel: threading.Event) -> None:
        self.hub = hub
        self.cancel = cancel
        self.note: str | None = None
        self._sub: Any = None
        self._monitor: Any = None
        self._self_box: Any = None

    def __enter__(self) -> _BaseGuard:
        if self.hub is None:
            self.note = (
                "This robot has no lidar, so nothing watched for obstacles on the way."
            )
            return self
        from ..nav.odometry import OdometryConfig
        from ..nav.safety import ObstacleMonitor

        self._monitor = ObstacleMonitor()
        self._self_box = OdometryConfig().self_box
        self._sub = self.hub.subscribe_internal(map=False)
        deadline = time.monotonic() + 3.0
        while self.hub.last_scan(0.5) is None:
            if self.cancel.is_set():
                self.__exit__(None, None, None)
                raise Stopped()
            if time.monotonic() > deadline:
                self.__exit__(None, None, None)
                raise RobotError(
                    "No scan came from the lidar, so the base did not move. Check it "
                    "on the Sensors page."
                )
            time.sleep(0.05)
        return self

    def check(self, vx: float, vy: float) -> str | None:
        """Why the base must stop for this motion (m/s, base frame), or None."""
        if self.hub is None:
            return None
        from ..nav.odometry import crop_box

        scan = self.hub.last_scan(0.5)
        if scan is None:
            return "The lidar stopped sending scans, so the base stopped."
        points = crop_box(np.asarray(scan, np.float64), self._self_box)
        verdict = self._monitor.check(points, vx, vy)
        if verdict.stop:
            return (
                f"Something is {max(0.0, verdict.nearest):.2f} m from the base in "
                "the way, so the base stopped."
            )
        return None

    def __exit__(self, *_: object) -> None:
        sub, self._sub = self._sub, None
        if sub is not None:
            try:
                self.hub.unsubscribe(sub)
            except Exception:  # noqa: BLE001
                pass
