"""The real robot, for the agent: Teleop's command target.

The agent sends its commands to the command target of the running Teleop
operation, the same one the Teleop page's arm and base controls use
(:func:`almond_axol.jog.session.active_session`). So the operation's safety
applies to the agent too: arm moves are planned collision-aware paths, the
base obeys the obstacle stop and the software E-stop, and the arms return
to rest when the operation stops.

The agent needs no one to start it. :meth:`LiveRobot.connect` starts Teleop
when nothing is running (through the control panel's own Start, see
``robot_control`` in :mod:`almond_axol.serve.app`) and waits for the arms.
Teleop it started this way it stops again (which parks the arms) when no
chat has used the robot for :data:`IDLE_RELEASE_S`, or when
:meth:`LiveRobot.release` is called (the last Robot chat switched to sim).
A Teleop someone else started is used as it is and left running.

Limits the agent adds on top:

- base drives run at :data:`BASE_SPEED_SCALE` of full speed, and one
  ``go_to`` covers at most :data:`MAX_GO_TO_M`;
- every call checks the session's stop flag; Stop cancels the move.

The head camera comes from the operation's video relay (its preview), with
no depth. Lidar scans come from the control panel's lidar hub.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections.abc import Callable
from typing import Any

import numpy as np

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
# Starting Teleop: how long the arms and the IK solver may take.
START_TIMEOUT_S = 240.0
# Teleop the agent started stops after this long unused (s).
IDLE_RELEASE_S = 600.0
IDLE_CHECK_S = 15.0
STARTING = "Starting the robot. Wait for the arms to connect."
NOT_RUNNING = "The robot stopped. Send the request again to start it."
NO_CONTROL = (
    "No operation is driving the robot. Start Teleop on the control panel, then "
    "try again."
)
IDLE = "The agent starts the robot when you send a request."


class LiveRobot(Robot):
    mode = "robot"

    def __init__(
        self,
        *,
        settings: Any = None,
        lidar_hub: Any = None,
        session_getter: Any = None,
        control: Any = None,
        in_use: Callable[[], bool] | None = None,
        idle_release_s: float = IDLE_RELEASE_S,
    ) -> None:
        """
        Args:
            settings:       The control panel's settings store.
            lidar_hub:      The control panel's lidar hub, for scans.
            session_getter: The running command target (tests replace it).
            control:        Starts and stops Teleop (``robot_control`` in
                            :mod:`almond_axol.serve.app`); None leaves
                            starting the robot to the operator.
            in_use:         Whether a chat is using the robot right now.
            idle_release_s: Stop Teleop the agent started after this long
                            unused.
        """
        super().__init__()
        self._settings = settings
        self._lidar_hub = lidar_hub
        if session_getter is None:
            from ..jog.session import active_session

            session_getter = active_session
        self._session_getter = session_getter
        self._control = control
        self._in_use = in_use
        self._idle_release_s = float(idle_release_s)
        self._connect_lock = threading.Lock()
        self._owned: str | None = None  # the operation the agent started
        self._starting = False
        self._last_error: str | None = None
        self._last_used = time.monotonic()
        self._poser: Any = None
        self._camera_mount: Any = None
        self._preview: Any = None

    # -- the target ---------------------------------------------------------------

    def _session(self) -> Any:
        session = self._session_getter()
        if session is None:
            raise RobotError(NOT_RUNNING if self._control is not None else NO_CONTROL)
        self._last_used = time.monotonic()
        return session

    def require_connection(self) -> None:
        self._session()

    def _ready(self, session: Any) -> bool:
        try:
            return bool(session.state().get("ready"))
        except Exception:  # noqa: BLE001 - a session shutting down
            return False

    def ready(self) -> bool:
        """Whether the robot is running and its IK solver is up."""
        session = self._session_getter()
        return session is not None and self._ready(session)

    def connect(
        self,
        *,
        cancel: threading.Event | None = None,
        notify: Callable[[str], None] | None = None,
    ) -> None:
        """Make sure the robot is running, starting Teleop if nothing is.

        Blocks until the arms and the IK solver are up. ``notify`` gets a
        line for the operator when the robot has to start. Raises
        :class:`RobotError` when another operation holds the robot or Teleop
        fails to start, and :class:`Stopped` when ``cancel`` is set.
        """
        if self.ready():
            self._last_used = time.monotonic()
            return
        control = self._control
        if control is None:
            self.require_connection()
            return
        with self._connect_lock:
            if self.ready():
                self._last_used = time.monotonic()
                return
            self._last_error = None
            current = control.current()
            if current is not None and current["op"] != "teleop":
                raise RobotError(_busy_text(current["label"]))
            op_id = None if current is None else current["id"]
            self._starting = True
            try:
                if current is None:
                    if notify is not None:
                        notify(STARTING)
                    try:
                        op_id = str(control.start()["id"])
                    except Exception as exc:  # noqa: BLE001 - shown to the operator
                        raise RobotError(f"The robot did not start: {exc}") from None
                    self._owned = op_id
                    _logger.info("agent: started Teleop to drive the robot")
                    threading.Thread(
                        target=self._watch_idle,
                        args=(op_id,),
                        name="agent-robot-idle",
                        daemon=True,
                    ).start()
                self._wait_ready(control, op_id, cancel)
            except RobotError as exc:
                self._last_error = str(exc)
                raise
            finally:
                self._starting = False
            self._last_used = time.monotonic()

    def _wait_ready(self, control: Any, op_id: str | None, cancel: Any) -> None:
        deadline = time.monotonic() + START_TIMEOUT_S
        while True:
            session = self._session_getter()
            if session is not None and self._ready(session):
                return
            current = control.current()
            if current is None or (op_id is not None and current["id"] != op_id):
                result = control.result(op_id) if op_id is not None else None
                error = (result or {}).get(
                    "error"
                ) or "Teleop stopped while it started."
                raise RobotError(f"The robot did not start: {error}")
            if cancel is not None and cancel.is_set():
                raise Stopped("Stopped while the robot was starting.")
            if time.monotonic() > deadline:
                raise RobotError(
                    "The robot took too long to start. Check Teleop's log on the "
                    "control panel."
                )
            time.sleep(0.25)

    def release(self) -> None:
        """Stop the Teleop the agent started, if it still runs (parks the arms)."""
        owned, self._owned = self._owned, None
        if owned is None or self._control is None:
            return
        _logger.info("agent: stopping the Teleop it started")
        try:
            self._control.stop(owned)
        except Exception:  # noqa: BLE001 - the operator can still stop it
            _logger.warning("agent: stopping Teleop failed", exc_info=True)

    def _watch_idle(self, op_id: str) -> None:
        """Stop the Teleop the agent started once no chat has used it for a while."""
        while self._owned == op_id:
            time.sleep(IDLE_CHECK_S)
            if self._owned != op_id:
                return
            current = self._control.current() if self._control is not None else None
            if current is None or current["id"] != op_id:
                # Someone stopped it, or it ended on its own.
                if self._owned == op_id:
                    self._owned = None
                return
            if self._in_use is not None and self._in_use():
                self._last_used = time.monotonic()
                continue
            if time.monotonic() - self._last_used >= self._idle_release_s:
                self.release()
                return

    def status(self) -> dict[str, Any]:
        session = self._session_getter()
        if session is None:
            out: dict[str, Any] = {"connected": False, "starting": self._starting}
            control = self._control
            current = control.current() if control is not None else None
            if self._starting:
                out["message"] = STARTING
            elif current is not None and current["op"] != "teleop":
                out["busy"] = current["label"]
                out["message"] = _busy_text(current["label"])
            elif self._last_error:
                out["error"] = self._last_error
                out["message"] = self._last_error
            else:
                out["message"] = IDLE if control is not None else NO_CONTROL
            return out
        try:
            state = session.state()
        except Exception as exc:  # noqa: BLE001
            return {"connected": False, "message": str(exc)}
        ready = bool(state.get("ready"))
        return {
            "connected": ready,
            "starting": self._starting or not ready,
            "simulated": state.get("mode") != "hardware",
            "ready": ready,
            "arms": bool(state.get("hasArms")),
            "base": state.get("base") is not None,
            "lift": state.get("lift") is not None,
            "owner": state.get("owner"),
            "startedByAgent": self._owned is not None,
            **({} if ready else {"message": STARTING}),
        }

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
        state = self._state()
        model = None
        try:
            from ..settings import resolve_robot_model

            model = resolve_robot_model().value
        except Exception:  # noqa: BLE001 - a guess is fine for the description
            pass
        return {
            "mode": "robot",
            "model": model,
            "simulatedHardware": state.get("mode") != "hardware",
            "arms": bool(state.get("hasArms")),
            "base": state.get("base") is not None,
            "lift": state.get("lift") is not None,
            "lidar": self._lidar_hub is not None,
            "cameras": self.cameras(),
            "gripperMaxOpeningM": 0.095,
            "owner": state.get("owner"),
        }

    def state(self) -> dict[str, Any]:
        state = self._state()
        arms = state.get("arms") or {}
        tips = state.get("tips") or {}
        out: dict[str, Any] = {
            "mode": "robot",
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
        if state.get("owner"):
            out["armsDrivenBy"] = state["owner"]
        return out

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
        session = self._session()
        plan = self._ctl(session.plan, arm, position.tolist(), quaternion.tolist())
        result = MoveResult(
            "done",
            position_error=float(plan["positionError"]),
            orientation_error=float(plan["orientationError"]),
            duration=float(plan["duration"]),
        )
        if not plan["reachable"]:
            result.status = "unreachable"
            result.message = "The target is out of reach or blocked; the arm went to the closest pose it can reach."
        start = self._ctl(session.execute, plan["id"])
        if not wait:
            return result
        done = self._wait_move(start, f"the {arm} arm")
        if done.status != "done":
            result.status = done.status
            result.message = done.message
        result.duration = done.duration
        return result

    def check_reach(
        self, arm: Arm, position: Any, quaternion: Any | None = None
    ) -> dict[str, Any]:
        position = as_vector(position, 3, "A tip position")
        if quaternion is None:
            quaternion = self.tip_pose(arm).quaternion
        quaternion = as_vector(quaternion, 4, "A quaternion")
        out = self._ctl(
            self._session().preview, arm, position.tolist(), quaternion.tolist()
        )
        return {
            "reachable": bool(out["reachable"]),
            "positionErrorM": round(float(out["positionError"]), 4),
            "orientationErrorDeg": round(
                math.degrees(float(out["orientationError"])), 2
            ),
            "closestPosition": [round(float(v), 4) for v in out["reached"]["position"]],
        }

    def move_joints(self, arm: Arm, joints: Any, *, wait: bool = True) -> MoveResult:
        self.check()
        if arm not in ARMS:
            raise RobotError("Choose the left or right arm.")
        target = as_vector(joints, 7, "Arm joints")
        start = self._ctl(self._session().go_to_joints, arm, target.tolist())
        result = MoveResult("done", duration=float(start.get("duration") or 0.0))
        if not start.get("reached", True):
            gap = float(np.max(np.abs(np.asarray(start["end"]) - target)))
            result.status = "unreachable"
            result.message = (
                "Going there would hit the body or the other arm, so the arm stops "
                f"short (up to {gap:.2f} rad from the angles asked for)."
            )
        if not wait:
            return result
        done = self._wait_move(start, f"the {arm} arm")
        if done.status != "done":
            result.status = done.status
            result.message = done.message
        result.duration = done.duration
        return result

    def rest(self, *, wait: bool = True) -> MoveResult:
        self.check()
        start = self._ctl(self._session().go_to_rest)
        if not wait:
            return MoveResult("done", duration=float(start.get("duration") or 0.0))
        return self._wait_move(start, "the arms to reach rest")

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
        session = self._session_getter()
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
        return self._state().get("base") is not None

    def base_pose(self) -> tuple[float, float, float] | None:
        session = self._session()
        getter = getattr(session, "base_pose", None)
        pose = getter() if callable(getter) else None
        if pose is None:
            base = session.state().get("base")
            if isinstance(base, dict) and {"x", "y", "yaw"} <= set(base):
                pose = (base["x"], base["y"], base["yaw"])
        if pose is None:
            return None
        return float(pose[0]), float(pose[1]), float(pose[2])

    def _speeds(self) -> tuple[float, float]:
        speed = self._session().base_speed()
        if speed is None:
            raise RobotError(
                "This robot has no wheeled base, or Jelly is not connected."
            )
        return float(speed[0]), float(speed[1])

    def _hold_for(
        self,
        vx: float,
        vy: float,
        wz: float,
        lift: int,
        seconds: float,
        done: Any = None,
    ) -> None:
        session = self._session()
        end = time.monotonic() + seconds
        try:
            while time.monotonic() < end:
                if self.cancel.is_set():
                    raise Stopped()
                if done is not None and done():
                    break
                self._ctl(session.hold, vx, vy, wz, lift, "agent")
                time.sleep(HOLD_PERIOD_S)
        finally:
            try:
                session.release("agent")
            except Exception:  # noqa: BLE001
                pass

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
        self._hold_for(*cmd, 0, float(min(max(seconds, 0.0), 10.0)))
        time.sleep(0.5)
        end = self.base_pose()
        out: dict[str, Any] = {"command": [round(c, 2) for c in cmd]}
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
            raise RobotError(
                "The base pose is unknown. Load a map on the Sensors page so the robot can localize."
            )
        if math.hypot(x - start[0], y - start[1]) > MAX_GO_TO_M:
            raise RobotError(
                f"That goal is more than {MAX_GO_TO_M:.0f} m away. Drive there in shorter steps, "
                "or use Go to on the map."
            )
        linear, angular = self._speeds()
        goal_yaw = start[2] if yaw is None else float(yaw)
        session = self._session()
        status = "done"
        t0 = time.monotonic()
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
        blocker = getattr(session, "navigation_blocker", None)
        if callable(blocker) and blocker():
            out["message"] = blocker()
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

    def cameras(self) -> list[str]:
        from ..video import preview as camera_preview

        state = camera_preview.current()
        return ["overhead"] if state.status == camera_preview.READY else []

    def capture(self, camera: str) -> CameraFrame:
        self.check()
        from ..video import preview as camera_preview

        if camera != "overhead":
            raise RobotError(
                "On the robot the agent can see through the overhead camera only."
            )
        state = camera_preview.current()
        if state.status != camera_preview.READY or state.source is None:
            raise RobotError(
                state.message
                or "The head camera is not streaming. Assign it under Settings, then "
                "Cameras, and turn on streaming for it."
            )
        source = state.source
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
        T_torso_cam = None
        try:
            from ..serve.lidar_color import read_zed_intrinsics

            lens = read_zed_intrinsics(
                source.serial, source.resolution, source.eye
            ).scaled(w, h)
            K = (lens.fx, lens.fy, lens.cx, lens.cy)
            T_torso_cam = self._torso_from_camera()
        except Exception:  # noqa: BLE001 - the picture still helps without a pose
            _logger.debug("agent: no camera calibration or pose", exc_info=True)
        return CameraFrame(
            camera=camera, rgb=rgb, K=K, depth=None, T_torso_cam=T_torso_cam
        )

    def _torso_from_camera(self) -> np.ndarray:
        from ..constants import AxolModel, urdf_path
        from ..scene.posing import RobotPoser
        from ..settings import (
            resolve_gripper,
            resolve_jelly_design,
            resolve_robot_model,
        )

        if self._poser is None:
            model = resolve_robot_model()
            mobile = model is AxolModel.MOBILE
            self._poser = RobotPoser.from_urdf(
                urdf_path(
                    model,
                    gripper=resolve_gripper(None) if mobile else "parallel",
                    jelly=resolve_jelly_design(None) if mobile else "standard",
                )
            )
        q = self._q()
        lift = self._session().lift_raised()
        T_base_cam = self._poser.base_from(
            "head_camera_left_optical", q[:7], q[7:14], lift
        )
        T_base_torso = self._poser.base_from("root", q[:7], q[7:14], lift)
        return np.linalg.inv(T_base_torso) @ T_base_cam

    def pixel_to_point(self, camera: str, u: float, v: float) -> np.ndarray:
        raise RobotError(
            "The head camera has no depth on the robot yet. Estimate the point from the "
            "picture and check it with arm_check_reach, or move a wrist above it and look."
        )

    def lidar(self) -> LidarScan:
        self.check()
        hub = self._lidar_hub
        if hub is None:
            raise RobotError("No lidar is set up on this robot.")
        points = hub.latest_scan(3.0)
        if points is None:
            raise RobotError(
                "No scan came from the lidar. Check it on the Sensors page."
            )
        return LidarScan(points=points)


def _busy_text(label: str) -> str:
    return f"{label} is running on the robot. Stop it on the control panel, then try again."
