"""The jog session: one owner for the arms, lift and base while jogging.

A :class:`JogSession` runs a fixed-rate control loop on the ``jog``
operation's thread. The control panel reaches it through the serve app,
from other threads, with three kinds of request:

- **Hold commands** (:meth:`JogSession.hold`): the base velocity, lift
  direction and gripper jog twists for the buttons currently held. The page
  sends them continuously while it is connected, zeros included, the way a
  headset streams teleop frames. A release ramps the base, lift and arms
  down like the real controllers; a page that stops sending (closed,
  hidden, disconnected) is a dead command source and everything stops at
  once.
- **Previews** (:meth:`JogSession.preview`): IK to the closest reachable
  tip pose, for the page's live ghost of the arm while a target is dragged.
- **Plans** (:meth:`JogSession.plan`): IK to the closest reachable tip pose
  and a trajectory to it. Nothing moves.
- **Execution** (:meth:`JogSession.execute` / :meth:`JogSession.cancel`):
  stream a plan's trajectory to the arms. It is refused when the arms have
  moved since planning.
- **Navigation** (:meth:`JogSession.set_autopilot`): a
  :class:`BaseAutopilot` (the control panel's map, driving to a goal) steers
  the base while a page is connected and holding nothing. Holding any
  control, a page that stops sending for :data:`NAV_LINK_GRACE_S`, or the
  session ending stops it: the operator always wins. A shorter gap only
  pauses the base, and the drive resumes when the page is back.

While the loop runs, the process's garbage collector is kept off the hot
path: everything allocated at startup is frozen out of its reach (a full
collection over the IK models and the server's heap otherwise pauses every
thread for a few hundred ms, long enough for Jelly to count its link as
lost), and any collection still over 50 ms is logged.

The arms are always streamed a command at the loop rate (the hold pose, or
the jog, when nothing is executing), which keeps the realtime core's
watchdog fed on hardware. Jogged arm targets go through the same stream as
executed plans.
"""

from __future__ import annotations

import asyncio
import logging
import math
import threading
import time
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from scipy.spatial.transform import Rotation

from ..utils.stall_diag import (
    freeze_startup_heap,
    install_gc_pause_logger,
    unfreeze_heap,
)
from .planner import Arm, JogPlan, JogPlanner, Pose, next_move_id
from .servo import FRAMES, ArmJog, Frame, JogLimits

_logger = logging.getLogger(__name__)

# Seconds without a hold command before the page counts as gone. The page
# sends one every 50 ms; this rides out a dropped frame or two.
HOLD_TIMEOUT_S = 0.25
# Seconds without the page before navigation gives up its goal. The base
# stops as soon as the page goes quiet (no command is sent, so Jelly's own
# timeout stops it), so this only decides whether the drive resumes when a
# flaky link (Wi-Fi without antennas, a busy server) comes back.
NAV_LINK_GRACE_S = 5.0
# A plan is refused at execute time if any arm joint has moved further than
# this from where the plan starts.
PLAN_START_TOLERANCE_RAD = 0.02
# Arms closer than this to the rest pose skip the return to rest on stop.
PARK_TOLERANCE_RAD = 0.01
# Number of joints per arm (the gripper is the 8th entry of a motion command).
ARM_DOF = 7
# A preview seeded from the last one is kept only while the arms hold the
# pose it was solved from.
PREVIEW_SEED_TOLERANCE_RAD = 1e-4
SIDES: tuple[Arm, Arm] = ("left", "right")

_session: JogSession | None = None
_session_lock = threading.Lock()


def active_session() -> JogSession | None:
    """The running jog session, or None when the ``jog`` operation is idle."""
    with _session_lock:
        return _session


def _set_active(session: JogSession | None) -> None:
    global _session
    with _session_lock:
        _session = session


class JogError(RuntimeError):
    """A jog request that cannot be carried out; the message is for the operator."""


class JogBackend(Protocol):
    """What the session drives: the simulator or the real robot."""

    mode: str
    connects_arms: bool
    """Whether :meth:`start` opens the arms (False for a Jelly-only robot)."""
    has_arms: bool
    has_lift: bool
    has_base: bool

    async def start(self) -> None: ...
    async def stop(self) -> None: ...
    async def arm_positions(self) -> tuple[np.ndarray, np.ndarray]:
        """Measured ``(8,)`` pose per arm: 7 joints and the gripper."""
        ...

    async def send_arms(self, left: np.ndarray, right: np.ndarray) -> None: ...
    def drive(
        self,
        command: tuple[float, float, float, int] | None,
        dt: float,
        *,
        exact: bool = False,
    ) -> None:
        """Forward this tick's base and lift command; None is a dead source.

        ``exact`` marks a computed command (navigation) that skips the axis
        snap meant for the drive controls.
        """
        ...

    def lift_state(self) -> dict[str, Any] | None: ...
    def base_speed(self) -> tuple[float, float] | None: ...
    def base_state(self) -> dict[str, Any] | None: ...


class BaseAutopilot(Protocol):
    """Something that steers the base on its own, such as navigation."""

    def base_command(self, now: float) -> tuple[float, float, float] | None:
        """The normalized ``(vx, vy, wz)`` to send now; None when not driving."""
        ...

    def take_over(self, message: str) -> None:
        """Stop driving (the operator took over, or Jog is going away)."""
        ...


_NO_TWIST = (0.0,) * 6


@dataclass(frozen=True)
class HoldCommand:
    """What one page is holding: base velocity, lift direction, gripper jogs.

    ``left`` / ``right`` are each gripper's jog twist, ``(x, y, z, roll,
    pitch, yaw)`` in -1..1, in ``frame`` and scaled by ``speed`` (0..1).
    """

    vx: float = 0.0
    vy: float = 0.0
    wz: float = 0.0
    lift: int = 0
    left: tuple[float, ...] = _NO_TWIST
    right: tuple[float, ...] = _NO_TWIST
    frame: Frame = "torso"
    speed: float = 1.0

    @property
    def base(self) -> tuple[float, float, float, int]:
        """The base and lift command the backend takes."""
        return (self.vx, self.vy, self.wz, self.lift)

    @property
    def engaged(self) -> bool:
        return any(v != 0 for v in (*self.base, *self.left, *self.right))


_IDLE = HoldCommand()


@dataclass
class _Source:
    """One page's latest hold command."""

    command: HoldCommand
    at: float
    engaged_at: float


@dataclass
class _Execution:
    """A move streaming to the arms: a plan of one arm, or both arms to rest."""

    id: int
    arm: str  # "left", "right" or "both"
    trajectory: list[np.ndarray]
    step: int = 0
    cancelled: bool = False


def _quaternion(rotation: np.ndarray) -> list[float]:
    """``[x, y, z, w]`` for a rotation matrix."""
    return [float(v) for v in Rotation.from_matrix(rotation).as_quat()]


def _pose_dict(pose: Pose) -> dict[str, list[float]]:
    return {
        "position": [float(v) for v in pose[0]],
        "quaternion": _quaternion(pose[1]),
    }


def _finite(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _twist(value: Any) -> tuple[float, ...]:
    """A gripper jog twist from a request: six numbers, each clipped to -1..1."""
    if value is None:
        return _NO_TWIST
    if not isinstance(value, (list, tuple)) or len(value) != 6:
        raise JogError("An arm jog needs six values: x, y, z, roll, pitch and yaw.")
    if not all(_finite(v) for v in value):
        raise JogError("Arm jog commands must be finite numbers.")
    return tuple(max(-1.0, min(1.0, float(v))) for v in value)


def _pose_from_request(position: list[float], quaternion: list[float]) -> Pose:
    if len(position) != 3 or len(quaternion) != 4:
        raise JogError("A target needs a 3D position and a quaternion.")
    values = [*position, *quaternion]
    if not all(math.isfinite(v) for v in values):
        raise JogError("The target pose has a non-finite value.")
    quat = np.asarray(quaternion, dtype=np.float64)
    norm = float(np.linalg.norm(quat))
    if norm < 1e-6:
        raise JogError("The target orientation is not a valid rotation.")
    rotation = Rotation.from_quat(quat / norm).as_matrix().astype(np.float32)
    return np.asarray(position, dtype=np.float32), rotation


class JogSession:
    """Runs the jog control loop for one backend."""

    def __init__(
        self,
        backend: JogBackend,
        planner_factory: Any,
        *,
        rate: float = 125.0,
        arm_speed: float = 0.6,
        min_duration: float = 1.0,
        jog_limits: JogLimits | None = None,
    ) -> None:
        """
        Args:
            backend:         The simulator or the robot.
            planner_factory: Zero-argument callable building the
                             :class:`JogPlanner` (loading the robot model
                             takes a second or more, so it runs on its own
                             thread).
            rate:            Control loop and trajectory rate in Hz.
            arm_speed:       Average speed (rad/s) of the furthest-moving
                             joint along a planned move.
            min_duration:    Shortest planned move in seconds.
            jog_limits:      Gripper jog speeds and ramps.
        """
        self._backend = backend
        self._rate = float(rate)
        self._arm_speed = float(arm_speed)
        self._min_duration = float(min_duration)
        self._lock = threading.Lock()
        self._sources: dict[str, _Source] = {}
        self._dead_until = -math.inf
        self._command: np.ndarray | None = None  # (14,) joints being held
        self._grip = (0.0, 0.0)
        self._plans: dict[int, JogPlan] = {}
        self._execution: _Execution | None = None
        self._last_result: dict[str, Any] | None = None
        self._tips: dict[str, Any] | None = None
        self._planner: JogPlanner | None = None
        self._planner_error: str | None = None
        self._planner_ready = threading.Event()
        self._planner_factory = planner_factory
        self._jog_limits = jog_limits or JogLimits()
        self._jogs: dict[Arm, ArmJog] | None = None
        # Per arm: (the arms' pose it was solved from, the last preview's
        # solution), the seed for the next preview and plan of that arm.
        self._preview_seed: dict[Arm, tuple[np.ndarray, np.ndarray]] = {}
        self._autopilot: BaseAutopilot | None = None
        # When the page went quiet while navigating (None while it's there).
        self._nav_gap_since: float | None = None
        self._stop = threading.Event()

    # -- planner -----------------------------------------------------------

    def _build_planner(self) -> None:
        try:
            planner = self._planner_factory()
            kinematics = getattr(planner, "kinematics", None)
            if kinematics is not None:
                self._jogs = {
                    side: ArmJog(kinematics, side, self._jog_limits) for side in SIDES
                }
            self._planner = planner
        except Exception as exc:  # noqa: BLE001 - reported to the page
            _logger.exception("jog: IK solver failed to start")
            self._planner_error = f"The IK solver failed to start: {exc}"
        finally:
            self._planner_ready.set()

    def _require_planner(self, timeout: float = 120.0) -> JogPlanner:
        if not self._planner_ready.wait(timeout):
            raise JogError("The IK solver is still starting. Try again in a moment.")
        if self._planner is None:
            raise JogError(self._planner_error or "The IK solver is not available.")
        return self._planner

    # -- requests from the serve app (any thread) --------------------------

    def hold(
        self,
        vx: float,
        vy: float,
        wz: float,
        lift: int,
        source: str = "page",
        *,
        arms: dict[str, Any] | None = None,
        frame: str = "torso",
        speed: float = 1.0,
    ) -> None:
        """Latch ``source``'s held controls.

        ``vx``, ``vy``, ``wz`` are the normalized base velocity and ``lift``
        the lift direction. ``arms`` maps ``"left"`` / ``"right"`` to that
        gripper's jog twist, ``(x, y, z, roll, pitch, yaw)`` in -1..1, in
        ``frame`` (``"torso"`` or ``"gripper"``), scaled by ``speed`` (0..1).

        Each connected page is its own source. Everything follows the source
        that most recently started holding something, so a second page
        sitting idle never cancels the operator's command. An invalid
        command releases the source before it is refused.
        """
        try:
            if not all(_finite(v) for v in (vx, vy, wz)):
                raise JogError("Drive commands must be finite numbers.")
            if lift not in (-1, 0, 1) or isinstance(lift, bool):
                raise JogError("The lift command must be -1, 0 or 1.")
            arms = arms or {}
            if not isinstance(arms, dict) or not set(arms) <= set(SIDES):
                raise JogError("Arm jogs are given per arm: left and right.")
            if frame not in FRAMES:
                raise JogError("Jog in the torso or the gripper frame.")
            if not _finite(speed):
                raise JogError("The jog speed must be a finite number.")
            left, right = _twist(arms.get("left")), _twist(arms.get("right"))
        except JogError:
            self.release(source)
            raise

        def clamp(v: float) -> float:
            return max(-1.0, min(1.0, float(v)))

        # No stick deadzone here: the page's drive pad has its own dead
        # centre, and its speed limit must scale the command linearly.
        self._latch(
            source,
            HoldCommand(
                clamp(vx),
                clamp(vy),
                clamp(wz),
                int(lift),
                left,
                right,
                frame,  # type: ignore[arg-type]
                max(0.0, min(1.0, float(speed))),
            ),
        )

    def navigation_blocker(self) -> str | None:
        """Why the base can't navigate now, or None when it can."""
        backend = self._backend
        if backend.mode != "hardware":
            return "Navigation drives the real robot. Turn off Sim and start Jog again."
        if not backend.has_base:
            return "Jelly's wheels aren't connected, so the robot can't drive."
        return None

    def base_speed(self) -> tuple[float, float] | None:
        """The base's speed (m/s) and turn rate (rad/s) at a full command."""
        return self._backend.base_speed()

    def lift_raised(self) -> float | None:
        """The lift's height as a fraction of travel (1 = fully raised).

        None without a lift, or before it is homed.
        """
        return self._lift_raised()

    def set_autopilot(self, autopilot: BaseAutopilot) -> None:
        """Let ``autopilot`` steer the base (see the module docs).

        Raises :class:`JogError` when the base can't navigate.
        """
        blocker = self.navigation_blocker()
        if blocker is not None:
            raise JogError(blocker)
        with self._lock:
            previous, self._autopilot = self._autopilot, autopilot
        if previous is not None and previous is not autopilot:
            previous.take_over("Stopped: another goal took over.")

    def clear_autopilot(self, autopilot: BaseAutopilot) -> None:
        """Stop listening to ``autopilot``, if it is the one steering."""
        with self._lock:
            if self._autopilot is autopilot:
                self._autopilot = None

    def _base_command(
        self, hold: HoldCommand | None, now: float
    ) -> tuple[tuple[float, float, float, int] | None, bool]:
        """This tick's base and lift command, and whether navigation set it."""
        with self._lock:
            autopilot = self._autopilot
        if autopilot is None:
            self._nav_gap_since = None
            return (None if hold is None else hold.base), False
        if hold is None:
            # Stop the wheels now, but keep the goal through a short gap.
            if self._nav_gap_since is None:
                self._nav_gap_since = now
            elif now - self._nav_gap_since > NAV_LINK_GRACE_S:
                self._nav_gap_since = None
                autopilot.take_over("Stopped: the page lost its link to Jog.")
            return None, False
        self._nav_gap_since = None
        if hold.engaged:
            autopilot.take_over("Stopped: you took over the controls.")
            return hold.base, False
        command = autopilot.base_command(now)
        if command is None:
            return hold.base, False
        return (*command, hold.lift), True

    def release(self, source: str = "page") -> None:
        """``source`` let go of every control."""
        self._latch(source, _IDLE)

    def _latch(self, source: str, command: HoldCommand) -> None:
        now = time.monotonic()
        with self._lock:
            previous = self._sources.get(source)
            if not command.engaged:
                engaged_at = -math.inf
            elif previous is not None and previous.command.engaged:
                engaged_at = previous.engaged_at
            else:
                engaged_at = now
            self._sources[source] = _Source(command, now, engaged_at)

    def disconnect(self, source: str = "page") -> None:
        """``source`` went away. If it was driving, everything stops at once."""
        with self._lock:
            gone = self._sources.pop(source, None)
            if gone is not None and gone.command.engaged:
                self._dead_until = time.monotonic() + HOLD_TIMEOUT_S

    def _still(self) -> bool:
        """Nothing held, executing or navigating: a pause won't be felt."""
        with self._lock:
            return (
                self._execution is None
                and self._autopilot is None
                and not any(s.command.engaged for s in self._sources.values())
            )

    def _effective_hold(self, now: float) -> HoldCommand | None:
        """This tick's held controls; None is a dead command source.

        Call with the lock held. A source that stops sending is dropped; if it
        was holding a control, the base, lift and arms stop at once as they
        do when a headset's link drops, instead of ramping down.
        """
        for name, source in list(self._sources.items()):
            if now - source.at > HOLD_TIMEOUT_S:
                del self._sources[name]
                if source.command.engaged:
                    self._dead_until = now + HOLD_TIMEOUT_S
        if now < self._dead_until or not self._sources:
            return None
        engaged = [s for s in self._sources.values() if s.command.engaged]
        if not engaged:
            return _IDLE
        return max(engaged, key=lambda s: s.engaged_at).command

    def current_q(self) -> np.ndarray:
        with self._lock:
            if self._command is None:
                raise JogError("The arms are still starting.")
            return self._command.copy()

    def plan(
        self, arm: Arm, position: list[float], quaternion: list[float]
    ) -> dict[str, Any]:
        """Plan a move of ``arm``'s tip to a pose. Blocking: run off the event loop."""
        if arm not in ("left", "right"):
            raise JogError("Choose the left or right arm.")
        if not self._backend.has_arms:
            raise JogError("The arms are not connected.")
        target = _pose_from_request(position, quaternion)
        planner = self._require_planner()
        q_now = self.current_q()
        plan = planner.plan(
            q_now,
            arm,
            target,
            speed=self._arm_speed,
            rate=self._rate,
            min_duration=self._min_duration,
            lift_raised=self._lift_raised(),
            seed=self._seed(arm, q_now),
            grip=self._grip,
        )
        with self._lock:
            # Only the latest plan can be executed.
            self._plans = {plan.id: plan}
        return self._plan_dict(plan, planner)

    def preview(
        self, arm: Arm, position: list[float], quaternion: list[float]
    ) -> dict[str, Any]:
        """The closest reachable pose of ``arm``'s tip to a target, for the
        page's live preview. Nothing moves. Blocking (a few milliseconds):
        run off the event loop.

        Each preview starts from the last one's solution while the arms hold
        still, so the previewed arm moves continuously as the target is
        dragged, and a Plan of the same target lands on the same pose.
        """
        if arm not in ("left", "right"):
            raise JogError("Choose the left or right arm.")
        if not self._backend.has_arms:
            raise JogError("The arms are not connected.")
        target = _pose_from_request(position, quaternion)
        planner = self._require_planner(timeout=0.0)
        q_now = self.current_q()
        solution = planner.solve(
            q_now,
            arm,
            target,
            self._lift_raised(),
            seed=self._seed(arm, q_now),
            grip=self._grip,
        )
        with self._lock:
            self._preview_seed[arm] = (q_now.copy(), solution.q.copy())
        own = planner.indices(arm)
        return {
            "arm": arm,
            "target": _pose_dict(target),
            "reached": _pose_dict(solution.tip),
            "reachable": solution.reached,
            "positionError": float(solution.position_error),
            "orientationError": float(solution.orientation_error),
            "joints": [float(solution.q[i]) for i in own],
        }

    def _seed(self, arm: Arm, q_now: np.ndarray) -> np.ndarray | None:
        """The last preview's solution for ``arm``, if the arms haven't moved."""
        with self._lock:
            seed = self._preview_seed.get(arm)
        if seed is None:
            return None
        if float(np.max(np.abs(seed[0] - q_now))) > PREVIEW_SEED_TOLERANCE_RAD:
            return None
        return seed[1]

    def _lift_raised(self) -> float | None:
        lift = self._backend.lift_state()
        return None if lift is None else lift.get("raised")

    def _plan_dict(self, plan: JogPlan, planner: JogPlanner) -> dict[str, Any]:
        solution = plan.solution
        own = planner.indices(plan.arm)
        return {
            "id": plan.id,
            "arm": plan.arm,
            "target": _pose_dict(plan.target),
            "reached": _pose_dict(solution.tip),
            "reachable": solution.reached,
            "positionError": float(solution.position_error),
            "orientationError": float(solution.orientation_error),
            "joints": [float(solution.q[i]) for i in own],
            "start": [float(plan.q_from[i]) for i in own],
            "path": [[float(v) for v in p] for p in plan.path],
            "duration": float(plan.duration),
        }

    def execute(self, plan_id: int) -> dict[str, Any]:
        """Start streaming a plan to the arms."""
        with self._lock:
            plan = self._plans.get(plan_id)
            if plan is None:
                raise JogError("That plan is out of date. Plan the move again.")
            if self._execution is not None:
                raise JogError("A move is already running. Stop it first.")
            if self._command is None:
                raise JogError("The arms are still starting.")
            drift = float(np.max(np.abs(self._command - plan.q_from)))
            if drift > PLAN_START_TOLERANCE_RAD:
                del self._plans[plan_id]
                raise JogError(
                    "The arm moved after this plan was made. Plan the move again."
                )
            del self._plans[plan_id]
            self._execution = _Execution(plan.id, plan.arm, plan.trajectory)
            self._last_result = None
        return {"id": plan.id, "duration": plan.duration}

    def go_to_rest(self) -> dict[str, Any]:
        """Move both arms to the rest pose, along the collision-aware path the
        session parks on when it stops. Runs like an executed plan (Stop move
        halts it). Blocking: run off the event loop. ``id`` is None when the
        arms are already at rest.
        """
        from ..teleop.config import VRTeleopConfig
        from .backends import rest_q

        if not self._backend.has_arms:
            raise JogError("The arms are not connected.")
        planner = self._require_planner()
        with self._lock:
            if self._execution is not None:
                raise JogError("A move is already running. Stop it first.")
        q_now = self.current_q()
        rest = rest_q()
        if float(np.max(np.abs(q_now - rest))) <= PARK_TOLERANCE_RAD:
            return {"id": None, "duration": 0.0}
        planner.kinematics.set_lift(self._lift_raised())
        planner.kinematics.set_gripper(*self._grip)
        config = VRTeleopConfig()
        trajectory = planner.joint_trajectory(
            q_now,
            rest,
            speed=config.reset_speed,
            rate=self._rate,
            min_duration=config.reset_min_duration,
        )
        with self._lock:
            if self._execution is not None:
                raise JogError("A move is already running. Stop it first.")
            if (
                self._command is None
                or float(np.max(np.abs(self._command - q_now)))
                > PLAN_START_TOLERANCE_RAD
            ):
                raise JogError("The arms moved while the path was planned. Try again.")
            move = _Execution(next_move_id(), "both", trajectory)
            self._execution = move
            self._plans = {}
            self._last_result = None
        return {"id": move.id, "duration": len(trajectory) / self._rate}

    def cancel(self) -> bool:
        """Stop a running move where it is. False when nothing was running."""
        with self._lock:
            if self._execution is None:
                return False
            self._execution.cancelled = True
            return True

    def state(self) -> dict[str, Any]:
        """Snapshot for the page."""
        with self._lock:
            command = None if self._command is None else self._command.copy()
            execution = self._execution
            hold = self._effective_hold(time.monotonic())
            tips = self._tips
            last = self._last_result
        jogs = self._jogs
        arms = None
        if command is not None:
            arms = {
                "left": [float(v) for v in command[:ARM_DOF]],
                "right": [float(v) for v in command[ARM_DOF:]],
            }
        return {
            "mode": self._backend.mode,
            "ready": self._planner_ready.is_set() and self._planner is not None,
            "solverError": self._planner_error,
            "hasArms": self._backend.has_arms,
            "arms": arms,
            "grip": list(self._grip),
            "tips": tips,
            "lift": self._backend.lift_state(),
            "base": self._backend.base_state(),
            "hold": {
                "active": hold is not None,
                "drive": list((hold or _IDLE).base[:3]),
                "lift": (hold or _IDLE).lift,
                "arms": {
                    "left": list((hold or _IDLE).left),
                    "right": list((hold or _IDLE).right),
                },
            },
            "armJog": None
            if jogs is None
            else {
                side: {"moving": jog.moving, "limited": jog.limited}
                for side, jog in jogs.items()
            },
            "execution": None
            if execution is None
            else {
                "id": execution.id,
                "arm": execution.arm,
                "progress": execution.step / max(1, len(execution.trajectory)),
            },
            "lastExecution": last,
        }

    # -- control loop (the operation's thread) -----------------------------

    def stop(self) -> None:
        self._stop.set()

    async def run(self, stop_event: threading.Event | None = None) -> None:
        """Run until :meth:`stop`, ``stop_event`` or cancellation.

        Reports its startup to the control panel (:mod:`almond_axol.progress`):
        connecting the arms and Jelly (just Jelly when there are no arms), then
        the IK solver, ready once both are up.
        """
        from .. import progress

        backend = self._backend
        # A Jelly-only run connects to Jelly instead of the arms.
        connect = "arms" if backend.connects_arms else "jelly"
        progress.plan([connect, "ik"])
        progress.step(connect)
        threading.Thread(
            target=self._build_planner, name="axol-jog-ik", daemon=True
        ).start()
        await backend.start()
        _set_active(self)
        progress.step("ik")
        announced = False
        gc_frozen = False
        uninstall_gc_log = install_gc_pause_logger(_logger, min_ms=50.0)
        try:
            if backend.has_arms:
                left, right = await backend.arm_positions()
                with self._lock:
                    self._command = np.concatenate(
                        [left[:ARM_DOF], right[:ARM_DOF]]
                    ).astype(np.float32)
                    self._grip = (float(left[ARM_DOF]), float(right[ARM_DOF]))
            dt = 1.0 / self._rate
            last = time.monotonic()
            tick = 0
            while not self._stop.is_set() and not (stop_event and stop_event.is_set()):
                started = time.monotonic()
                elapsed = min(0.1, started - last)
                last = started
                if not announced and self._planner_ready.is_set():
                    progress.ready()
                    announced = True
                    # The IK models are built: freeze the startup heap so a
                    # full collection doesn't stall the loop later. The
                    # one-off sweep takes a moment, so only while nothing
                    # moves.
                    if not gc_frozen and self._still():
                        frozen = freeze_startup_heap()
                        gc_frozen = True
                        _logger.info("jog: froze %d startup objects", frozen)
                with self._lock:
                    hold = self._effective_hold(started)
                # A late tick moves the arms at most two ticks' worth.
                await self._step_arms(hold, min(elapsed, 2.0 * dt))
                base, navigating = self._base_command(hold, started)
                if navigating:
                    backend.drive(base, elapsed, exact=True)
                else:
                    backend.drive(base, elapsed)
                if tick % max(1, round(self._rate / 15)) == 0:
                    self._refresh_tips()
                tick += 1
                spent = time.monotonic() - started
                await asyncio.sleep(max(0.0, dt - spent))
        finally:
            uninstall_gc_log()
            if gc_frozen:
                unfreeze_heap()
            _set_active(None)
            with self._lock:
                autopilot, self._autopilot = self._autopilot, None
            if autopilot is not None:
                autopilot.take_over("Stopped: Jog stopped.")
            backend.drive(None, 0.0)
            try:
                await self._park()
            finally:
                await backend.stop()

    async def _park(self) -> None:
        """Drive the arms back to rest before the torque comes off.

        Stopping disables the arms, and a disabled arm falls, so the session
        ends the way teleop and waypoints do: a collision-aware move to the
        rest pose. Skipped when the arms never moved under this session (the
        IK solver never came up) or are already at rest.
        """
        from ..teleop.config import VRTeleopConfig
        from .backends import rest_q

        planner = self._planner
        with self._lock:
            self._execution = None
            command = None if self._command is None else self._command.copy()
            grip = self._grip
        if planner is None or command is None or not self._backend.has_arms:
            return
        rest = rest_q()
        if float(np.max(np.abs(command - rest))) <= PARK_TOLERANCE_RAD:
            return
        config = VRTeleopConfig()
        _logger.info("jog: returning the arms to rest before stopping")
        trajectory = await asyncio.to_thread(
            planner.joint_trajectory,
            command,
            rest,
            speed=config.reset_speed,
            rate=self._rate,
            min_duration=config.reset_min_duration,
        )
        dt = 1.0 / self._rate
        for q in trajectory:
            started = time.monotonic()
            with self._lock:
                self._command = q.copy()
            left = np.append(q[:ARM_DOF], grip[0]).astype(np.float32)
            right = np.append(q[ARM_DOF:], grip[1]).astype(np.float32)
            await self._backend.send_arms(left, right)
            await asyncio.sleep(max(0.0, dt - (time.monotonic() - started)))

    async def _step_arms(self, hold: HoldCommand | None, dt: float) -> None:
        backend = self._backend
        if not backend.has_arms:
            return
        with self._lock:
            execution = self._execution
            if execution is not None:
                trajectory = execution.trajectory
                if execution.cancelled or execution.step >= len(trajectory):
                    finished = not execution.cancelled
                    self._last_result = {
                        "id": execution.id,
                        "arm": execution.arm,
                        "status": "done" if finished else "stopped",
                    }
                    self._execution = None
                else:
                    self._command = trajectory[execution.step].copy()
                    execution.step += 1
            executing = self._execution is not None
            command = None if self._command is None else self._command.copy()
            grip = self._grip
        if command is None:
            return
        command = self._jog_arms(command, None if executing else hold, executing, dt)
        left = np.append(command[:ARM_DOF], grip[0]).astype(np.float32)
        right = np.append(command[ARM_DOF:], grip[1]).astype(np.float32)
        await backend.send_arms(left, right)

    def _jog_arms(
        self,
        command: np.ndarray,
        hold: HoldCommand | None,
        executing: bool,
        dt: float,
    ) -> np.ndarray:
        """Advance held gripper jogs by one tick; returns the arm command.

        A planned move owns the arms: it stops any jog at once, as does a
        dead command source (``hold`` None).
        """
        jogs = self._jogs
        planner = self._planner
        if jogs is None or planner is None:
            return command
        if executing:
            for jog in jogs.values():
                jog.stop()
            return command
        jogged = False
        for side, jog in jogs.items():
            twist = None if hold is None else getattr(hold, side)
            if twist is not None and not any(twist) and not jog.moving:
                continue
            if not jogged and twist is not None:
                planner.kinematics.set_lift(self._lift_raised())
                planner.kinematics.set_gripper(*self._grip)
            q = jog.step(
                command,
                None if twist is None else np.asarray(twist),
                dt,
                frame=hold.frame if hold is not None else "torso",
                speed=hold.speed if hold is not None else 0.0,
            )
            if q is not None:
                command = q
                jogged = True
        if jogged:
            with self._lock:
                # A plan that started meanwhile wins the arms.
                if self._execution is None:
                    self._command = command.copy()
                else:
                    command = self._command.copy()
        return command

    def _refresh_tips(self) -> None:
        planner = self._planner
        if planner is None:
            return
        with self._lock:
            command = None if self._command is None else self._command.copy()
        if command is None:
            return
        poses = planner.tips(command, blocking=False)
        if poses is None:
            return
        left, right = poses
        tips = {"left": _pose_dict(left), "right": _pose_dict(right)}
        with self._lock:
            self._tips = tips
