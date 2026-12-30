"""The jog session: a standalone control loop around a :class:`JogController`.

A :class:`JogSession` runs a fixed-rate control loop that streams a
:class:`~almond_axol.jog.controller.JogController`'s commands to a
:class:`JogBackend` (the simulator or the real robot). The controller holds
everything a page asks for (holds, previews, plans, gripper jogs,
navigation); see :mod:`almond_axol.jog.controller`. The Teleop operation
drives the same controller from its own loop instead
(:class:`~almond_axol.teleop.page.TeleopArbiter`).

While the loop runs, the process's garbage collector is kept off the hot
path: everything allocated at startup is frozen out of its reach (a full
collection over the IK models and the server's heap otherwise pauses every
thread for a few hundred ms, long enough for Jelly to count its link as
lost), and any collection still over 50 ms is logged.

The arms are always streamed a command at the loop rate (the hold pose, or
the jog, when nothing is executing), which keeps the realtime core's
watchdog fed on hardware. Jogged arm targets go through the same stream as
executed plans.

:func:`active_session` is how the serve app finds the page's command
target: a running :class:`JogSession`, or the Teleop operation's arbiter.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from typing import Any, Protocol

import numpy as np

from ..kinematics.arm_ik import Obstacles
from ..utils.stall_diag import (
    freeze_startup_heap,
    install_gc_pause_logger,
    unfreeze_heap,
)
from .controller import (
    _IDLE,
    ARM_DOF,
    HOLD_TIMEOUT_S,
    IDLE_HOLD_TIMEOUT_S,
    NAV_LINK_GRACE_S,
    PARK_TOLERANCE_RAD,
    PLAN_START_TOLERANCE_RAD,
    SIDES,
    BaseAutopilot,
    HoldCommand,
    JogController,
    JogError,
)
from .planner import Arm
from .servo import JogLimits
from .two_arms import Reservation

__all__ = [
    "_IDLE",
    "ARM_DOF",
    "HOLD_TIMEOUT_S",
    "IDLE_HOLD_TIMEOUT_S",
    "NAV_LINK_GRACE_S",
    "PARK_TOLERANCE_RAD",
    "PLAN_START_TOLERANCE_RAD",
    "SIDES",
    "BaseAutopilot",
    "HoldCommand",
    "JogBackend",
    "JogError",
    "JogSession",
    "active_session",
]

_logger = logging.getLogger(__name__)

_session: Any = None
_session_lock = threading.Lock()


def active_session() -> Any:
    """The page's running command target, or None when nothing is running.

    A :class:`JogSession`, or the Teleop operation's
    :class:`~almond_axol.teleop.page.TeleopArbiter`; both have the same
    public API.
    """
    with _session_lock:
        return _session


def _set_active(session: Any) -> None:
    global _session
    with _session_lock:
        _session = session


def _clear_active(session: Any) -> None:
    """Unregister ``session`` if it is still the active one."""
    global _session
    with _session_lock:
        if _session is session:
            _session = None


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
    def jog_head(self, command: tuple[float, float]) -> None:
        """Turn the head while held: pan (left) and tilt (up), each -1..1."""
        ...

    def center_head(self) -> None:
        """Turn the head back to straight ahead."""
        ...

    def head_state(self) -> dict[str, Any] | None:
        """The head's angles in rad, or None without a head."""
        ...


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
                             :class:`~almond_axol.jog.planner.JogPlanner`
                             (loading the robot model takes a second or
                             more, so it runs on its own thread).
            rate:            Control loop and trajectory rate in Hz.
            arm_speed:       Average speed (rad/s) of the furthest-moving
                             joint along a planned move.
            min_duration:    Shortest planned move in seconds.
            jog_limits:      Gripper jog speeds and ramps.
        """
        self._backend = backend
        self._rate = float(rate)
        self.controller = JogController(
            backend,
            planner_factory,
            rate=rate,
            arm_speed=arm_speed,
            min_duration=min_duration,
            jog_limits=jog_limits,
        )
        self._stop = threading.Event()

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
        head: Any = None,
    ) -> None:
        """Latch ``source``'s held controls (see :meth:`JogController.hold`)."""
        self.controller.hold(
            vx, vy, wz, lift, source, arms=arms, frame=frame, speed=speed, head=head
        )

    def center_head(self) -> None:
        """Turn the head back to straight ahead."""
        if self._backend.head_state() is None:
            raise JogError("The head is not connected.")
        self._backend.center_head()

    def release(self, source: str = "page") -> None:
        self.controller.release(source)

    def disconnect(self, source: str = "page") -> None:
        self.controller.disconnect(source)

    def navigation_blocker(self) -> str | None:
        return self.controller.navigation_blocker()

    def base_speed(self) -> tuple[float, float] | None:
        return self.controller.base_speed()

    def lift_raised(self) -> float | None:
        return self.controller.lift_raised()

    def set_autopilot(self, autopilot: BaseAutopilot) -> None:
        self.controller.set_autopilot(autopilot)

    def arms_moving(self) -> bool:
        """Whether a planned arm move is running."""
        return self.controller.executing

    def clear_autopilot(self, autopilot: BaseAutopilot) -> None:
        self.controller.clear_autopilot(autopilot)

    def measured_grip(self) -> tuple[float | None, float | None]:
        """Each gripper's measured opening (0 closed, 1 open), or None where
        the robot doesn't report it. Unlike ``state()["grip"]`` (the
        command), this shows where a gripper stopped on an object."""
        read = getattr(self._backend, "measured_grip", None)
        if read is None:
            return None, None
        try:
            return read()
        except Exception:  # noqa: BLE001 - treated as not reported
            _logger.debug("reading the grippers failed", exc_info=True)
            return None, None

    def contact_torques(self) -> tuple[np.ndarray | None, np.ndarray | None] | None:
        """Each arm's push (Nm per arm joint: measured torque less gravity),
        or None where the robot doesn't report it. The sim's comes from its
        made-up touch (``SimBackend.touch``)."""
        read = getattr(self._backend, "contact_torques", None)
        if read is None:
            return None
        try:
            return read()
        except Exception:  # noqa: BLE001 - treated as not reported
            _logger.debug("reading the arms' push failed", exc_info=True)
            return None

    def current_q(self) -> np.ndarray:
        return self.controller.current_q()

    def plan(
        self,
        arm: Arm,
        position: list[float],
        quaternion: list[float],
        *,
        obstacles: Obstacles | None = None,
    ) -> dict[str, Any]:
        return self.controller.plan(arm, position, quaternion, obstacles=obstacles)

    def plan_arms(
        self,
        targets: dict[str, tuple[list[float], list[float]]],
        grips: dict[str, float] | None = None,
        *,
        obstacles: Obstacles | None = None,
    ) -> dict[str, Any]:
        return self.controller.plan_arms(targets, grips, obstacles=obstacles)

    def plan_reaching(
        self,
        targets: dict[str, tuple[list[float], list[float]]],
        grips: dict[str, float] | None = None,
        *,
        obstacles: Obstacles | None = None,
        turn: bool = True,
    ) -> dict[str, Any]:
        return self.controller.plan_reaching(
            targets, grips, obstacles=obstacles, turn=turn
        )

    # -- both arms at once (almond_axol.jog.two_arms) -------------------------

    def plan_beside(
        self,
        arm: str,
        position: list[float],
        quaternion: list[float],
        grips: dict[str, float] | None = None,
        *,
        obstacles: Obstacles | None = None,
        turn: bool = True,
    ) -> dict[str, Any]:
        """Plan ``arm``'s move whatever the other arm is doing (see
        :meth:`~almond_axol.jog.two_arms.TwoArmMoves.plan_beside`)."""
        return self.controller.plan_beside(
            arm, position, quaternion, grips, obstacles=obstacles, turn=turn
        )

    def execute_beside(self, plan_id: int, *, speed: float = 1.0) -> dict[str, Any]:
        """Start :meth:`plan_beside`'s plan beside the other arm's move."""
        return self.controller.execute_beside(plan_id, speed=speed)

    def plan_both(
        self,
        targets: dict[str, tuple[list[float], list[float]]],
        grips: dict[str, float] | None = None,
        *,
        obstacles: Obstacles | None = None,
        turn: bool = True,
    ) -> dict[str, Any]:
        """Plan both arms to their own targets, each on its own clock (see
        :meth:`~almond_axol.jog.two_arms.TwoArmMoves.plan_both`)."""
        return self.controller.plan_both(targets, grips, obstacles=obstacles, turn=turn)

    def execute_both(
        self, plan_id: int, *, speed: dict[str, float] | None = None
    ) -> dict[str, Any]:
        """Start both arms on :meth:`plan_both`'s plan."""
        return self.controller.execute_both(plan_id, speed=speed)

    def reserve(
        self, arm: str, centre: list[float], radius: float, **kw: Any
    ) -> Reservation:
        """Space for ``arm``'s gripper alone (see
        :meth:`~almond_axol.jog.two_arms.TwoArmMoves.reserve`)."""
        return self.controller.reserve(arm, centre, radius, **kw)

    def cancel_arm(self, arm: str) -> bool:
        """Stop ``arm``'s move; the other arm goes on."""
        return self.controller.cancel_arm(arm)

    def move_result(self, move_id: int) -> dict[str, Any] | None:
        """How a move ended, by its id; None while it runs."""
        return self.controller.move_result(move_id)

    def wait_move(
        self, move_id: int, timeout: float = 120.0, **kw: Any
    ) -> dict[str, Any]:
        """Wait for a move to end and say how."""
        return self.controller.wait_move(move_id, timeout, **kw)

    def set_grip(self, arm: str, opening: float) -> dict[str, Any]:
        return self.controller.set_grip(arm, opening)

    def preview(
        self,
        arm: Arm,
        position: list[float],
        quaternion: list[float],
        *,
        obstacles: Obstacles | None = None,
    ) -> dict[str, Any]:
        return self.controller.preview(arm, position, quaternion, obstacles=obstacles)

    def execute(self, plan_id: int, *, speed: float = 1.0) -> dict[str, Any]:
        return self.controller.execute(plan_id, speed=speed)

    def go_to_rest(self, *, obstacles: Any = None) -> dict[str, Any]:
        return self.controller.go_to_rest(obstacles=obstacles)

    def go_to_joints(
        self, goal: np.ndarray, *, obstacles: Any = None
    ) -> dict[str, Any]:
        return self.controller.go_to_joints(goal, obstacles=obstacles)

    def play_joints(self, arm: str, way: Any, **kw: Any) -> dict[str, Any]:
        """Run one arm through joint configurations as given (see
        :meth:`~almond_axol.jog.controller.JogController.play_joints`)."""
        return self.controller.play_joints(arm, way, **kw)

    def cancel(self) -> bool:
        return self.controller.cancel()

    def state(self) -> dict[str, Any]:
        return self.controller.state()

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
        controller = self.controller
        # A Jelly-only run connects to Jelly instead of the arms.
        connect = (
            "arms"
            if backend.connects_arms
            else "jelly"
            if getattr(backend, "connects_jelly", True)
            else "head"
        )
        progress.plan([connect, "ik"])
        progress.step(connect)
        controller.start_planner()
        await backend.start()
        _set_active(self)
        progress.step("ik")
        announced = False
        gc_frozen = False
        uninstall_gc_log = install_gc_pause_logger(_logger, min_ms=50.0)
        try:
            if backend.has_arms:
                left, right = await backend.arm_positions()
                controller.seed_arms(left, right)
            dt = 1.0 / self._rate
            last = time.monotonic()
            tick = 0
            while not self._stop.is_set() and not (stop_event and stop_event.is_set()):
                started = time.monotonic()
                elapsed = min(0.1, started - last)
                last = started
                if not announced and controller.planner_ready:
                    progress.ready()
                    announced = True
                    # The IK models are built: freeze the startup heap so a
                    # full collection doesn't stall the loop later. The
                    # one-off sweep takes a moment, so only while nothing
                    # moves.
                    if not gc_frozen and controller.still():
                        frozen = freeze_startup_heap()
                        gc_frozen = True
                        _logger.info("jog: froze %d startup objects", frozen)
                hold = controller.effective_hold(started)
                # A late tick moves the arms at most two ticks' worth.
                arms = controller.step_arms(hold, min(elapsed, 2.0 * dt))
                if arms is not None:
                    await backend.send_arms(*arms)
                base, navigating = controller.base_command(hold, started)
                if navigating:
                    backend.drive(base, elapsed, exact=True)
                else:
                    backend.drive(base, elapsed)
                backend.jog_head((0.0, 0.0) if hold is None else hold.head)
                if tick % max(1, round(self._rate / 15)) == 0:
                    controller.refresh_tips()
                tick += 1
                spent = time.monotonic() - started
                await asyncio.sleep(max(0.0, dt - spent))
        finally:
            uninstall_gc_log()
            if gc_frozen:
                unfreeze_heap()
            _clear_active(self)
            controller.end_autopilot("Stopped: Teleop stopped.")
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
        trajectory = await asyncio.to_thread(self.controller.park_trajectory)
        if not trajectory:
            return
        _logger.info("jog: returning the arms to rest before stopping")
        dt = 1.0 / self._rate
        for q in trajectory:
            started = time.monotonic()
            left, right = self.controller.hold_command(q)
            await self._backend.send_arms(left, right)
            await asyncio.sleep(max(0.0, dt - (time.monotonic() - started)))
