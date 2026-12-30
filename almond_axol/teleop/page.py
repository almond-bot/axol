"""The Teleop page and the headset: one session, two command sources.

The Teleop operation drives Axol from the control panel's Teleop page, from
a VR headset, or both. :class:`TeleopArbiter` decides who commands what:

- **Arms.** Owner ``none`` (nobody has driven yet), ``page`` or
  ``headset``. The headset owns the arms while
  :class:`~almond_axol.teleop.core.VRTeleopCore` is engaged on either arm or
  plays a return to rest; the page's plans, moves and gripper jogs are then
  refused (previews still work). The page takes the arms when it starts a
  move or a jog and keeps them (it goes on sending its last pose) until the
  headset engages or resets. That handover cancels a running page move and
  first seats the headset's IK at the pose the page holds
  (:meth:`~almond_axol.teleop.core.VRTeleopCore.sync_to_measured`), so the
  arms never jump back to the headset's old target.
- **Base and lift.** Every page connection is a command source, and so is
  the headset (its sticks). Holding a control beats navigation; between
  people, the one who most recently started holding something drives. A
  source that goes quiet while driving stops the base at once. Navigation
  drives while any source (a page or the headset) is connected and holding
  nothing, so it works from the headset with no page open.

The page logic itself is :class:`~almond_axol.jog.controller.JogController`.
The arbiter has the same public API as
:class:`~almond_axol.jog.session.JogSession`, and registers itself as
:func:`almond_axol.jog.session.active_session` while it runs, so the
serve app's ``/api/jog/*`` routes and navigation reach it unchanged.

Threads: :meth:`arm_output` runs on the control loop (once per tick),
:meth:`headset_frame` on the VR server thread, the handover hooks on the IK
thread, :meth:`run` as a task on the operation's event loop (base, lift,
gripper tips, scene feed), and the page's requests on server threads.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import math
import threading
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from ..jog.controller import BaseAutopilot, JogController
    from ..jog.planner import Arm, JogPlanner
    from ..jog.two_arms import Reservation
    from ..kinematics.arm_ik import Obstacles
    from ..vr.server import VRServer
    from .core import VRTeleopCore

_logger = logging.getLogger(__name__)

HEADSET_DRIVING = (
    "The headset is driving the arms. Release both grips to use this page."
)
ARMS_RESETTING = "The arms are moving to rest. Wait for them to stop."
ARMS_LIMP = "The arms are limp after a contact. Press Go to rest to continue."
MOTORS_OFF = "The motors are off. Turn on Motors to move the arms."
# How long the Motors switch waits for the arms to reach rest (s).
MOTORS_TIMEOUT_S = 120.0

# A planned move meant to touch something (the slow last centimetres of a
# pick or a place) ends at the touch on its own; the arms go limp only past
# this multiple of the contact stop, as a backstop.
TOUCH_LIMP_FACTOR = 2.5

# Base, lift and tips loop rate (Hz), and how often the base pose goes to the
# scene feed.
_BASE_RATE_HZ = 100.0
_BASE_FEED_HZ = 20.0
_TIPS_HZ = 15.0
# A planner that takes longer than this finishes while the session runs.
_PLANNER_WAIT_S = 30.0
# How long without a frame before the headset counts as gone from the page's
# headset card (s).
_HEADSET_STALE_S = 1.0


def _higher(limit: float, allowed: float | None) -> float:
    return limit if allowed is None else max(limit, allowed)


@dataclass
class PagePlanConfig:
    """How the Teleop page plans and jogs the arms."""

    arm_speed: float = 0.6
    """Average speed (rad/s) of the furthest-moving joint along a planned move."""
    min_duration: float = 1.0
    """Shortest planned move, in seconds."""
    gripper_speed: float = 0.06
    """Gripper jog speed (m/s) at full speed."""
    gripper_turn_speed: float = 0.5
    """Gripper jog turn rate (rad/s) at full speed."""
    joint_speed: float = 1.0
    """Fastest any arm joint turns while jogging a gripper (rad/s)."""

    def validate(self) -> None:
        speeds = (
            self.arm_speed,
            self.gripper_speed,
            self.gripper_turn_speed,
            self.joint_speed,
        )
        if min(speeds) <= 0 or self.min_duration < 0:
            raise ValueError(
                "Every page speed must be positive and page.min_duration zero or more."
            )


class _RobotLink:
    """The robot as the page sees it: arms, and Jelly's lift and base.

    Feeds the base and lift command to Jelly (real or
    :class:`~almond_axol.jog.sim.SimJelly`), snapping the drive controls'
    headings onto an axis here (Jelly is opened with its own snap off), and
    tracks the base pose: the simulated pose in sim, an estimate integrated
    from the wheel command on the robot.
    """

    def __init__(
        self, jelly: Any | None, *, mode: str, has_arms: bool, snap_deg: float
    ) -> None:
        self.jelly = jelly
        self.mode = mode
        self._has_arms = has_arms
        self._snap_deg = float(snap_deg)
        self.enabled = False
        self._pose = [0.0, 0.0, 0.0]
        # The motorized head (jog.head.HeadJog), shared with the arbiter.
        self.head: Any = None
        # Reads the arms' measured joints (TeleopArbiter.bind_measured).
        self.read_arms: Callable[[], tuple[np.ndarray, np.ndarray] | None] | None = None

    @property
    def has_arms(self) -> bool:
        return self._has_arms

    def measured_arms(self) -> tuple[np.ndarray, np.ndarray] | None:
        """Both arms' ``(8,)`` joints as the motors report them, or None in
        sim or without a reading. A page move settles on its target with it."""
        if self.mode != "hardware" or not self._has_arms or self.read_arms is None:
            return None
        return self.read_arms()

    @property
    def has_lift(self) -> bool:
        return self.enabled and self.jelly is not None and bool(self.jelly.has_lift)

    @property
    def has_base(self) -> bool:
        return self.enabled and self.jelly is not None and bool(self.jelly.has_wheels)

    @property
    def simulated_base(self) -> bool:
        return self.jelly is not None and hasattr(self.jelly, "pose")

    def drive(
        self,
        command: tuple[float, float, float, int] | None,
        dt: float,
        *,
        exact: bool = False,
    ) -> None:
        """Forward this tick's command; None is a dead source and sends nothing."""
        from ..jog.sim import body_velocity
        from ..robot.jelly import snap_to_axes

        jelly = self.jelly
        if jelly is None or not self.enabled:
            return
        if command is not None:
            # A dead source sends nothing: Jelly's own command timeout then
            # stops the wheels and the lift, as it does for a lost headset.
            vx, vy, wz, lift = command
            if not exact:
                vx, vy = snap_to_axes(vx, vy, self._snap_deg)
            if not jelly.has_wheels:
                vx = vy = wz = 0.0
            jelly.set_command(vx, vy, wz, lift if jelly.has_lift else 0)
        if jelly.has_wheels and dt > 0.0 and not self.simulated_base:
            bx, by, bw = body_velocity(*jelly.body_cmd, jelly.config)
            x, y, yaw = self._pose
            c, s = math.cos(yaw), math.sin(yaw)
            self._pose = [
                x + (bx * c - by * s) * dt,
                y + (bx * s + by * c) * dt,
                math.remainder(yaw + bw * dt, 2.0 * math.pi),
            ]

    def base_pose(self) -> tuple[float, float, float] | None:
        """``(x, y, yaw)`` of the base in the floor frame, or None without one."""
        if not self.has_base:
            return None
        if self.simulated_base:
            return tuple(self.jelly.pose)  # type: ignore[return-value]
        return self._pose[0], self._pose[1], self._pose[2]

    def base_speed(self) -> tuple[float, float] | None:
        from ..jog.sim import full_speed

        if self.jelly is None or not self.jelly.has_wheels:
            return None
        return full_speed(self.jelly.config)

    def head_state(self) -> dict[str, Any] | None:
        return None if self.head is None else self.head.state()

    def lift_state(self) -> dict[str, Any] | None:
        from ..jog.sim import LIFT_FULL_TRAVEL_S
        from ..robot.lift import JOG_SPEED

        if not self.has_lift:
            return None
        status = self.jelly.lift_status
        velocity = 0.0
        moving = False
        if status is not None:
            # Full jog speed (JOG_SPEED counts/s) runs the travel in
            # LIFT_FULL_TRAVEL_S seconds.
            velocity = float(status.velocity) / JOG_SPEED / LIFT_FULL_TRAVEL_S
            moving = bool(status.moving)
        return {
            "raised": self.jelly.lift_raised,
            "velocity": velocity,
            "moving": moving,
        }

    def lift_raised(self) -> float | None:
        if not self.has_lift:
            return None
        return self.jelly.lift_raised

    def base_state(self) -> dict[str, Any] | None:
        from ..jog.sim import body_velocity

        pose = self.base_pose()
        if pose is None:
            return None
        jelly = self.jelly
        command = [float(v) for v in jelly.body_cmd]
        return {
            "x": pose[0],
            "y": pose[1],
            "yaw": pose[2],
            "command": command,
            "velocity": list(body_velocity(*command, jelly.config)),
            "moving": any(abs(v) >= 1e-3 for v in command),
            "estimated": not self.simulated_base,
            "fault": bool(getattr(jelly, "wheel_fault", False)),
        }


def _pose_matrix(x: float, y: float, yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array(
        [[c, -s, 0.0, x], [s, c, 0.0, y], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
    )


class TeleopArbiter:
    """Decides whether the Teleop page or the headset drives each part.

    Construct it, pass it to :class:`~almond_axol.teleop.teleop.VRTeleop`
    (``arbiter=``), then run :meth:`running` around the teleop loop. A robot
    without arms (Jelly only) uses it without ``VRTeleop``: bind the VR
    server with :meth:`bind` and feed headset frames to
    :meth:`headset_frame`.
    """

    def __init__(
        self,
        planner_factory: Callable[[], JogPlanner],
        *,
        jelly: Any | None = None,
        mode: str = "hardware",
        has_arms: bool = True,
        rate: float = 120.0,
        page: PagePlanConfig | None = None,
        snap_deg: float = 0.0,
        fixed_base: bool = True,
    ) -> None:
        """
        Args:
            planner_factory: Builds the page's planner (on its own thread).
            jelly:           Jelly (or :class:`~almond_axol.jog.sim.SimJelly`),
                             opened with its own axis snap off, or None on a
                             static mount. Its lifecycle stays with the
                             caller (``VRTeleop`` enables and disables it).
            mode:            ``"sim"`` or ``"hardware"``.
            has_arms:        Whether this session drives the arms.
            rate:            The control loop's rate (Hz); page moves are
                             planned at it.
            page:            Page planning and jog speeds.
            snap_deg:        Snap the drive controls' headings this close to
                             an axis onto it (Jelly's ``axis_snap_deg``).
                             Navigation's headings stay exact.
            fixed_base:      Without Jelly's wheels, publish the base to the
                             scene as fixed (an Owl Mount, an Ox Cart, or
                             Jelly with its wheels off).
        """
        from ..jog.controller import JogController
        from ..jog.head import HeadJog
        from ..jog.servo import JogLimits
        from ..jog.settle_log import SettleLog

        page = page or PagePlanConfig()
        self._link = _RobotLink(jelly, mode=mode, has_arms=has_arms, snap_deg=snap_deg)
        # The motorized head, once the session has it running (bind_head).
        self._head = HeadJog()
        self._link.head = self._head
        self.controller: JogController = JogController(
            self._link,
            planner_factory,
            rate=rate,
            arm_speed=page.arm_speed,
            min_duration=page.min_duration,
            jog_limits=JogLimits(
                linear_speed=page.gripper_speed,
                angular_speed=page.gripper_turn_speed,
                joint_speed=page.joint_speed,
            ),
            name="Teleop",
            sim_navigation=True,
            settle_log=SettleLog() if mode == "hardware" else None,
        )
        self._rate = float(rate)
        self._fixed_base = fixed_base
        self._core: VRTeleopCore | None = None
        self._server: VRServer | None = None
        self._lock = threading.Lock()
        # The page holds the arms (it moved them since the headset last did).
        self._page_owned = False
        # A handover to the headset in flight: -1 while the core syncs, then
        # the sync's sequence number until an output from it is seen.
        self._handover: int | None = None
        self._last_tick: float | None = None
        self._last_frame: float | None = None
        self._view = "full"
        self._feed_epoch = 0
        # A made-up touch for sim (jog/touch.py), so contact works there too.
        self._sim_touch: Any = None
        # Why the arms should go limp, until the control loop takes it.
        self._limp: str | None = None
        # The arms are limp after a page or agent move.
        self._limp_from_page = False
        # The session's Motors switch (VRTeleop), when it has one.
        self._motors: Any = None

    # -- wiring ---------------------------------------------------------------

    def bind(self, core: VRTeleopCore | None, server: VRServer | None) -> None:
        """Attach the headset side: the teleop core and the VR server."""
        self._core = core
        self._server = server
        if core is not None:
            core.handover = self

    def bind_measured(
        self, read: Callable[[], tuple[np.ndarray, np.ndarray] | None]
    ) -> None:
        """Attach what reads the arms' measured joints (``VRTeleop``), so a
        page move settles on its target."""
        self._link.read_arms = read

    def bind_head(self, head: Any | None) -> None:
        """The session's running motorized head, or None without one."""
        self._head.head = head

    def center_head(self) -> None:
        """Turn the head back to straight ahead."""
        from ..jog.controller import JogError

        if self._head.state() is None:
            raise JogError("The head is not connected.")
        self._head.center()

    def bind_motors(self, motors: Any) -> None:
        """Attach the session's Motors switch (``VRTeleop``: ``motors_state``,
        ``request_motors``)."""
        self._motors = motors

    def motors_state(self) -> dict[str, Any]:
        """The arm motors: ``on``, ``changing``, ``error``, ``switchable``."""
        motors = self._motors
        if motors is None:
            return {"on": True, "changing": None, "error": None, "switchable": False}
        return dict(motors.motors_state())

    def set_motors(self, on: bool, timeout: float = MOTORS_TIMEOUT_S) -> dict[str, Any]:
        """Turn the arm motors on (the arms then go to rest) or off (after
        going to rest). Blocks until done or ``timeout``; returns
        :meth:`motors_state`."""
        motors = self._motors
        if motors is None:
            from ..jog.controller import JogError

            raise JogError("This session's motors can't be switched.")
        if not on:
            self.cancel()
        return dict(motors.request_motors(bool(on), timeout))

    def _motors_off(self) -> bool:
        motors = self._motors
        return motors is not None and not motors.motors_state().get("on", True)

    @property
    def jelly(self) -> Any | None:
        return self._link.jelly

    @property
    def sim_jelly(self) -> Any | None:
        """The simulated Jelly, or None (on the robot, or without Jelly)."""
        return self._link.jelly if self._link.simulated_base else None

    def base_pose(self) -> tuple[float, float, float] | None:
        """``(x, y, yaw)`` of the base in the floor frame (estimated on the robot)."""
        return self._link.base_pose()

    @contextlib.asynccontextmanager
    async def running(self) -> AsyncIterator[TeleopArbiter]:
        """Serve the page while the block runs.

        Starts the page's planner (waiting for it, unless it was started
        earlier and is ready) and the base loop, and registers the
        arbiter as :func:`~almond_axol.jog.session.active_session`. Call it
        after Jelly is enabled. On exit navigation stops and nothing more
        is sent to Jelly.
        """
        from ..jog.session import _clear_active, _set_active

        self._link.enabled = True
        self.controller.start_planner()
        # Building it takes the interpreter for a tenth of a second at a time,
        # which would shake the arms of an operator who engages meanwhile.
        await asyncio.to_thread(self.controller.wait_planner, _PLANNER_WAIT_S)
        stop = threading.Event()
        task = asyncio.create_task(self.run(stop), name="teleop-page")
        _set_active(self)
        try:
            yield self
        finally:
            _clear_active(self)
            stop.set()
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
            self.controller.end_autopilot("Stopped: Teleop stopped.")
            self._link.enabled = False

    async def run(self, stop: threading.Event) -> None:
        """Base, lift, gripper tips and the scene feed's base pose, until ``stop``."""
        from ..scene import feed

        controller = self.controller
        period = 1.0 / _BASE_RATE_HZ
        tips_every = max(1, round(_BASE_RATE_HZ / _TIPS_HZ))
        feed_every = max(1, round(_BASE_RATE_HZ / _BASE_FEED_HZ))
        last = time.monotonic()
        tick = 0
        try:
            while not stop.is_set():
                started = time.monotonic()
                elapsed = min(0.1, started - last)
                last = started
                hold = controller.effective_hold(started)
                base, navigating = controller.base_command(
                    hold, started, watched=self._headset_connected()
                )
                self._link.drive(base, elapsed, exact=navigating)
                self._head.jog((0.0, 0.0) if hold is None else hold.head)
                if tick % tips_every == 0:
                    controller.refresh_tips()
                if tick % feed_every == 0:
                    self._publish_base(feed)
                tick += 1
                await asyncio.sleep(max(0.0, period - (time.monotonic() - started)))
        finally:
            self._link.drive(None, 0.0)
            self._head.jog((0.0, 0.0))

    def _publish_base(self, feed: Any) -> None:
        pose = self._link.base_pose()
        try:
            if pose is not None:
                feed.publish_base(
                    feed.now(), _pose_matrix(*pose), "odometry", self._feed_epoch
                )
            elif self._fixed_base:
                feed.publish_base(feed.now(), np.eye(4), "fixed", self._feed_epoch)
        except Exception:  # noqa: BLE001 - the scene must never stop the base
            _logger.exception("teleop: base pose publish failed")

    # -- ownership --------------------------------------------------------------

    def _headset_connected(self) -> bool:
        """A headset is connected, whether or not it is sending frames.

        The headset's map pauses its frames while it is open, and a drive to
        a goal started there must keep going with no page open.
        """
        server = self._server
        return bool(server is not None and server.connected)

    def _headset_wants(self) -> bool:
        core = self._core
        return core is not None and (
            core.teleop_enabled or core.is_resetting or core.is_parking
        )

    def owner(self) -> str:
        """Who drives the arms: ``"page"``, ``"headset"`` or ``"none"``."""
        with self._lock:
            if self._page_owned:
                return "page"
        return "headset" if self._headset_wants() else "none"

    def _arms_blocker(self) -> str | None:
        """Why the page can't move the arms now, or None."""
        if self._motors_off():
            return MOTORS_OFF
        core = self._core
        if core is None:
            return None
        if core.ik_paused:
            return ARMS_LIMP
        if core.teleop_enabled:
            return HEADSET_DRIVING
        if core.is_resetting or core.is_parking:
            return ARMS_RESETTING
        return None

    def _require_arms(self) -> None:
        """Refuse a page arm request while the headset drives them."""
        blocker = self._arms_blocker()
        if blocker is not None:
            from ..jog.controller import JogError

            raise JogError(blocker)

    def arm_output(
        self, left: np.ndarray | None, right: np.ndarray | None
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """This tick's arm command, given what the headset side computed.

        Control loop, once per tick, after ``VRTeleopCore.compute_output``.
        ``left`` / ``right`` are ``(8,)`` commands (None before the IK is
        ready, which this passes through).
        """
        if left is None or right is None:
            return left, right
        now = time.perf_counter()
        dt = 1.0 / self._rate if self._last_tick is None else now - self._last_tick
        self._last_tick = now
        dt = min(max(dt, 0.0), 2.0 / self._rate)
        controller = self.controller
        core = self._core
        headset = self._headset_wants()
        hold = controller.effective_hold(time.monotonic())
        with self._lock:
            if self._page_owned:
                token = self._handover
                if (
                    token is not None
                    and token > 0
                    and core is not None
                    and core.seeded_seq >= token
                ):
                    # The headset side's output is at the page's pose now.
                    self._page_owned = False
                    self._handover = None
                else:
                    if headset:
                        # Hold still until the handover lands.
                        controller.freeze()
                        hold = None
                    out = controller.step_arms(hold, dt)
                    return out if out is not None else (left, right)
            if headset:
                # Engaging or resetting cancels a page move.
                controller.yield_arms(left, right)
                return left, right
            controller.follow(left, right)
            if controller.wants_arms(hold):
                self._page_owned = True
                if core is not None:
                    core.note_arms_moved()
                out = controller.step_arms(hold, dt)
                return out if out is not None else (left, right)
            return left, right

    def sync_needed(self) -> bool:
        """Whether the page holds the arms, so the headset must sync before it drives."""
        with self._lock:
            return self._page_owned

    def release_page_arms(self) -> None:
        """The arms moved by hand (a contact stop): the page lets go of them."""
        with self._lock:
            self._page_owned = False
            self._handover = None
            self.controller.freeze()

    # -- the core's handover hooks (IK thread) ---------------------------------

    def handover_pose(self) -> tuple[np.ndarray, np.ndarray] | None:
        with self._lock:
            if not self._page_owned or self._handover is not None:
                return None
            self.controller.freeze()
            pose = self.controller.arm_command()
            if pose is None:
                return None
            self._handover = -1
            return pose

    def handover_synced(self, seq: int) -> None:
        with self._lock:
            if self._page_owned and self._handover == -1:
                self._handover = int(seq)

    def handover_failed(self) -> None:
        with self._lock:
            self._handover = None

    # -- the headset (VR thread) -----------------------------------------------

    def headset_frame(
        self, frame: Any, *, resetting: bool = False, box_mode: bool = False
    ) -> None:
        """A headset frame arrived: note it, and latch its sticks for Jelly.

        ``resetting`` forces the sticks to zero while the arms play a return
        to rest, as plain teleop does.
        """
        from ..jog.controller import HoldCommand

        self._last_frame = time.monotonic()
        view = getattr(frame, "view", None)
        self._view = view if view in ("full", "controllers") else "full"
        jelly = self._link.jelly
        if jelly is None or not self._link.enabled:
            return
        command = jelly.vr_command(frame, resetting=resetting, box_mode=box_mode)
        if command is None:
            return
        vx, vy, wz, lift = command
        if not all(math.isfinite(v) for v in (vx, vy, wz)):
            vx = vy = wz = 0.0
            lift = 0
        clamp = lambda v: max(-1.0, min(1.0, float(v)))  # noqa: E731
        self.controller.latch(
            "headset", HoldCommand(clamp(vx), clamp(vy), clamp(wz), int(lift))
        )

    # -- the page's API (same as JogSession) -------------------------------------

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
        """Latch ``source``'s held controls.

        A gripper jog held while the headset drives the arms is refused; the
        drive pad, the lift and the head in the same hold still work.
        """
        jogging = bool(arms) and any(
            isinstance(twist, list | tuple) and any(v != 0 for v in twist)
            for twist in arms.values()
        )
        blocker = self._arms_blocker() if jogging else None
        if blocker is not None:
            from ..jog.controller import JogError

            self.controller.hold(
                vx, vy, wz, lift, source, frame=frame, speed=speed, head=head
            )
            raise JogError(blocker)
        self.controller.hold(
            vx, vy, wz, lift, source, arms=arms, frame=frame, speed=speed, head=head
        )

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

    def clear_autopilot(self, autopilot: BaseAutopilot) -> None:
        self.controller.clear_autopilot(autopilot)

    def measured_grip(self) -> tuple[float | None, float | None]:
        """Each gripper's opening (0 closed, 1 open) as the robot measures
        it, from the joints the control loop publishes to the scene; None
        where there is no fresh reading. In sim, the command (nothing to
        close on)."""
        if self._link.mode != "hardware":
            command = self.controller.arm_command()
            if command is None:
                return None, None
            return float(command[0][7]), float(command[1][7])
        from ..scene import feed

        sample = feed.latest_joints()
        if sample is None or feed.now() - sample.t > 0.5:
            return None, None
        return float(sample.q_left[7]), float(sample.q_right[7])

    def set_sim_touch(self, touch: Any) -> None:
        """Give the sim arms a made-up touch (a
        :class:`~almond_axol.jog.touch.SimTouch`), or None to drop it."""
        self._sim_touch = touch

    def contact_torques(self) -> tuple[np.ndarray | None, np.ndarray | None] | None:
        """Each arm's push (Nm per arm joint: measured torque less gravity
        and the held load), or None where the robot doesn't report it.

        On the robot it is what the headset's haptics read, refreshed by
        the control loop (:meth:`VRTeleopCore.push_torques`): reading it
        adds nothing to that loop. In sim it comes from the made-up touch
        (:meth:`set_sim_touch`).
        """
        touch = self._sim_touch
        if touch is not None and self._link.mode != "hardware":
            command = self.controller.arm_command()
            return None if command is None else touch(*command)
        core = self._core
        if core is None or self._link.mode != "hardware":
            return None
        push = core.push_torques()
        if not push:
            return None
        return push.get("left"), push.get("right")

    def contact_threshold(self) -> float | None:
        """The push (Nm) that counts as contact: the guarded return to
        rest's (``reset_torque_threshold``), None when the session doesn't
        say. 0 turns contact sensing off."""
        core = self._core
        config = getattr(core, "config", None)
        value = getattr(config, "reset_torque_threshold", None)
        return None if value is None else float(value)

    def move_contact_limit(self) -> float | None:
        """The torque (Nm) past which the page's running move counts as a
        collision and the arms go limp, as in a return to rest: the
        session's contact stop, :data:`TOUCH_LIMP_FACTOR` times it for a
        move meant to touch. None when no page move runs or the stop is
        off."""
        if not self._page_owned:
            return None
        touch = self.controller.move_may_touch()
        limit = self.contact_threshold()
        if touch is None or limit is None or limit <= 0:
            return None
        return limit * TOUCH_LIMP_FACTOR if touch else limit

    def move_contact_limits(self) -> tuple[float | None, float | None]:
        """:meth:`move_contact_limit` for each arm, ``(left, right)``: with
        a move per arm, only the arm whose move is meant to touch gets the
        higher one. A gripper working in contact (the agent's
        ``comply.Comply``) says its own."""
        limit = self.move_contact_limit()
        if limit is None:
            if not self._page_owned or not self.contact_threshold():
                return None, None
            allowed = self.controller.contact_allowed
            return allowed("left"), allowed("right")
        least = self.contact_threshold()
        assert least is not None
        touch = [self.controller.move_may_touch(arm) for arm in ("left", "right")]
        if limit > least or not any(touch):
            left, right = limit, limit
        else:
            left, right = (least * TOUCH_LIMP_FACTOR if t else least for t in touch)
        # An arm working in contact on purpose (holding something between
        # both grippers, agent/both_arms.py) may push as hard as it says.
        allowed = self.controller.contact_allowed
        return _higher(left, allowed("left")), _higher(right, allowed("right"))

    def request_limp(self, reason: str) -> None:
        """Stop the page's move and let the arms go limp, as after a
        contact in a return to rest (the control loop takes it on its next
        tick). Go to rest ends it."""
        with self._lock:
            self._limp = reason

    def note_limp(self, limp: bool) -> None:
        """The control loop let the arms go limp after a page or agent
        move (True), or they are back under control (False): Go to rest
        then plans around the scene (see :meth:`go_to_rest`)."""
        self._limp_from_page = limp

    def take_limp(self) -> str | None:
        """A limp request waiting for the control loop, once."""
        with self._lock:
            reason, self._limp = self._limp, None
        return reason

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
        self._require_arms()
        return self.controller.plan(arm, position, quaternion, obstacles=obstacles)

    def plan_arms(
        self,
        targets: dict[str, tuple[list[float], list[float]]],
        grips: dict[str, float] | None = None,
        *,
        obstacles: Obstacles | None = None,
    ) -> dict[str, Any]:
        self._require_arms()
        return self.controller.plan_arms(targets, grips, obstacles=obstacles)

    def plan_reaching(
        self,
        targets: dict[str, tuple[list[float], list[float]]],
        grips: dict[str, float] | None = None,
        *,
        obstacles: Obstacles | None = None,
        turn: bool = True,
    ) -> dict[str, Any]:
        """:meth:`plan_arms` that may take the gripper another way round
        (see :meth:`JogController.plan_reaching`)."""
        self._require_arms()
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
        self._require_arms()
        return self.controller.plan_beside(
            arm, position, quaternion, grips, obstacles=obstacles, turn=turn
        )

    def execute_beside(self, plan_id: int, *, speed: float = 1.0) -> dict[str, Any]:
        """Start :meth:`plan_beside`'s plan beside the other arm's move."""
        self._require_arms()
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
        self._require_arms()
        return self.controller.plan_both(targets, grips, obstacles=obstacles, turn=turn)

    def execute_both(
        self, plan_id: int, *, speed: dict[str, float] | None = None
    ) -> dict[str, Any]:
        """Start both arms on :meth:`plan_both`'s plan."""
        self._require_arms()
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
        self._require_arms()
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
        self._require_arms()
        return self.controller.execute(plan_id, speed=speed)

    def go_to_rest(self, *, obstacles: Any = None) -> dict[str, Any]:
        """Move both arms to rest around ``obstacles`` (see
        :meth:`JogController.go_to_rest`).

        After a contact stop the arms are limp. When a page or agent move
        stopped there, the hold ends with the arms held where the operator
        left them, and this plans from there around ``obstacles``: the arm
        may be over a table. After a contact in the headset's own moves it
        plays the headset's guarded return to rest, as its reset button
        does.
        """
        if self._motors_off():
            from ..jog.controller import JogError

            raise JogError(MOTORS_OFF)
        core = self._core
        if core is not None and core.ik_paused:
            if not self._limp_from_page:
                core.request_reset()
                return {"id": None, "duration": 0.0}
            core.release_hold()
            deadline = time.monotonic() + 2.0
            while self._limp_from_page and time.monotonic() < deadline:
                time.sleep(0.01)
            if self._limp_from_page or core.ik_paused:
                from ..jog.controller import JogError

                raise JogError("The arms are still limp. Press Go to rest again.")
            # A few ticks for the page to take up the held pose.
            time.sleep(4.0 / self._rate)
        self._require_arms()
        # An arm still where the headset's return to rest left it is at rest.
        parked = getattr(core, "rest_target", None)
        return self.controller.go_to_rest(obstacles=obstacles, parked=parked)

    def go_to_joints(
        self, goal: np.ndarray, *, obstacles: Any = None
    ) -> dict[str, Any]:
        """Move the arms to a joint configuration around ``obstacles`` (see
        :meth:`JogController.go_to_joints`), such as a pose saved earlier."""
        self._require_arms()
        return self.controller.go_to_joints(goal, obstacles=obstacles)

    def play_joints(self, arm: str, way: Any, **kw: Any) -> dict[str, Any]:
        """Run one arm through joint configurations as given (see
        :meth:`~almond_axol.jog.controller.JogController.play_joints`)."""
        self._require_arms()
        return self.controller.play_joints(arm, way, **kw)

    def cancel(self) -> bool:
        return self.controller.cancel()

    def headset_state(self) -> dict[str, Any]:
        core = self._core
        server = self._server
        last = self._last_frame
        age = None if last is None else time.monotonic() - last
        return {
            "connected": bool(server.connected) if server is not None else False,
            "engaged": {
                "left": bool(core.left_enabled) if core is not None else False,
                "right": bool(core.right_enabled) if core is not None else False,
            },
            "owner": self.owner(),
            "poseAgeMs": None if age is None else round(age * 1000.0),
            "view": self._view if age is not None and age < _HEADSET_STALE_S else None,
        }

    def state(self) -> dict[str, Any]:
        """Snapshot for the page: :meth:`JogController.state` plus who drives."""
        state = self.controller.state()
        headset = self.headset_state()
        state["owner"] = headset["owner"]
        state["headset"] = headset
        state["motors"] = self.motors_state()
        return state
