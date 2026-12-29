"""
VR teleoperation for the Axol robot.

VRTeleop connects a VRServer (headset input) and a MotionControl implementation
(Axol hardware or Sim visualizer) into a single runnable teleop session. IK
runs in a separate subprocess so JAX never blocks the asyncio event loop.

Typical usage::

    from almond_axol.robot import Sim
    from almond_axol.teleop import VRTeleop

    async def main():
        sim = Sim()
        async with VRTeleop(sim) as teleop:
            await teleop.run()

Or with custom components::

    async with VRTeleop(
        Axol(),
        config=VRTeleopConfig(teleop_max_vel=2.0),
        vr_server_config=VRServerConfig(port=9000),
    ) as teleop:
        await teleop.run()
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import multiprocessing
import multiprocessing.connection
import multiprocessing.context
import os
import signal
import threading
import time
from dataclasses import replace

import numpy as np

from .. import progress
from ..constants import PARK_TIMEOUT_S, PARK_ZERO_TIMEOUT_S, AxolModel
from ..kinematics import KinematicsConfig
from ..robot.base import (
    HardwareCleanupError,
    RobotBase,
    mark_hardware_cleanup_uncertain,
)
from ..robot.control import ContactWatchdog
from ..robot.head import Head, enable_or_warn, measured_angles
from ..robot.jelly import Jelly
from ..robot.start_pose import StartPoseError, check_start_pose
from ..teleop_activity import TeleopActivityMarker
from ..utils.jetson_diag import TegraStatsDiag
from ..utils.proc_diag import SystemDiag
from ..vr.config import VRServerConfig
from ..vr.server import VRServer
from .config import VRTeleopConfig, adopt_robot_gripper
from .core import VRTeleopCore, measured_arms, wait_for_ik_ready
from .live import LiveSettings
from .page import TeleopArbiter
from .recorder import make as _recorder_make
from .shutdown import (
    HELD_HINT,
    OUTCOME_MESSAGES,
    abort_on_sigint,
    park_arms,
    park_held,
    register_arms_probe,
    take_requested_stop_choice,
)
from .worker import run_ik_worker

_logger = logging.getLogger(__name__)

# Hybrid pacing split (seconds): the control loop sleeps via asyncio until
# this close to the deadline, then busy-finishes with a blocking time.sleep.
# asyncio timer wakeups on this host measured 636 us late on average (p99
# 2.3 ms — over half a 240 Hz cycle); time.sleep (nanosleep) lands within
# tens of us. The blocking part caps event-loop starvation at ~1.5 ms per
# cycle, and releases the GIL, so the VR/IK threads are unaffected. The
# hybrid measured 79 us mean wakeup error, 8x better than plain asyncio.
_FINE_SLEEP = 0.0015

# How long teardown waits for the arms to report their positions before it
# treats the bus as gone and skips the return-to-rest.
_BUS_PROBE_TIMEOUT_S = 0.5
# An arm measured further than this (rad, any joint) from where the last
# return to rest ended is away from rest, whatever moved it.
_AWAY_FROM_REST_RAD = 0.05

# With the arm motors off (VRTeleopConfig.start_motors), how often the loop
# reads where the arms hang, for the IK solver, the headset and the 3D scene,
# and how often it republishes that reading to the 3D scene, which needs a
# joint sample at least every MAX_JOINT_GAP_S (30 ms) to pose a frame.
_MOTORS_OFF_READ_HZ = 20.0
_MOTORS_OFF_TICK_S = 0.01

MOTORS_OFF_HELD = (
    "The arms stopped before they reached rest, so the motors stayed on. "
    "Move the arms clear, then turn off Motors again."
)
MOTORS_STAYED_ON = (
    "Some arm motors did not turn off. Turn off Motors again, or press the E-Stop."
)


@contextlib.contextmanager
def _defer_sigint_during_cleanup():
    """Keep a repeated Ctrl-C from interrupting ownership teardown.

    ``asyncio.run`` turns the first SIGINT into task cancellation and a second
    one into an immediate ``KeyboardInterrupt``. The latter can otherwise land
    inside a process/thread join and skip the remaining terminate/kill checks.
    Once shutdown starts, finish its bounded teardown before restoring the
    caller's handler.

    ``VRTeleop`` can also be used from a non-main thread, where Python forbids
    changing signal handlers. In that case teardown still runs, just without
    the main-thread-only guard.
    """

    previous_handler: object | None = None
    handler_installed = False
    try:
        previous_handler = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        handler_installed = True
    except (OSError, ValueError):
        pass
    try:
        yield
    finally:
        if handler_installed:
            try:
                signal.signal(signal.SIGINT, previous_handler)
            except (OSError, ValueError):
                _logger.warning(
                    "could not restore the SIGINT handler after teleop cleanup",
                    exc_info=True,
                )


class VRTeleop:
    """Connects a VR headset and robot into a teleoperation session.

    IK runs in a dedicated subprocess; the main process handles frame
    dispatch, smoothing, reset trajectory playback, and robot I/O.

    Args:
        robot:             Hardware or simulation target implementing :class:`MotionControl`.
        config:            Teleop session parameters (rest poses, loop frequency).
        kinematics_config: IK solver parameters forwarded to the subprocess.
        vr_server_config:  VR WebSocket server parameters (port, TLS certs).
        jelly:              Jelly (x-drive base + lift) for robots that
                           have one; ``None`` for a static base.
        head:              Motorized head for robots that have one, or ``None``.

    Each config left ``None`` is built from the robot's shared settings
    (``~/.almond/settings.json`` — the file the control panel and the
    ``axol`` CLI use; see :mod:`almond_axol.settings`) over the built-in
    defaults, so an SDK session runs the same teleop parameters as
    ``axol teleop``. Pass a config explicitly to override it.
    """

    # Class defaults, so a session built without __init__ (tests) still runs
    # step() and the frame callback as the headset alone.
    _arbiter: TeleopArbiter | None = None
    _scene_warned = False
    # The arm motors' state (see VRTeleopConfig.start_motors): on unless the
    # session started with them off, or the Motors switch turned them off.
    _motors_on = True
    # On, but found holding at a motors-off start: the arms hold where they
    # are, the IK stays paused, and nothing moves until the Motors switch.
    _motors_held = False
    _motors_request: bool | None = None
    _motors_changing: str | None = None
    _motors_error: str | None = None

    # The motorized head, or None without one.
    _head: Head | None = None

    def __init__(
        self,
        robot: RobotBase,
        *,
        config: VRTeleopConfig | None = None,
        kinematics_config: KinematicsConfig | None = None,
        vr_server_config: VRServerConfig | None = None,
        jelly: Jelly | None = None,
        arbiter: TeleopArbiter | None = None,
        head: Head | None = None,
    ) -> None:
        """Construct the teleoperation session.

        No network connections or subprocesses are started until :meth:`enable`
        (or ``async with``) is called.

        Args:
            robot:             Hardware or simulation target implementing :class:`RobotBase`.
            config:            Teleop loop parameters (rest poses, frequency, velocity limits).
                               ``None`` loads the shared ``teleop.*`` settings.
            kinematics_config: IK solver cost weights forwarded to the IK subprocess.
                               ``None`` loads the shared ``kinematics.*`` settings.
            vr_server_config:  VR WebSocket server parameters (port, TLS certs).
                               ``None`` loads the shared ``vr_server.*`` settings.
            jelly:              Jelly (x-drive base + telescoping lift),
                               or ``None`` for a robot on a static base. When
                               present, the headset thumbsticks drive it: left
                               stick translates, right stick x rotates, stick
                               clicks run the lift (left down / right up).
                               Deflection is the deadman — Jelly is active
                               whenever a stick leaves its deadzone,
                               independent of the arm engage toggle.
            arbiter:           The Teleop page's
                               :class:`~almond_axol.teleop.page.TeleopArbiter`,
                               or ``None`` for the headset alone. With one,
                               the page and the headset share the arms (the
                               arbiter decides who drives them each tick) and
                               the headset's sticks reach Jelly through it.
                               Open Jelly with ``axis_snap_deg=0`` then: the
                               arbiter snaps the drive controls itself.
            head:              The motorized head, not yet started, or
                               ``None`` for a fixed one. It turns with the
                               operator's headset, engaged or not. A head that
                               fails to start is reported and left out.
        """
        # Direct Python control-loop teleop is no longer supported. Keep this guard at
        # the reusable API boundary so custom callers cannot silently bypass
        # the production Rust core; Sim remains a valid alternate target.
        from ..robot.axol import AxolHardware

        if isinstance(robot, AxolHardware):
            raise TypeError(
                "VRTeleop requires almond_axol.robot.Axol (or Sim); direct Python "
                "control of the low-level AxolHardware object is not supported"
            )
        if config is None or kinematics_config is None or vr_server_config is None:
            # One read of the shared settings file serves every config that
            # was left to default (the same ``teleop`` op mapping the panel
            # and ``axol teleop`` apply).
            from ..settings import load_store, shared_config

            store = load_store()
            if config is None:
                config = shared_config(VRTeleopConfig, "teleop", "teleop", store=store)
            if kinematics_config is None:
                kinematics_config = shared_config(
                    KinematicsConfig, "teleop", "kinematics", store=store
                )
            if vr_server_config is None:
                vr_server_config = shared_config(
                    VRServerConfig, "teleop", "vr_server", store=store
                )
        # The robot's fitted gripper (AxolConfig.gripper) decides box mode;
        # a robot without one (Sim) leaves the config's value.
        arm = getattr(robot, "left", None) or getattr(robot, "right", None)
        robot_gripper = getattr(arm, "gripper_type", None)
        if isinstance(robot_gripper, str):
            adopt_robot_gripper(config, robot_gripper)
        # A session driving Jelly is on the mobile Axol; without one, infer it
        # (a Sim on a Jelly host still models the mobile body). Resolved once
        # so the IK worker and the headset overlay agree.
        from ..settings import (
            resolve_gripper,
            resolve_jelly_design,
            resolve_robot_model,
            resolve_wrist_camera,
        )

        robot_model = resolve_robot_model(
            kinematics_config.robot_model,
            jelly_enabled=True if jelly is not None else None,
            mount=kinematics_config.mount,
        )
        kinematics_config = replace(kinematics_config, robot_model=robot_model.value)
        # The mobile Axol has a URDF per gripper and Jelly design: solve with
        # the fitted ones.
        if robot_model is AxolModel.MOBILE:
            kinematics_config = replace(
                kinematics_config,
                gripper=resolve_gripper(kinematics_config.gripper or config.gripper),
                jelly_design=resolve_jelly_design(kinematics_config.jelly_design),
            )
        # Every model but the classic one has a URDF per wrist camera.
        if robot_model is not AxolModel.CLASSIC:
            kinematics_config = replace(
                kinematics_config,
                wrist_camera=resolve_wrist_camera(kinematics_config.wrist_camera),
            )
        self._robot = robot
        self._jelly = jelly
        self._arbiter = arbiter
        self._head = head
        self._config = config
        self._kinematics_config = kinematics_config
        self._vr_server = VRServer(vr_server_config)
        self._vr_server.set_on_frame(self._on_vr_frame)
        # Lock the headset HUD to plain teleop: no data-collection toggle and no
        # recording controls, since this flow never records.
        self._vr_server.set_mode("teleop")
        self._vr_server.set_pose_mode(
            "absolute" if config.absolute_mode else "relative"
        )

        # Engage toggle, EMA/trapezoidal smoothing, and reset handling all live
        # in the shared core so this flow and `axol collect-data` (AxolVRTeleop)
        # cannot drift apart.
        self._core = VRTeleopCore(
            config,
            _logger,
            self._broadcast_tracking,
            broadcast_mode=lambda key, value: self._live.on_changed(key, value),
            broadcast_json=self._broadcast_json,
            robot_model=kinematics_config.robot_model,
            jelly_design=kinematics_config.jelly_design,
            wrist_camera=kinematics_config.wrist_camera,
            broadcast_alert=self._broadcast_alert,
        )
        # Live session settings (box mode, re-engage, grip force, …): applied
        # from `set` messages off any client, published back as `settings`.
        self._live = LiveSettings(self._core, robot, self._publish_settings, head)
        self._vr_server.set_on_setting(self._live.apply)
        if arbiter is not None:
            arbiter.bind(self._core, self._vr_server)
            arbiter.bind_motors(self)
            arbiter.bind_measured(self.measured_arms)

        self._scene_warned = False
        # The Motors switch (request_motors): the control loop owns every
        # change, so the requests and their waiters meet under this lock.
        self._motors_on = True
        self._motors_held = False
        self._motors_request = None
        self._motors_changing = None
        self._motors_error = None
        self._motors_lock = threading.Lock()
        self._motors_waiters: list[threading.Event] = []
        self._motors_read_failed = False
        self._limp_next_read = 0.0
        self._limp_joints: tuple[np.ndarray, np.ndarray, float | None] | None = None
        self._parent_conn: multiprocessing.connection.Connection | None = None
        self._ik_process: multiprocessing.context.SpawnProcess | None = None
        self._ik_thread: threading.Thread | None = None
        self._ik_stop: threading.Event = threading.Event()
        # Set when enable() refused to start with the arms far from zero: they
        # may be raised and held there, so teardown leaves the motors on.
        self._hold_on_disable = False
        # Stashed only so the CPU diag can label the relay subprocess.
        self._video_manager: object | None = None

        self._ik_loop_times: list[float] = []
        self._ik_loop_times_lock: threading.Lock = threading.Lock()
        self._vr_frame_times: list[float] = []
        self._vr_frame_times_lock: threading.Lock = threading.Lock()

        self._vr_thread: threading.Thread | None = None
        self._vr_stop: threading.Event = threading.Event()
        self._vr_ready: threading.Event = threading.Event()
        # Set by the VR thread before ``_vr_ready`` is signalled when server
        # startup fails.  Without this side channel the caller waits forever
        # when certificate creation or socket binding raises before the normal
        # ready signal.  The value is reset for every enable attempt so a
        # cleaned-up instance remains retryable.
        self._vr_start_error: BaseException | None = None
        # A failure while undoing a partial VR startup is distinct from the
        # startup error itself: enable() preserves the useful primary error,
        # while disable() reports uncertain background cleanup after it has
        # attempted all other teardown.
        self._vr_cleanup_error: BaseException | None = None
        # Event loop of the VR server thread, captured so the IK thread can
        # broadcast tracking-state changes to the headset.
        self._vr_loop: asyncio.AbstractEventLoop | None = None

        # Teleop flight recorder (--teleop.record, see .recorder):
        # taps the measured side per control tick — cached joint positions
        # and torques (8 left + 8 right), refreshed by the impedance feedback
        # frames so reading them costs no CAN traffic.
        # Axol receives feedback at the native 240 Hz wire rate and owns the
        # same `_meas.npz` stage when recording is on. Sim keeps this
        # once-per-loop recorder.
        self._robot_recorder = (
            getattr(robot, "set_recording_engaged", None)
            if getattr(robot, "records_measurements_at_control_rate", False)
            else None
        )
        self._rec = (
            None
            if self._robot_recorder is not None
            else _recorder_make(config.record, "meas", {"qm": 16, "tq": 16})
        )

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def _run_vr_thread(self) -> None:
        """Run the VR WebSocket server in its own asyncio event loop.

        Keeping VR in a dedicated thread prevents burst WebSocket callbacks
        from contending with the IK thread for the GIL or CPU time.
        """

        async def _serve() -> None:
            self._vr_loop = asyncio.get_running_loop()
            try:
                await self._vr_server.enable()
            except BaseException as startup_error:
                self._vr_start_error = startup_error
                # Wake enable() before attempting cleanup.  Teardown is meant
                # to be bounded, but a third-party WebRTC close must not be
                # able to turn a known bind/certificate failure back into an
                # unbounded startup wait.
                self._vr_ready.set()
                # enable() may have opened a socket or created a background
                # server task before a later setup step failed.  Release any
                # partial state on this same event loop before the thread exits.
                try:
                    await self._vr_server.disable()
                except BaseException as cleanup_error:
                    self._vr_cleanup_error = cleanup_error
                    startup_error.add_note(
                        "VR server cleanup after failed startup also failed: "
                        f"{type(cleanup_error).__name__}: {cleanup_error}"
                    )
                return
            self._vr_ready.set()
            try:
                while not self._vr_stop.is_set():
                    await asyncio.sleep(0.05)
            finally:
                await self._vr_server.disable()

        try:
            asyncio.run(_serve())
        except BaseException as thread_error:
            # A failure after readiness is a shutdown/serve failure.  A startup
            # failure is handled inside _serve so its original exception is not
            # replaced by a cleanup exception.
            self._vr_cleanup_error = thread_error
        finally:
            # This must be unconditional: it is the completion signal for both
            # successful startup and every failure before the listener is live.
            self._vr_ready.set()

    def _broadcast_tracking(self, enabled: bool) -> None:
        """Push the engage-toggle state to the headset (fire-and-forget).

        The VR app uses it to allow screen repositioning (trigger grabs) only
        while the robot isn't being controlled. Safe to call from any thread.
        Goes through :meth:`VRServer.broadcast_tracking`, which also stores the
        state for headsets that connect later (even with nobody connected now).
        """
        if self._vr_loop is None:
            return
        try:
            asyncio.run_coroutine_threadsafe(
                self._vr_server.broadcast_tracking(enabled), self._vr_loop
            )
        except RuntimeError:
            pass  # VR loop already shut down

    def _broadcast_alert(
        self, alert: dict[str, str] | None, timeout: float | None = None
    ) -> None:
        """Store and push the headset alert (see ``VRTeleopCore.raise_alert``).

        Stored even with nobody connected, so a headset that joins later
        sees it. Fire-and-forget unless ``timeout`` is given: then block
        until it is delivered (or the timeout passes). Safe from any thread.
        """
        self._vr_server.set_alert(alert)
        if self._vr_loop is None:
            return
        try:
            future = asyncio.run_coroutine_threadsafe(
                self._vr_server.broadcast_alert(), self._vr_loop
            )
        except RuntimeError:
            return  # VR loop already shut down
        if timeout is not None:
            try:
                future.result(timeout=timeout)
            except Exception:
                pass

    def _publish_settings(self, snapshot: dict) -> None:
        """Push the live-settings snapshot to every client and store it for
        late joiners (see :class:`LiveSettings`)."""
        self._vr_server.set_announce("settings", snapshot)
        self._broadcast_json({"type": "settings", "value": snapshot})

    def _broadcast_json(self, payload: dict) -> None:
        """Fire-and-forget a JSON message to every headset. Safe from any thread."""
        if self._vr_loop is None or not self._vr_server.connected:
            return
        text = json.dumps(payload)
        try:
            asyncio.run_coroutine_threadsafe(
                self._vr_server.broadcast_text(text), self._vr_loop
            )
        except RuntimeError:
            pass  # VR loop already shut down

    async def enable(self) -> None:
        """Start the VR server, robot, and IK subprocess."""
        if any(
            resource is not None
            for resource in (
                self._ik_thread,
                self._parent_conn,
                self._ik_process,
                self._vr_thread,
            )
        ):
            raise HardwareCleanupError(
                "previous teleop cleanup is incomplete; retry disable() before "
                "starting another session"
            )
        progress.step("headset")
        self._vr_stop.clear()
        self._vr_ready.clear()
        self._vr_start_error = None
        self._vr_cleanup_error = None
        self._vr_thread = threading.Thread(
            target=self._run_vr_thread, daemon=True, name="vr-server"
        )
        self._vr_thread.start()
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, self._vr_ready.wait)
        if self._vr_start_error is not None:
            raise self._vr_start_error
        # Seed the connect-time announce so a headset / panel adopts the live
        # session settings (their controls mirror the server; see set_announce).
        self._live.announce()

        progress.step("arms")
        motors_off = await self._connect_arms()
        pos_l, pos_r = await self._robot.get_positions()
        if not motors_off and not self._motors_held:
            # The startup trajectory plays from here to rest unsupervised;
            # refuse it from far away. Arms that far from zero may be raised
            # (a park that stopped early leaves them held up), so
            # __aenter__'s teardown leaves the motors holding them rather
            # than turning them off.
            try:
                check_start_pose((pos_l, pos_r))
            except StartPoseError:
                self._hold_on_disable = True
                raise
        if self._jelly is not None:
            # After the arms so a Jelly failure (missing CAN interface, GPIO
            # chip) surfaces before the IK worker spins up; its command task
            # runs on this event loop.
            progress.step("jelly")
            await self._jelly.enable()
        if self._head is not None:
            progress.step("head")
            if motors_off or self._motors_held:
                # Nothing moves until the Motors switch, the head included.
                await self._watch_head()
            else:
                await self._start_head()

        self._core.set_initial_grips(
            pos_l[7] if pos_l is not None else None,
            pos_r[7] if pos_r is not None else None,
        )

        ctx = multiprocessing.get_context("spawn")
        parent_conn, child_conn = ctx.Pipe()
        self._parent_conn = parent_conn

        try:
            process = ctx.Process(
                target=run_ik_worker,
                args=(
                    child_conn,
                    self._config,
                    self._kinematics_config,
                    pos_l[:7] if pos_l is not None else None,
                    pos_r[:7] if pos_r is not None else None,
                ),
                daemon=True,
            )
        except BaseException as process_error:
            try:
                child_conn.close()
            except BaseException as close_error:
                process_error.add_note(
                    "additional IK child-pipe close failure: "
                    f"{type(close_error).__name__}: {close_error}"
                )
            raise
        # Retain the exact object before start: start() may create the child
        # and then raise, and the following local pipe close can also fail.
        # __aenter__'s unwind must be able to reap either partial startup.
        self._ik_process = process
        try:
            process.start()
        except BaseException as start_error:
            try:
                child_conn.close()
            except BaseException as close_error:
                start_error.add_note(
                    "additional IK child-pipe close failure: "
                    f"{type(close_error).__name__}: {close_error}"
                )
            raise
        child_conn.close()

        progress.step("ik")
        loop = asyncio.get_running_loop()
        msg = await loop.run_in_executor(None, wait_for_ik_ready, parent_conn, process)
        _, q_init, left_indices, right_indices, startup_traj = msg
        self._core.set_solution(q_init, left_indices, right_indices)

        cur_l, cur_r = await self._robot.get_positions()
        self._core.seed_filters(cur_l, cur_r)
        # Built here, not on the first grasp mid-session (see prepare_haptics).
        await asyncio.to_thread(self._core.prepare_haptics)
        if motors_off:
            # Nothing moves until the Motors switch: the IK follows the arms
            # where they hang (see _follow_limp_arms) and plays no startup
            # trajectory.
            self._motors_on = False
            self._core.pause_ik()
            self._core.resync_to_positions(cur_l, cur_r)
        elif self._motors_held:
            # Asked to start with the motors off, but they hold the arms (a
            # Stop that chose hold, a service restart): keep holding where
            # they are. No startup trajectory and no IK until the Motors
            # switch, so a session started with nobody there moves nothing.
            self._core.pause_ik()
            self._core.resync_to_positions(cur_l, cur_r)
        else:
            self._core.set_startup_trajectory(startup_traj)

        self._ik_stop.clear()
        self._ik_thread = threading.Thread(
            target=self._ik_loop, daemon=True, name="ik-loop"
        )
        self._ik_thread.start()

    async def _start_head(self) -> None:
        """Power the motorized head. One that won't start is left out."""
        if self._head is None:
            return
        running = await enable_or_warn(self._head)
        self._live.set_head(running)
        if self._arbiter is not None:
            self._arbiter.bind_head(running)

    async def _watch_head(self) -> None:
        """Take the head's power off (if it is on) and read where it is."""
        head = self._head
        if head is None:
            return
        try:
            await head.disable()
            await asyncio.to_thread(head.watch)
        except Exception:  # noqa: BLE001 - the arms' switch must still work
            _logger.exception("The head's motors did not turn off cleanly")
        if self._arbiter is not None:
            self._arbiter.bind_head(head)

    async def _connect_arms(self) -> bool:
        """Open the arms for this session: True when their motors stay off.

        With ``config.start_motors`` off on hardware the buses open for
        reading only. Motors found holding (a session that ended with the
        arms held) are taken over as on, so the switch never reads off while
        a motor holds, but held where they are (``_motors_held``): a
        motors-off start never moves the arms.
        """
        self._motors_held = False
        if self._config.start_motors or not self._motors_supported():
            await self._robot.enable()
            return False
        await self._robot.connect()  # type: ignore[attr-defined]
        if await self._any_motor_holding():
            _logger.info(
                "The arm motors are holding the arms. Teleop keeps them "
                "holding where they are. Use the Motors switch to move them."
            )
            await self._robot.enable()
            self._motors_held = True
            return False
        _logger.info("Teleop started with the arm motors off.")
        return True

    def _motors_supported(self) -> bool:
        """Whether the Motors switch can turn this robot's motors off.

        Hardware only: a robot that can open its buses without enabling and
        report which motors hold. The simulator's motors are always on.
        """
        return (
            self._guard_supported()
            and callable(getattr(self._robot, "connect", None))
            and callable(getattr(self._robot, "get_holding", None))
        )

    async def _any_motor_holding(self) -> bool:
        holding = await self._robot.get_holding()  # type: ignore[attr-defined]
        return any(bool(flag) for arm in holding if arm for flag in arm)

    # -- the Motors switch ----------------------------------------------------

    def motors_state(self) -> dict[str, object]:
        """The arm motors for the Teleop page: on, changing, and the last error.

        ``changing`` is ``"on"`` or ``"off"`` while a switch is being carried
        out (the arms are moving to rest), else None. Safe from any thread.
        """
        return {
            "on": bool(self._motors_on),
            "changing": self._motors_changing
            or (
                None
                if self._motors_request is None
                or self._motors_request == self._motors_on
                else ("on" if self._motors_request else "off")
            ),
            "error": self._motors_error,
            "switchable": self._motors_supported(),
        }

    def request_motors(self, on: bool, timeout: float | None = None) -> dict:
        """Turn the arm motors on (then move the arms to rest) or off (after
        moving them to rest), without ending the session.

        The control loop carries it out. Waits up to ``timeout`` seconds for
        it (None: forever) and returns :meth:`motors_state`. Safe from any
        thread; a later request replaces one the loop has not started yet.
        """
        if not self._motors_supported():
            if not on:
                self._motors_error = "The simulator's motors are always on."
            return self.motors_state()
        done = threading.Event()
        with self._motors_lock:
            self._motors_request = bool(on)
            self._motors_error = None
            self._motors_waiters.append(done)
        done.wait(timeout)
        return self.motors_state()

    def _motors_done(self) -> None:
        with self._motors_lock:
            self._motors_request = None
            waiters, self._motors_waiters = self._motors_waiters, []
        for waiter in waiters:
            waiter.set()

    async def _motors_step(self) -> bool:
        """One control tick's worth of the Motors switch.

        Carries out a pending switch, or with the motors off reads where the
        arms hang. True when the tick is spent here and nothing is commanded.
        """
        want = self._motors_request
        if want is not None:
            # On while held still has the move to rest to make.
            if want != self._motors_on or (want and self._motors_held):
                self._motors_changing = "on" if want else "off"
                try:
                    if want:
                        await self._turn_motors_on()
                    else:
                        await self._turn_motors_off()
                finally:
                    self._motors_changing = None
                    self._motors_done()
                return True
            self._motors_done()
        if self._motors_on:
            return False
        now = time.perf_counter()
        if now >= self._limp_next_read:
            self._limp_next_read = now + 1.0 / _MOTORS_OFF_READ_HZ
            await self._follow_limp_arms()
        elif self._limp_joints is not None:
            self._publish_scene_joints(*self._limp_joints)
        await asyncio.sleep(_MOTORS_OFF_TICK_S)
        return True

    async def _read_arms(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        return await asyncio.wait_for(
            self._robot.get_positions(), timeout=_BUS_PROBE_TIMEOUT_S
        )

    async def _follow_limp_arms(self) -> None:
        """With the motors off: keep the IK, the page, the headset and the 3D
        scene on the arms where they hang (they can be moved by hand)."""
        try:
            left, right = await self._read_arms()
        except Exception:  # noqa: BLE001 - a missed read is retried next tick
            if not self._motors_read_failed:
                self._motors_read_failed = True
                _logger.warning(
                    "The arm positions could not be read with the motors off.",
                    exc_info=True,
                )
            return
        if self._motors_read_failed:
            self._motors_read_failed = False
            _logger.info("The arm positions read again.")
        if left is None or right is None:
            self._limp_joints = None
            return
        self._core.resync_to_positions(left, right)
        if self._arbiter is not None:
            self._arbiter.controller.follow(left, right)
        lift = self._jelly.lift_raised if self._jelly is not None else None
        out = np.concatenate([left, right]).astype(np.float32)
        self._core.maybe_broadcast_joints(out, self._robot, lift=lift)
        self._limp_joints = (left, right, lift)
        self._publish_scene_joints(left, right, lift)

    async def _turn_motors_on(self) -> None:
        """Enable the arm motors where the arms are, then move them to rest.

        Motors already holding the arms (``_motors_held``) are on: only the
        move to rest and the IK are left to start.
        """
        left, right = await self._read_arms()
        try:
            check_start_pose((left, right))
        except StartPoseError as exc:
            self._motors_error = str(exc)
            return
        if self._motors_held:
            self._motors_held = False
            left, right = await self._robot.get_positions()
            if self._arbiter is not None:
                self._arbiter.release_page_arms()
            self._core.resync_to_positions(left, right)
            self._core.request_reset()
            self._core.resume_ik()
            self._motors_on = True
            _logger.info("Arm motors on: moving the arms to rest.")
            await self._start_head()
            return
        try:
            await self._robot.enable()
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - reported on the switch
            # enable() rolled back the motors it brought up. Reopen the
            # buses to go on reading the arms.
            _logger.exception("The arm motors did not turn on")
            self._motors_error = f"The motors did not turn on: {exc}"
            with contextlib.suppress(Exception):
                await self._robot.connect()  # type: ignore[attr-defined]
            return
        left, right = await self._robot.get_positions()
        if self._arbiter is not None:
            self._arbiter.release_page_arms()
        # Hold where the arms are, then go to rest from there.
        self._core.resync_to_positions(left, right)
        self._core.request_reset()
        self._core.resume_ik()
        self._motors_on = True
        _logger.info("Arm motors on: moving the arms to rest.")
        await self._start_head()

    async def _turn_motors_off(self) -> None:
        """Move the arms to rest, then disable the arm motors."""
        if self._arbiter is not None:
            # Stop the page's move but keep its hold: the park's first leg
            # takes the arms over from the pose the page holds them at (the
            # handover), never from this core's own stale target. Letting
            # go here would have the core command where it last was itself.
            self._arbiter.cancel()
            if self._arbiter.sync_needed():
                self._core.note_arms_moved()
        if self._motors_held:
            # The park plans from where the arms hold; it needs the IK.
            self._motors_held = False
            self._core.resume_ik()
        if await self._park_arms():
            # The park stopped early: the arms hold where they stopped.
            self._motors_error = MOTORS_OFF_HELD
            return
        await self._robot.disable()
        await self._robot.connect()  # type: ignore[attr-defined]
        if await self._any_motor_holding():
            # The core left them holding (a fault): take them over again
            # rather than report off.
            _logger.warning("Motors still hold after the disable: taking them over.")
            await self._robot.enable()
            left, right = await self._robot.get_positions()
            self._core.resync_to_positions(left, right)
            self._motors_error = MOTORS_STAYED_ON
            return
        self._motors_on = False
        self._core.pause_ik()
        if self._arbiter is not None:
            self._arbiter.release_page_arms()
        left, right = await self._read_arms()
        self._core.resync_to_positions(left, right)
        await self._watch_head()
        _logger.info("Arm motors off.")

    async def disable(self) -> None:
        """Disable motors, stop IK subprocess, and stop VR server."""
        with _defer_sigint_during_cleanup():
            await self._disable()

    async def _disable(self) -> None:
        """Teardown implementation, called with repeated SIGINT deferred."""
        cleanup_failures: list[tuple[str, BaseException]] = []
        hardware_failures: list[tuple[str, BaseException]] = []

        # What the operator chose for the arms at Stop (the control panel
        # asks when they are away from rest): park them, or leave every motor
        # holding its last command. Ctrl+C and the CLI always park.
        hold_on_disable = getattr(self, "_hold_on_disable", False)
        self._hold_on_disable = False
        requested = take_requested_stop_choice()
        if self._motors_held and self._motors_on:
            if requested == "rest":
                # The operator chose rest: park from where the arms hold.
                self._motors_held = False
                self._core.resume_ik()
            else:
                # Found holding and never moved since: a Stop nobody chose
                # for (a server shutdown, say) leaves them holding too.
                hold_on_disable = True
        hold = (
            ((requested or "rest") == "hold" or hold_on_disable)
            and self._can_hold_on_stop()
            and self._motors_on
        )
        if hold:
            _logger.info("Leaving the arms holding where they are; the motors stay on.")
        else:
            # Park before anything is torn down: the return-to-rest is planned
            # by the IK worker and played by the IK dispatch thread, both of
            # which the shutdown below stops. A park that stopped early left
            # the arms holding where they are: release them with the motors
            # on rather than drop them.
            hold = await self._park_arms() and self._can_hold_on_stop()

        # Stop new work first, then turn the hardware off before waiting on
        # background workers.  A wedged IK reader must not delay torque-off.
        if self._ik_thread is not None:
            self._ik_stop.set()
        if self._vr_thread is not None:
            self._vr_stop.set()

        if self._jelly is not None:
            try:
                await self._jelly.disable()
            except BaseException as exc:  # finish the arm shutdown too
                _logger.exception("Jelly disable failed")
                hardware_failures.append(("jelly", exc))
        if self._head is not None:
            try:
                await self._head.disable()
            except BaseException as exc:  # finish the arm shutdown too
                _logger.exception("head disable failed")
                hardware_failures.append(("head", exc))
        try:
            if hold:
                await self._robot.disconnect()  # type: ignore[attr-defined]
            else:
                await self._robot.disable()
        except BaseException as exc:
            _logger.exception("robot disable failed")
            hardware_failures.append(("robot", exc))

        thread = self._ik_thread
        if thread is not None:
            try:
                thread.join(timeout=3.0)
            except BaseException as exc:
                cleanup_failures.append(("IK thread join", exc))
            try:
                thread_alive = thread.is_alive()
            except BaseException as exc:
                cleanup_failures.append(("IK thread liveness check", exc))
                thread_alive = True
            if thread_alive:
                cleanup_failures.append(
                    ("IK thread", RuntimeError("IK dispatch thread did not stop"))
                )
            else:
                self._ik_thread = None

        if self._parent_conn is not None:
            # Only send the graceful sentinel after the dispatch thread has
            # released its end of the pipe. Closing still happens when it is
            # stuck, which unblocks a pending recv without racing two readers.
            if self._ik_thread is None:
                try:
                    while self._parent_conn.poll(0):
                        self._parent_conn.recv()
                    self._parent_conn.send(None)
                except BaseException:
                    # EOF/worker death is acceptable; process termination below
                    # is the authoritative ownership check.
                    pass
            try:
                # Drain in-flight worker responses before closing: the dispatch
                # thread can stop mid solve, and closing a connection with
                # unread data RSTs the peer — the worker's blocking recv then
                # dies with ConnectionResetError instead of reading the None
                # shutdown sentinel.
                self._parent_conn.close()
            except BaseException as exc:
                cleanup_failures.append(("IK pipe close", exc))
            else:
                self._parent_conn = None

        process = self._ik_process
        if process is not None:
            # A control signal interrupting one blocking join is not evidence
            # that the child remains live. Continue through liveness probes
            # and stronger shutdown actions; report the interruption only if
            # final ownership still cannot be proved.
            process_interruptions: list[tuple[str, BaseException]] = []

            def process_join(label: str, timeout: float) -> None:
                try:
                    process.join(timeout=timeout)
                except (KeyboardInterrupt, asyncio.CancelledError) as exc:
                    process_interruptions.append((label, exc))
                except BaseException as exc:
                    cleanup_failures.append((label, exc))

            def process_is_alive(label: str) -> bool:
                try:
                    return bool(process.is_alive())
                except (KeyboardInterrupt, asyncio.CancelledError) as exc:
                    process_interruptions.append((label, exc))
                    return True
                except BaseException as exc:
                    cleanup_failures.append((label, exc))
                    return True

            try:
                process_started = process.pid is not None
            except BaseException as exc:
                cleanup_failures.append(("IK process pid check", exc))
                process_started = True

            if process_started:
                process_join("IK process graceful join", 3.0)
                process_alive = process_is_alive("IK process post-join liveness check")
            else:
                # multiprocessing keeps pid at None until start succeeds. An
                # unstarted child needs no join (which itself raises), but
                # still probe rather than assuming a custom Process is inert.
                process_alive = process_is_alive("unstarted IK process liveness check")

            if process_alive:
                try:
                    process.terminate()
                except (KeyboardInterrupt, asyncio.CancelledError) as exc:
                    process_interruptions.append(("IK process terminate", exc))
                except BaseException as exc:
                    cleanup_failures.append(("IK process terminate", exc))
                process_join("IK process post-terminate join", 2.0)
                process_alive = process_is_alive(
                    "IK process post-terminate liveness check"
                )
            if process_alive:
                try:
                    process.kill()
                except (KeyboardInterrupt, asyncio.CancelledError) as exc:
                    process_interruptions.append(("IK process kill", exc))
                except BaseException as exc:
                    cleanup_failures.append(("IK process kill", exc))
                process_join("IK process post-kill join", 2.0)
                process_alive = process_is_alive("IK process post-kill liveness check")

            if process_alive:
                cleanup_failures.append(
                    ("IK process", RuntimeError("IK worker process did not stop"))
                )
                cleanup_failures.extend(process_interruptions)
            else:
                self._ik_process = None

        vr_thread = self._vr_thread
        if vr_thread is not None:
            try:
                vr_thread.join(timeout=5.0)
            except BaseException as exc:
                cleanup_failures.append(("VR thread join", exc))
            try:
                vr_alive = vr_thread.is_alive()
            except BaseException as exc:
                cleanup_failures.append(("VR thread liveness check", exc))
                vr_alive = True
            if vr_alive:
                cleanup_failures.append(
                    ("VR thread", RuntimeError("VR server thread did not stop"))
                )
            else:
                self._vr_loop = None
                vr_cleanup_error = getattr(self, "_vr_cleanup_error", None)
                if vr_cleanup_error is not None:
                    # The thread's same-loop cleanup failed.  Retry after the
                    # thread has exited; if this still fails, retain its
                    # reference so another disable() is required before enable
                    # may start a replacement server against uncertain state.
                    try:
                        await self._vr_server.disable()
                    except BaseException as retry_error:
                        vr_cleanup_error.add_note(
                            "VR server cleanup retry also failed: "
                            f"{type(retry_error).__name__}: {retry_error}"
                        )
                        cleanup_failures.append(("VR server cleanup", vr_cleanup_error))
                    else:
                        self._vr_thread = None
                        self._vr_start_error = None
                        self._vr_cleanup_error = None
                else:
                    self._vr_thread = None
                    self._vr_start_error = None
                    self._vr_cleanup_error = None

        if hardware_failures:
            first_label, first_failure = hardware_failures[0]
            for extra_label, extra in hardware_failures[1:] + cleanup_failures:
                first_failure.add_note(
                    f"additional teleop {extra_label} cleanup failure: "
                    f"{type(extra).__name__}: {extra}"
                )
            if isinstance(first_failure, HardwareCleanupError):
                raise first_failure
            raise HardwareCleanupError(
                f"teleop {first_label} disable failed; hardware ownership is uncertain"
            ) from first_failure
        if cleanup_failures:
            label, first_failure = cleanup_failures[0]
            for extra_label, extra in cleanup_failures[1:]:
                first_failure.add_note(
                    f"additional teleop {extra_label} cleanup failure: "
                    f"{type(extra).__name__}: {extra}"
                )
            raise RuntimeError(
                f"teleop {label} failed; background ownership is uncertain"
            ) from first_failure

    async def __aenter__(self) -> VRTeleop:
        # If enable() is interrupted partway — e.g. the operation is stopped
        # while the IK worker is still compiling JAX, cancelling enable()'s wait
        # for its "ready" message — __aexit__ never runs (the context never
        # finished entering). Without cleanup here the already-started VR server
        # thread leaks and keeps holding its WebSocket port, so the next teleop
        # fails to bind it ("address already in use"). Tear down what enable()
        # started before propagating.
        try:
            await self.enable()
        except BaseException as setup_error:
            try:
                await self.disable()
            except BaseException as cleanup_error:
                _logger.exception("teleop startup cleanup failed")
                mark_hardware_cleanup_uncertain(setup_error, cleanup_error)
            raise
        return self

    async def __aexit__(
        self, exc_type: object, exc: BaseException | None, _tb: object
    ) -> None:
        if isinstance(exc, Exception):
            # An error ended teleop (Ctrl+C and Stop are not errors). Say so
            # in the headset before the park and the VR server go away.
            try:
                self._core.raise_alert(
                    "session",
                    "Teleop stopped on an error",
                    "Tracking is off and the arms park before the motors turn "
                    "off. Stand clear.",
                )
                self._broadcast_alert(self._core.alert, timeout=2.0)
            except Exception:  # noqa: BLE001 - never mask the session error
                _logger.exception("headset alert failed")
        await self.disable()

    @property
    def vr_server(self) -> VRServer:
        """The headset's server (extra routes go on it before :meth:`enable`)."""
        return self._vr_server

    def set_video_expected(self, expected: bool) -> None:
        """Declare that camera video will be registered once it finishes starting.

        Call before ``async with`` / :meth:`enable` when cameras are
        configured: the VR server starts accepting headsets long before the
        video relay finishes opening the cameras, and an early video request
        would otherwise be answered "unavailable" — hiding the camera screens
        for the whole session. With this set, early requests wait
        (``webrtc-pending``) and receive their offer the moment
        :meth:`set_video_manager` / :meth:`set_video_sources` lands. See
        :meth:`almond_axol.vr.server.VRServer.set_video_expected`.
        """
        self._vr_server.set_video_expected(expected)

    def set_video_sources(self, sources: dict[str, object] | None) -> None:
        """Stream camera frames to the headset via WebRTC.

        Each value is a connected ``ZedCamera`` / stereo eye (registered
        directly) or any raw-frame source exposing ``width`` / ``height`` /
        ``fps`` + ``wait_next``; see
        :meth:`almond_axol.vr.server.VRServer.set_video_sources`. Must be
        called after :meth:`enable` (so the VR server exists). Safe to call
        from any thread. Requires the GStreamer NVENC stack (``axol
        gst.install``); without it video is silently disabled.
        """
        self._vr_server.set_video_sources(sources)  # type: ignore[arg-type]

    def set_video_manager(self, manager: object | None) -> None:
        """Stream camera video via a pre-built WebRTC manager.

        Used with the out-of-process video relay
        (:class:`almond_axol.video.video_proc.VideoRelayProcess`) so encoding
        and RTP traffic never contend with the teleop control loops. Must
        be called after :meth:`enable`. Safe to call from any thread.
        """
        self._video_manager = manager
        self._vr_server.set_video_manager(manager)

    # ------------------------------------------------------------------
    # Guarded return-to-rest bindings
    # ------------------------------------------------------------------

    def _guard_supported(self) -> bool:
        """True when this target can play a guarded return-to-rest.

        The guarded engine needs torque feedback and gravity comp — hardware
        (Axol) only. The Sim target has neither, and nothing physical to
        protect, so its resets play through the plain path instead.
        """
        return all(
            hasattr(self._robot, attr)
            for attr in (
                "torque_residuals",
                "gravity_compensate",
                "reset_command_state",
            )
        )

    async def _guard_send_step(self) -> None:
        left, right = self.step()
        if left is not None:
            await self._robot.motion_control(left=left, right=right)

    async def _guard_gravity_step(self) -> None:
        await self._robot.gravity_compensate(  # type: ignore[attr-defined]
            kd=self._config.reset_gravity_comp_kd
        )

    def _guard_positions(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        left_arm = getattr(self._robot, "left", None)
        right_arm = getattr(self._robot, "right", None)
        return (
            left_arm.positions if left_arm is not None else None,
            right_arm.positions if right_arm is not None else None,
        )

    def _can_hold_on_stop(self) -> bool:
        """True when the robot can be released with its motors still holding.

        Hardware only (the Sim target has nothing to hold), through the
        robot's ``disconnect()``: it closes the buses and leaves each motor
        on its last command, so the arms stay where they are.
        """
        return self._guard_supported() and callable(
            getattr(self._robot, "disconnect", None)
        )

    def _arms_away_from_rest(self) -> bool:
        """Whether stopping now would park the arms (the control panel's prompt).

        True on hardware while a return to rest is playing or the arms have
        left the rest pose. Read from the server thread; plain flag reads.
        """
        if not self._can_hold_on_stop() or not self._motors_on:
            return False
        return bool(self._core.is_resetting or not self._core.at_rest)

    def _away_from_rest(
        self, left: np.ndarray | None, right: np.ndarray | None
    ) -> bool:
        """Whether a measured arm is off the pose the last return to rest
        ended at (False before any). The core's own flag follows only the
        moves it knows of."""
        rest = self._core.rest_target
        if rest is None:
            return False
        for arm, span in ((left, slice(0, 7)), (right, slice(7, 14))):
            if arm is None:
                continue
            q = np.asarray(arm, dtype=np.float64)[:7]
            if float(np.max(np.abs(q - rest[span]))) > _AWAY_FROM_REST_RAD:
                return True
        return False

    async def _park_arms(self) -> bool:
        """Park the arms — rest, then zero — before the torque comes off.

        Returns ``True`` when the park started but did not finish: the arms
        are then holding wherever they stopped, and :meth:`_disable` must
        release the robot with the motors on instead of disabling it.
        ``False`` when the park finished or was skipped.

        Raised arms drop under gravity the moment they are disabled, so
        teardown parks them first: the guarded return to rest, then (with
        ``config.park_to_zero``) on to the all-zero joint pose with the grasp
        held, see :mod:`almond_axol.teleop.shutdown`. The park is skipped when
        there is nothing to park or no safe way to park it: a target with no
        guarded engine (Sim), arms already limp for hand-guiding (a contact
        hold — pulling them would fight the operator), no IK worker or
        dispatch thread (nothing can plan the path), arms already at rest
        with the zero leg off, or a bus that no longer reports positions. A
        stop that lands mid-reset (an X press, the startup move) finishes
        that move instead of starting a new one.

        Each leg is capped (:data:`PARK_TIMEOUT_S`, :data:`PARK_ZERO_TIMEOUT_S`)
        and every failure is swallowed, so teardown always continues. A
        contact trip, the cap, a second Ctrl+C or a refused plan ends the park
        at once with the arms holding their measured pose (see
        :func:`~almond_axol.teleop.shutdown.park_arms`); so does a park that
        raised. Turning the motors off there would drop raised arms (a false
        contact trip on a heavily loaded move is enough), so the motors stay
        on and the operator lowers the arms under Gravity comp.
        """
        if not self._guard_supported():
            return False
        if not self._motors_on:
            return False
        if self._core.ik_paused:
            return False
        park_to_zero = bool(self._config.park_to_zero)
        if self._ik_process is None or not self._ik_process.is_alive():
            return False
        if self._ik_thread is None or not self._ik_thread.is_alive():
            return False
        abort = threading.Event()
        try:
            left, right = await asyncio.wait_for(
                self._robot.get_positions(), timeout=_BUS_PROBE_TIMEOUT_S
            )
            if left is None and right is None:
                return False
            if self._away_from_rest(left, right):
                # Measured off the rest pose (another source moved them):
                # the park must start with the return to rest.
                self._core.note_arms_moved()
            if self._core.at_rest and not self._core.is_resetting and not park_to_zero:
                return False
        except BaseException:
            # The bus no longer reports a pose: nothing to plan a park from.
            _logger.warning(
                "The arm positions could not be read, so the arms were not parked.",
                exc_info=True,
            )
            return False
        try:
            with abort_on_sigint(abort):
                outcome = await park_arms(
                    self._core,
                    park_to_zero=park_to_zero,
                    send_step=self._guard_send_step,
                    gravity_step=self._guard_gravity_step,
                    torque_residuals=self._robot.torque_residuals,  # type: ignore[attr-defined]
                    reset_command_state=self._robot.reset_command_state,  # type: ignore[attr-defined]
                    get_positions=self._guard_positions,
                    announce=_logger.info,
                    abort=abort.is_set,
                    rest_timeout_s=PARK_TIMEOUT_S,
                    zero_timeout_s=PARK_ZERO_TIMEOUT_S,
                )
        except BaseException:
            _logger.warning(
                "The park did not finish. The arms are holding where they "
                "stopped, with the motors on. %s",
                HELD_HINT,
                exc_info=True,
            )
            return True
        if not park_held(outcome):
            return False
        _logger.warning("%s %s", OUTCOME_MESSAGES.get(outcome, outcome), HELD_HINT)
        return True

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    async def run(self) -> None:
        """Run the teleop control loop until cancelled."""
        interval = 1.0 / self._config.frequency
        loop_times: list[float] = []
        last_log = time.perf_counter()
        # Per-section timing, matching `axol collect-data` so the two flows can
        # be compared directly: `step` is the smoothing, `send` is the CAN
        # motion_control round-trip. A `send` that stays flat here but inflates
        # under collect-data points at cross-thread GIL contention, not the bus.
        sect = {"step": 0.0, "send": 0.0}
        max_gap = 0.0  # worst loop-iteration spacing within the window
        max_slip = 0.0  # worst lateness past the absolute deadline
        prev_iter = 0.0

        # Same /proc CPU sampler as collect-data, so the two flows' per-core
        # saturation + hottest process/thread breakdowns line up exactly.
        diag_labels: dict[int, str] = {os.getpid(): "main"}
        if self._ik_process is not None and getattr(self._ik_process, "pid", None):
            diag_labels[self._ik_process.pid] = "ik"
        relay_proc = getattr(self._video_manager, "_proc", None)
        if getattr(relay_proc, "pid", None):
            diag_labels[relay_proc.pid] = "relay"
        diag = SystemDiag(diag_labels, _logger)
        diag.start()
        # Jetson GPU / EMC / NVENC / per-core-freq / thermal sampler. This is the
        # A/B baseline for collect-data: teleop runs with the relay raw branch
        # closed, so its diag/tegra lines isolate the record-phase delta.
        tegra = TegraStatsDiag(_logger)
        tegra.start()

        guard = self._guard_supported()

        # Box mode's squeeze torque cap (VRTeleopConfig.box_squeeze_torque):
        # the core says which joints to cap and by how much for the current
        # state (box mode on, not resetting); the robot carries the caps to
        # the realtime core on every command. Written only on change, and
        # cleared when the loop ends so a robot object outliving this
        # session is not left capped. Sim / classic targets have no caps.
        set_caps = getattr(self._robot, "set_spring_caps", None)
        caps_applied: dict | None = None

        def _sync_squeeze() -> None:
            nonlocal caps_applied
            if set_caps is not None:
                want = self._core.spring_caps()
                if want != caps_applied:
                    set_caps(want)
                    caps_applied = want

        # Tracking-phase contact watchdog (hardware only, opt-in — the
        # threshold defaults to 0 = off): the same sustained-torque trip the
        # guarded return uses, but active while the operator drives (or
        # holds) the arms. On a trip tracking disengages and the arms go
        # limp until reset — see VRTeleopCore.contact_hold.
        track_watchdog = (
            ContactWatchdog(self._config.teleop_torque_threshold)
            if guard and self._config.teleop_torque_threshold > 0
            else None
        )
        # Planned moves from the page or the robot agent: the same trip as
        # a return to rest (hardware only). A collision stops the move and
        # the arms go limp until Go to rest. See TeleopArbiter.request_limp.
        move_watchdogs: dict[int, ContactWatchdog] = {}

        # enable() has already received PyRoKi's first solution before run()
        # can be entered. Publish this exact boundary for the independently
        # running Diagnostics process: the RT core's earlier 240 Hz bring-up
        # hold is safe robot traffic, but it is not a teleop-loop measurement.
        # This lifecycle gates the production Rust-core capture.
        activity = TeleopActivityMarker()
        try:
            activity.start()
        except OSError as exc:
            # Diagnostics must never prevent the robot's control loop from
            # starting (read-only home, full disk, etc.).
            _logger.warning("could not publish teleop timing boundary: %s", exc)
        # Lets the control panel ask what to do with the arms at Stop.
        register_arms_probe(self._arms_away_from_rest)
        if guard:
            # The agent's servo feels contact from the arms' torques.
            from ..servo.contact import register_residuals

            register_residuals(self._robot.torque_residuals)  # type: ignore[attr-defined]
        _logger.info("VRTeleop loop started at %.0f Hz", self._config.frequency)
        progress.ready()
        # Track an absolute deadline so late wakeups are corrected in the next
        # cycle rather than accumulating as permanent drift.
        deadline = time.perf_counter()
        try:
            while True:
                # The Motors switch, and the motors-off idle (it commands
                # nothing). Hardware only.
                if guard and await self._motors_step():
                    deadline = time.perf_counter()
                    prev_iter = 0.0
                    continue
                # Every rest move — the startup trajectory, an X reset, a
                # programmatic request_reset — plays through the shared guarded engine on
                # hardware: torque watchdog, and a limp gravity-comp hold on
                # contact (reset replans from wherever the arms are left).
                # See VRTeleopCore.guarded_return.
                if guard and self._core.is_resetting:
                    # Reset/exit motion is deliberately outside the latest
                    # engage segment. This branch bypasses the ordinary gate
                    # update below, so close both measured recorders before
                    # the guarded return starts instead of retaining its
                    # several-second trip to rest in _meas/_rt.
                    if self._robot_recorder is not None:
                        self._robot_recorder(False)
                    if self._rec is not None:
                        self._rec.set_engaged(False)
                    # A return wants the shoulders' full authority (the core
                    # reports no caps while resetting).
                    _sync_squeeze()
                    await self._core.guarded_return(
                        send_step=self._guard_send_step,
                        gravity_step=self._guard_gravity_step,
                        torque_residuals=self._robot.torque_residuals,  # type: ignore[attr-defined]
                        reset_command_state=self._robot.reset_command_state,  # type: ignore[attr-defined]
                        get_positions=self._guard_positions,
                        stopped=lambda: False,  # unwound by task cancellation
                        announce=_logger.info,
                    )
                    # Re-anchor pacing after the excursion so the next cycle
                    # doesn't try to catch up on the elapsed time.
                    deadline = time.perf_counter()
                    prev_iter = 0.0
                    continue
                deadline += interval
                t_start = time.perf_counter()
                left, right = self.step()
                t_step = time.perf_counter()
                if self._robot_recorder is not None:
                    self._robot_recorder(self._core.teleop_enabled)
                _sync_squeeze()
                await self._robot.motion_control(left=left, right=right)

                if self._rec is not None:
                    # Segment gate: record only while engaged; the disengage
                    # edge writes the _meas file (see recorder.set_engaged).
                    self._rec.set_engaged(self._core.teleop_enabled)
                    self._record_measured()

                if track_watchdog is not None and left is not None:
                    tripped = track_watchdog.update(
                        self._robot.torque_residuals()  # type: ignore[attr-defined]
                    )
                    if tripped is not None:
                        joint, residual = tripped
                        _logger.warning(
                            "teleop contact: %s torque residual %.1f exceeds "
                            "%.1f — going limp",
                            joint,
                            residual,
                            self._config.teleop_torque_threshold,
                        )
                        await self._core.contact_hold(
                            gravity_step=self._guard_gravity_step,
                            reset_command_state=self._robot.reset_command_state,  # type: ignore[attr-defined]
                            get_positions=self._guard_positions,
                            stopped=lambda: False,  # unwound by task cancellation
                            announce=_logger.info,
                        )
                        if self._arbiter is not None:
                            # The core re-synced to where the arms were
                            # left; the page lets go of its stale pose.
                            self._arbiter.release_page_arms()
                        track_watchdog = ContactWatchdog(
                            self._config.teleop_torque_threshold
                        )
                        deadline = time.perf_counter()
                        prev_iter = 0.0
                if guard and self._arbiter is not None and left is not None:
                    reason = self._arbiter.take_limp()
                    # Each arm has its own limit: one may be going in on an
                    # object while the other is on its way.
                    limits = self._arbiter.move_contact_limits()
                    if limits == (None, None):
                        move_watchdogs = {}
                    else:
                        residuals = self._robot.torque_residuals()  # type: ignore[attr-defined]
                        for side, limit in enumerate(limits):
                            if limit is None:
                                move_watchdogs.pop(side, None)
                                continue
                            dog = move_watchdogs.get(side)
                            if dog is None or dog.threshold != limit:
                                dog = move_watchdogs[side] = ContactWatchdog(limit)
                            tripped = dog.update(
                                tuple(
                                    r if k == side else None
                                    for k, r in enumerate(residuals)
                                )
                            )
                            if tripped is not None and reason is None:
                                joint, residual = tripped
                                reason = (
                                    f"{joint} torque residual {residual:.1f} "
                                    f"exceeds {limit:.1f}"
                                )
                    if reason is not None:
                        _logger.warning("page move contact: %s — going limp", reason)
                        self._arbiter.cancel()
                        move_watchdogs = {}
                        self._arbiter.note_limp(True)
                        try:
                            await self._core.contact_hold(
                                gravity_step=self._guard_gravity_step,
                                reset_command_state=self._robot.reset_command_state,  # type: ignore[attr-defined]
                                get_positions=self._guard_positions,
                                stopped=lambda: False,  # unwound by task cancellation
                                announce=_logger.info,
                            )
                        finally:
                            self._arbiter.release_page_arms()
                            self._arbiter.note_limp(False)
                        deadline = time.perf_counter()
                        prev_iter = 0.0
                        continue

                now = time.perf_counter()
                sect["step"] += t_step - t_start
                sect["send"] += now - t_step
                if prev_iter:
                    max_gap = max(max_gap, now - prev_iter)
                prev_iter = now
                loop_times.append(now)
                if now - last_log >= 1.0 and len(loop_times) > 1:
                    # Surface silent freeze modes: the control loop keeps
                    # commanding the last smoothed target when either of these
                    # dies, which reads as "teleop froze" with no explanation.
                    if self._ik_process is not None and not self._ik_process.is_alive():
                        _logger.error(
                            "IK worker process died (exit code %s) — arms are "
                            "holding the last target; restart teleop",
                            self._ik_process.exitcode,
                        )
                    elif self._ik_thread is not None and not self._ik_thread.is_alive():
                        _logger.error(
                            "IK dispatch thread died — arms are holding the "
                            "last target; restart teleop"
                        )
                    total = loop_times[-1] - loop_times[0]
                    rate = (len(loop_times) - 1) / total
                    with self._ik_loop_times_lock:
                        ik_times_snap = list(self._ik_loop_times)
                    if len(ik_times_snap) >= 2:
                        ik_total = ik_times_snap[-1] - ik_times_snap[0]
                        ik_hz = (
                            (len(ik_times_snap) - 1) / ik_total if ik_total > 0 else 0.0
                        )
                        with self._vr_frame_times_lock:
                            vr_times_snap = list(self._vr_frame_times)
                        if len(vr_times_snap) >= 2:
                            vr_total = vr_times_snap[-1] - vr_times_snap[0]
                            vr_hz = (
                                (len(vr_times_snap) - 1) / vr_total
                                if vr_total > 0
                                else 0.0
                            )
                            _logger.info(
                                "loop: %.1f Hz  vr: %.1f Hz  ik: %.1f Hz",
                                rate,
                                vr_hz,
                                ik_hz,
                            )
                        else:
                            _logger.info("loop: %.1f Hz  ik: %.1f Hz", rate, ik_hz)
                    else:
                        _logger.info("loop: %.1f Hz", rate)
                    n = len(loop_times)
                    _logger.debug(
                        "loop sections (mean ms): step=%.2f send=%.2f  "
                        "maxgap=%.1fms maxslip=%.1fms",
                        1e3 * sect["step"] / n,
                        1e3 * sect["send"] / n,
                        1e3 * max_gap,
                        1e3 * max_slip,
                    )
                    sect = {"step": 0.0, "send": 0.0}
                    max_gap = 0.0
                    max_slip = 0.0
                    loop_times.clear()
                    last_log = now

                # Hybrid pacing (see _FINE_SLEEP): asyncio for the bulk of
                # the wait, precise blocking sleep for the last stretch. The
                # zero-sleep on the hot path still yields once per cycle so
                # sibling tasks (jelly, diag) can't be starved outright.
                coarse = deadline - time.perf_counter() - _FINE_SLEEP
                await asyncio.sleep(max(coarse, 0.0))
                fine = deadline - time.perf_counter()
                if fine > 0.0:
                    time.sleep(fine)
                slip = time.perf_counter() - deadline
                if slip > max_slip:
                    max_slip = slip
        except asyncio.CancelledError:
            pass
        finally:
            if guard:
                self._motors_done()
            if self._robot_recorder is not None:
                self._robot_recorder(False)
            if set_caps is not None and caps_applied:
                set_caps(None)
            register_arms_probe(None)
            if guard:
                from ..servo.contact import register_residuals

                register_residuals(None)
            activity.stop()
            diag.stop()
            tegra.stop()

    # ------------------------------------------------------------------
    # Step
    # ------------------------------------------------------------------

    def step(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Return the latest smoothed joint positions.

        Returns ``(None, None)`` until the IK subprocess is ready. Once ready,
        always returns positions so the robot actively holds its commanded pose.
        The smoothing itself lives in :meth:`VRTeleopCore.compute_output` so it
        stays identical to the ``collect-data`` flow.

        Returns:
            Tuple ``(left, right)`` where each is a shape (8,) float32 array
            of joint positions in radians (Joint enum order), or ``None``
            if not yet ready.
        """
        # A limp realtime core ends tracking for good: tell the headset.
        self._core.check_robot_limp(self._robot)
        out = self._core.compute_output()
        if out is None:
            return None, None
        left, right = out[:8], out[8:]
        if self._arbiter is not None:
            # The page or the headset: whoever owns the arms this tick.
            left, right = self._arbiter.arm_output(left, right)
            out = np.concatenate([left, right]).astype(np.float32)
        lift = self._jelly.lift_raised if self._jelly is not None else None
        self._core.maybe_broadcast_joints(out, self._robot, lift=lift, head=self._head)
        self._core.maybe_broadcast_haptics(self._robot)
        self._publish_scene_joints(left, right, lift)
        return left, right

    def measured_arms(self) -> tuple[np.ndarray, np.ndarray] | None:
        """Both arms' ``(8,)`` joints as the motors report them, or None in
        sim, with the motors off, or without a reading (never the command:
        a page move settles on its target with these)."""
        if not self._motors_on:
            return None
        out = []
        for side in ("left", "right"):
            arm = getattr(self._robot, side, None)
            if arm is None or not hasattr(arm, "positions"):
                return None
            try:
                q = np.asarray(arm.positions, dtype=np.float64)
            except Exception:  # noqa: BLE001 - no reading yet
                return None
            if q.shape != (8,) or not np.all(np.isfinite(q)):
                return None
            out.append(q)
        return out[0], out[1]

    def _publish_scene_joints(
        self, left: np.ndarray, right: np.ndarray, lift: float | None
    ) -> None:
        """Record this tick's arm joints for the 3D scene (measured when known)."""
        from ..scene import feed

        try:
            q = []
            for side, command in (("left", left), ("right", right)):
                arm = getattr(self._robot, side, None)
                measured = None
                if arm is not None:
                    try:
                        measured = np.asarray(arm.positions, dtype=np.float64)
                    except Exception:  # noqa: BLE001 - no reading yet
                        measured = None
                if (
                    measured is None
                    or measured.shape != (8,)
                    or not np.all(np.isfinite(measured))
                ):
                    measured = command
                q.append(measured)
            look = measured_angles(self._head)
            turned = {} if look is None else {"head": look}
            feed.publish_joints(feed.now(), q[0], q[1], lift, **turned)
        except Exception:  # noqa: BLE001 - the scene must never stop the arms
            if not self._scene_warned:
                self._scene_warned = True
                _logger.warning("teleop: joint publish failed", exc_info=True)

    def _record_measured(self) -> None:
        """Append one measured-side row to the teleop recorder (hardware only).

        Reads the cached positions/torques the impedance feedback frames
        refresh every cycle — no CAN traffic. Arms that don't expose the
        cache (Sim, an absent arm, offsets not yet resolved) record NaN.
        """
        qm = np.full(16, np.nan, dtype=np.float32)
        tq = np.full(16, np.nan, dtype=np.float32)
        for sl, arm in (
            (slice(0, 8), getattr(self._robot, "left", None)),
            (slice(8, 16), getattr(self._robot, "right", None)),
        ):
            if arm is None:
                continue
            try:
                qm[sl] = arm.positions
                tq[sl] = arm.torques
            except Exception:  # noqa: BLE001 - recording must never break the loop
                pass
        assert self._rec is not None
        self._rec.record(qm=qm, tq=tq)

    # ------------------------------------------------------------------
    # VR frame callback (runs on every incoming frame)
    # ------------------------------------------------------------------

    def _on_vr_frame(self, frame) -> None:
        """Latch the reset rising edge as soon as the frame arrives.

        Called from the VR server thread; uses a lock for the frame-time list.
        """
        now = time.perf_counter()
        with self._vr_frame_times_lock:
            self._vr_frame_times.append(now)
            while (
                len(self._vr_frame_times) > 1
                and self._vr_frame_times[-1] - self._vr_frame_times[0] > 2.0
            ):
                self._vr_frame_times.pop(0)
        if self._motors_on and not self._motors_held:
            self._core.note_frame_reset(frame.reset)
        self._core.note_tracking_quality(frame)
        # Box mode splits the stick clicks into grasp taps and lift holds
        # (see VRTeleopCore.box_stick_frame); taps work without Jelly too.
        sticks = self._core.box_stick_frame(frame)
        if self._arbiter is not None:
            # The page and the headset share Jelly: the arbiter latches the
            # sticks as one command source among the page's.
            self._arbiter.headset_frame(
                sticks,
                resetting=self._core.is_resetting or self._core.is_parking,
                box_mode=self._core.box_mode,
            )
        elif self._jelly is not None:
            # The stick → Jelly mapping lives on Jelly (shared with the
            # collect-data flow). Resets force a stop so the base doesn't
            # creep while the arms replay their return-to-rest trajectory (or
            # park). Outside box mode the right stick's forward/back runs the
            # lift; box mode takes it for the grip width, so there a held
            # click runs the lift instead.
            self._jelly.apply_vr_frame(
                sticks,
                resetting=self._core.is_resetting or self._core.is_parking,
                box_mode=self._core.box_mode,
            )
        if self._head is not None:
            self._head.apply_vr_frame(
                frame,
                resetting=self._core.is_resetting or self._core.is_parking,
            )

    # ------------------------------------------------------------------
    # IK loop (daemon thread)
    # ------------------------------------------------------------------

    def _note_ik_sample(self, now: float) -> None:
        with self._ik_loop_times_lock:
            self._ik_loop_times.append(now)
            while (
                len(self._ik_loop_times) > 1
                and self._ik_loop_times[-1] - self._ik_loop_times[0] > 2.0
            ):
                self._ik_loop_times.pop(0)

    def _ik_loop(self) -> None:
        """Dispatch VR frames to the IK subprocess via the shared core.

        Runs in a dedicated daemon thread so asyncio event-loop activity (e.g.
        VR WebSocket burst callbacks) cannot delay IK scheduling. All the engage
        / reset / dispatch logic lives in :meth:`VRTeleopCore.run_ik_loop`, so
        it stays identical to the ``collect-data`` flow.
        """
        assert self._parent_conn is not None
        self._core.run_ik_loop(
            self._parent_conn,
            self._vr_server.get_render_frame,
            self._ik_stop,
            lambda: self._ik_process is None or self._ik_process.is_alive(),
            self._note_ik_sample,
            get_measured=lambda: measured_arms(self._robot),
            get_lift=(
                (lambda: self._jelly.lift_raised) if self._jelly is not None else None
            ),
        )
