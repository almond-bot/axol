"""
VR teleoperator as a LeRobot Teleoperator.

AxolVRTeleop wraps the VRServer and IK subprocess behind LeRobot's synchronous
Teleoperator interface. A background thread runs a dedicated asyncio event loop
for the VR WebSocket server, and a *separate* dedicated thread runs the IK
dispatch loop (blocking on the solver pipe). Keeping IK dispatch off the event
loop — and off the caller's control loop — means its waits release the GIL
instead of contending with the robot's CAN I/O, mirroring native VRTeleop. Both
keep running while get_action() / send_feedback() block on the calling thread.

Episode control is exposed via get_teleop_events(), mapped from VRState
transitions:
  - DATA_COLLECTION → RECORDING:         start recording (no event)
  - RECORDING → DATA_COLLECTION + reset: RERECORD_EPISODE (discard)
  - RECORDING → DATA_COLLECTION:         TERMINATE_EPISODE + SUCCESS/FAILURE

After a TERMINATE_EPISODE the caller should push SAVING to the headset via
send_feedback_state(VRState.SAVING) to block controls while writing the
episode, then send_feedback_state(VRState.DATA_COLLECTION) when done.

Typical usage::

    from almond_axol.lerobot.robot import AxolRobot, AxolRobotConfig
    from almond_axol.lerobot.teleop import AxolVRTeleop, AxolVRTeleopConfig

    robot_config = AxolRobotConfig()
    with AxolRobot(robot_config) as robot, AxolVRTeleop(AxolVRTeleopConfig()) as teleop:
        while True:
            obs = robot.get_observation()
            teleop.send_feedback(obs)
            action = teleop.get_action()
            robot.send_action(action)
"""

from __future__ import annotations

import asyncio
import json
import logging
import multiprocessing
import multiprocessing.connection
import multiprocessing.context
import threading
import time
from dataclasses import replace
from typing import Any

import numpy as np
from lerobot.lerobot_types import RobotAction
from lerobot.teleoperators.teleoperator import Teleoperator
from lerobot.teleoperators.utils import TeleopEvents
from lerobot.utils.decorators import check_if_already_connected, check_if_not_connected

from ... import progress
from ...constants import AxolModel, Joint
from ...robot.base import HardwareCleanupError, mark_hardware_cleanup_uncertain
from ...robot.head import Head, enable_or_warn, head_for_session
from ...robot.jelly import Jelly, detect_jelly
from ...settings import resolve_gripper, resolve_jelly_design, resolve_robot_model
from ...teleop.core import (
    TCPPoseSnapshot,
    VRTeleopCore,
    measured_arms,
    wait_for_ik_ready,
)
from ...teleop.live import LiveSettings
from ...teleop.shutdown import park_arms
from ...teleop.worker import run_ik_worker
from ...vr.models import VREpisodeOutcome, VRFrame, VRState
from ...vr.server import VRServer
from .config_vr import AxolVRTeleopConfig

_logger = logging.getLogger(__name__)

_JOINTS = list(Joint)
_ASYNC_DISCONNECT_TIMEOUT_S = 15.0
_LOOP_DRAIN_TIMEOUT_S = 2.0


class AxolVRTeleop(Teleoperator):
    """LeRobot Teleoperator wrapping the Axol VR teleoperation stack.

    Connects a VR headset (via VRServer) and an IK subprocess to produce
    joint position actions compatible with AxolRobot. Episode control signals
    are derived from VRState transitions and exposed via get_teleop_events().

    Args:
        config: Teleop session and IK solver parameters.
    """

    config_class = AxolVRTeleopConfig
    name = "axol_vr"

    # The motorized head, or None without one.
    _head: Head | None = None

    def __init__(self, config: AxolVRTeleopConfig) -> None:
        super().__init__(config)
        self.config = config

        # The gripperless SKU drops the gripper key from each arm's action
        # (matching AxolRobot's action features); the internal (16,) command
        # layout is unchanged — the gripper slots just aren't emitted.
        self._has_gripper = config.has_gripper
        joints = _JOINTS if config.has_gripper else _JOINTS[:-1]
        self._left_pos_keys = [f"left_{j.value}.pos" for j in joints]
        self._right_pos_keys = [f"right_{j.value}.pos" for j in joints]

        # Async bridge
        self._loop: asyncio.AbstractEventLoop | None = None
        self._loop_thread: threading.Thread | None = None
        self._startup_done_event: threading.Event | None = None
        self._cleanup_pending = False

        # VR + IK
        self._vr_server: VRServer | None = None
        # Whether camera video will be registered after connect (stashed here
        # since the VR server doesn't exist yet; applied in _connect_async).
        self._video_expected = False
        self._parent_conn: multiprocessing.connection.Connection | None = None
        self._ik_process: multiprocessing.context.SpawnProcess | None = None
        # IK dispatch runs in a dedicated daemon thread (not an asyncio task on
        # the VR event loop) so its blocking pipe reads release the GIL while the
        # solver works — keeping the caller's CAN control loop free of
        # cross-thread GIL contention, exactly like native VRTeleop.
        self._ik_thread: threading.Thread | None = None
        self._ik_stop = threading.Event()

        # Jelly (x-drive base + telescoping lift), operator-only
        # mobility on robots that have one: the thumbsticks reposition the
        # base/lift during a session, exactly as in native teleop. Whether the
        # robot has Jelly is inferred from the CAN interfaces attached (see
        # detect_jelly), gated by the jelly.wheels / jelly.lift switches. Jelly
        # state is NOT part of the action/observation space — it is never
        # recorded into the dataset and policies never control it.
        jelly_cfg = detect_jelly(config.jelly)
        self._jelly: Jelly | None = Jelly(jelly_cfg) if jelly_cfg is not None else None

        # The motorized head, when one is attached (see detect_head). A Mantis
        # rig has none, and its operator's own head is not the robot's.
        self._head: Head | None = (
            None
            if config.vr_teleop_config.absolute_mode
            else head_for_session(config.head)
        )

        # Enabling Jelly means this is the mobile Axol: the IK solver and the
        # headset overlay use its URDF unless the kinematics config names one.
        # Written back so the session's config records the version it ran.
        config.kinematics_config = replace(
            config.kinematics_config,
            robot_model=resolve_robot_model(
                config.kinematics_config.robot_model,
                jelly_enabled=jelly_cfg is not None,
                mount=config.kinematics_config.mount,
            ).value,
        )
        # The mobile Axol has a URDF per gripper and Jelly design: solve with
        # the fitted ones.
        if config.kinematics_config.robot_model == AxolModel.MOBILE.value:
            config.kinematics_config = replace(
                config.kinematics_config,
                gripper=resolve_gripper(
                    config.kinematics_config.gripper or config.vr_teleop_config.gripper
                ),
                jelly_design=resolve_jelly_design(
                    config.kinematics_config.jelly_design or config.jelly.design
                ),
            )

        # Engage toggle, EMA/trapezoidal smoothing, and reset handling all live
        # in the shared core so this flow and native `axol teleop` (VRTeleop)
        # cannot drift apart.
        self._core = VRTeleopCore(
            config.vr_teleop_config,
            _logger,
            self._broadcast_tracking,
            broadcast_mode=lambda key, value: self._live.on_changed(key, value),
            broadcast_json=self._broadcast_json,
            robot_model=config.kinematics_config.robot_model,
            jelly_design=config.kinematics_config.jelly_design,
            record_raw_tcp=config.record_raw_tcp,
            broadcast_alert=self._broadcast_alert,
        )
        # Live session settings (box mode, re-engage, reach, speed…) from the
        # headset HUD / control panel. This teleoperator never holds the robot
        # (LeRobot owns it), so the robot-side knobs (grip force) stay hidden
        # here unless the owner hands it over via ``live_settings.set_robot``.
        self._live = LiveSettings(self._core, None, self._publish_settings, self._head)
        # The robot whose measured joints feed box mode's squeeze lean (see
        # VRTeleopCore.run_ik_loop / measured_arms); collect-data sets it
        # once it owns the hardware. None (the default) adds no lean.
        self.measured_robot: object | None = None

        # Last smoothed command; protected by _q_lock so concurrent get_action
        # calls serialize (only the control loop calls it, so uncontended).
        self._q_out = np.zeros(16, dtype=np.float32)
        self._q_lock = threading.Lock()

        # Episode state. The three latches are set on the VR event-loop
        # thread (_on_vr_frame) and read-then-cleared on the control loop
        # (get_teleop_events); ``_event_lock`` makes that swap atomic so a
        # press landing between the read and the clear is never lost.
        self._prev_state: VRState = VRState.TELEOP
        self._event_lock = threading.Lock()
        self._rerecord_latch: bool = False
        self._terminate_latch: bool = False
        self._failure_latch: bool = False
        # Host perf_counter instant the terminated episode's data should end
        # at (see VRFrame.episode_end_t_host); None keeps every row.
        self._episode_end_t_host: float | None = None
        self._start_recording_latch: bool = False

        # Rolling ~2s windows of IK-solve and VR-frame timestamps, for the
        # loop/vr/ik Hz readout (parity with the native VRTeleop). Both lists
        # are written on the event-loop thread and read from the caller's
        # control thread, so all access is guarded by ``_rate_lock``.
        self._ik_loop_times: list[float] = []
        self._vr_frame_times: list[float] = []
        self._rate_lock = threading.Lock()

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @staticmethod
    def _window_hz(times: list[float]) -> float:
        if len(times) < 2:
            return 0.0
        span = times[-1] - times[0]
        return (len(times) - 1) / span if span > 0 else 0.0

    def ik_hz(self) -> float:
        """Recent IK-solve rate (Hz) over a ~2s window, or 0.0 before warmup.

        Thread-safe; call from the control loop to monitor solver throughput.
        """
        with self._rate_lock:
            return self._window_hz(self._ik_loop_times)

    def vr_hz(self) -> float:
        """Recent VR-frame arrival rate (Hz) over a ~2s window, or 0.0.

        Thread-safe; reflects how fast the headset is streaming poses.
        """
        with self._rate_lock:
            return self._window_hz(self._vr_frame_times)

    @property
    def is_connected(self) -> bool:
        return self._vr_server is not None or self._cleanup_pending

    @property
    def is_calibrated(self) -> bool:
        return True

    @property
    def jelly(self) -> Jelly | None:
        """Jelly when configured (operator-only mobility), else None.

        Exposed so the collect-data entry point can wire the video relay's
        ZED IMU samples into Jelly's heading hold. Deliberately absent
        from ``action_features``: Jelly is never part of the dataset.
        """
        return self._jelly

    @property
    def head(self) -> Head | None:
        """The motorized head when one is attached, else None.

        It never appears in ``action_features``. Data collection records it in
        its own columns (:mod:`almond_axol.recording.head_state`).
        """
        return self._head

    @property
    def live_settings(self) -> LiveSettings:
        """The session's live settings (see :mod:`almond_axol.teleop.live`).

        The collect-data entry point calls ``live_settings.set_robot(robot)``
        once it owns the hardware, which exposes the grip-force control.
        """
        return self._live

    @property
    def action_features(self) -> dict:
        return {key: float for key in self._left_pos_keys + self._right_pos_keys}

    @property
    def feedback_features(self) -> dict:
        return {key: float for key in self._left_pos_keys + self._right_pos_keys}

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    @check_if_already_connected
    def connect(
        self,
        calibrate: bool = True,
        q_start_left: np.ndarray | None = None,
        q_start_right: np.ndarray | None = None,
    ) -> None:
        """Start the VR server and IK subprocess.

        Args:
            q_start_left:  Shape (7,) current left arm positions (rad) in ARM_JOINTS
                           order. Used as the startup trajectory start so the arm ramps
                           from its actual position rather than zeros. Optional.
            q_start_right: Same for the right arm.
        """
        loop = asyncio.new_event_loop()
        self._loop = loop
        self._loop_thread = None
        connect_future: Any | None = None
        connect_done = threading.Event()

        async def connect_tracked() -> None:
            try:
                await self._connect_async(q_start_left, q_start_right)
            finally:
                # concurrent.futures.Future.cancel() can report cancellation
                # before the event-loop task has actually unwound.  Teardown
                # uses this coroutine-owned signal as the exit proof instead.
                connect_done.set()

        try:
            self._loop_thread = threading.Thread(
                target=loop.run_forever,
                name="vr-axol-event-loop",
                daemon=True,
            )
            self._loop_thread.start()
            self._startup_done_event = connect_done
            connect_coroutine = connect_tracked()
            try:
                connect_future = asyncio.run_coroutine_threadsafe(
                    connect_coroutine, loop
                )
            except BaseException:
                self._startup_done_event = None
                connect_coroutine.close()
                raise
            connect_future.result(timeout=120)
            self._startup_done_event = None
        except BaseException as setup_error:
            cleanup_failures: list[tuple[str, BaseException]] = []
            # A timeout or caller cancellation does not cancel the coroutine
            # submitted to the dedicated loop.  Request cancellation before
            # scheduling teardown so it cannot resume startup underneath the
            # cleanup coroutine.
            if connect_future is not None:
                try:
                    if not connect_future.done():
                        connect_future.cancel()
                except BaseException as cancel_error:
                    cleanup_failures.append(
                        ("startup-coroutine cancellation", cancel_error)
                    )
                # Give ordinary cancellation a brief graceful window. If it is
                # blocked in the IK-ready pipe read, disconnect() closes the
                # pipe/process and performs the authoritative final wait before
                # stopping the event loop.
                connect_done.wait(timeout=5.0)
            try:
                self.disconnect()
            except BaseException as cleanup_error:
                _logger.exception("AxolVRTeleop startup cleanup failed")
                cleanup_failures.append(("resource teardown", cleanup_error))
            if connect_future is not None and not connect_done.is_set():
                cleanup_failures.append(
                    (
                        "startup coroutine",
                        HardwareCleanupError(
                            "teleop startup coroutine did not stop; background "
                            "ownership is uncertain"
                        ),
                    )
                )
            if cleanup_failures:
                _first_label, first_failure = cleanup_failures[0]
                for label, failure in cleanup_failures:
                    setup_error.add_note(
                        f"additional teleop {label} cleanup failure: "
                        f"{type(failure).__name__}: {failure}"
                    )
                mark_hardware_cleanup_uncertain(setup_error, first_failure)
            raise
        _logger.info("AxolVRTeleop connected.")

    async def _connect_async(
        self,
        q_start_left: np.ndarray | None = None,
        q_start_right: np.ndarray | None = None,
    ) -> None:
        self._vr_server = VRServer(self.config.vr_server_config)
        self._vr_server.set_on_frame(self._on_vr_frame)
        # Lock the headset HUD to data collection: the operator can record
        # episodes but can't switch back to plain teleop.
        self._vr_server.set_mode("data_collection")
        self._vr_server.set_pose_mode(
            "absolute" if self.config.vr_teleop_config.absolute_mode else "relative"
        )
        self._vr_server.set_on_setting(self._live.apply)
        self._live.announce()
        # Park early headset video requests until set_video_manager /
        # set_video_sources lands (they run after the caller's camera setup).
        self._vr_server.set_video_expected(self._video_expected)
        progress.step("headset")
        await self._vr_server.enable()

        if self._jelly is not None:
            # Runs on this dedicated event loop, so Jelly's command task
            # lives here too — off the caller's synchronous control loop.
            progress.step("jelly")
            await self._jelly.enable()
        if self._head is not None:
            progress.step("head")
            head = await enable_or_warn(self._head)
            if head is None:
                self._head = None
                self._live.set_head(None)

        ctx = multiprocessing.get_context("spawn")
        parent_conn, child_conn = ctx.Pipe()
        self._parent_conn = parent_conn

        try:
            process = ctx.Process(
                target=run_ik_worker,
                args=(
                    child_conn,
                    self.config.vr_teleop_config,
                    self.config.kinematics_config,
                    q_start_left,
                    q_start_right,
                    self.config.record_raw_tcp,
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
        # Retain the exact object before start: if start succeeds but the
        # following local pipe close raises, connect()'s internal unwind must
        # still be able to terminate and reap the new child.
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

        # Receive ready message: ("ready", q_init, left_indices, right_indices, startup_traj)
        progress.step("ik")
        loop = asyncio.get_running_loop()
        msg = await loop.run_in_executor(None, wait_for_ik_ready, parent_conn, process)
        _, q_init, left_indices, right_indices, startup_traj = msg
        self._core.set_solution(q_init, left_indices, right_indices)
        self._core.set_initial_grips(
            q_start_left[7]
            if q_start_left is not None and len(q_start_left) > 7
            else None,
            q_start_right[7]
            if q_start_right is not None and len(q_start_right) > 7
            else None,
        )
        # Seed filters from current arm positions so the first step has no
        # transient (the core also seeds gripper from the grips set above).
        self._core.seed_filters(q_start_left, q_start_right)
        # Built here, not on the first grasp mid-take (see prepare_haptics).
        self._core.prepare_haptics()

        # Prime _q_out from the seeded filters so get_action() returns correct
        # starting positions immediately rather than the all-zeros default.
        with self._q_lock:
            out = self._core.compute_output()
            if out is not None:
                self._q_out = out

        self._core.set_startup_trajectory(startup_traj)

        self._ik_stop.clear()
        self._ik_thread = threading.Thread(
            target=self._ik_loop, daemon=True, name="vr-axol-ik-loop"
        )
        try:
            self._ik_thread.start()
        except BaseException as start_error:
            # Thread.start() either completes and owns a native thread or
            # fails before one exists.  Clear only after an explicit probe;
            # otherwise connect()'s cleanup retains and handles it.
            try:
                thread_alive = self._ik_thread.is_alive()
            except BaseException as probe_error:
                start_error.add_note(
                    "additional IK thread liveness-check failure: "
                    f"{type(probe_error).__name__}: {probe_error}"
                )
                thread_alive = True
            if not thread_alive:
                self._ik_thread = None
            raise

    def disconnect(self) -> None:
        """Stop owned resources and the dedicated event-loop thread.

        Loop teardown runs even when asynchronous resource cleanup fails, so
        a failed :meth:`connect` cannot leak the SDK's background thread.  The
        cleanup-pending latch remains set whenever any ownership proof fails.
        """
        loop = self._loop
        if loop is None:
            if self._cleanup_pending:
                raise RuntimeError(
                    "AxolVRTeleop cleanup is incomplete; background ownership "
                    "is uncertain and the process must not reconnect"
                )
            return
        failures: list[tuple[str, BaseException]] = []
        loop_thread = self._loop_thread

        try:
            loop_thread_alive = bool(loop_thread is not None and loop_thread.is_alive())
        except BaseException as error:
            failures.append(("event-loop thread liveness check", error))
            loop_thread_alive = True

        cleanup_future: Any | None = None
        if loop_thread_alive:
            cleanup_coroutine = self._disconnect_async()
            try:
                cleanup_future = asyncio.run_coroutine_threadsafe(
                    cleanup_coroutine, loop
                )
                cleanup_future.result(timeout=_ASYNC_DISCONNECT_TIMEOUT_S)
            except BaseException as error:
                failures.append(("asynchronous cleanup", error))
                if cleanup_future is None:
                    cleanup_coroutine.close()
                else:
                    try:
                        if not cleanup_future.done():
                            cleanup_future.cancel()
                    except BaseException as cancel_error:
                        failures.append(
                            ("asynchronous cleanup cancellation", cancel_error)
                        )
        elif any(
            resource is not None
            for resource in (
                self._vr_server,
                self._parent_conn,
                self._ik_process,
                self._ik_thread,
            )
        ):
            failures.append(
                (
                    "asynchronous cleanup",
                    RuntimeError(
                        "event loop stopped before partial resources were released"
                    ),
                )
            )

        # A failed connect may have been cancelled while awaiting a blocking
        # executor pipe read. Resource teardown above closes the pipe/process;
        # now give the exact startup coroutine a final chance to run its
        # finalizer before the loop is stopped. Future.cancel() alone is not an
        # exit proof, and the event is retained when this check fails.
        startup_done = getattr(self, "_startup_done_event", None)
        if startup_done is not None:
            if startup_done.wait(timeout=2.0):
                self._startup_done_event = None
            else:
                failures.append(
                    (
                        "startup coroutine",
                        HardwareCleanupError(
                            "teleop startup coroutine did not stop after resource "
                            "teardown"
                        ),
                    )
                )

        # Future.cancel() requests cancellation but does not join the asyncio
        # task. Keep the loop running while that coroutine and the server's
        # connection/lifespan tasks execute their asynchronous finalizers.
        if loop_thread_alive:
            drain_coroutine = self._drain_loop_tasks()
            drain_future: Any | None = None
            try:
                drain_future = asyncio.run_coroutine_threadsafe(drain_coroutine, loop)
                drain_future.result(timeout=_LOOP_DRAIN_TIMEOUT_S + 1.0)
            except BaseException as error:
                failures.append(("event-loop task drain", error))
                if drain_future is None:
                    drain_coroutine.close()
                elif not drain_future.done():
                    drain_future.cancel()

        # The event loop is an independently-owned resource.  Always stop and
        # join it, even if Jelly/VR/IK cleanup above raised, so direct SDK
        # connect failures cannot strand a background thread or its port.
        if loop_thread_alive:
            try:
                loop.call_soon_threadsafe(loop.stop)
            except BaseException as error:
                failures.append(("event-loop stop", error))

        thread_started = bool(
            loop_thread is not None
            and (getattr(loop_thread, "ident", None) is not None or loop_thread_alive)
        )
        if thread_started:
            try:
                loop_thread.join(timeout=5)
            except BaseException as error:
                failures.append(("event-loop thread join", error))
        if loop_thread is not None:
            try:
                loop_thread_alive = loop_thread.is_alive()
            except BaseException as error:
                failures.append(("final event-loop thread liveness check", error))
                loop_thread_alive = True
        else:
            loop_thread_alive = False

        if loop_thread_alive:
            failures.append(
                (
                    "event-loop thread",
                    RuntimeError("VR event-loop thread did not stop"),
                )
            )
        else:
            try:
                loop.close()
            except BaseException as error:
                failures.append(("event-loop close", error))
            else:
                self._loop = None
                self._loop_thread = None

        if failures:
            self._cleanup_pending = True
            label, first_failure = failures[0]
            for extra_label, extra in failures[1:]:
                first_failure.add_note(
                    f"additional teleop {extra_label} cleanup failure: "
                    f"{type(extra).__name__}: {extra}"
                )
            if isinstance(first_failure, HardwareCleanupError):
                raise first_failure
            raise RuntimeError(
                f"teleop {label} failed; background ownership is uncertain"
            ) from first_failure

        self._cleanup_pending = False
        _logger.info("AxolVRTeleop disconnected.")

    async def _drain_loop_tasks(self) -> None:
        """Join pending work on this teleoperator's dedicated loop before close."""
        loop = asyncio.get_running_loop()
        current = asyncio.current_task()
        deadline = loop.time() + _LOOP_DRAIN_TIMEOUT_S
        failures: list[BaseException] = []

        async def cancel_pending() -> None:
            while tasks := asyncio.all_tasks(loop) - {current}:
                if loop.time() >= deadline:
                    raise RuntimeError(
                        "VR event-loop tasks kept spawning during shutdown"
                    )
                for task in tasks:
                    # A second cancel would interrupt an async finally block
                    # already unwinding the timed-out disconnect coroutine.
                    if not task.cancelling():
                        task.cancel()
                done, pending = await asyncio.wait(
                    tasks, timeout=max(0.0, deadline - loop.time())
                )
                for task in done:
                    if not task.cancelled() and (error := task.exception()) is not None:
                        failures.append(error)
                if pending:
                    names = ", ".join(sorted(task.get_name() for task in pending))
                    raise RuntimeError(f"VR event-loop tasks did not stop: {names}")

        # Both task and generator finalizers can schedule more owned work.
        await cancel_pending()
        await loop.shutdown_asyncgens()
        await cancel_pending()
        if failures:
            raise RuntimeError(
                "VR event-loop task failed during shutdown"
            ) from failures[0]

    async def _disconnect_async(self) -> None:
        self._cleanup_pending = True
        cleanup_failures: list[tuple[str, BaseException]] = []
        hardware_failures: list[tuple[str, BaseException]] = []

        # Stop new dispatches and turn Jelly off before waiting on a worker
        # which may be wedged in a third-party solve or pipe call.
        if self._ik_thread is not None:
            self._ik_stop.set()
        if self._jelly is not None:
            try:
                await self._jelly.disable()
            except BaseException as exc:
                _logger.exception("Jelly disable failed")
                hardware_failures.append(("jelly", exc))
        if self._head is not None:
            try:
                await self._head.disable()
            except BaseException as exc:
                _logger.exception("head disable failed")
                hardware_failures.append(("head", exc))

        thread = self._ik_thread
        thread_alive = False
        if thread is not None:
            try:
                await asyncio.get_running_loop().run_in_executor(None, thread.join, 3.0)
            except BaseException as exc:
                cleanup_failures.append(("IK thread join", exc))
            try:
                thread_alive = thread.is_alive()
            except BaseException as exc:
                cleanup_failures.append(("IK thread liveness check", exc))
                thread_alive = True
            if not thread_alive:
                self._ik_thread = None

        if self._parent_conn is not None:
            if self._ik_thread is None:
                try:
                    while self._parent_conn.poll(0):
                        self._parent_conn.recv()
                    self._parent_conn.send(None)
                except BaseException:
                    # Worker death/EOF is acceptable; the process liveness
                    # check below is authoritative.
                    pass
            try:
                self._parent_conn.close()
            except BaseException as exc:
                cleanup_failures.append(("IK pipe close", exc))
            else:
                self._parent_conn = None

        process = self._ik_process
        if process is not None:

            def process_join(label: str, timeout: float) -> None:
                try:
                    process.join(timeout=timeout)
                except BaseException as exc:
                    cleanup_failures.append((label, exc))

            def process_is_alive(label: str) -> bool:
                try:
                    return bool(process.is_alive())
                except BaseException as exc:
                    cleanup_failures.append((label, exc))
                    return True

            try:
                process_started = process.pid is not None
            except BaseException as exc:
                cleanup_failures.append(("IK process pid check", exc))
                process_started = True

            if not process_started:
                # multiprocessing guarantees pid remains None until a child
                # was actually spawned.  Still probe rather than assuming, so
                # an unexpected Process implementation fails closed.
                process_alive = process_is_alive("unstarted IK process liveness check")
            else:
                process_join("IK process graceful join", 3.0)
                process_alive = process_is_alive("IK process post-join liveness check")
                if process_alive:
                    try:
                        process.terminate()
                    except BaseException as exc:
                        cleanup_failures.append(("IK process terminate", exc))
                    process_join("IK process post-terminate join", 2.0)
                    process_alive = process_is_alive(
                        "IK process post-terminate liveness check"
                    )
                if process_alive:
                    try:
                        process.kill()
                    except BaseException as exc:
                        cleanup_failures.append(("IK process kill", exc))
                    process_join("IK process post-kill join", 2.0)
                    process_alive = process_is_alive(
                        "IK process post-kill liveness check"
                    )

            if process_alive and not process_started:
                # A nonstandard Process reported live despite having no pid;
                # try the same strongest shutdown sequence before declaring
                # ownership uncertain.
                try:
                    process.terminate()
                except BaseException as exc:
                    cleanup_failures.append(("IK process terminate", exc))
                process_join("IK process post-terminate join", 2.0)
                process_alive = process_is_alive(
                    "IK process post-terminate liveness check"
                )
                if process_alive:
                    try:
                        process.kill()
                    except BaseException as exc:
                        cleanup_failures.append(("IK process kill", exc))
                    process_join("IK process post-kill join", 2.0)
                    process_alive = process_is_alive(
                        "IK process post-kill liveness check"
                    )

            if process_alive:
                cleanup_failures.append(
                    ("IK process", RuntimeError("IK worker process did not stop"))
                )
            else:
                self._ik_process = None

        # A dispatch blocked in the pipe can become runnable only after the
        # child is killed or the parent endpoint is closed.  The initial join
        # therefore is not the ownership proof: join and probe the exact
        # retained thread once more after those unblock actions, and clear its
        # reference only when that final probe proves exit.
        if thread is not None and thread_alive:
            try:
                await asyncio.get_running_loop().run_in_executor(None, thread.join, 2.0)
            except BaseException as exc:
                cleanup_failures.append(("IK thread final join", exc))
            try:
                thread_alive = thread.is_alive()
            except BaseException as exc:
                cleanup_failures.append(("IK thread final liveness check", exc))
                thread_alive = True
            if thread_alive:
                cleanup_failures.append(
                    ("IK thread", RuntimeError("IK dispatch thread did not stop"))
                )
            else:
                self._ik_thread = None

        # The live dispatch thread calls into the VR server for render frames.
        # Retain that dependency when thread exit is unproved; disconnect()
        # still unwinds the independently-owned event-loop thread and latches
        # the instance fail-closed for the remainder of the process.
        if self._vr_server is not None and self._ik_thread is None:
            try:
                await self._vr_server.disable()
            except BaseException as exc:
                cleanup_failures.append(("VR server disable", exc))
            else:
                self._vr_server = None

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
        self._cleanup_pending = False

    # ------------------------------------------------------------------
    # Calibration / configuration (no-ops)
    # ------------------------------------------------------------------

    def calibrate(self) -> None:
        pass

    def configure(self) -> None:
        pass

    # ------------------------------------------------------------------
    # Reset control
    # ------------------------------------------------------------------

    def request_reset(self) -> None:
        """Programmatically trigger a rest-pose return move.

        Safe to call from any thread. The IK loop will pick up the latch on
        its next iteration and send a reset request to the IK subprocess,
        which plans a collision-aware trajectory back to the rest pose.
        Poll :attr:`is_resetting` to know when the move completes.
        """
        self._core.request_reset()

    @property
    def is_resetting(self) -> bool:
        """True while a reset is pending, being planned, or playing back."""
        return self._core.is_resetting

    @property
    def is_tracking(self) -> bool:
        """True while either arm is actively following the operator."""
        return self._core.teleop_enabled

    @property
    def reset_pending(self) -> bool:
        """True while a reset press is latched but not yet dispatched.

        The "operator asked to go home" signal: a paused IK pipeline holds
        the latch (see :meth:`pause_ik`), so a gravity-comp hold loop waits
        on this rather than :attr:`is_resetting` (which also covers an
        in-flight planning round trip being cancelled underneath it).
        """
        return self._core.reset_pending

    @property
    def at_rest(self) -> bool:
        """True while the last completed move left the arms in the rest pose.

        See :attr:`VRTeleopCore.at_rest`; a teardown park reads it to decide
        whether a return-to-rest would move the arms at all.
        """
        return self._core.at_rest

    @property
    def ik_paused(self) -> bool:
        """True while the IK pipeline is frozen for an out-of-band move.

        See :attr:`VRTeleopCore.ik_paused`; the pause brackets every limp
        gravity-comp hold, so a teardown park reads it to leave hand-guided
        arms alone.
        """
        return self._core.ik_paused

    @property
    def tracking_lost(self) -> str | None:
        """Why tracking ended for the rest of the session (``limp``, ``ik``), or ``None``.

        See ``VRTeleopCore.stop_tracking_for_good``: the headset already
        shows an alert, and no grip can engage again.
        """
        return self._core.tracking_lost

    @property
    def ik_worker_alive(self) -> bool:
        """True while the IK subprocess and its dispatch thread are both up.

        The subprocess plans rest moves and the thread hands it the reset
        request, so without either nothing can plan a return-to-rest and a
        teardown park skips rather than waits.
        """
        return (
            self._ik_process is not None
            and self._ik_process.is_alive()
            and self._ik_thread is not None
            and self._ik_thread.is_alive()
        )

    def cancel_reset(self) -> None:
        """Abandon a pending, planning, or playing reset move.

        Used by the contact-guarded return-to-rest: on contact the move must
        stop where it is instead of finishing the plan. Call
        :meth:`pause_ik` first so no new dispatch can start. Safe from any
        thread.
        """
        self._core.cancel_reset()

    def pause_ik(self) -> None:
        """Idle the IK/engage pipeline while the arms are moved out-of-band.

        Used by ``collect-data``'s contact-fallback gravity-comp hold: while
        paused, VR frames are not dispatched to the solver (grips can't
        engage tracking) and a reset press is latched but *held*, so it can't
        plan from a solution the hand-guided arms no longer match. Call
        :meth:`resync_to_positions` with the measured positions, then
        :meth:`resume_ik`, to hand control back. Safe from any thread.
        """
        self._core.pause_ik()

    def resume_ik(self) -> None:
        """Resume the IK/engage pipeline after :meth:`pause_ik`.

        A reset latched during the pause dispatches on the next IK loop
        iteration, planning from the (re-synced) current solution.
        """
        self._core.resume_ik()

    def block_engage(self) -> None:
        """Ignore the grips until :meth:`unblock_engage`.

        Used by ``collect-data`` while an episode saves: the arms are home
        and nothing streams the tracking target, so an engage there would
        snap the arms to the controller once the next episode starts
        commanding. Afterwards both grips must be released, then squeezed,
        to engage. Safe from any thread.
        """
        self._core.block_engage()

    def unblock_engage(self) -> None:
        """Lift :meth:`block_engage`. Safe from any thread."""
        self._core.unblock_engage()

    def resync_to_positions(
        self, pos_left: np.ndarray | None, pos_right: np.ndarray | None
    ) -> None:
        """Re-adopt measured arm positions after an out-of-band move.

        Call while paused (:meth:`pause_ik`): re-seeds the IK solution, grip
        targets, and smoothing filters from the measured ``(>=8,)`` per-arm
        position vectors (as returned by ``AxolRobot.positions``), so a
        pending reset plans from the arms' true pose and the first command
        after resuming produces no transient.
        """
        with self._q_lock:
            self._core.resync_to_positions(pos_left, pos_right)
            out = self._core.compute_output()
            if out is not None:
                self._q_out = out

    async def guarded_return(self, **kwargs: Any) -> None:
        """Play the pending return-to-rest guarded; see the shared engine.

        Thin passthrough to :meth:`VRTeleopCore.guarded_return`, which owns
        the contact-watchdog / gravity-comp-fallback sequencing shared with
        native ``axol teleop``. The caller supplies
        the flow-specific hooks (robot commands, gravity cycle, residuals,
        announcements); await from a coroutine on the robot's event loop
        with a reset already pending or playing.
        """
        await self._core.guarded_return(**kwargs)

    async def park_arms(self, **kwargs: Any) -> str:
        """Play the shutdown park (rest, then zero) before torque-off.

        Thin passthrough to :func:`almond_axol.teleop.shutdown.park_arms`,
        the orchestrator shared with native ``axol teleop``. The caller
        supplies the same flow-specific hooks as :meth:`guarded_return`;
        await from a coroutine on the robot's event loop. Returns the park's
        outcome (``"done"`` or why it stopped early).
        """
        return await park_arms(self._core, **kwargs)

    @property
    def is_parking(self) -> bool:
        """True from the shutdown park's start until a fresh worker handshake."""
        return self._core.is_parking

    async def contact_hold(self, **kwargs: Any) -> None:
        """Limp gravity-comp hold after a tracking-time contact trip.

        Thin passthrough to :meth:`VRTeleopCore.contact_hold`: tracking is
        disengaged, the arms drop into the gravity-comp hold, and a reset
        press re-syncs the pipeline and leaves the reset latched for the
        caller's normal guarded return. The caller supplies the same
        flow-specific hooks as :meth:`guarded_return` (minus the tracking
        ones); await from a coroutine on the robot's event loop.
        """
        await self._core.contact_hold(**kwargs)

    def spring_caps(self) -> dict[Joint, float] | None:
        """Per-joint spring-torque caps the arms should run under right now.

        Thin passthrough to :meth:`VRTeleopCore.spring_caps`: box mode's
        squeeze cap on the shoulders while clamping a box, ``None`` when
        nothing is capped. ``collect-data`` hands the result to
        ``Axol.set_spring_caps`` on change, the same as native teleop.
        """
        return self._core.spring_caps()

    # ------------------------------------------------------------------
    # Teleoperator interface
    # ------------------------------------------------------------------

    @check_if_not_connected
    def send_feedback(self, feedback: dict[str, Any]) -> None:
        """Accept robot observation. Currently a no-op — IK worker maintains its own state."""
        pass

    def set_video_expected(self, expected: bool) -> None:
        """Declare that camera video will be registered after :meth:`connect`.

        Call before :meth:`connect` when cameras are configured: the VR server
        starts accepting headsets during the IK worker's JAX compile, well
        before :meth:`set_video_manager` / :meth:`set_video_sources` runs, and
        an early video request would otherwise be answered "unavailable" —
        hiding the camera screens for the whole session. With this set, early
        requests wait (``webrtc-pending``) and receive their offer once video
        registration lands. See
        :meth:`almond_axol.vr.server.VRServer.set_video_expected`.
        """
        self._video_expected = expected
        if self._vr_server is not None:
            self._vr_server.set_video_expected(expected)

    def set_video_sources(self, sources: dict[str, Any] | None) -> None:
        """Stream wrist-camera frames to the headset via WebRTC.

        Each value is a connected ``ZedCamera`` / stereo eye (registered
        directly) or any raw-frame source exposing ``width`` / ``height`` /
        ``fps`` + ``wait_next``; see
        :meth:`almond_axol.vr.server.VRServer.set_video_sources`. Must be
        called after :meth:`connect` (so the VR server exists). Safe to call
        from any thread. Requires the GStreamer NVENC stack (``axol
        gst.install``); without it video is silently disabled.
        """
        if self._vr_server is not None:
            self._vr_server.set_video_sources(sources)

    def set_video_manager(self, manager: Any | None) -> None:
        """Stream to the headset via a pre-built WebRTC manager (e.g. a relay).

        ``manager`` implements the ``WebRTCManager`` signaling interface and is
        normally an out-of-process :class:`~almond_axol.video.video_proc.VideoRelayProcess`,
        so all camera grab/encode and RTP traffic stays off the control process
        — see :meth:`almond_axol.vr.server.VRServer.set_video_manager`. Must be
        called after :meth:`connect`. Pass ``None`` to disable video.
        """
        if self._vr_server is not None:
            self._vr_server.set_video_manager(manager)

    def _broadcast_tracking(self, enabled: bool) -> None:
        """Push the engage-toggle state to the headset (fire-and-forget).

        The VR app uses it to allow screen repositioning (trigger grabs) only
        while the robot isn't being controlled. Safe to call from any thread.
        """
        if self._vr_server is None or self._loop is None:
            return
        try:
            asyncio.run_coroutine_threadsafe(
                self._vr_server.broadcast_tracking(enabled), self._loop
            )
        except RuntimeError:
            pass  # event loop already shut down

    def _broadcast_alert(
        self, alert: dict[str, str] | None, timeout: float | None = None
    ) -> None:
        """Store and push the headset alert (see ``VRTeleopCore.raise_alert``).

        Fire-and-forget unless ``timeout`` is given: then block until it is
        delivered (or the timeout passes), for a teardown that shuts the
        event loop down next. Safe to call from any thread.
        """
        if self._vr_server is None:
            return
        self._vr_server.set_alert(alert)
        if self._loop is None:
            return
        try:
            future = asyncio.run_coroutine_threadsafe(
                self._vr_server.broadcast_alert(), self._loop
            )
        except RuntimeError:
            return  # event loop already shut down
        if timeout is not None:
            try:
                future.result(timeout=timeout)
            except Exception:
                pass

    def raise_alert(
        self, kind: str, title: str, detail: str, *, timeout: float | None = None
    ) -> None:
        """Show a fault alert in the headset (see ``VRTeleopCore.raise_alert``).

        With ``timeout``, also wait for it to reach the connected headsets,
        for a teardown that disconnects right after.
        """
        self._core.raise_alert(kind, title, detail)
        if timeout is not None:
            self._broadcast_alert(self._core.alert, timeout=timeout)

    def clear_alert(self, *kinds: str) -> None:
        """Take the headset alert down (only if its kind is in ``kinds``, if given)."""
        self._core.clear_alert(*kinds)

    def _broadcast_json(self, obj: dict[str, Any]) -> None:
        """Push an arbitrary JSON message to the headset (fire-and-forget).

        Used by the shared core for the URDF overlay state in absolute (Mantis)
        mode and the ~20 Hz joint/pair-status push. Skipped with no headset
        connected. Safe to call from any thread.
        """
        if (
            self._vr_server is None
            or self._loop is None
            or not self._vr_server.connected
        ):
            return
        try:
            asyncio.run_coroutine_threadsafe(
                self._vr_server.broadcast_text(json.dumps(obj)), self._loop
            )
        except RuntimeError:
            pass  # event loop already shut down

    def _publish_settings(self, snapshot: dict) -> None:
        """Push the live-settings snapshot to every client and store it for
        late joiners (see :class:`LiveSettings`)."""
        if self._vr_server is None:
            return
        self._vr_server.set_announce("settings", snapshot)
        if self._loop is None:
            return
        text = json.dumps({"type": "settings", "value": snapshot})
        try:
            asyncio.run_coroutine_threadsafe(
                self._vr_server.broadcast_text(text), self._loop
            )
        except RuntimeError:
            pass  # event loop already shut down

    def send_feedback_state(self, state: VRState) -> None:
        """Broadcast a state override to all connected VR clients.

        Used to push server-driven states (e.g. ``VRState.SAVING``,
        ``VRState.DATA_COLLECTION``) back to the headset so the UI can block
        controls appropriately. Safe to call from any thread.
        """
        if self._vr_server is None or self._loop is None:
            return
        text = json.dumps({"type": "state", "value": state.value})
        asyncio.run_coroutine_threadsafe(
            self._vr_server.broadcast_text(text), self._loop
        )

    def send_feedback_discard_saves(self, enabled: bool) -> None:
        """Tell the headsets whether a discard saves the take as a failure.

        On with collect-data's ``save_discards_as_failure`` (MCAP): the
        headset's discard popup then reads "Save as failure?". Announced on
        connect too, so a headset that joins mid-session gets it. Safe to
        call from any thread.
        """
        if self._vr_server is None:
            return
        self._vr_server.set_announce("discard_saves", True if enabled else None)
        if self._loop is None:
            return
        text = json.dumps({"type": "discard_saves", "value": bool(enabled)})
        asyncio.run_coroutine_threadsafe(
            self._vr_server.broadcast_text(text), self._loop
        )

    def send_feedback_episode(self, episode: int) -> None:
        """Broadcast the current episode number to all connected VR clients.

        ``episode`` is the 1-based index of the episode being collected, shown
        in the in-headset HUD during data collection. Also stored on the server
        so a headset that connects mid-session picks up the current value on
        connect. Safe to call from any thread.
        """
        if self._vr_server is None or self._loop is None:
            return
        # Seed the connect-time announce for late-joining clients, then push the
        # live update to everyone already connected.
        self._vr_server.set_episode(episode)
        text = json.dumps({"type": "episode", "value": episode})
        asyncio.run_coroutine_threadsafe(
            self._vr_server.broadcast_text(text), self._loop
        )

    def send_feedback_error(self, timeout: float = 2.0) -> None:
        """Broadcast the error state to all connected VR clients.

        Blocks until the broadcast completes (or ``timeout`` seconds elapse) so
        the state update is delivered before ``disconnect()`` shuts down the
        event loop. Safe to call from any thread.

        Args:
            timeout: Maximum seconds to wait for delivery (default: 2.0).
        """
        if self._vr_server is None or self._loop is None:
            return
        text = json.dumps({"type": "state", "value": "error"})
        future = asyncio.run_coroutine_threadsafe(
            self._vr_server.broadcast_text(text), self._loop
        )
        try:
            future.result(timeout=timeout)
        except Exception:
            pass

    @check_if_not_connected
    def get_action(self) -> RobotAction:
        """Return the latest IK target, smoothed at the control-loop rate.

        Mirrors native ``VRTeleop.step()``: the EMA + trapezoidal velocity
        smoothing (and any active reset/startup trajectory) is advanced *here*,
        on the caller's control loop, not in the IK loop. Running the smoothing
        at the fast, regular control rate instead of the slower, jittery
        IK-solve rate is what keeps motion smooth — applied at the IK rate the
        setpoint stair-cases, and the robot's velocity feedforward (which
        differentiates commanded positions) turns each step's jump into a torque
        spike (jerk). Call once per control step at a steady rate.
        """
        # A limp realtime core ends tracking for good: tell the headset.
        self._core.check_robot_limp(self.measured_robot)
        with self._q_lock:
            out = self._core.compute_output()
            if out is not None:
                self._q_out = out
            q = self._q_out
        if out is not None:
            self._core.maybe_broadcast_joints(
                out,
                self.measured_robot,
                lift=self._jelly.lift_raised if self._jelly is not None else None,
                head=self._head,
            )
            self._core.maybe_broadcast_haptics(self.measured_robot)
        # The core's output layout is fixed at (16,): left arm at [0:8], right
        # at [8:16], grips in slots 7/15. On the gripperless SKU the shorter
        # key lists simply skip the grip slots.
        action: RobotAction = {}
        offset = len(_JOINTS)
        for i, key in enumerate(self._left_pos_keys):
            action[key] = float(q[i])
        for i, key in enumerate(self._right_pos_keys):
            action[key] = float(q[offset + i])
        return action

    def pose_capture_ts(self) -> float | None:
        """Host-clock capture time of the latest recorded pose.

        ``time.perf_counter`` seconds, estimated by the VR server's pose
        interpolator (``VRFrame.t_host``). Mantis data collection stamps dataset
        rows with this so image exposure and pose share one capture timeline.
        Its raw TCP samples are independent of virtual IK completion. Other
        modes report the pose behind the latest solved action. ``None`` before
        a usable pose or when the client doesn't stamp capture times.
        """
        return self._core.last_pose_host_ts

    def latest_vr_frame(self) -> VRFrame | None:
        """The newest frame the headset (or tracker bridge) sent, or ``None``.

        Raw operator input as received: controller poses in the headset's
        tracking space, grips, buttons and sticks. MCAP recording stores it
        as the episode's teleop input.
        """
        server = self._vr_server
        return server.get_frame() if server is not None else None

    def tcp_poses(self) -> dict | None:
        """Latest base-frame TCP target per side (absolute/Mantis mode only).

        ``{"left": [x, y, z, qx, qy, qz, qw], "right": [...]}`` in the robot
        base frame. Mantis collection uses the calibrated raw tracker sample
        at receive cadence, independent of the virtual IK solution and its
        pose filters. Other absolute-mode callers receive the latest IK
        target. ``None`` before a usable engage or outside absolute mode.
        """
        snapshot = self._core.last_tcp_snapshot
        if snapshot is None:
            return None
        return {"left": list(snapshot.left), "right": list(snapshot.right)}

    def tcp_pose_snapshot(self) -> TCPPoseSnapshot | None:
        """Atomically read the latest immutable TCP pose and capture time.

        The returned reference contains tuple-backed poses, so neither the IK
        thread nor a caller can mutate a sample while data collection uses it.
        """
        return self._core.last_tcp_snapshot

    def recording_pose_snapshot(self) -> TCPPoseSnapshot | None:
        """The pose sample Mantis data collection records this tick.

        Mantis collection reads the newest receive-side calibrated tracker
        sample, with its original capture time and engage epoch. An invalidated
        anchor returns no sample; it never falls back to an older IK pose.
        Other callers retain the pull-based calibrated snapshot behavior.
        """
        if self.config.record_raw_tcp:
            # Receive-side publication is epoch-fenced and retains capture time;
            # never fall back to a potentially older IK sample after a fault.
            return self._core.last_tcp_snapshot
        server = self._vr_server
        frame = server.get_frame() if server is not None else None
        snapshot = self._core.calibrated_pose_snapshot(frame)
        return snapshot if snapshot is not None else self._core.last_tcp_snapshot

    def tcp_last_change_ts(self) -> float | None:
        """Monotonic time the tracked TCP pose last took a *new* value.

        ``time.perf_counter`` seconds of the last published sample whose TCP
        differed from the previous one (see :attr:`VRTeleopCore.last_tcp_change_ts`).
        This is diagnostic only: a live operator may deliberately hold a
        perfectly still pose, so data-quality checks use the capture heartbeat
        from :meth:`pose_capture_ts` rather than treating unchanged TCP values
        as stale. ``None`` before the first absolute-mode solve.
        """
        return self._core.last_tcp_change_ts

    def tracking_sides(self) -> dict[str, bool]:
        """Whether each controller/tracker contributed a currently live pose."""
        return dict(self._core.last_tracking)

    def tracking_quality(self) -> dict[str, Any] | None:
        """Live source quality, including faults hidden by filtered/held poses."""
        return self._core.tracking_quality()

    def trigger_sides(self) -> dict[str, bool]:
        """Whether each managed Mantis trigger has a fresh CAN heartbeat.

        Quest and legacy senders default both sides to live because their grip
        input is part of the controller frame rather than a separate CAN node.
        """
        return dict(self._core.last_trigger_live)

    def is_engaged(self) -> bool:
        """Whether teleop tracking is currently engaged (both grips squeezed).

        Mirrors the shared core's engage toggle. While disengaged the IK
        target — and therefore the recorded TCP — holds still even though the
        operator's hands move, and the *next* engage re-fits the world→base
        transform; Mantis data collection uses this to count disengaged frames
        and to flag mid-episode re-engages that invalidate an episode.
        """
        return self._core.teleop_enabled

    def get_teleop_events(self) -> dict[TeleopEvents | str, Any]:
        """Return episode control events derived from VRState transitions.

        Consumes and clears any latched events. Call once per control step.
        The read-and-clear happens under ``_event_lock`` (shared with the VR
        frame callback's latch writes), so a state transition arriving
        between the read and the clear cannot be silently dropped.
        """
        with self._event_lock:
            rerecord = self._rerecord_latch
            terminate = self._terminate_latch
            failure = self._failure_latch
            episode_end_t_host = self._episode_end_t_host
            start_recording = self._start_recording_latch
            self._rerecord_latch = False
            self._terminate_latch = False
            self._failure_latch = False
            self._episode_end_t_host = None
            self._start_recording_latch = False
        return {
            TeleopEvents.IS_INTERVENTION: False,
            TeleopEvents.TERMINATE_EPISODE: terminate,
            TeleopEvents.SUCCESS: terminate and not failure,
            TeleopEvents.FAILURE: failure,
            TeleopEvents.RERECORD_EPISODE: rerecord,
            "start_recording": start_recording,
            # Where the terminated episode's data should be cut (host
            # perf_counter seconds), or None to keep every captured row.
            "episode_end_t_host": episode_end_t_host if terminate else None,
        }

    # ------------------------------------------------------------------
    # VR frame callback (asyncio thread)
    # ------------------------------------------------------------------

    def _on_vr_frame(self, frame: VRFrame) -> None:
        """Latch reset rising edge and detect episode state transitions.

        Runs on the event-loop thread for every incoming WebSocket frame.
        """
        # Track the VR send rate (one frame per WebSocket message).
        now = time.perf_counter()
        with self._rate_lock:
            self._vr_frame_times.append(now)
            while self._vr_frame_times and now - self._vr_frame_times[0] > 2.0:
                self._vr_frame_times.pop(0)

        # Reset rising edge
        self._core.note_frame_reset(frame.reset)
        self._core.note_tracking_quality(frame)
        self._core.note_raw_tcp_frame(frame)

        # Box mode splits the stick clicks into grasp taps and lift holds
        # (see VRTeleopCore.box_stick_frame); taps work without Jelly too.
        sticks = self._core.box_stick_frame(frame)
        if self._jelly is not None:
            # Shared stick → Jelly mapping (see Jelly.apply_vr_frame). Resets
            # force a stop so the base doesn't creep during return-to-rest (or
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

        # Episode state transitions. Latch writes take _event_lock so they
        # can't land inside get_teleop_events' read-then-clear and vanish.
        prev = self._prev_state
        curr = frame.state
        if prev == VRState.DATA_COLLECTION and curr == VRState.RECORDING:
            with self._event_lock:
                self._start_recording_latch = True

        if prev == VRState.RECORDING and curr == VRState.DATA_COLLECTION:
            if frame.reset:
                # Discard episode — consume the reset so it doesn't trigger
                # rest-pose move.
                with self._event_lock:
                    self._rerecord_latch = True
                self._core.clear_reset_request()
            else:
                with self._event_lock:
                    self._terminate_latch = True
                    self._failure_latch = (
                        frame.episode_outcome == VREpisodeOutcome.FAILURE
                    )
                    self._episode_end_t_host = (
                        None if self._failure_latch else frame.episode_end_t_host
                    )
        self._prev_state = curr

    # ------------------------------------------------------------------
    # IK loop (daemon thread)
    # ------------------------------------------------------------------

    def _note_ik_sample(self, now: float) -> None:
        with self._rate_lock:
            self._ik_loop_times.append(now)
            while (
                len(self._ik_loop_times) > 1
                and self._ik_loop_times[-1] - self._ik_loop_times[0] > 2.0
            ):
                self._ik_loop_times.pop(0)

    def _ik_loop(self) -> None:
        """Dispatch VR frames to the IK subprocess via the shared core.

        Runs in a dedicated daemon thread (not an asyncio task on the VR event
        loop): its blocking pipe reads release the GIL while the solver works, so
        the caller's CAN control loop isn't starved by cross-thread GIL
        contention — this is what keeps ``send`` flat under load. All the engage
        / reset / dispatch logic lives in :meth:`VRTeleopCore.run_ik_loop`, so it
        stays identical to native ``axol teleop``. The EMA/trapezoidal smoothing
        is *not* applied here — it runs in ``get_action`` at the control-loop
        rate so the commanded setpoint stays smooth even when this loop solves
        slower or with jitter (see ``get_action``).
        """
        assert self._parent_conn is not None
        self._core.run_ik_loop(
            self._parent_conn,
            self._vr_server.get_render_frame,  # type: ignore[union-attr]
            self._ik_stop,
            lambda: self._ik_process is None or self._ik_process.is_alive(),
            self._note_ik_sample,
            # Read live: collect-data hands the robot over after connect().
            get_measured=lambda: measured_arms(self.measured_robot),
            get_lift=(
                (lambda: self._jelly.lift_raised) if self._jelly is not None else None
            ),
        )
