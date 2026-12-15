"""Persistent in-process robot connection for the web control panel.

Unlike the four operations (which open the robot themselves for the duration
of a task), this module keeps a *detached* link to the robot alive while the
panel is idle: it brings up the CAN interfaces, pings all 16 motors once a
second (reachability, status, temperature, voltage), and samples position /
velocity / torque at :data:`~.telemetry.SAMPLE_HZ` into the telemetry hub for
the diagnostics dashboard.

Bus access is split into command and observation. Exactly one process may
*command* the motors at a time — request/response reads from two processes
would cross-match replies — so while a task runs the link releases its
command buses (see :meth:`RobotLink.release`) and stops polling. Observation
is unrestricted: each arm also carries an always-open, never-transmitting
:class:`~almond_axol.motor.BusObserver` that decodes the running task's own
motor traffic, so live telemetry keeps streaming into the hub regardless of
what owns command of the robot.

The pollers also yield to control loops the link doesn't know about (e.g.
``axol teleop`` launched from a terminal while the link is connected): the
observer watches the command arbitration IDs, and any joint with fresh
command traffic is dropped from the ping/sample sweeps — its telemetry comes
from the passive tap instead — so the link adds zero bus load on a joint
someone is driving, keeping the full bus budget available to the control
rate.

The link runs on its own asyncio event loop in a dedicated thread so the CAN
reader loops and the ping timer never touch uvicorn's loop.
"""

from __future__ import annotations

import asyncio
import logging
import math
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable

from ..constants import (
    ARM_JOINTS,
    CAN_LEFT,
    CAN_MANTIS_LEFT,
    CAN_MANTIS_RIGHT,
    CAN_RIGHT,
)
from ..motor import BusObserver, CanBus, Joint, Motor, MotorError
from ..motor.config import Access, DamiaoParam
from ..motor.damiao import DamiaoMotor
from ..motor.myactuator import MyActuatorMotor, mit_ranges
from ..teleop_activity import active_teleop
from ..utils.can_channels import (
    require_distinct_axol_channels,
    require_mantis_channels,
)
from .commands import flag_enabled
from .telemetry import SAMPLE_HZ, TelemetryHub, motor_key

_logger = logging.getLogger(__name__)

# Ping cadence + per-motor read timeout. One full sweep reads 16 motors; the
# timeout is generous so a momentarily-busy bus doesn't flap the indicator.
_PING_INTERVAL_S = 1.0
_PING_TIMEOUT_S = 0.5

# Per-parameter budget for a config read/write over the idle link. A write also
# commits to ROM, so it gets longer than a read.
_CONFIG_READ_TIMEOUT_S = 0.5
_CONFIG_WRITE_TIMEOUT_S = 2.0

# Per-read timeout for the fast telemetry sweep. Tighter than the ping's: a
# skipped sample is invisible on a chart, a flapping health dot is not.
_SAMPLE_TIMEOUT_S = 0.2

# Per-read timeout while syncing the observers' fixed-point decode ranges
# from the motors at connect. Best-effort: an unanswered motor keeps the
# conservative defaults and is retried on the next connect/reacquire.
_RANGE_SYNC_TIMEOUT_S = 1.0

# How recently a joint must have received a motion command for the link's
# pollers to treat it as externally driven and go silent on it (data comes
# from the passive observer instead). Covers control loops the link doesn't
# know about — e.g. `axol teleop` launched from a terminal while the link is
# connected — where every polled request/response would steal bus bandwidth
# from the control rate. Commands only come from a commanding process (the
# observer can't transmit and the link's polls never use command IDs), so
# this can't self-suppress off the link's own traffic.
_EXTERNAL_CMD_FRESH_S = 1.0

# How often the link checks for a passive observer whose proxy died under it
# (its interface went away: a panel `can.setup` USB-resets the arm hub, a USB
# drop re-enumerates it) and tries to reopen it once the interface is back up.
_OBSERVER_REOPEN_INTERVAL_S = 1.0

# How often a connected link whose command bus died checks whether the motors
# answer again, and the per-motor timeout of that check. The bus dies when the
# robot is switched off: the first unanswered ping makes the proxy report a
# dead bus and exit (see ``CanBus.stalled``). Without a reopen, the panel shows
# every motor unreachable after power returns until the operator disconnects
# and reconnects.
_COMMAND_REOPEN_INTERVAL_S = 2.0
_COMMAND_PROBE_TIMEOUT_S = 0.3

# State machine surfaced to the UI.
#   disconnected -> connecting -> connected
#   connected    -> busy (a task owns the bus)  -> connected
#   any          -> error
STATE_DISCONNECTED = "disconnected"
STATE_CONNECTING = "connecting"
STATE_CONNECTED = "connected"
STATE_BUSY = "busy"
STATE_ERROR = "error"


# Motor status names that are healthy at idle: OK, or DISABLED (motors sit
# disabled between tasks). Anything else — over-temp/voltage/current, stall,
# encoder faults, lost comm — is a fault an operation must not start over.
_HEALTHY_MOTOR_STATUSES = {"OK", "DISABLED", None}

# How old the newest telemetry frame may be for ``status()`` to report joint
# positions from it. Frames arrive at ``SAMPLE_HZ``.
_MOTION_FRESH_S = 2.0


def motor_faults(
    motors: list[dict[str, Any]], *, connected: bool
) -> list[dict[str, Any]]:
    """Faulted motors from a serialized health list: unreachable or errored.

    Only meaningful while the link is connected (the idle ping keeps the health
    fresh); an unconnected link reports no faults rather than stale ones.
    """
    if not connected:
        return []
    faults: list[dict[str, Any]] = []
    for m in motors:
        if m["reachable"] is None:
            # Unknown while a task owns the bus — nothing was read, so there is
            # nothing to fault on.
            continue
        if not m["reachable"]:
            problem = "unreachable"
        elif m["status"] not in _HEALTHY_MOTOR_STATUSES:
            problem = str(m["status"]).replace("_", " ").lower()
            if problem == "unknown":
                problem = "unknown fault"
        else:
            continue
        faults.append(
            {
                "arm": m["arm"],
                "joint": m["joint"],
                "problem": problem,
                "temperature": m.get("temperature"),
            }
        )
    return faults


def _joint_name_for_id(value: Any) -> str | None:
    """Joint name for a motor CAN id (0x01–0x08 in Joint order), else None."""
    try:
        motor_id = int(str(value), 0)
    except (TypeError, ValueError):
        return None
    joints = list(Joint)
    if 1 <= motor_id <= len(joints):
        return joints[motor_id - 1].name
    return None


def scoped_motor_faults(
    faults: list[dict[str, Any]],
    args: dict[str, Any],
    *,
    unselected_joints_only_skip_absent: bool = False,
) -> list[dict[str, Any]]:
    """Filter faults down to the motors a command launch will actually touch.

    Keys off the shared argument conventions of the motor-driving diagnostics:
    the ``arm`` selector (``--l``/``--r``), the ROM tests' ``no_left`` /
    ``no_right`` skips, a ``joints`` subset, and a single motor ``id``
    (ignored in guided zeroing, which walks ``joints`` instead). A bench setup
    with only some motors on the bus can then run a scoped test without the
    absent motors' "unreachable" faults blocking the launch — while faults on
    the motors the run *does* drive still block it.

    ``unselected_joints_only_skip_absent`` is for a command whose ``joints``
    picks what *moves* while every motor that answers on the bus is still
    brought up and held (the ROM soak): an unreachable unselected joint is
    one the run treats as absent and never enables, so its fault is dropped,
    but any other fault on an unselected joint (a reachable motor in an
    error state) still blocks because the run will energize that motor.
    """
    arm = str(args.get("arm") or "").strip().lower()
    if arm in ("left", "right"):
        faults = [f for f in faults if f["arm"] == arm]
    if flag_enabled(args.get("no_left")):
        faults = [f for f in faults if f["arm"] != "left"]
    if flag_enabled(args.get("no_right")):
        faults = [f for f in faults if f["arm"] != "right"]

    joint_names: set[str] | None = None
    joints = args.get("joints")
    if isinstance(joints, str) and joints.strip():
        joint_names = {p.strip().upper() for p in joints.split(",") if p.strip()}
    elif not flag_enabled(args.get("guided")):
        joint = _joint_name_for_id(args.get("id") or args.get("current_id"))
        if joint is not None:
            joint_names = {joint}
    if joint_names is not None:
        faults = [
            f
            for f in faults
            if f["joint"].upper() in joint_names
            or (unselected_joints_only_skip_absent and f["problem"] != "unreachable")
        ]
    elif flag_enabled(args.get("guided")):
        # Guided zeroing without an explicit subset walks the seven arm
        # joints; the gripper is never touched (it has no zero to set), so
        # a gripper fault must not block the launch.
        faults = [f for f in faults if f["joint"].upper() != Joint.GRIPPER.name]
    return faults


def _format_error(exc: BaseException) -> str:
    """Short, human-readable error for the UI status pill.

    ``RuntimeError``s raised by the bring-up path are already written for
    humans ("Robot not detected"), so show them as-is; anything else keeps
    the exception type as context. Multi-line errors (e.g. a driver build
    failure dumping compiler output) are reduced to their first line.
    """
    if isinstance(exc, RuntimeError) and str(exc):
        text = str(exc)
    else:
        text = f"{type(exc).__name__}: {exc}"
    return text.strip().splitlines()[0] if text.strip() else type(exc).__name__


class _ArmLink:
    """One arm's CAN buses: a command bus with its motors, plus a passive observer.

    The command bus (and the request/response polling it enables) opens and
    closes with bus ownership; the observer socket stays open from connect to
    disconnect so the hub keeps receiving state while a task commands the arm.
    """

    def __init__(self, channel: str, side: str) -> None:
        self.channel = channel
        self.side = side
        self._bus: CanBus | None = None
        self._motors: dict[Joint, Motor] = {}
        # Serializes reads to one motor between the ping and sample loops, so
        # two in-flight requests to the same CAN ID can't mismatch replies.
        self._locks: dict[Joint, asyncio.Lock] = {}
        # joint name -> {"reachable": bool, "status": str | None, ...}
        self.health: dict[str, dict[str, Any]] = {}
        self.observer: BusObserver | None = None

    @property
    def motors(self) -> dict[Joint, Motor]:
        return self._motors

    def lock(self, joint: Joint) -> asyncio.Lock:
        return self._locks[joint]

    async def open(self, joints: list[Joint]) -> None:
        """Open the bus and construct one motor per joint in ``joints``.

        The gripperless SKU passes the 7 arm joints only, so the absent
        gripper motor is never pinged (and never reported unreachable).
        """
        self._bus = CanBus(self.channel)
        await self._bus.start()
        self._motors = {joint: Motor(self._bus, joint) for joint in joints}
        self._locks = {joint: asyncio.Lock() for joint in joints}

    async def close(self) -> None:
        if self._bus is not None:
            # Retain the live/uncertain bus reference when close fails so the
            # caller can retry and cannot mistake dropped Python state for
            # exclusive hardware ownership.
            await self._bus.close()
        self._bus = None
        self._motors = {}
        self._locks = {}

    @property
    def bus_dead(self) -> bool:
        """True when the command bus was opened and its proxy has since died.

        The proxy exits on a dead-bus report (the motors lost power) or when
        its interface goes away. A bus that was never opened, or was closed on
        purpose (released to a task), is not dead.
        """
        return self._bus is not None and not self._bus.is_open

    async def probe(self, joints: list[Joint]) -> bool:
        """True when any motor in ``joints`` answers a status read.

        Uses a short-lived bus of its own, the same check ``can.setup`` runs
        after bring-up. It sends one read at a time and stops at the first
        answer, or as soon as the proxy reports the bus dead (the hub firmware
        reports the first unanswered frame), so a powered-off arm costs one
        frame per check.
        """
        try:
            async with CanBus(self.channel, publishes_stall=False, quiet=True) as bus:
                for joint in joints:
                    if not bus.is_open:
                        return False
                    try:
                        await asyncio.wait_for(
                            Motor(bus, joint).get_error_code(),
                            timeout=_COMMAND_PROBE_TIMEOUT_S,
                        )
                    except asyncio.CancelledError:
                        raise
                    except Exception:  # noqa: BLE001 - silence means "not back yet"
                        continue
                    return True
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - interface gone, proxy failed
            _logger.debug("probe of %s failed: %s", self.channel, exc)
        return False

    async def open_observer(self, joints: list[Joint]) -> None:
        """Start the passive observer socket.

        Idempotent across reacquires while its proxy lives; one that died
        under it (the interface went away mid-task) is replaced.
        """
        if self.observer is None:
            self.observer = BusObserver(self.channel, joints)
        await self.observer.start()

    async def close_observer(self) -> None:
        if self.observer is not None:
            try:
                await self.observer.close()
            except Exception as exc:  # noqa: BLE001 - teardown is best-effort
                _logger.debug("closing %s observer failed: %s", self.channel, exc)
            self.observer = None

    async def sync_observer_ranges(self) -> None:
        """Teach the observer each motor's fixed-point decode ranges.

        The observer never transmits, so it can't learn the MIT scaling
        ranges itself; while the link owns command it reads them the normal
        request/response way — firmware version + model for MyActuator,
        the PMAX/VMAX/TMAX registers for Damiao — and hands them over.
        Best-effort per motor: an unanswered read keeps that joint on the
        conservative defaults and is retried on the next connect/reacquire.
        """
        observer = self.observer
        if observer is None:
            return
        for joint, motor in self._motors.items():
            if observer.ranges_synced(joint):
                continue
            driver = motor._driver
            try:
                async with self._locks[joint]:
                    if isinstance(driver, MyActuatorMotor):
                        version = await asyncio.wait_for(
                            motor.get_firmware_version(), _RANGE_SYNC_TIMEOUT_S
                        )
                        model = await asyncio.wait_for(
                            motor.get_model(), _RANGE_SYNC_TIMEOUT_S
                        )
                        p_max, t_max = mit_ranges(version, model)
                        observer.set_myactuator_ranges(joint, p_max, t_max)
                    elif isinstance(driver, DamiaoMotor):
                        p_max = await asyncio.wait_for(
                            motor.read_config(DamiaoParam.PMAX), _RANGE_SYNC_TIMEOUT_S
                        )
                        v_max = await asyncio.wait_for(
                            motor.read_config(DamiaoParam.VMAX), _RANGE_SYNC_TIMEOUT_S
                        )
                        t_max = await asyncio.wait_for(
                            motor.read_config(DamiaoParam.TMAX), _RANGE_SYNC_TIMEOUT_S
                        )
                        observer.set_damiao_ranges(joint, p_max, v_max, t_max)
            except (MotorError, asyncio.TimeoutError, OSError) as exc:
                _logger.debug(
                    "range sync for %s %s failed (%s) — observer keeps defaults",
                    self.side,
                    joint.name,
                    exc,
                )

    async def ping(self) -> dict[str, dict[str, Any]]:
        """Read each motor's status/temperature/voltage; never raises.

        Joints currently driven by another process are not touched — every
        request/response would steal bus bandwidth from that control loop —
        and their health entry is synthesized from passively observed data
        instead (Damiao feedback carries status + temperature; fields the
        traffic doesn't cover keep their last polled value).

        Returns the slow-telemetry sweep keyed by ``arm:JOINT`` for the hub.
        """
        sweep: dict[str, dict[str, Any]] = {}
        commanded: set[Joint] = set()
        passive_slow: dict[Joint, dict[str, Any]] = {}
        if self.observer is not None:
            commanded = self.observer.commanded_joints(_EXTERNAL_CMD_FRESH_S)
            passive_slow = self.observer.slow_snapshot()
        for joint, motor in self._motors.items():
            if joint in commanded:
                prev = self.health.get(joint.name, {})
                observed = passive_slow.get(joint, {})
                self.health[joint.name] = {
                    # Command traffic (and its feedback) proves the motor is
                    # alive without asking it anything.
                    "reachable": True,
                    "status": observed.get("status") or prev.get("status"),
                    "temperature": (
                        observed.get("temperature")
                        if observed.get("temperature") is not None
                        else prev.get("temperature")
                    ),
                    "voltage": (
                        observed.get("voltage")
                        if observed.get("voltage") is not None
                        else prev.get("voltage")
                    ),
                }
                sweep[motor_key(self.side, joint.name)] = self.health[joint.name]
                continue
            reachable = True
            status: str | None = None
            temperature: float | None = None
            voltage: float | None = None
            try:
                async with self._locks[joint]:
                    code = await asyncio.wait_for(
                        motor.get_error_code(), timeout=_PING_TIMEOUT_S
                    )
                    status = getattr(code, "name", str(code))
                    temperature = await asyncio.wait_for(
                        motor.get_temperature(), timeout=_PING_TIMEOUT_S
                    )
                    voltage = await asyncio.wait_for(
                        motor.get_voltage(), timeout=_PING_TIMEOUT_S
                    )
            except (MotorError, asyncio.TimeoutError, Exception):  # noqa: BLE001
                # A failed temperature/voltage read after a good status read
                # still counts as reachable; a failed status read does not.
                reachable = status is not None
            self.health[joint.name] = {
                "reachable": reachable,
                "status": status,
                "temperature": temperature,
                "voltage": voltage,
            }
            sweep[motor_key(self.side, joint.name)] = self.health[joint.name]
        return sweep

    async def sample(self) -> dict[str, list[float]]:
        """One fast sweep: position / velocity / torque for every motor.

        Joints currently driven by another process (e.g. a teleop session
        launched from a terminal while the link is connected) are not polled
        — their control traffic already carries everything this sweep would
        ask for, and the three request/response reads per joint would eat
        into the bus bandwidth available to the control rate. Their values
        come from the passive observer's decode of that traffic instead.
        """
        commanded: set[Joint] = set()
        passive: dict[str, list[float]] = {}
        if self.observer is not None:
            commanded = self.observer.commanded_joints(_EXTERNAL_CMD_FRESH_S)
            if commanded:
                for joint, values in self.observer.fast_snapshot().items():
                    if joint in commanded:
                        passive[motor_key(self.side, joint.name)] = list(values)

        async def read(joint: Joint, motor: Motor) -> tuple[str, list[float] | None]:
            try:
                async with self._locks[joint]:
                    pos = await asyncio.wait_for(
                        motor.get_position(), timeout=_SAMPLE_TIMEOUT_S
                    )
                    vel = await asyncio.wait_for(
                        motor.get_velocity(), timeout=_SAMPLE_TIMEOUT_S
                    )
                    torque = await asyncio.wait_for(
                        motor.get_torque(), timeout=_SAMPLE_TIMEOUT_S
                    )
            except (MotorError, asyncio.TimeoutError, Exception):  # noqa: BLE001
                return motor_key(self.side, joint.name), None
            return motor_key(self.side, joint.name), [pos, vel, torque]

        results = await asyncio.gather(
            *(
                read(joint, motor)
                for joint, motor in self._motors.items()
                if joint not in commanded
            )
        )
        polled = {key: values for key, values in results if values is not None}
        return {**passive, **polled}


class RobotLink:
    """Owns the idle-time robot connection (CAN + ping + telemetry sampling)."""

    def __init__(
        self,
        left_channel: str | None = CAN_LEFT,
        right_channel: str | None = CAN_RIGHT,
        hub: TelemetryHub | None = None,
        has_gripper: Callable[[], bool] | None = None,
        profile: str = "axol",
    ) -> None:
        """Construct the link.

        Args:
            left_channel:  SocketCAN interface for the left side; None disables.
            right_channel: Same for the right side.
            hub:           Telemetry hub to publish sweeps into.
            has_gripper:   Callable returning whether this robot has grippers
                           (e.g. ``SettingsStore.has_gripper``), re-read on
                           every connect. ``None`` means always ``True``.
            profile:       ``axol`` for all configured arm motors, or ``mantis``
                           for only the two grippers at CAN ID 8.
        """
        if profile not in ("axol", "mantis"):
            raise ValueError(f"unknown hardware profile: {profile}")
        if profile == "axol":
            left_channel, right_channel = require_distinct_axol_channels(
                (left_channel, right_channel)
            )
        else:
            left_channel, right_channel = require_mantis_channels(
                (left_channel, right_channel)
            )
        self._profile = profile
        self._has_gripper_provider = has_gripper
        self._arms: list[_ArmLink] = []
        if left_channel:
            self._arms.append(_ArmLink(left_channel, "left"))
        if right_channel:
            self._arms.append(_ArmLink(right_channel, "right"))

        self.hub = hub if hub is not None else TelemetryHub()

        self._state = STATE_DISCONNECTED
        self._error: str | None = None
        self._last_ping: float | None = None

        # Dedicated event loop running in a daemon thread.
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self._loop.run_forever, name="axol-robot-link", daemon=True
        )
        self._thread.start()
        self._ping_task: asyncio.Task[Any] | None = None
        self._sample_task: asyncio.Task[Any] | None = None
        # Publishes observer-decoded telemetry while a task owns command; runs
        # from connect to disconnect (it idles while the link owns the bus).
        self._publish_task: asyncio.Task[Any] | None = None
        # Reopens an observer whose proxy died under it; same lifetime as the
        # publish loop it keeps fed.
        self._observer_watch_task: asyncio.Task[Any] | None = None
        # Reopens a command bus whose proxy died while the link was connected
        # (the robot was switched off), once a motor answers again.
        self._command_watch_task: asyncio.Task[Any] | None = None
        # One-shot best-effort observer range sync, fired on connect/reacquire.
        self._sync_task: asyncio.Task[Any] | None = None
        # A caller-side Future timeout only requests cancellation; the loop
        # coroutine can still be unwinding.  Serialize open/close lifecycles
        # on the owning loop so an immediate retry can never overlap it.
        self._lifecycle_lock = asyncio.Lock()
        self._lock = threading.Lock()
        # True from before the first bus open until every close completes.
        # It deliberately means "open or uncertain": a timeout/cancellation
        # must never be mistaken for proof that another hardware owner is safe.
        self._buses_may_be_open = False
        # Joint set snapshotted when the buses open, so status() stays
        # consistent with the motors actually being pinged even if the
        # has_gripper setting is toggled mid-connection. None = link down;
        # status() then reports the live setting (what the next connect uses).
        self._active_joints: list[Joint] | None = None

    def _has_gripper(self) -> bool:
        if self._has_gripper_provider is None:
            return True
        return bool(self._has_gripper_provider())

    def _joints(self) -> list[Joint]:
        """The motors this robot actually has (gripper excluded on the gripperless SKU).

        While the link is up this is the connect-time snapshot matching the
        opened motors; otherwise the current setting.
        """
        if self._profile == "mantis":
            return [Joint.GRIPPER]
        with self._lock:
            active = self._active_joints
        if active is not None:
            return active
        return list(Joint) if self._has_gripper() else list(ARM_JOINTS)

    # -- thread plumbing ----------------------------------------------------

    def _submit(self, coro: Any, timeout: float = 30.0) -> Any:
        """Run a coroutine on the link loop from any thread and wait for it."""
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        try:
            return future.result(timeout=timeout)
        except BaseException:
            # Most importantly, cancel cleanup that timed out before a caller
            # retries it; two overlapping close coroutines are not evidence of
            # exclusive CAN ownership. Cancel is harmless if it already ended.
            future.cancel()
            raise

    def _set_state(self, state: str, error: str | None = None) -> None:
        with self._lock:
            self._state = state
            self._error = error
        self.hub.push_state(state)

    # -- public API ---------------------------------------------------------

    def connect(self) -> dict[str, Any]:
        """Bring up CAN, open the buses, and start the ping loop."""
        with self._lock:
            already_active = self._state in (STATE_CONNECTED, STATE_BUSY)
            cleanup_needed = self._buses_may_be_open
        if already_active:
            return self.status()
        self._set_state(STATE_CONNECTING)
        if cleanup_needed:
            try:
                self._submit(self._stop_and_close())
            except Exception as exc:  # noqa: BLE001
                self._set_state(STATE_ERROR, _format_error(exc))
                _logger.warning("robot pre-connect cleanup failed: %s", exc)
                return self.status()
        try:
            self._enable_can()
        except Exception as exc:  # noqa: BLE001 - report any bring-up failure
            self._set_state(STATE_ERROR, _format_error(exc))
            _logger.warning("robot connect failed: %s", exc)
            return self.status()
        try:
            self._submit(self._open_and_start())
        except Exception as exc:  # noqa: BLE001 - report any bring-up failure
            self._set_state(STATE_ERROR, _format_error(exc))
            _logger.warning("robot connect failed: %s", exc)
            return self.status()
        self._set_state(STATE_CONNECTED)
        return self.status()

    def disconnect(self) -> dict[str, Any]:
        """Stop pinging and close every bus, observers included."""
        with self._lock:
            if self._state == STATE_BUSY:
                raise RuntimeError("cannot disconnect while a task owns the robot bus")
        try:
            self._submit(self._close_all())
        except Exception as exc:  # noqa: BLE001
            self._set_state(STATE_ERROR, _format_error(exc))
            _logger.warning("robot disconnect cleanup failed: %s", exc)
            return self.status()
        self._set_state(STATE_DISCONNECTED)
        with self._lock:
            self._last_ping = None
            # The snapshot describes the motors whose health was just cleared;
            # status() now falls back to the live setting.
            self._active_joints = None
        for arm in self._arms:
            arm.health = {}
        self.hub.clear_slow()
        return self.status()

    def release(self) -> None:
        """Hand command of the CAN bus to a task: stop polling, close the
        command buses. The passive observers stay open, so telemetry keeps
        streaming from whatever traffic the task generates.

        No-op unless currently connected. The prior state is remembered so
        :meth:`reacquire` only reconnects if the link was up before the task.

        Once the buses are handed over the collected health is dropped: it
        describes motors this link no longer reads, and keeping it would let
        the panel show a motor as reachable at its pre-handover voltage for
        the whole run — including after its power was cut mid-task. A release
        that fails keeps it, since that link never gave the buses up.
        """
        with self._lock:
            if self._state != STATE_CONNECTED and not self._buses_may_be_open:
                return
        self._set_state(STATE_BUSY)
        try:
            self._submit(self._stop_polling())
        except Exception as exc:  # noqa: BLE001
            # An operation must never open the same CAN buses after a failed
            # telemetry shutdown.  Preserve the failure in status and let the
            # runner abort before it starts a hardware worker.
            self._set_state(STATE_ERROR, _format_error(exc))
            _logger.warning("robot release failed: %s", exc)
            raise RuntimeError(f"could not release robot link: {exc}") from exc
        for arm in self._arms:
            arm.health = {}
        self.hub.clear_slow()

    def reacquire(self) -> bool:
        """Re-open the command buses + ping loop after a task releases the bus.

        Returns ``True`` when this call reconnected, ``False`` when there was
        nothing to reacquire (the link was not handed to a task), so a caller
        that only borrowed the buses knows whether it has to give them back.
        """
        with self._lock:
            if self._state != STATE_BUSY:
                return False
        try:
            self._submit(self._open_and_start())
        except Exception as exc:  # noqa: BLE001
            self._set_state(STATE_ERROR, _format_error(exc))
            _logger.warning("robot reacquire failed: %s", exc)
            raise RuntimeError(f"could not reacquire robot link: {exc}") from exc
        self._set_state(STATE_CONNECTED)
        return True

    def probe(self) -> dict[str, Any]:
        """Ping every motor now and return the resulting :meth:`status`.

        The idle ping already refreshes health once a second; this forces one
        sweep so a caller that must decide on *current* motor state (the
        cleanup-lockout clear) never reads a snapshot from before it asked.
        """
        with self._lock:
            if self._state != STATE_CONNECTED:
                raise RuntimeError(f"robot link is {self._state}")
        self._submit(self._ping_once())
        return self.status()

    def motor_faults(self) -> list[dict[str, Any]]:
        """Current motor faults (see :func:`motor_faults`); [] when not connected."""
        return self.status()["faults"]

    def channels(self) -> tuple[str | None, str | None]:
        """The (left, right) CAN interfaces the link opens; None = arm disabled."""
        left = next((a.channel for a in self._arms if a.side == "left"), None)
        right = next((a.channel for a in self._arms if a.side == "right"), None)
        return left, right

    def profile(self) -> str:
        """The hardware represented by this idle link: ``axol`` or ``mantis``."""
        return self._profile

    def set_channels(
        self,
        left_channel: str | None,
        right_channel: str | None,
        *,
        profile: str = "axol",
    ) -> None:
        """Swap the CAN interfaces the link uses (e.g. a non-Axol-hub adapter).

        A ``None`` channel disables that arm, so a single-adapter setup can run
        one arm only. No-op when nothing changes; raises ``RuntimeError`` while
        the link (or a task borrowing its bus) is up, since the open buses
        belong to the old interfaces.
        """
        if profile not in ("axol", "mantis"):
            raise ValueError(f"unknown hardware profile: {profile}")
        if profile == "axol":
            left_channel, right_channel = require_distinct_axol_channels(
                (left_channel, right_channel)
            )
        else:
            left_channel, right_channel = require_mantis_channels(
                (left_channel, right_channel)
            )
        if (
            self.channels() == (left_channel, right_channel)
            and self._profile == profile
        ):
            return
        with self._lock:
            if self._state not in (STATE_DISCONNECTED, STATE_ERROR):
                raise RuntimeError(
                    "disconnect the robot link before changing CAN interfaces"
                )
            if self._buses_may_be_open:
                raise RuntimeError(
                    "robot bus ownership is uncertain; retry disconnect before "
                    "changing CAN interfaces"
                )
            self._arms = []
            if left_channel:
                self._arms.append(_ArmLink(left_channel, "left"))
            if right_channel:
                self._arms.append(_ArmLink(right_channel, "right"))
            self._profile = profile
        self.hub.clear_slow()

    def status(self) -> dict[str, Any]:
        with self._lock:
            state = self._state
            error = self._error
            last_ping = self._last_ping
        motors: list[dict[str, Any]] = []
        joints = self._joints()
        # Where each joint is: the newest telemetry frame, which the link's
        # own sampling feeds while it is idle and the passive observers feed
        # while a task owns the bus.
        motion = self.hub.latest_motion(_MOTION_FRESH_S)
        for arm in self._arms:
            # While a task owns the bus this link reads nothing itself, but
            # the passive observer still decodes the task's own traffic. Its
            # readings expire within seconds, so a motor that loses power
            # mid-task stops being reported rather than keeping a stale one.
            observed: dict[Joint, dict[str, Any]] = {}
            if state == STATE_BUSY and arm.observer is not None:
                try:
                    observed = arm.observer.slow_snapshot()
                except Exception as exc:  # noqa: BLE001 - a status poll must not fail
                    _logger.debug("observer snapshot failed: %s", exc)
            for joint in joints:
                h = arm.health.get(joint.name) or observed.get(joint) or {}
                # No health at all means nobody is reading this motor (a task
                # owns the bus and sends it nothing): unknown, reported as
                # null rather than as a reachable/unreachable claim this link
                # cannot make.
                reachable = h.get("reachable")
                motor = arm.motors.get(joint)
                live = motion.get(motor_key(arm.side, joint.name))
                motors.append(
                    {
                        "arm": arm.side,
                        "joint": joint.name,
                        # "myactuator" / "damiao" while the link has the motor
                        # open, else None.
                        "type": motor.motor_type if motor is not None else None,
                        "reachable": None if reachable is None else bool(reachable),
                        "status": h.get("status"),
                        "temperature": h.get("temperature"),
                        "voltage": h.get("voltage"),
                        # Joint angle in radians, or None with no fresh reading.
                        "position": float(live[0]) if live else None,
                    }
                )
        reachable = sum(1 for m in motors if m["reachable"] is True)
        left_channel, right_channel = self.channels()
        return {
            "state": state,
            "connected": state in (STATE_CONNECTED, STATE_BUSY),
            "error": error,
            "lastPing": last_ping,
            "channels": {"left": left_channel, "right": right_channel},
            "profile": self._profile,
            "hasGripper": Joint.GRIPPER in joints,
            "motors": motors,
            "motorCount": len(motors),
            "reachableCount": reachable,
            "faults": motor_faults(
                motors, connected=state in (STATE_CONNECTED, STATE_BUSY)
            ),
        }

    def _idle_motor(self, arm: str, joint_name: str) -> tuple[_ArmLink, Joint]:
        """Resolve a motor the link can address right now.

        Raises ``RuntimeError`` unless the link currently owns the bus, and
        ``KeyError`` for an unknown arm/joint.
        """
        with self._lock:
            if self._state != STATE_CONNECTED:
                raise RuntimeError(f"robot link is {self._state}")
        arm_link = next((a for a in self._arms if a.side == arm), None)
        if arm_link is None:
            raise KeyError(arm)
        joint = Joint[joint_name]
        if joint not in arm_link.motors:
            raise KeyError(joint_name)
        return arm_link, joint

    def motor_details(self, arm: str, joint_name: str) -> dict[str, Any]:
        """Full one-motor readout (the ``motor.info`` set) for the dashboard.

        Raises ``RuntimeError`` unless the link currently owns the bus, and
        ``KeyError`` for an unknown arm/joint.
        """
        arm_link, joint = self._idle_motor(arm, joint_name)
        return self._submit(_read_motor_details(arm_link, joint))

    def motor_config(self, arm: str, joint_name: str) -> dict[str, Any]:
        """Every configuration parameter of one motor, for the parameter editor.

        Parameters the motor's firmware doesn't implement are listed with
        ``supported: false`` and no value, and a parameter that fails to read
        carries an ``error`` instead of failing the whole readout. Same
        ownership rules as :meth:`motor_details`.
        """
        arm_link, joint = self._idle_motor(arm, joint_name)
        return self._submit(_read_motor_config(arm_link, joint))

    def set_motor_config(
        self,
        arm: str,
        joint_name: str,
        name: str,
        value: float,
        *,
        allow_protected: bool = False,
    ) -> dict[str, Any]:
        """Write one configuration parameter, persist it, and read it back.

        Raises ``ValueError`` for a request the parameter table refuses (unknown
        or read-only parameter, a protected one without ``allow_protected``,
        one this firmware doesn't implement, a non-finite value) and
        ``MotorError`` if the motor doesn't complete the write.
        """
        arm_link, joint = self._idle_motor(arm, joint_name)
        return self._submit(
            _write_motor_config(arm_link, joint, name, value, allow_protected)
        )

    def shutdown(self) -> None:
        """Tear down the link and stop the loop thread (server shutdown)."""
        try:
            with self._lock:
                busy = self._state == STATE_BUSY
            if busy:
                _logger.warning(
                    "server stopped while a task still owned the robot bus; "
                    "skipping detached-link cleanup"
                )
            else:
                self.disconnect()
        finally:
            self._loop.call_soon_threadsafe(self._loop.stop)

    # -- loop-side coroutines ----------------------------------------------

    async def _open_and_start(self) -> None:
        async with self._lifecycle_lock:
            # Snapshot the joint set from the live setting for this connection;
            # status() reports from the same snapshot until the link is torn down.
            joints = self._joints()
            with self._lock:
                self._active_joints = joints
                self._buses_may_be_open = bool(self._arms)
                # A timestamp from before CAN ownership changed cannot
                # authorize a new hardware operation. Only the ping loop's
                # first complete post-open sweep makes this link fresh again.
                self._last_ping = None
            for arm in self._arms:
                arm.health = {}
            self.hub.clear_slow()
            for arm in self._arms:
                # Observer first so no early feedback is missed; a no-op when it
                # survived a release/reacquire cycle.
                await arm.open_observer(joints)
                await arm.open(joints)
            if self._ping_task is None or self._ping_task.done():
                self._ping_task = asyncio.ensure_future(self._ping_loop())
            if self._sample_task is None or self._sample_task.done():
                self._sample_task = asyncio.ensure_future(self._sample_loop())
            if self._publish_task is None or self._publish_task.done():
                self._publish_task = asyncio.ensure_future(self._publish_loop())
            if self._observer_watch_task is None or self._observer_watch_task.done():
                self._observer_watch_task = asyncio.ensure_future(
                    self._observer_watch_loop()
                )
            if self._command_watch_task is None or self._command_watch_task.done():
                self._command_watch_task = asyncio.ensure_future(
                    self._command_watch_loop()
                )
            # Range sync happens off the connect path: with the motors powered
            # off, each read runs into its timeout, and 16 motors of that would
            # stall connect for many seconds.
            if self._sync_task is None or self._sync_task.done():
                self._sync_task = asyncio.ensure_future(self._sync_observer_ranges())

    async def _sync_observer_ranges(self) -> None:
        for arm in self._arms:
            try:
                await arm.sync_observer_ranges()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - sync is best-effort
                _logger.debug("observer range sync for %s failed: %s", arm.side, exc)

    async def _cancel(
        self,
        task: asyncio.Task[Any] | None,
        failures: list[BaseException] | None = None,
    ) -> None:
        """Cancel ``task`` and wait for it; a non-cancel failure is collected
        into ``failures`` (or re-raised when no list is given)."""
        if task is None:
            return
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        except BaseException as exc:  # preserve but let teardown continue
            if failures is None:
                raise
            failures.append(exc)

    async def _stop_polling(self) -> None:
        """Stop the request/response loops and close the command buses.

        The observers (and the publish loop feeding on them) stay up — this
        is the release path that hands command to a task while telemetry
        keeps flowing.
        """
        async with self._lifecycle_lock:
            await self._stop_polling_locked()

    async def _stop_polling_locked(self) -> None:
        failures: list[BaseException] = []
        for task in (self._ping_task, self._sample_task, self._sync_task):
            await self._cancel(task, failures)
        self._ping_task = None
        self._sample_task = None
        self._sync_task = None
        closed = await asyncio.gather(
            *(arm.close() for arm in self._arms), return_exceptions=True
        )
        failures.extend(
            result for result in closed if isinstance(result, BaseException)
        )
        if failures:
            raise failures[0]

    async def _stop_and_close(self) -> None:
        """Full teardown: polling, publish loop, and the observer sockets.

        ``_buses_may_be_open`` only drops once every command bus has verifiably
        closed; a failed close keeps it set so the next connect retries the
        cleanup instead of opening a second owner on the same CAN interfaces.
        """
        async with self._lifecycle_lock:
            failures: list[BaseException] = []
            try:
                await self._stop_polling_locked()
            except BaseException as exc:  # still tear the observers down
                failures.append(exc)
            await self._cancel(self._publish_task, failures)
            self._publish_task = None
            await self._cancel(self._observer_watch_task, failures)
            self._observer_watch_task = None
            await self._cancel(self._command_watch_task, failures)
            self._command_watch_task = None
            for arm in self._arms:
                await arm.close_observer()
            if not failures:
                with self._lock:
                    self._buses_may_be_open = False
            if failures:
                raise failures[0]

    async def _close_all(self) -> None:
        await self._stop_and_close()

    async def _ping_once(self) -> None:
        """One health sweep of every arm, published to the hub."""
        sweeps = await asyncio.gather(*(arm.ping() for arm in self._arms))
        slow: dict[str, dict[str, Any]] = {}
        for sweep in sweeps:
            slow.update(sweep)
        if slow:
            self.hub.push_slow(slow)
        with self._lock:
            self._last_ping = time.time()

    async def _ping_loop(self) -> None:
        while True:
            start = self._loop.time()
            try:
                await self._ping_once()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - keep the loop alive
                _logger.debug("ping sweep error: %s", exc)
            elapsed = self._loop.time() - start
            await asyncio.sleep(max(0.0, _PING_INTERVAL_S - elapsed))

    async def _sample_loop(self) -> None:
        interval = 1.0 / SAMPLE_HZ
        while True:
            start = self._loop.time()
            try:
                sweeps = await asyncio.gather(*(arm.sample() for arm in self._arms))
                motors: dict[str, list[float]] = {}
                for sweep in sweeps:
                    motors.update(sweep)
                if motors:
                    self.hub.push_frame(motors)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - keep the loop alive
                _logger.debug("telemetry sweep error: %s", exc)
            elapsed = self._loop.time() - start
            await asyncio.sleep(max(0.0, interval - elapsed))

    async def _publish_loop(self) -> None:
        """Feed motor state and on-wire timing from the passive observers.

        Timing is sampled only after ``VRTeleop.run`` begins, which is after
        PyRoKi has produced its first solution. This excludes the RT core's
        bring-up/compile-time hold traffic while still
        measuring ``axol teleop`` launched independently from a terminal.
        Motor state only takes over here in BUSY: while the link owns the bus,
        its normal sample loop already publishes values (and silently sources
        externally commanded joints from the same observer).
        """
        interval = 1.0 / SAMPLE_HZ
        slow_period = max(1, int(SAMPLE_HZ))  # ~1 Hz, matching the idle ping
        tick = 0
        timing_session: str | None = None
        while True:
            await asyncio.sleep(interval)
            with self._lock:
                busy = self._state == STATE_BUSY
            tick += 1
            try:
                activity = active_teleop()
                if activity is not None and activity.token != timing_session:
                    timing_session = activity.token
                    self.hub.start_timing_session()
                elif activity is None:
                    timing_session = None

                if activity is not None:
                    timing: dict[str, dict[str, Any]] = {}
                    for arm in self._arms:
                        if arm.observer is None:
                            continue
                        snapshot = arm.observer.timing_snapshot(
                            since=activity.started_at
                        )
                        if snapshot is not None:
                            timing[arm.side] = snapshot
                    if timing:
                        self.hub.push_timing(timing)

                if not busy:
                    continue
                motors: dict[str, list[float]] = {}
                for arm in self._arms:
                    if arm.observer is None:
                        continue
                    for joint, values in arm.observer.fast_snapshot().items():
                        motors[motor_key(arm.side, joint.name)] = list(values)
                if motors:
                    self.hub.push_frame(motors)
                if tick % slow_period == 0:
                    slow: dict[str, dict[str, Any]] = {}
                    for arm in self._arms:
                        if arm.observer is None:
                            continue
                        for joint, reading in arm.observer.slow_snapshot().items():
                            slow[motor_key(arm.side, joint.name)] = reading
                    if slow:
                        self.hub.push_slow(slow)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - keep the loop alive
                _logger.debug("observer publish error: %s", exc)

    async def _observer_watch_loop(self) -> None:
        """Reopen a passive observer whose proxy died under it.

        The observers outlive any one task, but not their interface: a
        ``can.setup`` launched from the panel USB-resets the arm hub (and a
        USB drop re-enumerates it), so the observer's proxy exits on ENETDOWN.
        Nothing else reopens it — reacquire reuses the observer — so without
        this the dashboard stays dark for the rest of the task and every one
        after it, and :meth:`BusObserver.commanded_joints` goes blind to an
        external control loop. Retries every
        :data:`_OBSERVER_REOPEN_INTERVAL_S` once the interface is back up.
        """
        from ..cli.can.setup import iface_up

        lost: set[str] = set()
        while True:
            await asyncio.sleep(_OBSERVER_REOPEN_INTERVAL_S)
            for arm in self._arms:
                observer = arm.observer
                if observer is None or observer.alive:
                    lost.discard(arm.channel)
                    continue
                if arm.channel not in lost:
                    lost.add(arm.channel)
                    _logger.warning(
                        "passive observer for %s lost its proxy; reopening "
                        "once the interface is back up",
                        arm.channel,
                    )
                if not iface_up(arm.channel):
                    continue
                # Serialized with connect/disconnect, which open and close the
                # observers themselves; one torn down meanwhile is left alone.
                async with self._lifecycle_lock:
                    if arm.observer is not observer or observer.alive:
                        continue
                    try:
                        await observer.start()
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:  # noqa: BLE001 - retried next tick
                        _logger.debug(
                            "reopening %s observer failed: %s", arm.channel, exc
                        )
                        continue
                lost.discard(arm.channel)
                _logger.info("passive observer for %s reopened", arm.channel)

    async def _command_watch_loop(self) -> None:
        """Reopen a command bus that died while the link was connected.

        Switching the robot off kills the link's command bus: the first ping
        nothing answers makes the proxy report a dead bus and exit, and an
        arm hub that loses power takes its interface with it. Every motor then
        reads unreachable, which is right while the power is off, but nothing
        brought the bus back once it returned. This checks every
        :data:`_COMMAND_REOPEN_INTERVAL_S`: when the interface is up and a
        motor answers a probe, it opens a fresh bus and the ping loop picks it
        up on its next sweep.

        Only while ``connected``: in ``busy`` the buses are closed on purpose
        and belong to a task. A queue still holding frames means nothing on the
        wire is acknowledging them yet, so the probe waits for it to drain
        rather than queue more behind it.
        """
        from ..cli.can.setup import iface_up, tx_backlog

        lost: set[str] = set()
        while True:
            await asyncio.sleep(_COMMAND_REOPEN_INTERVAL_S)
            with self._lock:
                connected = self._state == STATE_CONNECTED
            if not connected:
                continue
            for arm in self._arms:
                if not arm.bus_dead:
                    lost.discard(arm.channel)
                    continue
                if arm.channel not in lost:
                    lost.add(arm.channel)
                    _logger.warning(
                        "%s arm: CAN bus %s stopped (robot switched off?); "
                        "reconnecting when the motors answer again",
                        arm.side,
                        arm.channel,
                    )
                if not iface_up(arm.channel):
                    continue
                if await asyncio.to_thread(tx_backlog, arm.channel):
                    continue
                joints = self._joints()
                # Fresh command traffic from another process (``axol teleop``
                # from a terminal) already shows the motors are powered, and a
                # probe would only add reads to its bus.
                driven = arm.observer is not None and bool(
                    arm.observer.commanded_joints(_EXTERNAL_CMD_FRESH_S)
                )
                if not driven and not await arm.probe(joints):
                    continue
                async with self._lifecycle_lock:
                    with self._lock:
                        connected = self._state == STATE_CONNECTED
                    # A disconnect or a release meanwhile closed this bus on
                    # purpose; leave it to whoever owns it now.
                    if not connected or not arm.bus_dead:
                        continue
                    try:
                        await arm.close()
                        await arm.open(joints)
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:  # noqa: BLE001 - retried next tick
                        _logger.debug("reopening %s failed: %s", arm.channel, exc)
                        continue
                    # The motors may have been off at connect, leaving the
                    # observer on its default decode ranges.
                    if self._sync_task is None or self._sync_task.done():
                        self._sync_task = asyncio.ensure_future(
                            self._sync_observer_ranges()
                        )
                lost.discard(arm.channel)
                _logger.info("%s arm: CAN bus %s reconnected", arm.side, arm.channel)

    # -- CAN bring-up -------------------------------------------------------

    def _can_already_up(self) -> bool:
        """True when every CAN interface is administratively up (no sudo needed)."""
        from ..cli.can.setup import iface_up

        if not self._arms:
            return False
        return all(iface_up(arm.channel) for arm in self._arms)

    def _configured_interfaces_present(self) -> bool:
        """True when every interface selected for this link currently exists."""
        return bool(self._arms) and all(
            (Path("/sys/class/net") / arm.channel).exists() for arm in self._arms
        )

    def _uses_axol_hub(self) -> bool:
        """True when the link runs on the Axol hub's persistently-named pair.

        Anything else — a renamed single adapter, a one-arm setup, a generic
        ``can0`` — is a custom configuration whose bring-up must not run the
        hub-specific ``can.setup`` (udev rules, interface renames, RX-wedge
        recovery), just plain SocketCAN interface configuration.
        """
        return self._profile == "axol" and {arm.channel for arm in self._arms} == {
            CAN_LEFT,
            CAN_RIGHT,
        }

    def _uses_mantis_hub(self) -> bool:
        """True when every selected bus belongs to the named Mantis hub."""
        channels = {arm.channel for arm in self._arms}
        return (
            self._profile == "mantis"
            and bool(channels)
            and channels
            <= {
                CAN_MANTIS_LEFT,
                CAN_MANTIS_RIGHT,
            }
        )

    def _enable_custom_can(self) -> None:
        """Bring up user-chosen CAN interfaces (no Axol hub adapter present).

        The interfaces must already exist; a missing one is reported by name
        so the operator can pick another in the UI. Interfaces that are down
        are configured (bitrate, txqueuelen) and brought up; ones already up
        are left untouched. Shared with ``axol can.enable --channels``.

        Arms on direct interfaces (the computer's own CAN controllers) are
        also remembered for the boot bring-up, as ``can.setup --left/--right``
        does, so a mapping chosen in the panel survives a reboot. That needs
        root, which the hosted serve has; a manual serve skips it.
        """
        from ..cli.can.setup import (
            _PROFILE_MANAGED_CHANNELS,
            bring_up_interfaces,
            remember_direct_channels,
        )

        channels = [arm.channel for arm in self._arms]
        bring_up_interfaces(channels)
        if (
            self._profile == "axol"
            and os.geteuid() == 0
            and not set(channels) & _PROFILE_MANAGED_CHANNELS
        ):
            try:
                remember_direct_channels(channels)
            except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError):
                _logger.warning(
                    "Could not save the direct CAN interfaces %s for boot; they "
                    "are up for this session only.",
                    ", ".join(channels),
                    exc_info=True,
                )

    def _enable_can(self) -> None:
        """Bring up the CAN interfaces.

        1. If the interfaces are already up AND a motor answers, do nothing
           (common case: cron brought them up at boot).
        2. If they're up but silent, re-run the bring-up script: the
           dual-channel gs_usb adapter can sit in a TX-only wedge where
           everything looks healthy kernel-side but no received frame is ever
           delivered — a down/up cycle recovers it (see ``can.setup``'s
           ``rx_alive``). Motors that are simply powered off look the same;
           the extra flap is harmless then.
        3. Otherwise run the full ``can.setup`` (driver, udev rules,
           persistent names, @reboot bring-up, then bring-up)
           non-interactively.

        We run the full setup rather than just the persisted startup script
        (``can.enable``) when the interfaces are down: on a fresh axol the
        script doesn't exist yet, and on a partially-configured one the driver
        may be unloaded or the interfaces unnamed, so the bare bring-up script
        can't connect. The whole setup is idempotent (see
        :func:`ensure_setup`), so re-running it on an already-configured
        machine is safe and cheap.

        ``axol serve`` runs as root under the hosted install, so the privileged
        steps inside :func:`ensure_setup` run without a sudo prompt.

        Custom (non-Axol-hub) interfaces skip all of that: they just need to
        exist and be up (see :meth:`_enable_custom_can`).
        """
        from ..cli.can.setup import (
            _MANTIS_PROFILE,
            bring_up_can,
            ensure_mantis_setup,
            ensure_setup,
            rx_alive,
        )

        if not self._arms:
            raise RuntimeError("No CAN interfaces configured")
        if self._uses_mantis_hub():
            if (
                not _MANTIS_PROFILE.cron_script.exists()
                or not self._configured_interfaces_present()
            ):
                _logger.info(
                    "Mantis CAN profile or named interfaces missing; running "
                    "automatic setup."
                )
                ensure_mantis_setup()
                return
            if self._can_already_up() and rx_alive(_MANTIS_PROFILE):
                _logger.info("Mantis CAN interfaces already up; grippers responding.")
                return
            bring_up_can(_MANTIS_PROFILE)
            return
        if not self._uses_axol_hub():
            self._enable_custom_can()
            return

        if self._can_already_up():
            if rx_alive():
                _logger.info("CAN interfaces already up; motors responding.")
                return
            _logger.warning(
                "CAN interfaces are up but no motor answers (adapter RX may "
                "be wedged, or the motors are powered off) — re-cycling the "
                "interfaces."
            )
            bring_up_can()
            return

        _logger.info("CAN interfaces down; running can.setup.")
        ensure_setup()
        _logger.info("CAN setup complete; interfaces brought up.")


def _finite(value: float | None) -> float | None:
    """JSON-safe value: NaN/inf (which a motor can report) become null."""
    return value if value is not None and math.isfinite(value) else None


async def _read_motor_config(arm_link: _ArmLink, joint: Joint) -> dict[str, Any]:
    """The configuration table of one link-owned motor, read parameter by parameter."""
    motor = arm_link.motors[joint]
    params: list[dict[str, Any]] = []
    async with arm_link.lock(joint):
        try:
            firmware = await asyncio.wait_for(
                motor.get_firmware_version(), timeout=_PING_TIMEOUT_S
            )
        except (MotorError, asyncio.TimeoutError):
            firmware = None
        for param, spec in motor.config_params.items():
            entry: dict[str, Any] = {
                "name": param.name,
                "index": int(param),
                "unit": spec.unit,
                "access": spec.access.name.lower(),
                "integer": spec.integer,
                "supported": True,
                "value": None,
                "error": None,
            }
            params.append(entry)
            try:
                supported = await asyncio.wait_for(
                    motor.config_param_supported(param),
                    timeout=_CONFIG_READ_TIMEOUT_S,
                )
            except (MotorError, asyncio.TimeoutError) as exc:
                entry["error"] = str(exc) or "timed out"
                continue
            if not supported:
                entry["supported"] = False
                continue
            # Retry once: every 0xC0 reply shares a response ID, so a stray
            # late reply is refused (index-echo check) rather than misread.
            for _ in range(2):
                try:
                    value = await asyncio.wait_for(
                        motor.read_config(param), timeout=_CONFIG_READ_TIMEOUT_S
                    )
                except (MotorError, asyncio.TimeoutError) as exc:
                    entry["error"] = str(exc) or "timed out"
                    continue
                entry["value"] = _finite(value)
                entry["error"] = None if entry["value"] is not None else "not a number"
                break
    return {
        "arm": arm_link.side,
        "joint": joint.name,
        "type": motor.motor_type,
        "firmware": firmware,
        "params": params,
    }


async def _write_motor_config(
    arm_link: _ArmLink,
    joint: Joint,
    name: str,
    value: float,
    allow_protected: bool,
) -> dict[str, Any]:
    """Write one parameter of a link-owned motor and read it back."""
    motor = arm_link.motors[joint]
    if not math.isfinite(value):
        raise ValueError("value must be a finite number")
    try:
        param = motor.resolve_config_param(name)
    except MotorError as exc:
        raise ValueError(str(exc)) from exc
    spec = motor.config_params[param]
    if spec.access is Access.READ_ONLY:
        raise ValueError(f"{name} is read-only")
    if spec.access is Access.PROTECTED and not allow_protected:
        raise ValueError(
            f"{name} is protected (factory, calibration, or bus identity); "
            "confirm the protected write to change it"
        )
    async with arm_link.lock(joint):
        if not await motor.config_param_supported(param):
            raise ValueError(f"{name} is not implemented by this motor's firmware")
        await asyncio.wait_for(
            motor.write_config(param, value), timeout=_CONFIG_WRITE_TIMEOUT_S
        )
        readback = await asyncio.wait_for(
            motor.read_config(param), timeout=_CONFIG_READ_TIMEOUT_S
        )
    return {"name": param.name, "requested": value, "value": _finite(readback)}


async def _read_motor_details(arm_link: _ArmLink, joint: Joint) -> dict[str, Any]:
    """The ``motor.info`` read set against a link-owned motor."""
    motor = arm_link.motors[joint]

    async def read(coro: Any) -> Any:
        try:
            return await asyncio.wait_for(coro, timeout=_PING_TIMEOUT_S)
        except (MotorError, asyncio.TimeoutError, Exception):  # noqa: BLE001
            return None

    async with arm_link.lock(joint):
        status = await read(motor.get_error_code())
        mode = await read(motor.get_control_mode())
        gains = await read(motor.get_gains())
        # MyActuator only: the 0xA4 position planner's stored acceleration —
        # 0 = direct tracking (what wire_mode a4 and tune.a4 need), anything
        # else re-plans every streamed target. Shown and edited on the
        # dashboard's Firmware-loop tab next to the loop gains.
        planner = None
        driver = getattr(motor, "_driver", None)
        if isinstance(driver, MyActuatorMotor):
            acc = await read(driver.get_planner_acceleration())
            if acc is not None:
                planner = {"accel": acc[0], "decel": acc[1]}
        return {
            "arm": arm_link.side,
            "joint": joint.name,
            "type": motor.motor_type,
            "model": await read(motor.get_model()),
            "firmware": await read(motor.get_firmware_version()),
            "status": getattr(status, "name", None),
            "mode": getattr(mode, "name", None),
            "position": await read(motor.get_position()),
            "velocity": await read(motor.get_velocity()),
            "torque": await read(motor.get_torque()),
            "temperature": await read(motor.get_temperature()),
            "voltage": await read(motor.get_voltage()),
            "gains": vars(gains) if gains is not None else None,
            "planner": planner,
        }
