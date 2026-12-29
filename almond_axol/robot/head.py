"""The motorized head: a pan and a tilt motor on their own CAN bus.

Two Damiao J4310 motors carry the head camera:

    id 1  pan   turns the head left and right
    id 2  tilt  looks up and down

Angles are radians in the head's own frame, zero looking straight ahead and
level (the rest pose). Pan is positive to the left and tilt is positive up, as
seen from the robot. The mechanical stops and the soft limits inside them:

    axis   stops          soft limits
    pan    -80 to +80     -75 to +75
    tilt   -60 to +40     -55 to +35

Like the arm joints, each motor's encoder zero is set against a hard stop
(pan's left one, tilt's lower one), and :data:`ZERO_STOP_DEG` puts the public
zero back at straight ahead. Which way each motor counts is learned from the
move to the stop during ``axol motor.set-zero-pos --head --guided`` and kept in
``~/.almond/head_zero.json``. A head without that file is never powered: with
the wrong sign it would drive into a stop.

The motors run Damiao's force-position mode: the motor closes a position loop
with a torque ceiling (:attr:`HeadConfig.max_torque`), so gravity doesn't make
the tilt sag and a blocked head pushes no harder than that. Every motor is
armed with the loss-of-comms alarm, so it lets go by itself when this process
dies.

:class:`Head` runs its own thread and event loop, so any thread may call its
latched command interface, and the arms' control loop never waits on it.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import threading
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, NamedTuple, TypeVar

from ..constants import CAN_HEAD
from ..motor.bus import CanBus
from ..motor.damiao import DamiaoMotor
from ..motor.types import ControlMode, MotorStatus

_logger = logging.getLogger(__name__)

AXES = ("pan", "tilt")
MOTOR_IDS: dict[str, int] = {"pan": 0x01, "tilt": 0x02}
# Joint names used wherever the head's angles are broadcast or recorded.
JOINT_NAMES: dict[str, str] = {"pan": "head_pan_0", "tilt": "head_tilt_0"}

# Mechanical travel from straight ahead and level, in degrees (from CAD).
STOPS_DEG: dict[str, tuple[float, float]] = {
    "pan": (-80.0, 80.0),
    "tilt": (-60.0, 40.0),
}
# The stop each encoder zero is set against. Tilt uses the lower one, which the
# head's own weight holds it on.
ZERO_STOP_DEG: dict[str, float] = {"pan": 80.0, "tilt": -60.0}

# How far past a stop a reading may be before it can't come from this zero.
_PLAUSIBLE_MARGIN_RAD = math.radians(8.0)
# The operator facing more than this away from straight ahead (they turned
# around) leaves the pan where it is, instead of swinging it across.
_BEHIND_RAD = math.radians(150.0)
# Yaw is undefined looking straight up or down.
_STEEP_PITCH_RAD = math.radians(75.0)
# Seconds without a reply before a motor counts as gone.
_SILENT_S = 0.5
# A held jog that hasn't been repeated for this long has been let go (s).
_JOG_TIMEOUT_S = 0.25
_START_TIMEOUT_S = 15.0
# Longest a shutdown spends returning the head to straight ahead.
_PARK_TIMEOUT_S = 3.0
_PARKED_RAD = math.radians(2.0)
# How often the angles are read while the motors are off.
_WATCH_HZ = 20.0
# Damiao register 9 counts the loss-of-comms alarm in 50 us ticks.
_TIMEOUT_REGISTER = 9
_TIMEOUT_TICKS_PER_MS = 20

_SYS_NET = Path("/sys/class/net")

ZERO_FILE_NAME = "head_zero.json"
_ZERO_FORMAT = "almond-head-zero"

ZERO_COMMAND = "axol motor.set-zero-pos --head --guided"


class HeadError(RuntimeError):
    """The head can't start or stopped working. The text is for the operator."""


class HeadAngles(NamedTuple):
    """A pan and tilt in radians: positive is left and up."""

    pan: float
    tilt: float


STRAIGHT_AHEAD = HeadAngles(0.0, 0.0)


@dataclass
class HeadConfig:
    """Configuration for the motorized head.

    Attributes:
        enabled:         Use the head when it is attached. Whether a robot has
                         one is detected (:func:`detect_head`), not configured.
                         Off leaves its motors unpowered.
        channel:         SocketCAN interface of the head's bus.
        follow:          Turn the head with the operator's headset when a VR
                         session starts. Also a live setting. Off keeps the
                         head looking straight ahead.
        pan_min_deg:     Soft limit to the right, in degrees.
        pan_max_deg:     Soft limit to the left, in degrees.
        tilt_min_deg:    Soft limit looking down, in degrees.
        tilt_max_deg:    Soft limit looking up, in degrees.
        max_speed:       Fastest the head follows the headset, in deg/s.
        return_speed:    Speed of a return to straight ahead, in deg/s.
        jog_speed:       Speed of a held jog, in deg/s.
        max_accel:       Acceleration limit of every move, in deg/s².
        smoothing:       Time constant in seconds of the follow filter. Higher
                         is smoother and later.
        max_torque:      Most torque either motor pushes with, in Nm.
        frequency:       Command rate in Hz.
        can_timeout_ms:  Damiao loss-of-comms alarm written to both motors
                         (RAM only). A motor that gets no command this long
                         turns itself off.
        simulate:        Simulate a head in a sim run.
    """

    enabled: bool = True
    channel: str = CAN_HEAD
    follow: bool = True
    pan_min_deg: float = -75.0
    pan_max_deg: float = 75.0
    tilt_min_deg: float = -55.0
    tilt_max_deg: float = 35.0
    max_speed: float = 180.0
    return_speed: float = 60.0
    jog_speed: float = 40.0
    max_accel: float = 900.0
    smoothing: float = 0.06
    max_torque: float = 2.0
    frequency: float = 100.0
    can_timeout_ms: float = 300.0
    simulate: bool = False

    def limits(self, axis: str) -> tuple[float, float]:
        """``(low, high)`` soft limits of ``axis`` in radians."""
        low, high = (
            (self.pan_min_deg, self.pan_max_deg)
            if axis == "pan"
            else (self.tilt_min_deg, self.tilt_max_deg)
        )
        return math.radians(low), math.radians(high)

    def clamp(self, pan: float, tilt: float) -> HeadAngles:
        """The nearest angles inside the soft limits."""
        values = []
        for axis, value in zip(AXES, (pan, tilt), strict=True):
            low, high = self.limits(axis)
            values.append(min(high, max(low, float(value))))
        return HeadAngles(*values)

    def validate(self) -> None:
        """Raise ``ValueError`` for settings the head can't run with."""
        for axis in AXES:
            low, high = (math.degrees(v) for v in self.limits(axis))
            stop_low, stop_high = STOPS_DEG[axis]
            if not stop_low < low < 0.0 < high < stop_high:
                raise ValueError(
                    f"The head's {axis} limits must lie either side of 0 and inside "
                    f"its stops ({stop_low:g} to {stop_high:g} degrees)."
                )
        for name in (
            "max_speed",
            "return_speed",
            "jog_speed",
            "max_accel",
            "smoothing",
            "max_torque",
            "frequency",
        ):
            value = getattr(self, name)
            if not (math.isfinite(value) and value > 0):
                raise ValueError(f"The head's {name} must be above 0.")
        # Two missed ticks must not trip the alarm.
        if self.can_timeout_ms < 3000.0 / self.frequency:
            raise ValueError(
                "The head's can_timeout_ms must be at least three command periods."
            )


# -- zeroing record ----------------------------------------------------------


@dataclass(frozen=True)
class AxisZero:
    """How one motor's reading maps to the head's frame."""

    sign: int  # +1 when the motor counts the way the axis is positive
    zeroed_at: str = ""
    reading_before_rad: float | None = None

    def to_public(self, axis: str, reading: float) -> float:
        return math.radians(ZERO_STOP_DEG[axis]) + self.sign * reading

    def to_motor(self, axis: str, angle: float) -> float:
        return self.sign * (angle - math.radians(ZERO_STOP_DEG[axis]))


def zero_path() -> Path:
    """``~/.almond/head_zero.json`` (under ``ALMOND_HOME`` when it is set)."""
    from ..utils.paths import almond_path

    return almond_path(ZERO_FILE_NAME)


def load_zero(path: Path | None = None) -> dict[str, AxisZero]:
    """The zeroed axes. Empty when the head was never zeroed on this robot."""
    path = path or zero_path()
    try:
        doc = json.loads(path.read_text())
    except FileNotFoundError:
        return {}
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HeadError(
            f"{path} can't be read ({exc}). Zero the head again: {ZERO_COMMAND}"
        ) from None
    if not isinstance(doc, Mapping) or doc.get("format") != _ZERO_FORMAT:
        raise HeadError(f"{path} is not a head zero. Zero the head: {ZERO_COMMAND}")
    out: dict[str, AxisZero] = {}
    for axis in AXES:
        entry = doc.get(axis)
        if isinstance(entry, Mapping) and entry.get("sign") in (1, -1):
            out[axis] = AxisZero(
                sign=int(entry["sign"]),
                zeroed_at=str(entry.get("zeroed_at") or ""),
                reading_before_rad=entry.get("reading_before_rad"),
            )
    return out


def save_zero(axis: str, zero: AxisZero, path: Path | None = None) -> None:
    """Record that ``axis`` was zeroed, keeping the other axis's entry."""
    path = path or zero_path()
    try:
        zeros = load_zero(path)
    except HeadError:
        zeros = {}
    zeros[axis] = zero
    doc: dict[str, Any] = {"format": _ZERO_FORMAT, "version": 1}
    for name, entry in zeros.items():
        doc[name] = {
            "motor_id": MOTOR_IDS[name],
            "end_stop_deg": ZERO_STOP_DEG[name],
            "sign": entry.sign,
            "zeroed_at": entry.zeroed_at,
            "reading_before_rad": entry.reading_before_rad,
        }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(json.dumps(doc, indent=2) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    try:
        from ..utils.paths import adopt_state_file

        adopt_state_file(path)
    except Exception:  # noqa: BLE001 - ownership is a convenience
        pass


def now_text() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


# -- detection ---------------------------------------------------------------

_T = TypeVar("_T")


def _run_blocking(work: Callable[[], Awaitable[_T]]) -> _T:
    """Run a coroutine to completion from any thread, event loop or not."""
    result: list[_T] = []
    failure: list[BaseException] = []

    async def main() -> None:
        result.append(await work())

    def target() -> None:
        try:
            asyncio.run(main())
        except BaseException as exc:  # noqa: BLE001 - re-raised below
            failure.append(exc)

    thread = threading.Thread(target=target, name="axol-head-query", daemon=True)
    thread.start()
    thread.join()
    if failure:
        raise failure[0]
    return result[0]


def _iface_up(channel: str) -> bool:
    try:
        return bool(int((_SYS_NET / channel / "flags").read_text(), 16) & 1)
    except (OSError, ValueError):
        return False


def make_motor(bus: CanBus, axis: str) -> DamiaoMotor:
    """The driver of the ``axis`` motor. Its ID alone would mean an arm joint."""
    motor_id = MOTOR_IDS[axis]
    return DamiaoMotor(bus, motor_id, 0x10 + motor_id)


async def _query(channel: str) -> dict[str, dict[str, Any]]:
    """Ask both motors for one feedback frame. Nothing is powered or moved."""
    out: dict[str, dict[str, Any]] = {}
    async with CanBus(channel, publishes_stall=False, quiet=True) as bus:
        motors = {axis: make_motor(bus, axis) for axis in AXES}

        async def ask(axis: str) -> None:
            motor = motors[axis]
            try:
                feedback = await motor._request_feedback(timeout=0.05, attempts=3)
            except Exception:  # noqa: BLE001 - silent is an answer here
                return
            out[axis] = {
                "reading": feedback.position,
                "status": motor.last_status,
                "temperature": max(feedback.t_mos, feedback.t_rotor),
            }

        await asyncio.gather(*(ask(axis) for axis in AXES))
    return out


def query_motors(channel: str = CAN_HEAD) -> dict[str, dict[str, Any]]:
    """Which head motors answer on ``channel``, with their raw readings."""
    if not _iface_up(channel):
        return {}
    try:
        return _run_blocking(lambda: _query(channel))
    except Exception as exc:  # noqa: BLE001 - a dead bus has no head on it
        _logger.debug("head: %s can't be queried: %s", channel, exc)
        return {}


def detect_head(cfg: HeadConfig) -> HeadConfig | None:
    """``cfg`` when a head is attached and switched on, else ``None``.

    The interface alone doesn't say: an Almond CAN Hub rev 2 has a head bus
    whether or not a head is plugged into it. So this asks the two motors,
    which takes a fraction of a second and moves nothing.
    """
    if not cfg.enabled or not (_SYS_NET / cfg.channel).exists():
        return None
    found = query_motors(cfg.channel)
    if not found:
        _logger.info("head: no motors answer on %s, running without it", cfg.channel)
        return None
    missing = [axis for axis in AXES if axis not in found]
    if missing:
        _logger.warning(
            "head: the %s motor (CAN ID %#04x) doesn't answer on %s, running "
            "without the head. Check its cable.",
            missing[0],
            MOTOR_IDS[missing[0]],
            cfg.channel,
        )
        return None
    return replace(cfg)


# -- motion ------------------------------------------------------------------


class AxisProfile:
    """One axis's setpoint: a smoothed, speed- and acceleration-limited chase."""

    def __init__(self, position: float, max_accel: float, smoothing: float) -> None:
        self.position = position
        self.velocity = 0.0
        self._accel = max_accel
        self._tau = smoothing

    def step(self, target: float, max_speed: float, dt: float) -> float:
        error = target - self.position
        # The exponential approach, capped by the speed that can still be
        # braked off within the remaining distance.
        speed = min(
            abs(error) / self._tau,
            math.sqrt(2.0 * 0.8 * self._accel * abs(error)),
            max_speed,
        )
        wanted = math.copysign(speed, error)
        change = self._accel * dt
        self.velocity += min(change, max(-change, wanted - self.velocity))
        self.position += self.velocity * dt
        if (target - self.position) * error <= 0.0 and abs(self.velocity) <= 2 * change:
            self.position, self.velocity = target, 0.0
        return self.position


def headset_angles(quaternion: Any) -> tuple[float, float]:
    """``(yaw, pitch)`` of a WebXR head orientation, positive left and up.

    WebXR looks along -Z with +Y up.
    """
    x, y, z, w = quaternion.x, quaternion.y, quaternion.z, quaternion.w
    fx = -2.0 * (x * z + w * y)
    fy = -2.0 * (y * z - w * x)
    fz = -(1.0 - 2.0 * (x * x + y * y))
    return math.atan2(-fx, -fz), math.asin(min(1.0, max(-1.0, fy)))


def _wrap(angle: float) -> float:
    return math.remainder(angle, math.tau)


@dataclass(frozen=True)
class HeadSample:
    """One reading of both motors.

    ``at`` is on the :func:`time.monotonic` clock, 0 before the first reading.
    """

    pan: float = 0.0
    tilt: float = 0.0
    pan_velocity: float = 0.0
    tilt_velocity: float = 0.0
    pan_torque: float = 0.0
    tilt_torque: float = 0.0
    at: float = 0.0


@dataclass(frozen=True)
class HeadCommand:
    """The latest setpoint sent to the motors. ``at`` is monotonic."""

    id: int
    at: float
    pan: float
    tilt: float


class Head:
    """The pan/tilt head behind a latched, thread-safe command interface.

    Example::

        from almond_axol.robot.head import Head, HeadConfig, detect_head

        cfg = detect_head(HeadConfig())
        if cfg is not None:
            with Head(cfg) as head:
                head.set_target(pan=0.5, tilt=-0.2)
                time.sleep(1)
                print(head.position)

    Starting powers the motors where they are and then turns the head to
    straight ahead. Stopping returns it there before the power comes off.
    """

    simulated = False

    def __init__(self, config: HeadConfig | None = None) -> None:
        """
        Args:
            config: Settings. ``None`` uses this robot's shared ``head``
                    settings (``~/.almond/settings.json``).
        """
        if config is None:
            from ..settings import shared_config

            config = shared_config(HeadConfig, "teleop", "head")
        config.validate()
        self._config = config
        self._lock = threading.Lock()
        self._target = STRAIGHT_AHEAD
        self._speed = math.radians(config.return_speed)
        self._jog = (0.0, 0.0)
        self._jog_at = -math.inf
        self._jogging = False
        self._sample = HeadSample()
        # The motors' feedback behind the sample, to tell a new reply apart.
        self._seen: tuple[object, object] = (None, None)
        self._command: HeadCommand | None = None
        self._fault: str | None = None
        self._following = bool(config.follow)
        self._neutral_yaw: float | None = None
        self._last_frame: object | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._start_error: BaseException | None = None
        # Reads the angles while the motors are off (see watch).
        self._watcher: threading.Thread | None = None
        self._watch_stop = threading.Event()

    # -- state --------------------------------------------------------------

    @property
    def config(self) -> HeadConfig:
        return self._config

    @property
    def running(self) -> bool:
        """True while the motors are powered and following their target."""
        thread = self._thread
        return (
            thread is not None
            and thread.is_alive()
            and self._ready.is_set()
            and self._fault is None
        )

    @property
    def watching(self) -> bool:
        """True while the motors are off and their angles are read (:meth:`watch`)."""
        return self._watcher is not None and self._sample.at > 0.0

    @property
    def fault(self) -> str | None:
        """Why the head stopped, or ``None`` while it works."""
        return self._fault

    @property
    def sample(self) -> HeadSample:
        """The latest reading of both motors."""
        return self._sample

    @property
    def position(self) -> HeadAngles:
        """The measured pan and tilt in radians."""
        sample = self._sample
        return HeadAngles(sample.pan, sample.tilt)

    @property
    def target(self) -> HeadAngles:
        """Where the head is going, in radians."""
        with self._lock:
            return self._target

    @property
    def latest_command(self) -> HeadCommand | None:
        """The latest setpoint sent to the motors."""
        return self._command

    @property
    def follow(self) -> bool:
        """Whether the head turns with the headset."""
        return self._following

    def set_follow(self, follow: bool) -> None:
        """Start or stop following the headset. Off looks straight ahead."""
        self._following = bool(follow)
        if not follow:
            self.look_forward()

    def joints(self) -> dict[str, float]:
        """The measured angles by joint name, for the 3D views."""
        position = self.position
        return {JOINT_NAMES["pan"]: position.pan, JOINT_NAMES["tilt"]: position.tilt}

    # -- commands (any thread) ------------------------------------------------

    def set_target(
        self, pan: float, tilt: float, *, speed: float | None = None
    ) -> None:
        """Turn the head to ``pan`` and ``tilt`` (rad), inside the soft limits.

        Args:
            pan:   Positive to the left.
            tilt:  Positive up.
            speed: Top speed in rad/s. ``None`` uses ``config.max_speed``.
        """
        if not (math.isfinite(pan) and math.isfinite(tilt)):
            raise ValueError("Head angles must be finite numbers.")
        top = math.radians(self._config.max_speed)
        if speed is not None:
            if not (math.isfinite(speed) and speed > 0):
                raise ValueError("The head speed must be above 0.")
            top = min(top, speed)
        target = self._config.clamp(pan, tilt)
        with self._lock:
            self._target = target
            self._speed = top
            self._jog = (0.0, 0.0)
            self._jogging = False

    def look_forward(self) -> None:
        """Turn the head back to straight ahead and level."""
        self.set_target(*STRAIGHT_AHEAD, speed=math.radians(self._config.return_speed))

    def jog(self, pan: float, tilt: float) -> None:
        """Turn while held: -1 to 1 of ``config.jog_speed`` per axis.

        Send it again at least every 0.25 s. The head stops when the calls do.
        """
        if not (math.isfinite(pan) and math.isfinite(tilt)):
            raise ValueError("Head jogs must be finite numbers.")
        with self._lock:
            self._jog = (max(-1.0, min(1.0, pan)), max(-1.0, min(1.0, tilt)))
            self._jog_at = time.monotonic()
            self._jogging = self._jogging or any(self._jog)

    def apply_vr_frame(self, frame: Any, *, resetting: bool = False) -> None:
        """Turn the head with the headset pose in a :class:`~almond_axol.vr.models.VRFrame`.

        Straight ahead is where the head camera's screen rests in front of the
        operator (``frame.head_neutral_yaw`` and ``head_neutral_pitch``). When
        the headset doesn't say, it is the way they first faced, and level. While the arms
        return to rest the head looks straight ahead. Frames without a head
        pose change nothing, so a head holds still when the headset goes quiet.
        """
        if frame is self._last_frame:
            return
        self._last_frame = frame
        if not self._following:
            return
        if resetting or frame.reset:
            self.look_forward()
            return
        pose = getattr(frame, "head", None)
        if pose is None:
            return
        yaw, pitch = headset_angles(pose.quaternion)
        neutral = getattr(frame, "head_neutral_yaw", None)
        if neutral is None:
            if self._neutral_yaw is None:
                self._neutral_yaw = yaw
            neutral = self._neutral_yaw
        pan = _wrap(yaw - neutral)
        if abs(pan) > _BEHIND_RAD or abs(pitch) > _STEEP_PITCH_RAD:
            pan = self.target.pan
        self.set_target(
            pan, pitch - (getattr(frame, "head_neutral_pitch", None) or 0.0)
        )

    # -- lifecycle ------------------------------------------------------------

    def start(self) -> None:
        """Power the motors and turn the head to straight ahead. Blocking.

        Raises :class:`HeadError` when a motor doesn't answer, reports a fault
        or was never zeroed.
        """
        if self._thread is not None and self._thread.is_alive():
            return
        self._end_watch()
        self._stop.clear()
        self._ready.clear()
        self._start_error = None
        self._fault = None
        self._thread = threading.Thread(
            target=self._thread_main, name="axol-head", daemon=True
        )
        self._thread.start()
        if not self._ready.wait(_START_TIMEOUT_S):
            self._stop.set()
            raise HeadError("The head did not start. Check its power and cable.")
        if self._start_error is not None:
            self._thread.join(2.0)
            error, self._start_error = self._start_error, None
            if isinstance(error, HeadError):
                raise error
            raise HeadError(f"The head did not start: {error}") from error

    def stop(self) -> None:
        """Return the head to straight ahead, then take its power off. Blocking."""
        self._end_watch()
        self._stop.set()
        thread = self._thread
        if thread is None:
            return
        thread.join(_PARK_TIMEOUT_S + 5.0)
        if thread.is_alive():
            raise HeadError("The head did not shut down. Its CAN bus may be stuck.")
        self._thread = None

    def watch(self) -> None:
        """With the motors off, keep reading where the head is.

        Nothing is powered or moved: the head can be turned by hand, and
        :attr:`position` follows it. Does nothing while the head runs, or when
        it was never zeroed. :meth:`start` and :meth:`stop` end it.
        """
        if self._watcher is not None or (
            self._thread is not None and self._thread.is_alive()
        ):
            return
        try:
            zeros = load_zero()
        except HeadError as exc:
            _logger.warning("head: its angles can't be read. %s", exc)
            return
        if any(axis not in zeros for axis in AXES):
            return
        self._watch_stop.clear()
        self._watcher = threading.Thread(
            target=self._watch_main, args=(zeros,), name="axol-head-watch", daemon=True
        )
        self._watcher.start()

    def _end_watch(self) -> None:
        watcher, self._watcher = self._watcher, None
        if watcher is None:
            return
        self._watch_stop.set()
        watcher.join(3.0)
        if watcher.is_alive():
            raise HeadError("The head's CAN bus is stuck. Check the head's cable.")

    def _watch_main(self, zeros: dict[str, AxisZero]) -> None:
        while not self._watch_stop.is_set():
            try:
                asyncio.run(self._watch(zeros))
            except Exception as exc:  # noqa: BLE001 - retried until stopped
                _logger.debug("head: can't be read: %s", exc)
            self._watch_stop.wait(1.0)

    async def _watch(self, zeros: dict[str, AxisZero]) -> None:
        async with CanBus(
            self._config.channel, publishes_stall=False, quiet=True
        ) as bus:
            motors = {axis: make_motor(bus, axis) for axis in AXES}
            for motor in motors.values():
                await motor._read_limits()
            while not self._watch_stop.is_set():
                for motor in motors.values():
                    await motor._request_feedback(timeout=0.05, attempts=2)
                self._take_sample(motors, zeros)
                await asyncio.sleep(1.0 / _WATCH_HZ)

    async def enable(self) -> None:
        """:meth:`start` for async callers."""
        await asyncio.to_thread(self.start)

    async def disable(self) -> None:
        """:meth:`stop` for async callers."""
        await asyncio.to_thread(self.stop)

    def __enter__(self) -> Head:
        self.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.stop()

    async def __aenter__(self) -> Head:
        await self.enable()
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.disable()

    # -- control thread --------------------------------------------------------

    def _thread_main(self) -> None:
        try:
            asyncio.run(self._session())
        except BaseException as exc:  # noqa: BLE001 - reported to the caller
            if not self._ready.is_set():
                self._start_error = exc
            else:
                self._set_fault(str(exc) or type(exc).__name__)
        finally:
            self._ready.set()

    def _set_fault(self, reason: str) -> None:
        if self._fault is None:
            self._fault = reason
            _logger.error("head: stopped: %s", reason)

    def _advance(self, profiles: dict[str, AxisProfile], dt: float) -> HeadAngles:
        """Move the setpoint one tick toward the latest command."""
        config = self._config
        now = time.monotonic()
        with self._lock:
            if self._jogging:
                if now - self._jog_at > _JOG_TIMEOUT_S or not any(self._jog):
                    # Released, or the page went away: stop where it is.
                    self._jogging = False
                    self._jog = (0.0, 0.0)
                    self._target = config.clamp(
                        profiles["pan"].position, profiles["tilt"].position
                    )
                else:
                    step = math.radians(config.jog_speed) * dt
                    self._target = config.clamp(
                        self._target.pan + self._jog[0] * step,
                        self._target.tilt + self._jog[1] * step,
                    )
                    self._speed = math.radians(config.max_speed)
            target, speed = self._target, self._speed
        return HeadAngles(
            profiles["pan"].step(target.pan, speed, dt),
            profiles["tilt"].step(target.tilt, speed, dt),
        )

    def _profiles(self, position: HeadAngles) -> dict[str, AxisProfile]:
        accel = math.radians(self._config.max_accel)
        return {
            axis: AxisProfile(value, accel, self._config.smoothing)
            for axis, value in zip(AXES, position, strict=True)
        }

    def _note_command(self, setpoint: HeadAngles) -> None:
        previous = self._command
        self._command = HeadCommand(
            1 if previous is None else previous.id + 1, time.monotonic(), *setpoint
        )

    async def _drive(
        self,
        position: HeadAngles,
        exchange: Callable[[HeadAngles], Awaitable[HeadAngles | None]],
    ) -> None:
        """Run the command loop until stopped, then return to straight ahead.

        ``exchange`` sends a setpoint. It returns the measured angles when the
        motors had to be powered again, so the setpoint restarts from there.
        """
        profiles = self._profiles(position)
        self.look_forward()
        self._ready.set()
        period = 1.0 / self._config.frequency
        last = time.monotonic()
        parking_until: float | None = None
        while True:
            started = time.monotonic()
            # A late tick never makes the setpoint jump.
            dt = min(started - last, 3.0 * period)
            last = started
            if self._stop.is_set():
                if parking_until is None:
                    parking_until = started + _PARK_TIMEOUT_S
                self.look_forward()
                parked = all(abs(p.position) < _PARKED_RAD for p in profiles.values())
                if parked or started >= parking_until:
                    return
            setpoint = self._advance(profiles, dt)
            restarted = await exchange(setpoint)
            self._note_command(setpoint)
            if restarted is not None:
                profiles = self._profiles(restarted)
            await asyncio.sleep(max(0.0, period - (time.monotonic() - started)))

    async def _session(self) -> None:
        config = self._config
        zeros = load_zero()
        missing = [axis for axis in AXES if axis not in zeros]
        if missing:
            raise HeadError(
                f"The head's {' and '.join(missing)} zero was never set. "
                f"Run `{ZERO_COMMAND}`, or use Set zero position in Diagnostics."
            )
        # A dead head bus must not read as the arms' e-stop, so the stall stays
        # out of the process-wide record.
        async with CanBus(config.channel, publishes_stall=False) as bus:
            motors = {axis: make_motor(bus, axis) for axis in AXES}
            powered = False
            try:
                position = await self._read_start(motors, zeros)
                # From here even a failed bring-up has to end with them off.
                powered = True
                for axis in AXES:
                    await self._power(motors[axis])
                heard = time.monotonic()

                async def exchange(setpoint: HeadAngles) -> HeadAngles | None:
                    nonlocal heard
                    fresh = self._take_sample(motors, zeros)
                    now = time.monotonic()
                    if fresh:
                        heard = now
                    elif now - heard > _SILENT_S:
                        raise HeadError(
                            "A head motor stopped answering. Check the head's cable."
                        )
                    restarted = await self._recover(motors)
                    if restarted:
                        self._take_sample(motors, zeros)
                        setpoint = self.position
                    for axis, angle in zip(AXES, setpoint, strict=True):
                        await motors[axis].set_position_force(
                            zeros[axis].to_motor(axis, angle),
                            # Room to catch up with the setpoint.
                            math.radians(config.max_speed) * 1.5,
                            config.max_torque,
                        )
                    return self.position if restarted else None

                await self._drive(position, exchange)
            finally:
                if powered:
                    await self._power_off(motors)

    async def _read_start(
        self, motors: dict[str, DamiaoMotor], zeros: dict[str, AxisZero]
    ) -> HeadAngles:
        """The measured angles before power, refused when they can't be right."""
        angles: dict[str, float] = {}
        for axis in AXES:
            motor = motors[axis]
            await motor._read_limits()
            angle = zeros[axis].to_public(axis, await motor.get_position())
            low, high = (math.radians(v) for v in STOPS_DEG[axis])
            if not low - _PLAUSIBLE_MARGIN_RAD <= angle <= high + _PLAUSIBLE_MARGIN_RAD:
                raise HeadError(
                    f"The head's {axis} reads {math.degrees(angle):.0f} degrees, which "
                    "is outside its travel. If you zeroed it, power-cycle Axol so the "
                    f"zero takes effect. Otherwise zero it again: {ZERO_COMMAND}"
                )
            angles[axis] = angle
        position = HeadAngles(angles["pan"], angles["tilt"])
        self._sample = HeadSample(*position, at=time.monotonic())
        return position

    async def _power(self, motor: DamiaoMotor) -> None:
        # The alarm and the mode go in before the enable, so the motor never
        # holds torque without them.
        ticks = round(self._config.can_timeout_ms * _TIMEOUT_TICKS_PER_MS)
        await motor.clear_errors()
        await motor._write_register(_TIMEOUT_REGISTER, ticks)
        stored = await motor._read_register(_TIMEOUT_REGISTER)
        if int(stored) != ticks:
            raise HeadError(
                "A head motor did not accept its safety timeout. Try again."
            )
        await motor.set_control_mode(ControlMode.POSITION_FORCE)
        await motor.enable()
        # The reply also replaces the feedback cached before the enable, which
        # still says disabled.
        if not await motor.is_holding():
            status = motor.last_status or MotorStatus.UNKNOWN
            raise HeadError(
                f"A head motor did not turn on ({status.value}). Power-cycle Axol, "
                "then start again."
            )

    async def _recover(self, motors: dict[str, DamiaoMotor]) -> bool:
        """Power motors again after the loss-of-comms alarm. Raise on a fault."""
        statuses = {axis: motors[axis].last_status for axis in AXES}
        for axis, status in statuses.items():
            if status not in (MotorStatus.OK, MotorStatus.LOST_COMM, None):
                raise HeadError(
                    f"The head's {axis} motor reports {status.value}. Let it cool or "
                    "power-cycle Axol, then start again."
                )
        lost = [axis for axis, s in statuses.items() if s is MotorStatus.LOST_COMM]
        for axis in lost:
            _logger.warning("head: %s lost its commands for a moment, resuming", axis)
            await self._power(motors[axis])
        if lost:
            await asyncio.gather(*(motors[axis].get_position() for axis in AXES))
        return bool(lost)

    def _take_sample(
        self, motors: dict[str, DamiaoMotor], zeros: dict[str, AxisZero]
    ) -> bool:
        """Publish the newest feedback. False when a motor sent none since last."""
        feedback = {axis: motors[axis]._feedback for axis in AXES}
        pan, tilt = feedback["pan"], feedback["tilt"]
        if pan is None or tilt is None:
            return False
        if pan is self._seen[0] or tilt is self._seen[1]:
            return False
        self._seen = (pan, tilt)
        self._sample = HeadSample(
            pan=zeros["pan"].to_public("pan", pan.position),
            tilt=zeros["tilt"].to_public("tilt", tilt.position),
            pan_velocity=zeros["pan"].sign * pan.velocity,
            tilt_velocity=zeros["tilt"].sign * tilt.velocity,
            pan_torque=zeros["pan"].sign * pan.torque,
            tilt_torque=zeros["tilt"].sign * tilt.torque,
            at=time.monotonic(),
        )
        return True

    async def _power_off(self, motors: dict[str, DamiaoMotor]) -> None:
        for axis, motor in motors.items():
            try:
                await motor.disable()
            except Exception as exc:  # noqa: BLE001 - the alarm turns it off too
                _logger.warning(
                    "head: the %s motor did not confirm it is off (%s). It turns "
                    "itself off when its commands stop.",
                    axis,
                    exc,
                )


class SimHead(Head):
    """A head that follows its setpoint perfectly and touches no hardware."""

    simulated = True

    def watch(self) -> None:
        self._sample = HeadSample(*self.position, at=time.monotonic())

    @property
    def watching(self) -> bool:
        return self._sample.at > 0.0 and not self.running

    async def _session(self) -> None:
        async def exchange(setpoint: HeadAngles) -> None:
            self._sample = HeadSample(*setpoint, at=time.monotonic())

        self._sample = HeadSample(at=time.monotonic())
        await self._drive(STRAIGHT_AHEAD, exchange)


def measured_angles(head: Any) -> tuple[float, float] | None:
    """Where ``head`` looks as its motors read it: ``(pan, tilt)`` in radians,
    or None without a head or a reading. The motors may be off."""
    if head is None or not (head.running or getattr(head, "watching", False)):
        return None
    position = head.position
    return position.pan, position.tilt


def head_for_session(cfg: HeadConfig, *, sim: bool = False) -> Head | None:
    """The head a session should run, not yet started, or ``None``."""
    if sim:
        return SimHead(cfg) if cfg.enabled and cfg.simulate else None
    detected = detect_head(cfg)
    return Head(detected) if detected is not None else None


def hold_straight_ahead(cfg: HeadConfig) -> Head | None:
    """Start the head looking straight ahead, for a run nothing else moves it in.

    Policies and replays use it, so the head camera sees the scene from the
    same angle every time. Blocking. A head that won't start is reported and
    left out. Pass the result to :func:`release` when the run ends.
    """
    head = head_for_session(replace(cfg, follow=False))
    if head is None:
        return None
    try:
        head.start()
    except HeadError as exc:
        _logger.warning("Running without the head. %s", exc)
        return None
    return head


def release(head: Head | None) -> None:
    """Stop a head from :func:`hold_straight_ahead`. Never raises."""
    if head is None:
        return
    try:
        head.stop()
    except Exception:  # noqa: BLE001 - the arms' teardown must still run
        _logger.exception("head shutdown failed")


async def enable_or_warn(head: Head | None) -> Head | None:
    """Start ``head`` for a session that can run without it.

    A head that won't start is reported and dropped, so the arms still work.
    """
    if head is None:
        return None
    try:
        await head.enable()
    except HeadError as exc:
        _logger.warning("Running without the head. %s", exc)
        return None
    return head
