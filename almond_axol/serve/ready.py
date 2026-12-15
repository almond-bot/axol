"""Keeps Axol connected for as long as ``axol serve`` runs as the service.

The Teleop page shows the robot's motors before anything runs, and its
**Motors** switch turns them on. Both need the idle links up: the CAN adapters
identified, Axol connected and surveyed, Jelly's wheels and lift connected.
:class:`ReadyKeeper` is the supervisor that gets the links there and keeps
them there with no browser open. Whenever nothing else owns the hardware it
runs those steps, then tries again (with a growing delay) when one fails.

It never turns the motors on. The idle links only read the motors, and
starting Teleop, which enables them, is an operator's action on the page
(``POST /api/op/start``). Nothing here starts an operation, at boot or after a
run ends.

The keeper owns the *decisions* only. Everything it reads and drives comes in
through :class:`ReadyHooks`, which ``serve/app.py`` builds from the same
endpoint coroutines an operator's own requests run, so every reservation and
discovery rule applies to the keeper exactly as it does to a person pressing
the buttons. That also keeps this module free of FastAPI and testable with
plain fakes.

It stands aside for an update, a setup or diagnostics session, the
hardware-cleanup lockout and any running operation.

An operator's Start asks for the same steps, with the keeper on or off, so a
page never has to connect the hardware itself (:meth:`ReadyKeeper.prepare`).
:attr:`ReadyKeeper.lock` keeps that Start and the keeper's attempt from
running at once.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Literal

_logger = logging.getLogger(__name__)

# How often the keeper looks at the robot.
TICK_S = 2.0
# How long a successful check lasts. The idle links reopen a bus that went
# quiet by themselves, so this only has to catch a link that closed.
CHECK_S = 6.0
# Wait after a failed attempt: doubles from the first value up to the second,
# so an unpowered robot is not probed in a tight loop yet connects soon after
# its power comes on.
RETRY_MIN_S = 5.0
RETRY_MAX_S = 30.0

# The streaming resolution Teleop uses when the saved camera spec has
# streaming switched off. Same value the runner assumes for a spec that never
# named one (``OperationRunner._camera_spec_for_profile``).
DEFAULT_STREAM_RESOLUTION = "SVGA"

# Per-slot ``stream`` values that opt a camera out (``OperationRunner._branch``).
_STREAM_OFF = (False, None, "off", "")

KeepReadyState = Literal["off", "waiting", "connecting", "ready"]
# What a live hardware Teleop is doing, or None when none is running.
TeleopPhase = Literal["starting", "ready", "stopping"]

MSG_LOCKOUT = (
    "The last operation could not confirm that the motors are off. "
    "Press the E-Stop, then release it."
)
MSG_UPDATING = "An update is installing."
MSG_SESSION = "A setup or diagnostics session is running."
MSG_MANTIS = "Mantis is the active device."
MSG_UNEXPECTED = (
    "The Host Computer could not connect the robot. It tries again by itself."
)


def streaming_camera_spec(cameras: dict[str, Any] | None) -> dict[str, Any] | None:
    """``cameras`` with streaming on for every camera that has a serial.

    The saved spec can switch streaming off globally (``stream_resolution:
    "off"``) or per camera (``stream: {slot: false}``); the Teleop page always
    shows the cameras, so a Teleop started without a camera spec of its own
    turns both back on. A stereo camera's eye selection and every recording
    choice are left as saved. The result is a copy for one run: the saved spec
    is not changed.
    """
    if not cameras:
        return cameras
    spec = dict(cameras)
    resolution = str(spec.get("stream_resolution") or "").strip()
    if not resolution or resolution.lower() == "off":
        # The pre-branch ``resolution`` key was the streaming resolution.
        legacy = str(spec.get("resolution") or "").strip()
        spec["stream_resolution"] = (
            legacy if legacy and legacy.lower() != "off" else DEFAULT_STREAM_RESOLUTION
        )
    saved_stream = spec.get("stream")
    stream = dict(saved_stream) if isinstance(saved_stream, dict) else {}
    serials = spec.get("serials")
    for slot, serial in (serials if isinstance(serials, dict) else {}).items():
        if not str(serial or "").strip():
            continue
        if stream.get(slot, True) in _STREAM_OFF:
            stream[slot] = True
    spec["stream"] = stream
    return spec


@dataclass(frozen=True)
class ReadyHooks:
    """What the keeper reads and drives; ``serve/app.py`` supplies the real ones.

    The predicates are cheap, synchronous reads of server state. Each step is
    one of the server's own actions and returns ``None`` when it is done, or
    the reason it could not be, as a short sentence for the operator. No step
    enables a motor.
    """

    # An in-process operation is starting, running or stopping.
    operation_running: Callable[[], bool]
    # A setup or diagnostics subprocess session owns hardware.
    session_active: Callable[[], bool]
    # A software update is in progress.
    updating: Callable[[], bool]
    # The hardware-cleanup lockout reserves the robot.
    lockout: Callable[[], bool]
    # The saved active device: "axol" or "mantis".
    hardware_profile: Callable[[], str]
    # Identify the attached CAN hardware when that is still needed.
    discover: Callable[[], Awaitable[str | None]]
    # Connect the idle Axol link. Refused after a manual Disconnect.
    connect_robot: Callable[[], Awaitable[str | None]]
    # Connect Jelly's wheels and lift where present. Never blocks the arms.
    connect_jelly: Callable[[], Awaitable[None]]


# An attempt that stood aside (an update, another owner of the hardware)
# rather than failed: nothing to report and no delay to add.
_STOOD_ASIDE = object()


class ReadyKeeper:
    """Keeps the idle links connected. See the module docstring."""

    def __init__(
        self,
        hooks: ReadyHooks,
        *,
        enabled: bool = False,
        clock: Callable[[], float] = time.monotonic,
        tick_s: float = TICK_S,
        check_s: float = CHECK_S,
        retry_min_s: float = RETRY_MIN_S,
        retry_max_s: float = RETRY_MAX_S,
    ) -> None:
        self._hooks = hooks
        self._enabled = enabled
        self._clock = clock
        self._tick_s = tick_s
        self._check_s = check_s
        self._retry_min_s = retry_min_s
        self._retry_max_s = retry_max_s
        # Failed attempts in a row, and the earliest time of the next look.
        self._failures = 0
        self._next_at = 0.0
        # Why the last attempt did not leave the hardware connected.
        self._message: str | None = None
        # An attempt has finished (connected or not) since the keeper started.
        self._tried = False
        self._attempting = False
        self._lock = asyncio.Lock()
        self._task: asyncio.Task[None] | None = None

    # -- lifecycle ------------------------------------------------------------

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def lock(self) -> asyncio.Lock:
        """Held across one bring-up and, for a Start, the start that follows.

        The keeper holds it for each attempt. An operator's Start that asks
        for a bring-up holds it across :meth:`prepare` and its own start, so
        the two never connect the hardware twice.
        """
        return self._lock

    def start(self) -> None:
        """Start supervising on the running loop. A disabled keeper stays idle."""
        if not self._enabled or (self._task is not None and not self._task.done()):
            return
        self._task = asyncio.get_running_loop().create_task(
            self._run(), name="keep-ready"
        )

    async def close(self) -> None:
        """Stop supervising. The links it connected stay as they are."""
        task, self._task = self._task, None
        if task is None:
            return
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task

    async def _run(self) -> None:
        while True:
            await self.tick()
            await asyncio.sleep(self._tick_s)

    # -- status -----------------------------------------------------------------

    def status(self) -> dict[str, Any]:
        """The ``keepReady`` object of ``GET /api/op/status``."""
        state: KeepReadyState
        message: str | None = None
        if not self._enabled:
            state = "off"
        else:
            try:
                state, message = self._live_state()
            except Exception:  # noqa: BLE001 - a status poll must not fail
                _logger.exception("keep-ready status failed")
                state, message = "waiting", MSG_UNEXPECTED
        return {"enabled": self._enabled, "state": state, "message": message}

    def _live_state(self) -> tuple[KeepReadyState, str | None]:
        hooks = self._hooks
        locked = hooks.lockout()
        if not locked and hooks.operation_running():
            # The operation has the hardware, so it was connected.
            return "ready", None
        blocker = self._blocker(locked)
        if blocker is not None:
            return "waiting", blocker
        if self._attempting or not self._tried:
            return "connecting", None
        if self._message is not None:
            return "waiting", self._message
        return "ready", None

    def _blocker(self, locked: bool) -> str | None:
        """Why the keeper must not touch the hardware now, or None when it may."""
        hooks = self._hooks
        if locked:
            return MSG_LOCKOUT
        if hooks.updating():
            return MSG_UPDATING
        if hooks.session_active():
            return MSG_SESSION
        if hooks.hardware_profile() == "mantis":
            return MSG_MANTIS
        return None

    # -- the loop body ------------------------------------------------------------

    async def tick(self) -> None:
        """One look at the robot, and one attempt when it is due. Never raises."""
        if not self._enabled:
            return
        try:
            await self._decide()
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - the supervisor must outlive any step
            _logger.exception("keep-ready attempt failed")
            self._attempting = False
            self._tried = True
            self._retry_later(MSG_UNEXPECTED)

    async def _decide(self) -> None:
        hooks = self._hooks
        locked = hooks.lockout()
        # The lockout reports as running too, but nothing runs behind it.
        if not locked and hooks.operation_running():
            # The operation owns the buses and hands the links back when it
            # ends. Look again as soon as it has.
            self._failures = 0
            self._next_at = 0.0
            self._message = None
            return
        if self._blocker(locked) is not None:
            return
        if self._clock() < self._next_at:
            return
        self._attempting = True
        try:
            async with self._lock:
                # An operator's Start may have held the lock and changed
                # everything checked above.
                if self._must_stand_aside():
                    return
                reason = await self._prepare(self._must_stand_aside)
        finally:
            self._attempting = False
        if reason is _STOOD_ASIDE:
            return
        self._tried = True
        if reason is None:
            self._failures = 0
            self._message = None
            self._next_at = self._clock() + self._check_s
            return
        if str(reason) != self._message:
            _logger.info("keep-ready: %s", reason)
        self._retry_later(str(reason))

    async def prepare(self) -> str | None:
        """Get the hardware ready for a run: None, or why it is not.

        Identifies the CAN hardware, connects Axol and waits for its motor
        survey, then connects Jelly. These are the keeper's own steps, for an
        operator's Start to run first whether or not the keeper is enabled.
        The caller holds :attr:`lock` across this and the start that follows.
        """
        reason = await self._prepare(lambda: False)
        return None if reason is None else str(reason)

    async def _prepare(self, stand_aside: Callable[[], bool]) -> object:
        hooks = self._hooks
        for step in (hooks.discover, hooks.connect_robot):
            reason = await step()
            if stand_aside():
                return _STOOD_ASIDE
            if reason is not None:
                return reason
        try:
            await hooks.connect_jelly()
        except Exception:  # noqa: BLE001 - Jelly never keeps the arms from starting
            _logger.warning("keep-ready: Jelly connect failed", exc_info=True)
        return _STOOD_ASIDE if stand_aside() else None

    def _must_stand_aside(self) -> bool:
        """Whether the world changed under an attempt (each step awaits)."""
        hooks = self._hooks
        locked = hooks.lockout()
        return hooks.operation_running() or self._blocker(locked) is not None

    def _retry_later(self, message: str) -> None:
        self._failures += 1
        delay = self._retry_min_s * 2 ** min(self._failures - 1, 16)
        self._next_at = self._clock() + min(delay, self._retry_max_s)
        self._message = message
