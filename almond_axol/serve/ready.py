"""Keeps Teleop running, with the arm motors off, for as long as ``axol serve``
runs as the service.

The Teleop page expects the robot to be usable the moment it opens: the
cameras streaming, the 3D scene and the IK solver running. :class:`ReadyKeeper`
is the supervisor that gets it there and keeps it there with no browser open.
Whenever nothing else owns the hardware it identifies the CAN adapters,
connects Axol and Jelly, and starts Teleop on the hardware with the arm motors
off (``teleop.start_motors`` false), then tries again (with a growing delay)
when any of that fails or the run ends by itself.

It never turns the arm motors on. Teleop only reads the arms while their
motors are off, and the page's **Motors** switch turns them on inside the
running session (``POST /api/teleop/motors``). When a setting Teleop reads
only at start changes (the gripper, the mount, the IK solver, the cameras,
Jelly), the keeper restarts its Teleop while the motors are still off.

Anything else that needs the robot (another operation, an update, a
diagnostics session) stops that idle Teleop first and holds the keeper off
(:meth:`ReadyKeeper.hold_off`); the keeper starts Teleop again once the robot
is free.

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
# Wait after a failed attempt (or a run that ended by itself): doubles from
# the first value up to the second, so an unpowered robot is not probed in a
# tight loop yet comes up soon after its power does.
RETRY_MIN_S = 5.0
RETRY_MAX_S = 30.0
# A run that stays up this long worked: the next failure starts the delay over.
STABLE_RUN_S = 30.0
# After an operator's Stop, how long the keeper waits before it starts Teleop
# again, so a follow-up action (another operation, an update) gets the robot.
RESTART_S = 10.0

# What the keeper starts: Teleop on the hardware with the arm motors off.
# ``sim`` is a per-run field, so it is named here rather than left to a saved
# value.
TELEOP_ARGS: dict[str, Any] = {"sim": False, "teleop.start_motors": False}

# The streaming resolution Teleop uses when the saved camera spec has
# streaming switched off. Same value the runner assumes for a spec that never
# named one (``OperationRunner._camera_spec_for_profile``).
DEFAULT_STREAM_RESOLUTION = "SVGA"

KeepReadyState = Literal["off", "paused", "waiting", "connecting", "starting", "ready"]
# What a live hardware Teleop is doing, or None when none is running.
TeleopPhase = Literal["starting", "ready", "stopping"]

MSG_LOCKOUT = (
    "The last operation could not confirm that the motors are off. "
    "Press the E-Stop, then release it."
)
MSG_UPDATING = "An update is installing. Teleop starts when it finishes."
MSG_SESSION = "A setup or diagnostics session is running. Teleop starts when it ends."
MSG_MANTIS = "Mantis is the active device."
MSG_OTHER_OPERATION = "Another operation is running. Teleop starts when it ends."
MSG_STOPPING = "Teleop is stopping."
MSG_RUN_ENDED = "Teleop stopped. It starts again by itself."
MSG_UNEXPECTED = "Teleop could not start. It tries again by itself."
MSG_PAUSED = "Teleop is stopped. Press Start Teleop to start it again."


def streaming_camera_spec(cameras: dict[str, Any] | None) -> dict[str, Any] | None:
    """``cameras`` with a streaming resolution, for a Teleop started without a
    camera spec of its own.

    The Teleop page always shows the cameras, so where the saved spec
    switches streaming off globally (``stream_resolution: "off"``) the run
    streams at the saved (legacy ``resolution``) or the default resolution.
    The per-camera choices (``stream: {slot: false}``, a stereo camera's eye)
    and every recording choice are left as saved: a camera the operator
    opted out of stays out. The result is a copy for one run: the saved spec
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
    return spec


@dataclass(frozen=True)
class ReadyHooks:
    """What the keeper reads and drives; ``serve/app.py`` supplies the real ones.

    The predicates are cheap, synchronous reads of server state. Each step is
    one of the server's own actions and returns ``None`` when it is done, or
    the reason it could not be, as a short sentence for the operator. No step
    enables an arm motor.
    """

    # An in-process operation is starting, running or stopping.
    operation_running: Callable[[], bool]
    # What the running operation is, when it is Teleop on Axol's hardware.
    teleop_phase: Callable[[], TeleopPhase | None]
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
    # Start Teleop on the hardware with the arm motors off, cameras streaming.
    start_teleop: Callable[[], Awaitable[str | None]]
    # The running Teleop is the keeper's, its arm motors are off, and a
    # setting it reads only at start changed since.
    teleop_stale: Callable[[], bool] = lambda: False
    # Stop that Teleop (the keeper then starts it again with the new
    # settings). Never stops one whose motors are on.
    stop_stale_teleop: Callable[[], Awaitable[None]] | None = None


# An attempt that stood aside (an update, another owner of the hardware)
# rather than failed: nothing to report and no delay to add.
_STOOD_ASIDE = object()


class ReadyKeeper:
    """Keeps Teleop running with the arm motors off. See the module docstring."""

    def __init__(
        self,
        hooks: ReadyHooks,
        *,
        enabled: bool = False,
        clock: Callable[[], float] = time.monotonic,
        tick_s: float = TICK_S,
        retry_min_s: float = RETRY_MIN_S,
        retry_max_s: float = RETRY_MAX_S,
        stable_run_s: float = STABLE_RUN_S,
        restart_s: float = RESTART_S,
    ) -> None:
        self._hooks = hooks
        self._enabled = enabled
        self._clock = clock
        self._tick_s = tick_s
        self._retry_min_s = retry_min_s
        self._retry_max_s = retry_max_s
        self._stable_run_s = stable_run_s
        self._restart_s = restart_s
        # Failed attempts in a row, and the earliest time of the next one.
        self._failures = 0
        self._next_at = 0.0
        # Why the last attempt (or run) did not leave Teleop running.
        self._message: str | None = None
        # When the keeper first saw the current operation running.
        self._running_since: float | None = None
        # The run that is ending was stopped on purpose (note_stop).
        self._stopped = False
        self._attempting = False
        # An operator stopped Teleop to use the robot from a terminal: start
        # nothing until they start it again (resume). Not saved, so a serve
        # restart starts un-paused.
        self._paused = False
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

    # -- others that need the robot -------------------------------------------

    @property
    def paused(self) -> bool:
        return self._paused

    def pause(self) -> None:
        """An operator stopped Teleop: leave the robot alone until resume()."""
        if not self._paused:
            _logger.info("keep-ready: paused until Teleop is started again")
        self._paused = True
        self._stopped = True

    def resume(self) -> None:
        """An operator started something: the keeper looks after Teleop again."""
        if self._paused:
            _logger.info("keep-ready: resumed")
        self._paused = False
        self._failures = 0
        self._message = None

    def hold_off(self, seconds: float) -> None:
        """Start nothing for ``seconds``: something else is taking the robot."""
        self._next_at = max(self._next_at, self._clock() + seconds)

    def note_stop(self) -> None:
        """An operator stopped the running operation: that is not a failure.

        Teleop starts again after :data:`RESTART_S`, so a follow-up action
        (another operation, an update) gets the robot first.
        """
        self._stopped = True
        self.hold_off(self._restart_s)

    # -- status -----------------------------------------------------------------

    def status(self) -> dict[str, Any]:
        """The ``keepReady`` object of ``GET /api/op/status``."""
        state: KeepReadyState
        message: str | None = None
        if not self._enabled:
            state = "off"
        elif self._paused and not self._hooks.operation_running():
            state, message = "paused", MSG_PAUSED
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
            phase = hooks.teleop_phase()
            if phase == "ready":
                return "ready", None
            if phase == "starting":
                return "starting", None
            return "waiting", MSG_STOPPING if phase else MSG_OTHER_OPERATION
        blocker = self._blocker(locked)
        if blocker is not None:
            return "waiting", blocker
        if self._attempting:
            return "connecting", None
        if self._message is not None:
            return "waiting", self._message
        return "starting", None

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
            self._retry_later(MSG_UNEXPECTED)

    async def _decide(self) -> None:
        hooks = self._hooks
        now = self._clock()
        locked = hooks.lockout()
        # The lockout reports as running too, but nothing runs behind it.
        if not locked and hooks.operation_running():
            if self._running_since is None:
                self._running_since = now
            elif now - self._running_since >= self._stable_run_s:
                self._failures = 0
            await self._restart_if_stale()
            return
        if self._running_since is not None:
            ran = now - self._running_since
            self._running_since = None
            if self._stopped:
                # Stopped on purpose: start again after the hold-off.
                self._message = None
            elif ran >= self._stable_run_s:
                # It ended by itself after working (motor power lost, say):
                # start again soon.
                self._failures = 0
                self._message = None
                self.hold_off(self._retry_min_s)
            else:
                # It ended early, again and again: a delay that grows.
                self._retry_later(MSG_RUN_ENDED)
        self._stopped = False
        if self._paused or self._blocker(locked) is not None:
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
                reason = await self._bring_up()
        finally:
            self._attempting = False
        if reason is _STOOD_ASIDE:
            return
        if reason is None:
            # Count the run from here, so one that dies before the next look
            # is still seen to have ended.
            self._running_since = self._clock()
            self._message = None
            return
        if str(reason) != self._message:
            _logger.info("keep-ready: %s", reason)
        self._retry_later(str(reason))

    async def _restart_if_stale(self) -> None:
        """Stop the keeper's idle Teleop when a setting it reads at start
        changed; the next attempt starts it with the new value."""
        hooks = self._hooks
        stop = hooks.stop_stale_teleop
        # An operator's Start holds the lock while it decides about the
        # running Teleop: leave that Teleop to it.
        if stop is None or self._paused or self._lock.locked():
            return
        async with self._lock:
            if not hooks.teleop_stale():
                return
            _logger.info("keep-ready: a setting changed: restarting Teleop")
            # Stopped on purpose: not a failure, and it starts again soon.
            self._stopped = True
            await stop()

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

    async def _bring_up(self) -> object:
        """Prepare and start: None, the reason it failed, or stood aside."""
        reason = await self._prepare(self._must_stand_aside)
        if reason is not None:
            return reason
        if self._clock() < self._next_at:
            # Something asked for the robot while the links connected.
            return _STOOD_ASIDE
        reason = await self._hooks.start_teleop()
        if reason is not None and self._must_stand_aside():
            # Someone else took the hardware first; that is not a failure.
            return _STOOD_ASIDE
        return reason

    def _must_stand_aside(self) -> bool:
        """Whether the world changed under an attempt (each step awaits)."""
        hooks = self._hooks
        locked = hooks.lockout()
        return (
            self._paused
            or hooks.operation_running()
            or self._blocker(locked) is not None
        )

    def _retry_later(self, message: str) -> None:
        self._failures += 1
        delay = self._retry_min_s * 2 ** min(self._failures - 1, 16)
        self.hold_off(min(delay, self._retry_max_s))
        self._message = message
