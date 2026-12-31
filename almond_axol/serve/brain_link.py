"""Always-on link that shows the server's state on the Axol Brain's LED strip.

Like the safety link, it stays open while tasks run: its traffic (one small
frame twice a second, on 0x480/0x481) is clear of the head motors' IDs. The
state comes from :class:`LightRules`, fed by the server.

Nothing needs connecting by hand, and a silent board is not a fault. The
E-Stop cuts the board's power, most robots with a head bus have no board, and
an Almond CAN Hub rev 2 has that bus even with nothing plugged into it. Until
a board answers the link sends one frame every :data:`_SEARCH_S`, and every
:data:`_LOST_S` once one has. The hub drops a frame nobody acknowledges within
50 ms, so these never pile up to replay when power returns.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from ..constants import CAN_HEAD
from ..robot.brain import REPEAT_S, Brain, Light, light_name

_logger = logging.getLogger(__name__)

_LOST_S = 2.0
_SEARCH_S = 10.0
_REACHABLE_S = 1.5
# Leave the strip alone this long after another process set it.
_YIELD_S = 1.5
# A close waits for an open under way, which alone can take over 10 s.
_CLOSE_TIMEOUT_S = 20.0

# A motor has to stay faulted this long: motors read as unreachable for a
# moment while they boot after a power cut.
FAULT_SETTLE_S = 3.0
# How long an operation that failed keeps the strip red.
FAILED_SHOWN_S = 30.0


@dataclass
class Activity:
    """What the server is doing, as :class:`LightRules` needs it."""

    running: bool = False  # an operation holds the robot
    holding_still: bool = False  # ... but it is Teleop with the motors off
    helper_running: bool = False  # a setup or diagnostic command
    locked_out: bool = False  # motors could not be shown safe
    motor_fault: bool = False
    command: str | None = None  # the current or last operation
    failed_id: str | None = None  # its session id, when it ended in an error
    episode: dict[str, Any] | None = field(default=None)  # policy_state()


class LightRules:
    """Turns :class:`Activity` into a light. Remembers when faults began."""

    def __init__(self) -> None:
        self._fault_since: float | None = None
        self._failed: tuple[str, float] | None = None

    def choose(self, a: Activity, now: float) -> Light:
        if not a.motor_fault:
            self._fault_since = None
        elif self._fault_since is None:
            self._fault_since = now
        if a.failed_id is not None and (
            self._failed is None or self._failed[0] != a.failed_id
        ):
            self._failed = (a.failed_id, now)

        if a.locked_out:
            return Light.ERROR
        if self._fault_since is not None and now - self._fault_since >= FAULT_SETTLE_S:
            return Light.ERROR
        if a.running and not a.holding_still:
            phase = (a.episode or {}).get("phase")
            if phase == "faulted":
                return Light.ERROR
            if phase == "saving":
                return Light.SAVING
            # A policy's episode is also called "recording" when no dataset
            # is being written.
            if phase == "recording" and (
                (a.episode or {}).get("dataset")
                or (a.command or "").startswith("collect")
            ):
                return Light.RECORDING
            return Light.RUNNING
        if a.helper_running:
            return Light.RUNNING
        if (
            a.failed_id is not None
            and self._failed is not None
            and now - self._failed[1] < FAILED_SHOWN_S
        ):
            return Light.ERROR
        return Light.IDLE


class BrainLink:
    """Owns the server's connection to the Axol Brain.

    ``activity`` is called from the link's own thread, twice a second. If it
    fails, nothing is sent, and the strip falls back to "no host".
    """

    def __init__(
        self, activity: Callable[[], Activity], channel: str = CAN_HEAD
    ) -> None:
        self._activity = activity
        self._channel = channel
        self._rules = LightRules()
        self._brain: Brain | None = None
        self._light: Light | None = None
        self._detected = False
        self._paused = False
        self._sent_at: float | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._task: Any = None
        self._lock: asyncio.Lock | None = None

    # -- public API, any thread --------------------------------------------

    def start(self) -> None:
        """Start the link's thread (server startup)."""
        if self._loop is not None:
            return
        self._loop = asyncio.new_event_loop()
        self._lock = asyncio.Lock()
        self._thread = threading.Thread(
            target=self._loop.run_forever, name="axol-brain-link", daemon=True
        )
        self._thread.start()
        self._task = asyncio.run_coroutine_threadsafe(self._run(), self._loop)

    def pause(self) -> None:
        """Close the bus and keep it closed until :meth:`resume`."""
        self._paused = True
        self._close_now()

    def resume(self) -> None:
        """Let the link reopen the bus."""
        self._paused = False

    def shutdown(self) -> None:
        """Close the bus and stop the thread (server shutdown)."""
        if self._loop is None:
            return
        try:
            self._task.cancel()
            self._close_now()
        except Exception as exc:  # noqa: BLE001 - shutdown continues
            _logger.warning("brain link shutdown: %s", exc)
        finally:
            self._loop.call_soon_threadsafe(self._loop.stop)

    def _close_now(self) -> None:
        if self._loop is not None:
            asyncio.run_coroutine_threadsafe(self._close(), self._loop).result(
                _CLOSE_TIMEOUT_S
            )

    # -- the link's loop ----------------------------------------------------

    async def _run(self) -> None:
        while True:
            try:
                await self._tick(time.monotonic())
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - tried again next tick
                _logger.debug("brain link: %s", exc)
            await asyncio.sleep(REPEAT_S)

    async def _close(self) -> None:
        assert self._lock is not None
        async with self._lock:
            await self._drop()

    async def _drop(self) -> None:
        brain, self._brain = self._brain, None
        if brain is not None:
            await brain.close()

    def _interval(self) -> float:
        age = None if self._brain is None else self._brain.status_age
        if age is not None and age <= _REACHABLE_S:
            return 0.0  # every tick
        return _LOST_S if self._detected else _SEARCH_S

    async def _tick(self, now: float) -> None:
        from ..cli.can.setup import iface_up

        # Every tick, so the rules see faults begin and end on time.
        light = self._rules.choose(self._activity(), now)
        assert self._lock is not None
        async with self._lock:
            if self._brain is not None and not self._brain.running:
                await self._drop()  # the interface went away
            if self._paused:
                return
            brain = self._brain
            if brain is not None and brain.status is not None and not self._detected:
                self._detected = True
                _logger.info(
                    "Axol Brain found on %s (firmware %s)",
                    self._channel,
                    brain.status.firmware_version,
                )
            if brain is not None:
                other = brain.other_host_age
                if other is not None and other < _YIELD_S:
                    return
            # Kept across a reopen, so a bus that keeps dying is not hammered.
            if self._sent_at is not None and now - self._sent_at < self._interval():
                return
            self._sent_at = now
            if brain is None:
                if not iface_up(self._channel):
                    return
                brain = Brain(self._channel)
                await brain.start(bring_up=False, listen_lightly=True)
                self._brain = brain
            await brain.set_light(light)
            if light is not self._light:
                _logger.debug("lights: %s", light_name(light))
                self._light = light
