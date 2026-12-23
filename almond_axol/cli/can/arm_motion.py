"""Tell the left arm from the right by which one the operator moves.

Axol's two arms carry identical motor chains, so when each arm is on its own
single-channel CAN adapter nothing on the bus says which side it is. The
operator does: they move one arm by hand and this module reports the bus whose
joint positions changed.

Strictly read-only. It polls joint positions and never enables a motor, so the
arms stay limp and can be moved by hand. ``can.setup`` turns the answer into
persistent interface names.
"""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any, Literal

from ...constants import ARM_JOINTS, Joint

if TYPE_CHECKING:
    from ...motor import CanBus, Motor

ArmSide = Literal["left", "right"]
ArmIdentificationPhase = Literal[
    "starting", "waiting", "saving", "done", "timeout", "cancelled", "error"
]

# How far one joint must turn before its arm counts as moved (rad, ~15 deg):
# well above encoder noise and the sway a neighbouring arm picks up through
# the shared mount.
MOVE_THRESHOLD_RAD = 0.26
# The moved arm must lead the other by this factor. Both arms moving together
# is never resolved by whichever happened to travel slightly further.
MOVE_DOMINANCE = 3.0
# Consecutive samples that must agree, so one corrupt reading decides nothing.
_CONFIRM_SAMPLES = 3
_POLL_INTERVAL_S = 0.05
_READ_TIMEOUT_S = 0.1
# An arm silent for this long has lost power or its cable.
_LOST_AFTER_S = 2.0


def other_side(side: ArmSide) -> ArmSide:
    return "right" if side == "left" else "left"


class ArmMotionError(RuntimeError):
    """Identification cannot continue; the message says what to do about it."""


class ArmMotionDetector:
    """Decides which bus moved from successive joint positions. Pure logic."""

    def __init__(self, keys: list[str]) -> None:
        self._keys = list(keys)
        self._baseline: dict[str, dict[Joint, float]] = {}
        self._travel: dict[str, float] = {}
        self._leader: str | None = None
        self._streak = 0
        self.both_moved = False
        self.reset()

    def reset(self) -> None:
        """Take the next reading of every arm as its new starting pose."""
        self._baseline = {key: {} for key in self._keys}
        self._travel = dict.fromkeys(self._keys, 0.0)
        self._leader = None
        self._streak = 0

    @property
    def progress(self) -> float:
        """The furthest arm's travel as a fraction of the threshold, 0 to 1."""
        return min(1.0, max(self._travel.values(), default=0.0) / MOVE_THRESHOLD_RAD)

    def update(self, readings: Mapping[str, Mapping[Joint, float]]) -> str | None:
        """Add one sample of every arm; the moved arm's key once it is certain."""
        for key in self._keys:
            baseline = self._baseline[key]
            travel = 0.0
            for joint, position in readings.get(key, {}).items():
                travel = max(
                    travel, abs(position - baseline.setdefault(joint, position))
                )
            self._travel[key] = travel

        ranked = sorted(self._keys, key=lambda key: self._travel[key], reverse=True)
        leader = ranked[0]
        runner_up = self._travel[ranked[1]] if len(ranked) > 1 else 0.0
        if runner_up >= MOVE_THRESHOLD_RAD:
            # Both arms really moved: start over from where they are now.
            self.reset()
            self.both_moved = True
            return None
        if (
            self._travel[leader] < MOVE_THRESHOLD_RAD
            or self._travel[leader] < MOVE_DOMINANCE * runner_up
        ):
            self._leader, self._streak = None, 0
            return None
        self._streak = self._streak + 1 if leader == self._leader else 1
        self._leader = leader
        return leader if self._streak >= _CONFIRM_SAMPLES else None


class ArmIdentification:
    """One identification in progress, shared between the UI and its worker.

    The worker thread runs the setup; request handlers read :meth:`payload`
    and may switch the arm being moved or cancel at any time.
    """

    def __init__(self, arm: ArmSide = "left", *, confirm_lone: bool = False) -> None:
        """``confirm_lone``: with only one arm answering, ignore movement until
        :meth:`choose` confirms its side. The arm that is missing may be the
        one the operator was asked to move."""
        self._confirm_lone = confirm_lone
        self._side_needed = False
        self._lock = threading.Lock()
        self._cancelled = threading.Event()
        self._restart = False
        self._arm: ArmSide = arm
        self._phase: ArmIdentificationPhase = "starting"
        self._message: str | None = None
        self._arms_answering = 0
        self._both_moved = False
        self._progress = 0.0

    @property
    def arm(self) -> ArmSide:
        with self._lock:
            return self._arm

    @property
    def phase(self) -> ArmIdentificationPhase:
        with self._lock:
            return self._phase

    @property
    def cancelled(self) -> bool:
        return self._cancelled.is_set()

    def cancel(self) -> None:
        self._cancelled.set()

    @property
    def side_needed(self) -> bool:
        """True while a lone arm's side has not been confirmed."""
        with self._lock:
            return self._side_needed

    def choose(self, arm: ArmSide, *, confirm: bool = False) -> None:
        """Switch which arm the operator moves; ignored once one was found.

        ``confirm``: the operator said that the one arm answering is ``arm``.
        """
        with self._lock:
            if self._phase not in ("starting", "waiting"):
                return
            if arm != self._arm or (confirm and self._side_needed):
                self._arm = arm
                self._restart = True
            if confirm:
                self._confirm_lone = self._side_needed = False

    def set_phase(
        self, phase: ArmIdentificationPhase, message: str | None = None
    ) -> None:
        with self._lock:
            self._phase = phase
            self._message = message

    def begin_waiting(self, arms_answering: int) -> None:
        with self._lock:
            self._phase = "waiting"
            self._arms_answering = arms_answering
            self._side_needed = self._confirm_lone and arms_answering == 1

    def settle(self) -> ArmSide:
        """Fix the side the moved arm gets, so a late switch can't flip it."""
        with self._lock:
            self._phase = "saving"
            return self._arm

    def take_restart(self) -> bool:
        with self._lock:
            restart, self._restart = self._restart, False
            if restart:
                self._both_moved = False
            return restart

    def report(self, detector: ArmMotionDetector) -> None:
        with self._lock:
            self._progress = detector.progress
            self._both_moved = detector.both_moved

    def payload(self) -> dict[str, Any]:
        """JSON state for the control panel."""
        with self._lock:
            result: dict[str, Any] = {
                "phase": self._phase,
                "arm": self._arm,
                "armsAnswering": self._arms_answering,
                "sideNeeded": self._side_needed,
                "bothMoved": self._both_moved,
                "progress": round(self._progress, 2),
            }
            if self._message:
                result["message"] = self._message
            return result


class _ArmReader:
    """Polls one arm's joint positions over its open bus."""

    def __init__(self, bus: CanBus) -> None:
        from ...motor import Motor

        self._motors: dict[Joint, Motor] = {
            joint: Motor(bus, joint) for joint in ARM_JOINTS
        }
        # Joints that answered the first sweep; a missing motor is not waited
        # for again on every sample.
        self._answering: list[Joint] | None = None
        self.last_reply = time.monotonic()

    async def read(self) -> dict[Joint, float]:
        positions: dict[Joint, float] = {}
        for joint in self._answering or ARM_JOINTS:
            try:
                positions[joint] = await asyncio.wait_for(
                    self._motors[joint].get_position(), _READ_TIMEOUT_S
                )
            except Exception:  # noqa: BLE001 - silence is judged by last_reply
                continue
        if positions:
            self.last_reply = time.monotonic()
            if self._answering is None:
                self._answering = list(positions)
        return positions


async def watch_for_motion(
    interfaces: Mapping[str, str],
    session: ArmIdentification,
    *,
    timeout: float | None = None,
    on_tick: Callable[[ArmMotionDetector], None] | None = None,
) -> str | None:
    """Wait until the operator moves one arm; return its key in ``interfaces``.

    ``interfaces`` maps a caller-chosen key (the adapter serial) to a CAN
    interface that is already up. Returns None when ``session`` is cancelled
    or ``timeout`` passes.

    Raises:
        ArmMotionError: An arm's bus could not be opened, or it stopped
            answering while waiting.
    """
    from ...motor import CanBus

    detector = ArmMotionDetector(list(interfaces))
    buses = {key: CanBus(iface, quiet=True) for key, iface in interfaces.items()}
    try:
        try:
            for bus in buses.values():
                await bus.start()
        except Exception as exc:  # noqa: BLE001 - any open failure ends the wait
            raise ArmMotionError(
                "Could not read the arms. Check the USB cables, then try again."
            ) from exc
        readers = {key: _ArmReader(bus) for key, bus in buses.items()}
        session.begin_waiting(len(readers))
        deadline = None if timeout is None else time.monotonic() + timeout
        while not session.cancelled:
            if deadline is not None and time.monotonic() >= deadline:
                return None
            if session.take_restart():
                detector.both_moved = False
                detector.reset()
            samples = await asyncio.gather(*(r.read() for r in readers.values()))
            now = time.monotonic()
            if any(now - r.last_reply > _LOST_AFTER_S for r in readers.values()):
                raise ArmMotionError(
                    "An arm stopped answering. Check its power, then try again."
                )
            moved = detector.update(dict(zip(readers, samples, strict=True)))
            if session.side_needed:
                detector.reset()
                moved = None
            session.report(detector)
            if on_tick is not None:
                on_tick(detector)
            if moved is not None and not session.cancelled:
                return moved
            await asyncio.sleep(_POLL_INTERVAL_S)
        return None
    finally:
        for bus in buses.values():
            await bus.close()
