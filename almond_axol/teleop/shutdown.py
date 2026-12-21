"""Shutdown park: rest, then zero, before a flow torques the arms off.

Disabling raised arms drops them under gravity, so every hardware flow parks
them first. The park is two legs of the same guarded, collision-aware return
every rest move uses (:meth:`VRTeleopCore.guarded_return`): home to the rest
pose, then — with ``VRTeleopConfig.park_to_zero`` — on to the all-zero joint
pose, where the arms hang straight down and nothing moves when the torque
comes off. The grippers hold the grasp that was commanded when the park began
through both legs (:meth:`VRTeleopCore.begin_park`).

Native ``axol teleop`` (``VRTeleop._park_arms``) and ``collect-data``
(``_park_before_disconnect``) both run :func:`park_arms`, so the sequencing
cannot drift between them. Each caller supplies its own robot hooks and
decides what to log. Every outcome other than ``"done"`` leaves the arms
somewhere a torque-off could drop them from, so :func:`park_arms` first
re-targets the command stream to the measured pose
(:meth:`VRTeleopCore.hold_measured_pose`), and the caller (see
:func:`park_held`) then releases the robot with the motors still holding
instead of disabling them. A false contact trip on a heavily loaded move must never
turn into a fall; the operator lowers the arms under Gravity comp.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import signal
import threading
import time
from collections.abc import Awaitable, Callable, Iterator
from typing import TYPE_CHECKING

import numpy as np

from ..constants import PARK_TIMEOUT_S, PARK_ZERO_TIMEOUT_S

_logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from .core import VRTeleopCore

# What each non-``done`` outcome means for the operator, worded for the
# warning the flows log before they release the robot with the arms held
# where they stopped (motors on). Followed by :data:`HELD_HINT`.
OUTCOME_MESSAGES: dict[str, str] = {
    "contact": "The park stopped on contact. The arms are holding where they "
    "stopped, with the motors on.",
    "timeout": "The park ran out of time. The arms are holding where they "
    "stopped, with the motors on.",
    "aborted": "The park was stopped by a second Ctrl+C. The arms are holding "
    "where they stopped, with the motors on.",
    "failed": "The path for the park was refused. The arms are holding where "
    "they stopped, with the motors on.",
    "missed": "The arms did not reach the park pose. They are holding where "
    "they stopped, with the motors on.",
}

# What the operator does next with arms left holding after a park that did
# not finish.
HELD_HINT = "To lower the arms, start Gravity comp and guide them down by hand."

# How long a park that stopped early streams the measured-pose hold before
# returning, so the command the motors keep after release is that hold.
_HOLD_SETTLE_S = 0.2

# A park counts as done only when every measured arm joint is this close to
# where its last leg went (rad). A park whose commands never reached the
# motors (refused by the step guard as too far from where the arms are)
# plays out on paper only; turning the torque off then drops the arms.
_ARRIVED_TOL_RAD = 0.2


def park_held(outcome: str) -> bool:
    """Whether a park that ended with ``outcome`` must leave the motors on."""
    return outcome != "done"


# What the operator chose for the arms when a teleop session stops (see
# :func:`request_stop_choice`): ``"rest"`` parks them (the default, and the
# only choice a Ctrl+C or a CLI stop gets), ``"hold"`` leaves every motor
# holding its last command. The control panel turns its **Gravity comp**
# choice into ``"hold"`` followed by a gravity-comp operation, so the arms
# never go unpowered in between.
STOP_CHOICES = ("rest", "hold")

_stop_lock = threading.Lock()
_stop_choice: str | None = None
_arms_probe: Callable[[], bool] | None = None


def register_arms_probe(probe: Callable[[], bool] | None) -> None:
    """Install (or, with ``None``, remove) the live session's away-from-rest probe.

    ``probe()`` answers "would stopping now move or drop the arms?": true
    while the session drives hardware arms that are not settled at rest.
    One teleop session runs per process (``axol serve`` runs its operations
    in-process, one at a time), so a single slot is enough.
    """
    global _arms_probe
    with _stop_lock:
        _arms_probe = probe


def arms_away_from_rest() -> bool:
    """Whether the live session's arms are away from rest (``False`` if none)."""
    with _stop_lock:
        probe = _arms_probe
    if probe is None:
        return False
    try:
        return bool(probe())
    except Exception:  # noqa: BLE001 - a broken probe must not block a stop
        return False


def request_stop_choice(choice: str | None) -> None:
    """Record what the next stop does with the arms (``None`` = the default park)."""
    global _stop_choice
    if choice is not None and choice not in STOP_CHOICES:
        raise ValueError(
            f"unknown stop choice {choice!r}; expected one of {STOP_CHOICES}"
        )
    with _stop_lock:
        _stop_choice = choice


def take_stop_choice() -> str:
    """Return the stop choice for this teardown and clear it (default ``"rest"``)."""
    return take_requested_stop_choice() or "rest"


def take_requested_stop_choice() -> str | None:
    """Return the stop choice an operator made for this teardown, or None when
    nobody chose (a plain Stop, a server shutdown), and clear it."""
    global _stop_choice
    with _stop_lock:
        choice, _stop_choice = _stop_choice, None
    return choice


@contextlib.contextmanager
def abort_on_sigint(abort: threading.Event) -> Iterator[None]:
    """Turn a Ctrl+C during the park into an abort request, not an exception.

    Teardown runs with SIGINT ignored so a repeated Ctrl+C can't abandon the
    arms mid-move or skip the torque-off; inside the park a second Ctrl+C is
    still meaningful — the operator wants the arms to stop where they are —
    so it sets ``abort`` instead. Main thread only (Python forbids handler
    changes elsewhere, and under ``axol serve`` there is no Ctrl+C to catch);
    off the main thread this is a no-op.
    """
    previous: object | None = None
    installed = False
    try:
        previous = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGINT, lambda _signum, _frame: abort.set())
        installed = True
    except (OSError, ValueError):
        pass
    try:
        yield
    finally:
        if installed:
            with contextlib.suppress(OSError, ValueError):
                signal.signal(signal.SIGINT, previous)


async def park_arms(
    core: VRTeleopCore,
    *,
    park_to_zero: bool,
    send_step: Callable[[], Awaitable[object]],
    gravity_step: Callable[[], Awaitable[object]],
    torque_residuals: Callable[[], tuple[object, object]],
    reset_command_state: Callable[[], None],
    get_positions: Callable[[], tuple[np.ndarray, np.ndarray]],
    announce: Callable[[str], None],
    abort: Callable[[], bool] | None = None,
    rest_timeout_s: float = PARK_TIMEOUT_S,
    zero_timeout_s: float = PARK_ZERO_TIMEOUT_S,
) -> str:
    """Play the shutdown park on ``core``: ``done`` or why it stopped early.

    The caller has already decided a park is possible (hardware target,
    position-controlled arms, a live IK worker and dispatch thread, a bus
    that reports positions). Legs: the return to rest (skipped when the arms
    are already home and no reset is playing — a stop that lands mid-reset
    finishes that move), then the zero leg when ``park_to_zero``. A leg
    that ends on contact, its cap, an abort, or a refused plan ends the park
    there: nobody is left in the headset to hand-guide the arms and press
    reset, so the limp contact hold is skipped and the arms hold where they
    stopped instead. Tracking is blocked for the whole park; the grips and
    the headset's reset button are ignored.

    Returns ``"done"``, ``"contact"``, ``"timeout"``, ``"aborted"``,
    ``"failed"`` or ``"missed"`` (see :data:`OUTCOME_MESSAGES`): ``"done"``
    only when the measured joints are at the last leg's goal
    (:func:`arrived`), ``"missed"`` when the legs played out but the arms
    are not there. On any outcome but
    ``"done"`` the arms are left commanded to hold their measured pose
    (:meth:`VRTeleopCore.hold_measured_pose`, streamed for
    :data:`_HOLD_SETTLE_S`), and the caller must release the robot with the
    motors on (:func:`park_held`) rather than disable it. Hook arguments are
    those of :meth:`VRTeleopCore.guarded_return`; ``abort`` is polled every
    cycle.
    """
    legs: list[tuple[str, float]] = []
    if not (core.at_rest and not core.is_resetting):
        legs.append(("rest", rest_timeout_s))
    if park_to_zero:
        legs.append(("zero", zero_timeout_s))
    if not legs:
        return "done"
    core.block_engage()
    core.begin_park()

    async def _hold_where_they_are() -> None:
        reset_command_state()
        left, right = get_positions()
        core.hold_measured_pose(left, right)
        interval = 1.0 / float(core.config.frequency)
        for _ in range(max(1, round(_HOLD_SETTLE_S / interval))):
            await send_step()
            await asyncio.sleep(interval)

    try:
        try:
            outcome = await _play_legs(
                core,
                legs,
                send_step=send_step,
                gravity_step=gravity_step,
                torque_residuals=torque_residuals,
                reset_command_state=reset_command_state,
                get_positions=get_positions,
                announce=announce,
                abort=abort,
            )
        except BaseException:
            # A leg raised partway: the last command is a point on the
            # abandoned path. Re-target the hold to where the arms are before
            # the caller releases the robot with the motors on.
            try:
                await _hold_where_they_are()
            except BaseException:  # keep the original error
                _logger.warning(
                    "could not re-target the held arms to their measured pose",
                    exc_info=True,
                )
            raise
        if outcome == "done" and not arrived(core, legs[-1][0], get_positions):
            _logger.warning(
                "The park played out but the arms are not at its %s pose.",
                legs[-1][0],
            )
            outcome = "missed"
        if park_held(outcome):
            await _hold_where_they_are()
        return outcome
    finally:
        core.unblock_engage()


def arrived(
    core: VRTeleopCore,
    goal: str,
    get_positions: Callable[[], tuple[np.ndarray | None, np.ndarray | None]],
) -> bool:
    """Whether the measured arms are at a park leg's ``goal`` (``"rest"``:
    where the last return to rest ended, or ``"zero"``), every joint within
    :data:`_ARRIVED_TOL_RAD`. False when it can't tell: no reading, or no
    rest pose known yet."""
    try:
        left, right = get_positions()
    except Exception:  # noqa: BLE001 - unknown is not arrived
        _logger.warning("Could not read the arms to check the park.", exc_info=True)
        return False
    if goal == "zero":
        target = np.zeros(14, dtype=np.float64)
    else:
        rest = core.rest_target
        if rest is None:
            return False
        target = np.asarray(rest, dtype=np.float64)
    checked = False
    for arm, span in ((left, slice(0, 7)), (right, slice(7, 14))):
        if arm is None:
            continue
        q = np.asarray(arm, dtype=np.float64)[:7]
        if not np.all(np.isfinite(q)):
            return False
        if float(np.max(np.abs(q - target[span]))) > _ARRIVED_TOL_RAD:
            return False
        checked = True
    return checked


async def _play_legs(
    core: VRTeleopCore,
    legs: list[tuple[str, float]],
    *,
    send_step: Callable[[], Awaitable[object]],
    gravity_step: Callable[[], Awaitable[object]],
    torque_residuals: Callable[[], tuple[object, object]],
    reset_command_state: Callable[[], None],
    get_positions: Callable[[], tuple[np.ndarray, np.ndarray]],
    announce: Callable[[str], None],
    abort: Callable[[], bool] | None,
) -> str:
    """Play the park's legs in order; the first non-``done`` outcome ends it."""
    for goal, timeout in legs:
        contact = False
        deadline = time.perf_counter() + timeout

        def _on_contact() -> None:
            nonlocal contact
            contact = True

        def _stopped() -> bool:
            return (
                contact
                or time.perf_counter() >= deadline
                or (abort is not None and abort())
            )

        core.reset_error = None
        if goal == "zero":
            announce("Parking the arms at zero before torque-off.")
            core.request_zero()
        else:
            announce("Returning the arms to rest before torque-off.")
            if not core.is_resetting:
                core.request_reset()
        await core.guarded_return(
            send_step=send_step,
            gravity_step=gravity_step,
            torque_residuals=torque_residuals,
            reset_command_state=reset_command_state,
            get_positions=get_positions,
            stopped=_stopped,
            # The hold's "press reset" prompt has no one to read it here.
            announce=lambda msg: None if contact else announce(msg),
            on_contact=_on_contact,
            move_timeout_s=timeout,
        )
        if contact:
            return "contact"
        if abort is not None and abort():
            return "aborted"
        if time.perf_counter() >= deadline:
            return "timeout"
        if core.reset_error is not None:
            return "failed"
    return "done"
