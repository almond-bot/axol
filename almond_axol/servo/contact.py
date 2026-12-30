"""Feeling contact while the servo moves the gripper.

On the robot, contact shows as a joint torque well above what the arm
needs to hold itself up (:meth:`~almond_axol.robot.axol.AxolHardware.torque_residuals`,
measured torque minus the gravity model). The running Teleop registers that
reading here (:func:`register_residuals`; one session per process, like the
stop probes in :mod:`almond_axol.teleop.shutdown`).

:class:`TorqueContact` is the limit every guarded move has
(:class:`~almond_axol.robot.control.ContactWatchdog`): a joint pushed past
:data:`CONTACT_NM` for ``CONTACT_DEBOUNCE_S``. It compares the residual with
zero, not with what it was when the servo started: an arm that sets off
turns its friction round, and the gravity model is off by another amount
elsewhere. Both change a residual by 1 to 4.5 Nm in free air (the recorded
descents in ``tests/data/servo_residuals.json``). A light touch near the
target is felt at the fingertips instead (:mod:`almond_axol.agent.feel`),
which the agent's servos add (:mod:`almond_axol.agent.servoing`).

Without a registered reading (the simulator, a robot whose Teleop doesn't
report torques) there is no torque contact (:func:`torque_contact` returns
None).
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Any

import numpy as np

# The push on a joint (Nm) that counts as contact, as for every guarded move.
CONTACT_NM = 6.0

_lock = threading.Lock()
_residuals: Callable[[], tuple[Any, Any]] | None = None


def register_residuals(read: Callable[[], tuple[Any, Any]] | None) -> None:
    """Install (or, with None, remove) the live session's torque residuals:
    ``read()`` returns ``(left, right)``, each ``(7,)`` or None."""
    global _residuals
    with _lock:
        _residuals = read


def residuals_reader() -> Callable[[], tuple[Any, Any]] | None:
    with _lock:
        return _residuals


class TorqueContact:
    """Contact on one arm from its joint torques (see the module docs)."""

    def __init__(
        self,
        read: Callable[[], tuple[Any, Any]],
        arm: str,
        *,
        threshold: float = CONTACT_NM,
        debounce_s: float | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        from ..robot.control import (  # noqa: PLC0415
            CONTACT_DEBOUNCE_S,
            ContactWatchdog,
        )

        self._read = read
        self._index = 0 if arm == "left" else 1
        self._clock = clock
        self._watchdog = ContactWatchdog(
            threshold, CONTACT_DEBOUNCE_S if debounce_s is None else debounce_s
        )

    def _now(self) -> np.ndarray | None:
        try:
            values = self._read()[self._index]
        except Exception:  # noqa: BLE001 - no reading this tick
            return None
        if values is None:
            return None
        arr = np.asarray(values, np.float64)
        return arr if np.all(np.isfinite(arr)) else None

    def __call__(self) -> str | None:
        now = self._now()
        if now is None:
            return None
        sides = (now, None) if self._index == 0 else (None, now)
        return (
            None
            if self._watchdog.update(sides, self._clock()) is None
            else ("something")
        )


def torque_contact(arm: str) -> TorqueContact | None:
    """A contact sensor for ``arm`` from the registered torques, or None."""
    read = residuals_reader()
    return None if read is None else TorqueContact(read, arm)
