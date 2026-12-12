"""Feeling contact while the servo moves the gripper.

On the robot, contact shows as a joint torque well above what the arm
needs to hold itself up (:meth:`~almond_axol.robot.axol.AxolHardware.torque_residuals`,
measured torque minus the gravity model). The running Teleop registers that
reading here (:func:`register_residuals`; one session per process, like the
stop probes in :mod:`almond_axol.teleop.shutdown`), and
:class:`TorqueContact` watches the servoed arm's joints:

- The residual each joint had when the servo started is its baseline
  (friction and model error at that pose), and a joint counts as in contact
  when its residual moves more than ``threshold`` from it.
- That must last ``debounce_s``, so a jolt from the arm's own acceleration
  doesn't count.

Without a registered reading (the simulator, a robot whose Teleop doesn't
report torques) there is no torque contact; a servo that must stop on
contact is then refused (:func:`torque_contact` returns None).
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Any

import numpy as np

# How far a joint's torque residual must move from where it was when the
# servo started (motor torque units, Nm on Damiao) to count as contact, and
# for how long.
CONTACT_NM = 1.5
DEBOUNCE_S = 0.06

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
        debounce_s: float = DEBOUNCE_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._read = read
        self._index = 0 if arm == "left" else 1
        self.threshold = threshold
        self.debounce_s = debounce_s
        self._clock = clock
        self._baseline: np.ndarray | None = None
        self._since: float | None = None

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
        if self._baseline is None:
            self._baseline = now
            return None
        over = np.abs(now - self._baseline) > self.threshold
        t = self._clock()
        if not over.any():
            self._since = None
            return None
        if self._since is None:
            self._since = t
        if t - self._since >= self.debounce_s:
            return "something"
        return None


def torque_contact(arm: str) -> TorqueContact | None:
    """A contact sensor for ``arm`` from the registered torques, or None."""
    read = residuals_reader()
    return None if read is None else TorqueContact(read, arm)
