"""Whether this robot has the motorized pan/tilt head, for picking its model.

There is no setting: a robot has the head when its head bus exists and both
head motors answer on it (:func:`.head.detect_head`). :func:`attached` asks
them, so :func:`almond_axol.constants.urdf_path` can name the model with the
head (``*_head.urdf``) wherever a URDF is picked.

- A yes is kept while the interface exists: cutting the motors' power must not
  swap the model of a robot that is running.
- A no is asked again after :data:`RETRY_S`, so a head that gets power later
  is found.
- A session holds its answer (:func:`hold`) from start to stop, so everything
  it starts loads one model, and a sim keeps the head it simulates (or none).

``AXOL_HEAD=1`` / ``AXOL_HEAD=0`` in the environment overrides the motors'
answer (tests use it).
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

from ..constants import CAN_HEAD

ENV = "AXOL_HEAD"
RETRY_S = 30.0

_SYS_NET = Path("/sys/class/net")

_lock = threading.Lock()
_query_lock = threading.Lock()
_held: list[tuple[object, bool]] = []
_seen = False
_asked_at: float | None = None


def attached() -> bool:
    """Whether the robot's model should have the motorized head."""
    global _seen, _asked_at
    with _lock:
        if _held:
            return _held[-1][1]
    override = os.environ.get(ENV)
    if override in ("0", "1"):
        return override == "1"
    if not (_SYS_NET / CAN_HEAD).exists():
        with _lock:
            _seen, _asked_at = False, None
        return False
    with _query_lock:
        with _lock:
            if _seen:
                return True
            if _asked_at is not None and time.monotonic() - _asked_at < RETRY_S:
                return False
        from .head import AXES, query_motors

        found = query_motors(CAN_HEAD)
        answer = all(axis in found for axis in AXES)
        with _lock:
            _seen, _asked_at = answer, time.monotonic()
        return answer


def hold(value: bool) -> object:
    """Answer ``value`` until :func:`release` gets the token this returns."""
    token = object()
    with _lock:
        _held.append((token, bool(value)))
    return token


def release(token: object) -> None:
    with _lock:
        _held[:] = [entry for entry in _held if entry[0] is not token]
