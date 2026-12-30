"""Motor corrections found by motor, whatever hub and computer the robot has.

``axol tune.motor`` saves a correction in the calibration file, which belongs
to one Axol hub. A robot delivered with another hub and another computer has
no such file. So a correction is also uploaded under its motor's
:class:`~.motor_correction.MotorIdentity` (not its zero), arm and
joint, and bring-up looks up each shoulder motor that has no measurement here.

An answer is kept in ``~/.almond/motor_corrections.json``, so a corrected robot
needs the internet once. A motor without one is asked for again after
:data:`_ASK_AGAIN_S`.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any

from .calibration_cloud import fetch_motor_correction
from .motor_correction import MotorCorrection, MotorIdentity

_logger = logging.getLogger(__name__)

CACHE_PATH = Path.home() / ".almond" / "motor_corrections.json"

#: Longest one lookup may hold up a bring-up.
LOOKUP_TIMEOUT_S = 3.0
_ASK_AGAIN_S = 600.0
_cache_lock = threading.Lock()


def _read_cache() -> dict[str, Any]:
    try:
        cache = json.loads(CACHE_PATH.read_text())
    except (OSError, ValueError):
        return {}
    return cache if isinstance(cache, dict) else {}


def _remember(name: str, answer: dict[str, Any]) -> None:
    with _cache_lock:
        cache = {**_read_cache(), name: answer}
        try:
            CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
            tmp = CACHE_PATH.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(cache) + "\n")
            os.replace(tmp, CACHE_PATH)
        except OSError as exc:
            _logger.debug("motor corrections not kept: %s", exc)


def known_correction(
    side: str, joint: str, motor: MotorIdentity
) -> MotorCorrection | None:
    """The correction of exactly this motor at this joint, if there is one.

    Never raises. Blocks for up to :data:`LOOKUP_TIMEOUT_S` when it has to ask.
    """
    name = f"{side}-{joint}-{motor.key}"
    kept = _read_cache().get(name)
    if isinstance(kept, dict):
        try:
            if "motor_correction" in kept:
                correction = MotorCorrection.from_json(kept["motor_correction"])
                if correction.motor == motor:
                    return correction
            elif 0 <= time.time() - float(kept["asked_at"]) < _ASK_AGAIN_S:
                return None
        except (ValueError, KeyError, TypeError):
            pass  # a damaged entry: ask again
    try:
        correction = fetch_motor_correction(
            side, joint, motor, timeout=LOOKUP_TIMEOUT_S
        )
    except RuntimeError as exc:
        _logger.debug("%s: %s", name, exc)
        return None  # offline: ask again at the next start
    if correction is None:
        _remember(name, {"asked_at": time.time()})
        return None
    _remember(name, {"motor_correction": correction.to_json()})
    return correction
