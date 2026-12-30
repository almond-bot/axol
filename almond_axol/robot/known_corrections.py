"""Motor corrections that ship with the software, found by motor.

``axol tune.motor`` saves a correction in the calibration file, which belongs
to one Axol hub. A robot delivered with another hub and another computer has
no such file, so its corrections are also kept in
``known_motor_corrections.json`` next to this module. Bring-up looks each
shoulder motor up there by its :class:`~.motor_correction.MotorIdentity`
(firmware and encoder zero), arm and joint. What was measured on the robot
itself always wins.

``scripts/bundle_motor_corrections.py`` adds a robot's corrections.
"""

from __future__ import annotations

import json
import logging
from functools import lru_cache
from pathlib import Path

from .motor_correction import MotorCorrection, MotorIdentity

_logger = logging.getLogger(__name__)

KNOWN_CORRECTIONS_PATH = Path(__file__).with_name("known_motor_corrections.json")


@lru_cache(maxsize=1)
def _known() -> dict[tuple[str, str, MotorIdentity], MotorCorrection]:
    out: dict[tuple[str, str, MotorIdentity], MotorCorrection] = {}
    try:
        for entry in json.loads(KNOWN_CORRECTIONS_PATH.read_text()):
            correction = MotorCorrection.from_json(entry["motor_correction"])
            out[entry["side"], entry["joint"], correction.motor] = correction
    except (OSError, ValueError, KeyError, TypeError) as exc:
        _logger.warning("Could not read the shipped motor corrections: %s", exc)
    return out


def has_known_corrections(side: str, joint: str) -> bool:
    """Whether any correction ships for this joint, so its motor is worth reading."""
    return any(key[:2] == (side, joint) for key in _known())


def known_correction(
    side: str, joint: str, motor: MotorIdentity
) -> MotorCorrection | None:
    """The shipped correction of exactly this motor at this joint, if any."""
    return _known().get((side, joint, motor))
