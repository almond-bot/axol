"""One ID per robot, made from its arm motors.

A robot's calibration has to be found again on another computer and behind
another Axol hub, so it is stored under an ID the robot carries itself:
``AX-`` and 12 hex digits, a hash of the factory data of all 14 arm motors.
Zeroing a joint or updating a motor's firmware doesn't change it.

The motors only answer when they are powered, which they are not when a config
is built. So each bring-up (:func:`note_robot`) records which robot is on the
hub in ``~/.almond/robot.json``, and everything that loads or saves calibration
goes by the record. Without one (software from before the ID, one arm), the
hub's serial names the robot, as it always did.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..constants import ARM_JOINTS, CAN_LEFT, CAN_RIGHT
from .hardware_ids import DAMIAO_ID_REGISTERS, combined_id, damiao_id

_logger = logging.getLogger(__name__)

ROBOT_PATH = Path.home() / ".almond" / "robot.json"

_SLOTS = tuple(f"{side}.{j.value}" for side in ("left", "right") for j in ARM_JOINTS)
#: With this many motors in common it is the same robot with motors replaced.
_SAME_ROBOT = 8


def robot_id(motors: Mapping[str, str]) -> str:
    """The robot's ID from ``{"left.shoulder_1": motor ID}``, or ``""`` when a
    motor is missing."""
    return combined_id("AX", (motors.get(slot, "") for slot in _SLOTS))


async def _read_motor_id(driver: Any) -> str:
    if hasattr(driver, "get_factory_data"):
        built, calibration, _direction, counts = await driver.get_factory_data()
        text = f"{built}-{calibration}-{counts}"
        return "MA-" + hashlib.sha256(text.encode()).hexdigest()[:12].upper()
    values: dict[str, Any] = {}
    for name, register in DAMIAO_ID_REGISTERS:
        value = await driver._read_register(register, timeout=0.05, attempts=3)
        if value is None and not values:
            return ""  # the first one is on every firmware: no motor there
        values[name] = value
    return damiao_id(values)


async def read_arm_motors(side: str, motors: Mapping[Any, Any]) -> dict[str, str]:
    """``{"left.shoulder_1": motor ID}`` of one arm, on an open, quiet bus.

    Every motor is read twice, and one that doesn't give the same ID both
    times has none: a lost reply must never make another robot of this one.
    """
    out: dict[str, str] = {}
    for joint in ARM_JOINTS:
        if joint in motors:
            driver = motors[joint]._driver
            first = await _read_motor_id(driver)
            if first and first == await _read_motor_id(driver):
                out[f"{side}.{joint.value}"] = first
    return out


def _load() -> dict[str, Any]:
    try:
        record = json.loads(ROBOT_PATH.read_text())
    except (OSError, ValueError):
        return {}
    return record if isinstance(record, dict) else {}


def known_robot_id(hub_serial: str | None) -> str | None:
    """The robot last seen on this hub."""
    record = _load()
    if not hub_serial or record.get("hub_serial") != hub_serial:
        return None
    return record.get("robot_id") or None


def another_robot_on(hub_serial: str | None) -> bool:
    """Whether the hub was last seen with a robot that isn't the recorded one
    and whose ID could not be read, because only one arm was started."""
    record = _load()
    return bool(hub_serial) and (
        record.get("hub_serial") == hub_serial and record.get("robot_id") == ""
    )


def _write(path: Path, document: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


def note_robot(motors: Mapping[str, str], hub_serial: str) -> str | None:
    """Record the robot on ``hub_serial`` from its motors' IDs; returns its ID.

    With some motors replaced it is still the same robot, so its calibration
    on this computer moves to the new ID. One arm alone gives no ID, but tells
    when the recorded robot is no longer the one on the hub.
    """
    found = robot_id(motors)
    record = _load()
    if not found:
        known = record.get("motors")
        if known_robot_id(hub_serial) and motors and isinstance(known, dict):
            same = sum(known.get(slot) == motor for slot, motor in motors.items())
            if 2 * same < len(motors):
                _write(ROBOT_PATH, {"hub_serial": hub_serial, "robot_id": ""})
        return known_robot_id(hub_serial)
    old = record.get("robot_id")
    if (old, record.get("hub_serial")) == (found, hub_serial):
        return found
    before = record.get("motors")
    if old and old != found and isinstance(before, dict):
        if sum(before.get(slot) == motors[slot] for slot in _SLOTS) >= _SAME_ROBOT:
            _rename(old, found)
    _write(
        ROBOT_PATH,
        {"hub_serial": hub_serial, "robot_id": found, "motors": dict(motors)},
    )
    return found


def _rename(old: str, new: str) -> None:
    from .calibration import CALIBRATION_PATH, FACTORY_CALIBRATION_PATH

    for path in (CALIBRATION_PATH, FACTORY_CALIBRATION_PATH):
        try:
            document = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if isinstance(document, dict) and document.get("robot_id") == old:
            _write(path, {**document, "robot_id": new})


async def identify_attached(
    hub_serial: str, left: str = CAN_LEFT, right: str = CAN_RIGHT
) -> str | None:
    """Read the motors of the robot on the two buses and :func:`note_robot` it.

    For commands that don't bring the robot up; nothing else may use the
    buses. Falls back to the record when a motor doesn't answer.
    """
    from ..motor import CanBus, Motor

    motors: dict[str, str] = {}
    try:
        for side, channel in (("left", left), ("right", right)):
            async with CanBus(channel) as bus:
                arm = {joint: Motor(bus, joint) for joint in ARM_JOINTS}
                motors |= await read_arm_motors(side, arm)
    except Exception as exc:  # noqa: BLE001 - no power, no bus
        _logger.debug("robot not identified: %s", exc)
        return known_robot_id(hub_serial)
    return note_robot(motors, hub_serial)
