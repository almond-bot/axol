"""Hardware IDs and firmware versions for the parts of Axol and Jelly.

The robot is named by its Axol hub's USB serial (:mod:`.identity`). The hub,
the MyActuator arm motors and Jelly's lift board report firmware versions.

Damiao motors (each gripper, Jelly's four wheels, and each arm's ``wrist_2``
and ``wrist_3``) have no serial number: their SN register is reserved. Each
one keeps the results of its factory calibration in flash, though:

- ``k1``, ``k2``: the encoder compensation found by the sensor calibration,
  which corrects how that motor's encoder was fitted;
- ``Rs``, ``Ls``, ``flux``: the phase resistance, inductance and flux linkage
  the parameter identification measured on that motor.

These differ from motor to motor and change only when the motor is
recalibrated with Damiao's tool or its driver board is replaced, so a Damiao
motor's ID (``DM-`` and 12 hex digits) is a SHA-256 of them. Left out on
purpose: the phase current offsets (``u_off``, ``v_off``), which the firmware
may measure again at power-on, and the angle offset (``m_off``), which moves
when the motor is zeroed.

A part made of several Damiao motors gets an ID from its motors' IDs: an arm
(``ARM-``) from its ``wrist_2`` and ``wrist_3``, Jelly's base (``JB-``) from
its four wheels. Replacing one of those motors changes the part's ID; the
per-motor IDs say which one.

Nothing here raises: reading IDs must never stop a bring-up.
"""

from __future__ import annotations

import hashlib
import json
import logging
import struct
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from typing import Any

_logger = logging.getLogger(__name__)

FORMAT = "almond-hardware-ids"
VERSION = 1
FILE_NAME = "hardware.json"

# (name, Damiao register ID): the factory calibration values an ID is made of.
# Rs comes first: every Damiao firmware has it, so it doubles as the probe
# that the motor is there.
DAMIAO_ID_REGISTERS: tuple[tuple[str, int], ...] = (
    ("rs", 17),
    ("ls", 18),
    ("flux", 19),
    ("k1", 52),
    ("k2", 53),
)
# Firmware and model registers, recorded beside the ID but not part of it.
DAMIAO_INFO_REGISTERS: tuple[tuple[str, int], ...] = (
    ("sw_ver", 14),
    ("sub_ver", 36),
    ("hw_ver", 13),
    ("sn", 15),
    ("npp", 16),
    ("gr", 20),
)
ID_METHOD = (
    "Damiao motors (DM-): SHA-256 of the factory calibration registers Rs, Ls, "
    "flux, k1 and k2. Arms (ARM-): from their wrist_2 and wrist_3 motor IDs. "
    "Jelly base (JB-): from its four wheel motor IDs."
)


def damiao_id(values: Mapping[str, Any]) -> str:
    """``DM-XXXXXXXXXXXX`` from a motor's calibration registers, or ``""``.

    Uses the registers that answered (a firmware without one leaves it out,
    the same way every time). All-zero values tell motors apart no better
    than nothing, so they give no ID.
    """
    used: list[tuple[str, float]] = []
    for name, _rid in DAMIAO_ID_REGISTERS:
        value = values.get(name)
        if isinstance(value, int | float):
            used.append((name, float(value)))
    if not used or all(v == 0.0 for _n, v in used):
        return ""
    digest = hashlib.sha256()
    for name, value in used:
        digest.update(name.encode())
        # The register's own float32 bits: a value read twice hashes the same.
        digest.update(struct.pack("<f", value))
    return "DM-" + digest.hexdigest()[:12].upper()


def combined_id(prefix: str, ids: Iterable[str]) -> str:
    """``<prefix>-XXXXXXXXXXXX`` from part IDs in a fixed order, or ``""``
    when any is missing."""
    parts = list(ids)
    if not parts or any(not p for p in parts):
        return ""
    digest = hashlib.sha256("\n".join(parts).encode()).hexdigest()
    return f"{prefix}-{digest[:12].upper()}"


def damiao_firmware(info: Mapping[str, Any]) -> str:
    """A Damiao motor's firmware as ``sw_ver.sub_ver`` (``""`` if unread)."""
    sw, sub = info.get("sw_ver"), info.get("sub_ver")
    if not isinstance(sw, int):
        return ""
    return f"{sw}.{sub}" if isinstance(sub, int) else str(sw)


async def read_damiao(
    driver: Any, *, timeout: float = 0.05, attempts: int = 3
) -> dict[str, Any]:
    """A Damiao motor's ID, the registers it is made of, and its firmware.

    ``driver`` is a :class:`~almond_axol.motor.damiao.DamiaoMotor` on an open,
    quiet bus. A motor that doesn't answer gets ``id: ""`` and ``problem``.
    """
    can_id = getattr(driver, "_motor_id", 0)
    out: dict[str, Any] = {
        "type": "damiao",
        "can_id": can_id if isinstance(can_id, int) else 0,
    }
    registers: dict[str, Any] = {}
    for name, rid in (*DAMIAO_ID_REGISTERS, *DAMIAO_INFO_REGISTERS):
        try:
            value = await driver._read_register(rid, timeout=timeout, attempts=attempts)
        except Exception:  # noqa: BLE001 - an unread register is recorded as such
            value = None
        if value is None and not registers:
            # The first register got no answer: the motor isn't there.
            out.update(
                id="", firmware="", registers={}, problem="the motor did not answer"
            )
            return out
        if not isinstance(value, int | float) or value != value:  # NaN
            value = None
        registers[name] = value
    out["id"] = damiao_id(registers)
    out["firmware"] = damiao_firmware(registers)
    out["registers"] = registers
    if not out["id"]:
        out["problem"] = "its calibration registers did not give an ID"
    return out


async def read_myactuator(driver: Any) -> dict[str, Any]:
    """A MyActuator motor's model and firmware (it has no serial number)."""
    can_id = getattr(driver, "_motor_id", 0)
    out: dict[str, Any] = {
        "type": "myactuator",
        "can_id": can_id if isinstance(can_id, int) else 0,
    }
    model = getattr(driver, "_model", None)
    firmware = getattr(driver, "_fw_version", None)
    try:
        if not model:
            model = await driver.get_model()
        if not firmware:
            firmware = await driver.get_firmware_version()
    except Exception as exc:  # noqa: BLE001 - recorded, never raised
        out["problem"] = f"could not read it ({exc})"
    out["model"] = model if isinstance(model, str) else ""
    out["firmware"] = str(firmware) if isinstance(firmware, int) and firmware else ""
    return out


async def read_arm(arm: Any) -> dict[str, dict[str, Any]]:
    """``{"arm": {...}, "gripper": {...}}`` for one :class:`AxolArm` whose
    bus is open and quiet (before the realtime core takes it)."""
    from ..motor.damiao import DamiaoMotor

    motors: dict[str, Any] = {}
    gripper: dict[str, Any] = {}
    for joint, motor in arm.motors.items():
        name = str(getattr(joint, "value", joint))
        driver = getattr(motor, "_driver", None)
        if driver is None:
            continue
        if isinstance(driver, DamiaoMotor):
            entry = await read_damiao(driver)
        else:
            entry = await read_myactuator(driver)
        if name == "gripper":
            gripper = entry
        else:
            motors[name] = entry
    arm_entry: dict[str, Any] = {
        "id": combined_id(
            "ARM", (motors.get(j, {}).get("id", "") for j in ("wrist_2", "wrist_3"))
        ),
        "motors": motors,
    }
    out = {"arm": arm_entry}
    if gripper:
        out["gripper"] = {
            "id": gripper.get("id", ""),
            "firmware": gripper.get("firmware", ""),
            "motor": gripper,
        }
    return out


async def read_wheels(
    channel: str, wheels: Iterable[tuple[str, int]]
) -> dict[str, Any]:
    """Jelly's base: each wheel motor's ID and the base's, read on
    ``channel`` before the wheel core takes it."""
    from ..motor.bus import CanBus
    from ..motor.damiao import DamiaoMotor

    out: dict[str, Any] = {}
    try:
        async with CanBus(channel) as bus:
            for name, motor_id in wheels:
                driver = DamiaoMotor(bus, motor_id, feedback_id=0x10 + motor_id)
                out[name] = await read_damiao(driver)
    except Exception as exc:  # noqa: BLE001 - recorded, never raised
        _logger.warning("Jelly: could not read the wheel motor IDs (%s)", exc)
        return {
            "id": "",
            "wheels": out,
            "problem": f"could not read the wheels ({exc})",
        }
    firmware = sorted({w.get("firmware", "") for w in out.values()} - {""})
    return {
        "id": combined_id("JB", (out[name].get("id", "") for name in out)),
        "firmware": ", ".join(firmware),
        "wheels": out,
    }


def document(
    *,
    robot_serial: str,
    hub_firmware: str = "",
    arms: Mapping[str, Mapping[str, Any]] | None = None,
    jelly: Mapping[str, Any] | None = None,
    lift: Mapping[str, Any] | None = None,
    read_at: str | None = None,
) -> dict[str, Any]:
    """The whole hardware record: ``arms`` is ``{side: read_arm(...)}``."""
    doc: dict[str, Any] = {
        "format": FORMAT,
        "version": VERSION,
        "read_at": read_at
        or datetime.now(UTC).replace(microsecond=0).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "id_method": ID_METHOD,
        "robot": {"serial": robot_serial, "hub_firmware": hub_firmware},
    }
    for side, parts in (arms or {}).items():
        if "arm" in parts:
            doc[f"{side}_arm"] = dict(parts["arm"])
        if "gripper" in parts:
            doc[f"{side}_gripper"] = dict(parts["gripper"])
    if jelly:
        doc["jelly_base"] = dict(jelly)
    if lift:
        doc["lift"] = dict(lift)
    return doc


def _motor_line(motors: Mapping[str, Mapping[str, Any]]) -> str:
    """``joint=model firmware`` (or ``joint=DM-... firmware``) per motor."""
    parts = []
    for joint, m in motors.items():
        what = m.get("model") or m.get("id") or "?"
        fw = m.get("firmware") or "?"
        parts.append(f"{joint}={what} fw {fw}")
    return "; ".join(parts)


def episode_metadata(doc: Mapping[str, Any] | None, sha256: str = "") -> dict[str, str]:
    """The ``hardware`` metadata record: one string per field."""
    if not doc:
        return {"status": "not read"}
    out: dict[str, str] = {
        "status": "read",
        "read_at": str(doc.get("read_at", "")),
        "id_method": ID_METHOD,
        "file": FILE_NAME,
        "file_sha256": sha256,
        "robot.serial": str(doc.get("robot", {}).get("serial", "")),
        "robot.hub_firmware": str(doc.get("robot", {}).get("hub_firmware", "")),
    }
    for side in ("left", "right"):
        arm = doc.get(f"{side}_arm")
        if arm:
            out[f"{side}_arm.id"] = str(arm.get("id", ""))
            out[f"{side}_arm.motors"] = _motor_line(arm.get("motors", {}))
        gripper = doc.get(f"{side}_gripper")
        if gripper:
            out[f"{side}_gripper.id"] = str(gripper.get("id", ""))
            out[f"{side}_gripper.firmware"] = str(gripper.get("firmware", ""))
            if gripper.get("type"):
                out[f"{side}_gripper.type"] = str(gripper["type"])
    base = doc.get("jelly_base")
    if base:
        out["jelly_base.id"] = str(base.get("id", ""))
        out["jelly_base.firmware"] = str(base.get("firmware", ""))
        out["jelly_base.wheels"] = ", ".join(
            f"{name}={w.get('id') or 'unread'}"
            for name, w in base.get("wheels", {}).items()
        )
    lift = doc.get("lift")
    if lift:
        out["lift.firmware"] = str(lift.get("firmware", ""))
        out["lift.build_id"] = str(lift.get("build_id", ""))
    # The hardware ID of each device the commands name (their
    # target_device_id), so a command leads to the part it drove.
    devices = {
        "left_arm": doc.get("left_arm", {}).get("id", ""),
        "right_arm": doc.get("right_arm", {}).get("id", ""),
        "left_gripper": doc.get("left_gripper", {}).get("id", ""),
        "right_gripper": doc.get("right_gripper", {}).get("id", ""),
        "jelly": doc.get("jelly_base", {}).get("id", ""),
    }
    out["devices"] = ", ".join(f"{k}={v}" for k, v in devices.items() if v)
    dupes = duplicate_ids(doc)
    if dupes:
        out["duplicate_ids"] = ", ".join(dupes)
    if doc.get("synthetic"):
        out["synthetic"] = "true"
    return out


def damiao_entries(doc: Mapping[str, Any]) -> list[tuple[str, Mapping[str, Any]]]:
    """``(where, motor entry)`` for every Damiao motor in a record."""
    out: list[tuple[str, Mapping[str, Any]]] = []
    for side in ("left", "right"):
        for joint, m in doc.get(f"{side}_arm", {}).get("motors", {}).items():
            if m.get("type") == "damiao":
                out.append((f"{side} {joint}", m))
        motor = doc.get(f"{side}_gripper", {}).get("motor")
        if motor:
            out.append((f"{side} gripper", motor))
    for name, w in doc.get("jelly_base", {}).get("wheels", {}).items():
        out.append((f"{name} wheel", w))
    return out


def duplicate_ids(doc: Mapping[str, Any]) -> list[str]:
    """Damiao IDs shared by two motors of one robot (which should never
    happen): ``"DM-... (left gripper, right gripper)"``."""
    seen: dict[str, list[str]] = {}
    for where, m in damiao_entries(doc):
        if m.get("id"):
            seen.setdefault(str(m["id"]), []).append(where)
    return [f"{i} ({', '.join(w)})" for i, w in seen.items() if len(w) > 1]


def to_json(doc: Mapping[str, Any]) -> bytes:
    return (json.dumps(doc, indent=2, sort_keys=False) + "\n").encode()
