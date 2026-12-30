"""Per-robot joint calibration persisted at ``~/.almond/calibration.json``.

The friction and gain constants baked into :mod:`almond_axol.robot.config`
were measured on one reference robot. Motor-to-motor friction varies enough
between builds that every robot should be calibrated with ``axol
tune.friction`` (and optionally ``axol tune.pid``) — both commands take
``--save``, which writes the identified values here. The file is read by
:class:`~almond_axol.robot.config.AxolConfig` every time a config is
constructed, so saved values override the shared defaults on this machine
while explicit overrides (draccus dotted flags, the control panel's Advanced
settings) still win over both.

File shape (every level optional)::

    {
      "version": 1,
      "hub_serial": "004800345542501420373234",
      "left": {
        "elbow": {
          "kp": 40.0,
          "kd": 3.0,
          "j_eff": 0.0,
          "friction": {"fc": 0.68, "k": 801.3, "fv": 0.87, "fo": -0.25},
          "mass": 0.25,
          "com": [-0.0251, 0.0, -0.0712],
          "updated_at": "2026-08-16T01:00:00Z"
        }
      },
      "right": { ... }
    }

``com`` is the fitted centre of mass of the link this joint drives (metres,
URDF link frame — same convention as ``JointConfig.com``), written by ``axol
tune.gravity --save``. It overrides the CAD value in the gravity model, which
is what fixes the static droop a few-percent mass/CoM error causes under
load (parked error = unmodeled torque / kp).

``mass`` is the mass (kg) of that same link, overriding the coded
``JointConfig.mass``. It is recorded alongside every fitted ``com`` (the
fit is only meaningful paired with the mass it was made against) and is how
a custom end-effector's weight travels with the robot: ``wrist_3``'s mass
includes the gripper, so ``axol tune.factory --mass wrist_3=<kg>`` writes
it here and into the cloud copy every later machine pulls.

``motor_correction`` is the measured correction of a motor that pushes
unevenly, written by ``axol tune.motor`` (see :mod:`.motor_correction`). Only
motors that need one carry it. ``null`` says the motor was measured and needs
none, which also overrides a correction in the factory data.

``kp`` / ``kd`` are the tuned gains — the top of the stiffness blend
(``s=1.0``, the production default) — exactly like the :class:`JointConfig`
defaults they replace.

This module is deliberately I/O-only (no imports from ``config``) so
``config.py`` can consume it without an import cycle.
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from types import EllipsisType
from typing import Any

from .identity import hub_serial as current_hub_serial
from .motor_correction import MotorCorrection
from .robot_id import another_robot_on, known_robot_id

_logger = logging.getLogger(__name__)

CALIBRATION_PATH = Path.home() / ".almond" / "calibration.json"

# This robot's factory calibration as fetched from the cloud (``axol
# calibration.pull`` — see :mod:`.calibration_cloud`). Same file shape as
# ``calibration.json``. It sits *between* the coded defaults and the local
# file in the override order: coded config ← factory data ← calibration.json
# — a value tuned locally always wins over the factory's.
FACTORY_CALIBRATION_PATH = Path.home() / ".almond" / "factory_calibration.json"

_SIDES = ("left", "right")
# ``kd_soft`` and ``cogging`` entries written by older versions are silently
# dropped on load.
_SCALAR_FIELDS = ("kp", "kd", "j_eff", "kd_host", "kd_host_hz", "kd_host_q")
# The low-speed friction curve ``tune.friction --profile slow`` fits (see
# :mod:`almond_axol.tuning.friction_model`) and the share of it cancelled.
_STRIBECK_FIELDS = (
    "stribeck_gain",
    "stribeck_dfs",
    "stribeck_load_gain",
    "stribeck_vs",
    "stribeck_pole",
)
# Per-joint settings that are tuning choices, not measurements: a
# calibration file (local or pulled from the cloud) never sets them — the
# firmware loop gains and wire mode would otherwise let a document put a
# joint on the motor's own position loop or write its ROM. They are dropped
# on load with a warning; set them in the panel settings or with --gain.
_IGNORED_FIELDS = (
    "firmware",
    "wire_mode",
    "stiction_gain",
    "stiction_load_gain",
    "stiction_err_deg",
    "dither_nm",
    "dither_hz",
)
_FRICTION_FIELDS = ("fc", "k", "fv", "fo")
# Optional: load-proportional Coulomb friction (``FrictionParams.fl``).
_FRICTION_OPTIONAL = ("fl",)

# A corrupt file must never take the robot down, but silently ignoring it
# would make a bad calibration mysterious — warn once per process.
_warned_invalid = False
_warned_identity: set[tuple[Path, str | None, str]] = set()
_warned_fields: set[tuple[Path, str, str, str]] = set()


def _warn_dropped(path: Path, side: str, joint: str, field: str, why: str) -> None:
    """Warn once per process about a calibration field that load drops."""
    key = (path, side, joint, field)
    if key in _warned_fields:
        return
    _warned_fields.add(key)
    _logger.warning(
        "Calibration file %s: ignoring %s %s %s (%s).", path, side, joint, field, why
    )


def _invalid_stribeck(stribeck: dict[str, Any]) -> list[str]:
    """The ``stribeck_*`` entries load would drop: not finite and >= 0."""
    bad = []
    for field, value in stribeck.items():
        v = _coerce_float(value)
        if v is None or not math.isfinite(v) or v < 0.0:
            bad.append(f"{field}={value!r}")
    return bad


def _backup_displaced_calibration(path: Path, contents: bytes) -> Path:
    """Preserve a calibration file before replacing its robot identity.

    Backups sit beside the live file as ``<name>.displaced``, then
    ``<name>.displaced.1``, and so on. Exclusive creation makes the numbering
    collision-safe even when two writers race; a failed backup aborts the
    replacement, leaving the live file untouched.
    """
    index = 0
    while True:
        suffix = ".displaced" if index == 0 else f".displaced.{index}"
        backup = path.with_name(path.name + suffix)
        try:
            with backup.open("xb") as file:
                file.write(contents)
        except FileExistsError:
            index += 1
            continue
        return backup


def _belongs(document: dict[str, Any], hub_serial: str) -> bool:
    """Whether a document is of the robot on this hub: by the robot's ID, or
    by the hub when one of the two has no ID (older files)."""
    mine, theirs = known_robot_id(hub_serial), document.get("robot_id")
    if theirs and (mine or another_robot_on(hub_serial)):
        return mine == theirs
    return document.get("hub_serial") == hub_serial


def _stamp(document: dict[str, Any], hub_serial: str) -> dict[str, Any]:
    """The document with the identity of the robot on this hub."""
    mine = known_robot_id(hub_serial)
    if mine is None and not another_robot_on(hub_serial):
        mine = document.get("robot_id")
    return {
        **document,
        "hub_serial": hub_serial,
        **({"robot_id": mine} if mine else {}),
    }


def _owner(document: dict[str, Any]) -> str:
    if document.get("robot_id"):
        return f"robot {document['robot_id']!r}"
    return f"hub {document.get('hub_serial')!r}"


def _coerce_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def load_calibration(
    path: Path = CALIBRATION_PATH, *, expected_hub_serial: str | None = None
) -> dict[str, dict[str, Any]]:
    """Read and sanitize the calibration file.

    Returns ``{"left": {joint: {...}}, "right": {joint: {...}}}`` with only
    recognized, numeric fields kept; an absent or unreadable file yields empty
    sides. Joint keys are not validated here — the consumer looks joints up
    by name and ignores strangers — so a file written by a newer version with
    extra joints degrades gracefully. When ``expected_hub_serial`` is given,
    an unscoped legacy document or a document for another robot is ignored.
    Omitting it retains the legacy low-level loading behavior for callers that
    are inspecting or migrating old files; hardware defaults always pass it.
    """
    global _warned_invalid
    out: dict[str, dict[str, Any]] = {side: {} for side in _SIDES}
    try:
        raw = json.loads(path.read_text())
    except FileNotFoundError:
        return out
    except Exception:  # noqa: BLE001 - a corrupt file must not kill the robot
        if not _warned_invalid:
            _warned_invalid = True
            _logger.warning(
                "Ignoring unreadable calibration file %s — fix or delete it.", path
            )
        return out
    if not isinstance(raw, dict):
        if not _warned_invalid:
            _warned_invalid = True
            _logger.warning(
                "Ignoring calibration file %s: top level is not an object.", path
            )
        return out

    if expected_hub_serial is not None:
        stored_hub_serial = raw.get("hub_serial")
        if not _belongs(raw, expected_hub_serial):
            reason = (
                "has no robot identity"
                if stored_hub_serial is None
                else f"belongs to {_owner(raw)}"
            )
            warning_key = (path, expected_hub_serial, repr(stored_hub_serial))
            if warning_key not in _warned_identity:
                _warned_identity.add(warning_key)
                _logger.warning(
                    "Ignoring calibration file %s: it %s, not the selected hub %r.",
                    path,
                    reason,
                    expected_hub_serial,
                )
            return out

    for side in _SIDES:
        joints = raw.get(side)
        if not isinstance(joints, dict):
            continue
        for joint, entry in joints.items():
            if not isinstance(entry, dict):
                continue
            clean: dict[str, Any] = {}
            for field in _STRIBECK_FIELDS:
                if field not in entry:
                    continue
                value = _coerce_float(entry.get(field))
                if value is not None and math.isfinite(value) and value >= 0.0:
                    clean[field] = value
                else:
                    _warn_dropped(
                        path,
                        side,
                        str(joint),
                        field,
                        f"{entry.get(field)!r} is not a finite number >= 0; "
                        "the coded default applies",
                    )
            for field in _IGNORED_FIELDS:
                if field in entry:
                    _warn_dropped(
                        path,
                        side,
                        str(joint),
                        field,
                        "a tuning setting, not calibration — set it in the panel "
                        "settings or with --gain",
                    )
            for field in _SCALAR_FIELDS:
                value = _coerce_float(entry.get(field))
                if value is not None:
                    if field == "kd" and value > 5.0:
                        # Saved under the old 0-50 kd wire encoding (the
                        # MIT kd field actually decodes against 0-5 on every
                        # firmware): divide by 10 to preserve the behavior
                        # the value was tuned to. No legitimate post-fix kd
                        # exceeds 5 — the encoder clamps there.
                        _logger.warning(
                            "Calibration for %s %s has kd=%.1f from the old "
                            "0-50 encoding; interpreting as %.2f on the true "
                            "0-5 scale. Re-save to silence this.",
                            side,
                            joint,
                            value,
                            value / 10.0,
                        )
                        value /= 10.0
                    clean[field] = value
            if "mass" in entry:
                mass = _coerce_float(entry.get("mass"))
                if mass is not None and math.isfinite(mass) and mass > 0.0:
                    clean["mass"] = mass
                else:
                    _logger.warning(
                        "Calibration for %s %s has an invalid mass %r (need a "
                        "positive number of kg); ignoring it.",
                        side,
                        joint,
                        entry.get("mass"),
                    )
            com = entry.get("com")
            if isinstance(com, (list, tuple)) and len(com) == 3:
                com_clean = [_coerce_float(v) for v in com]
                if all(v is not None for v in com_clean):
                    clean["com"] = com_clean
                else:
                    _logger.warning(
                        "Calibration for %s %s has a non-numeric com entry; "
                        "ignoring it.",
                        side,
                        joint,
                    )
            friction = entry.get("friction")
            if isinstance(friction, dict):
                fclean = {f: _coerce_float(friction.get(f)) for f in _FRICTION_FIELDS}
                if all(v is not None for v in fclean.values()):
                    for f in _FRICTION_OPTIONAL:
                        extra = _coerce_float(friction.get(f))
                        if extra is not None:
                            fclean[f] = extra
                    clean["friction"] = fclean
                elif any(v is not None for v in fclean.values()):
                    _logger.warning(
                        "Calibration for %s %s has a partial friction entry "
                        "(need all of fc/k/fv/fo); ignoring it.",
                        side,
                        joint,
                    )
            if "motor_correction" in entry:
                correction = entry["motor_correction"]
                try:
                    if correction is not None:
                        MotorCorrection.from_json(correction)
                    clean["motor_correction"] = correction
                except ValueError as exc:
                    _warn_dropped(path, side, str(joint), "motor_correction", str(exc))
            if clean:
                out[side][str(joint)] = clean
    return out


def slow_friction_calibrated(entry: dict[str, Any]) -> bool:
    """Whether a joint's calibration entry holds a slow-profile friction fit.

    ``tune.factory`` (slow profile, the default) and ``tune.friction
    --profile slow --save`` write the fitted Stribeck curve next to the
    friction; the standard-profile sweep and pre-#317 factory runs do not.
    A joint with it runs :data:`almond_axol.robot.config._SLOW_FRICTION_GAINS`.
    """
    return "stribeck_dfs" in entry


def joint_calibration(side: str, joint: str, hub_serial: str | None) -> dict[str, Any]:
    """One joint's calibration: the factory data under the local file."""
    if not hub_serial:
        return {}
    factory = load_factory_calibration(expected_hub_serial=hub_serial)
    local = load_calibration(expected_hub_serial=hub_serial)
    return {**factory[side].get(joint, {}), **local[side].get(joint, {})}


def load_motor_corrections(hub_serial: str | None) -> dict[tuple[str, str], Any]:
    """``{(side, joint): MotorCorrection}`` of this robot.

    The local file wins over the factory data per joint, as for every other
    calibration field. A correction measured before the joint's friction was
    calibrated is left out: the joint runs other gains since.
    """
    out: dict[tuple[str, str], Any] = {}
    for side in _SIDES:
        for joint in ("shoulder_1", "shoulder_2"):
            entry = joint_calibration(side, joint, hub_serial)
            if entry.get("motor_correction") is None:
                continue
            correction = MotorCorrection.from_json(entry["motor_correction"])
            if correction.suits(slow_friction_calibrated(entry)):
                out[side, joint] = correction
            else:
                _logger.warning(
                    "The friction calibration of the %s arm's %s changed since its "
                    "motor correction was measured, so the motor runs without one "
                    "and may vibrate. Run `axol tune.motor --%s --joint %s`.",
                    side,
                    joint,
                    side[0],
                    joint,
                )
    return out


def load_factory_calibration(
    *, expected_hub_serial: str | None = None
) -> dict[str, dict[str, Any]]:
    """The fetched factory calibration, sanitized like the local file."""
    return load_calibration(
        path=FACTORY_CALIBRATION_PATH,
        expected_hub_serial=expected_hub_serial,
    )


def factory_calibration_missing(hub_serial: str) -> bool:
    """Whether the cloud should be asked for this robot's calibration.

    Not when there is one here, nor within ten minutes of being told that
    there is none for this robot.
    """
    try:
        document = json.loads(FACTORY_CALIBRATION_PATH.read_text())
        age = time.time() - FACTORY_CALIBRATION_PATH.stat().st_mtime
    except (OSError, ValueError):
        return True
    if not isinstance(document, dict) or not _belongs(document, hub_serial):
        return True
    if any(document.get(side) for side in _SIDES):
        return False
    return "robot_id" not in document or not 0 <= age < 600


def save_factory_calibration(
    document: dict[str, Any],
    path: Path = FACTORY_CALIBRATION_PATH,
    *,
    hub_serial: str | None = None,
) -> Path:
    """Persist a fetched factory-calibration document (atomic write).

    ``hub_serial`` scopes legacy cloud documents that predate identity
    metadata. A contradictory identity is rejected instead of caching data
    under the wrong robot.
    """
    stored_hub_serial = document.get("hub_serial")
    if hub_serial is not None:
        if not hub_serial:
            raise ValueError("hub_serial must not be empty")
        if stored_hub_serial is not None and not _belongs(document, hub_serial):
            raise ValueError(
                "Factory calibration identity mismatch: document belongs to "
                f"{stored_hub_serial!r}, not {hub_serial!r}"
            )
        document = _stamp(document, hub_serial)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)
    return path


# Serializes update_joint_calibration's read-modify-write: factory calibration
# saves both arms' fits from worker threads.
_UPDATE_LOCK = threading.Lock()


def update_joint_calibration(*args: Any, **kwargs: Any) -> Path:
    """Save one joint's calibration (see :func:`_update_joint_calibration`).

    Safe to call from several threads at once.
    """
    with _UPDATE_LOCK:
        return _update_joint_calibration(*args, **kwargs)


def _update_joint_calibration(
    side: str,
    joint: str,
    *,
    kp: float | None = None,
    kd: float | None = None,
    j_eff: float | None = None,
    kd_host: float | None = None,
    kd_host_hz: float | None = None,
    kd_host_q: float | None = None,
    friction: dict[str, float] | None = None,
    com: tuple[float, float, float] | None = None,
    stribeck: dict[str, float] | None = None,
    mass: float | None = None,
    motor_correction: MotorCorrection | None | EllipsisType = ...,
    hub_serial: str | None = None,
    path: Path = CALIBRATION_PATH,
) -> Path:
    """Merge new values into one joint's calibration entry and persist.

    Only the provided fields are touched — saving PID gains or its host
    damping band does not clobber a previously saved friction fit, and vice
    versa. ``friction`` must carry all of ``fc`` / ``k`` / ``fv`` / ``fo``;
    ``com`` is the link's fitted centre of mass (metres, URDF link frame)
    and ``mass`` its mass (kg, must be positive); ``friction`` may add
    ``fl``; ``stribeck`` carries any of the ``stribeck_*`` fields (the
    low-speed friction curve and its gain).
    ``motor_correction`` is a measured correction, or ``None`` to record that
    the joint's motor needs none.
    The document is scoped to ``hub_serial`` (auto-detected when omitted) and
    stale data for another robot is never merged into it. If an existing file
    is unscoped or belongs to another robot, it is preserved in a numbered
    ``.displaced`` backup before the new robot's file replaces it. The write
    is atomic (tmp + rename), matching the settings store.
    """
    if side not in _SIDES:
        raise ValueError(f"side must be one of {_SIDES}, got {side!r}")
    if friction is not None:
        missing = [f for f in _FRICTION_FIELDS if f not in friction]
        if missing:
            raise ValueError(f"friction is missing fields: {', '.join(missing)}")
    if stribeck is not None:
        unknown = sorted(set(stribeck) - set(_STRIBECK_FIELDS))
        if unknown:
            raise ValueError(f"unknown stribeck fields: {', '.join(unknown)}")
        bad = _invalid_stribeck(stribeck)
        if bad:
            # load_calibration would drop these, so the saved fit would
            # silently never apply: refuse instead.
            raise ValueError(
                f"stribeck fields must be finite and >= 0: {', '.join(bad)}"
            )
    if mass is not None and not (math.isfinite(mass) and mass > 0.0):
        raise ValueError(f"mass must be a positive number of kg, got {mass!r}")

    if hub_serial is None:
        hub_serial = current_hub_serial()
    elif not hub_serial:
        raise ValueError("hub_serial must not be empty")
    if not hub_serial:
        raise RuntimeError(
            "Cannot save per-robot calibration without an Axol hub identity; "
            "attach the hub or explicitly supply its serial"
        )

    original: bytes | None = None
    try:
        original = path.read_bytes()
        raw = json.loads(original)
        if not isinstance(raw, dict):
            raw = {}
    except FileNotFoundError:
        raw = {}
    except Exception:  # noqa: BLE001 - start fresh rather than refuse to save
        _logger.warning("Rewriting unreadable calibration file %s.", path)
        raw = {}

    stored_hub_serial = raw.get("hub_serial")
    if not _belongs(raw, hub_serial):
        backup = (
            _backup_displaced_calibration(path, original)
            if original is not None
            else None
        )
        scope = "an unscoped legacy robot" if stored_hub_serial is None else _owner(raw)
        if backup is not None:
            _logger.warning(
                "Replacing calibration file %s for %s with calibration for "
                "hub %r; displaced values were preserved in %s.",
                path,
                scope,
                hub_serial,
                backup,
            )
        raw = {}

    raw = _stamp({**raw, "version": 1}, hub_serial)
    side_map = raw.setdefault(side, {})
    if not isinstance(side_map, dict):
        side_map = {}
        raw[side] = side_map
    entry = side_map.setdefault(joint, {})
    if not isinstance(entry, dict):
        entry = {}
        side_map[joint] = entry
    # Scrub retired fields left behind by older versions: the software
    # damping gain and the cogging cancellation series.
    entry.pop("kd_soft", None)
    entry.pop("cogging", None)

    for field, value in (
        ("kp", kp),
        ("kd", kd),
        ("j_eff", j_eff),
        ("kd_host", kd_host),
        ("kd_host_hz", kd_host_hz),
        ("kd_host_q", kd_host_q),
    ):
        if value is not None:
            entry[field] = float(value)
    if motor_correction is not ...:
        entry["motor_correction"] = (
            motor_correction.to_json() if motor_correction is not None else None
        )
    if friction is not None:
        entry["friction"] = {
            f: float(friction[f])
            for f in _FRICTION_FIELDS + _FRICTION_OPTIONAL
            if f in friction
        }
    if stribeck is not None:
        if "stribeck_dfs" in stribeck and "stribeck_gain" not in stribeck:
            # A fit saved without a gain (the tune tools, for a shoulder
            # whose motor model is not known): the gain an earlier fit saved
            # goes with that fit, or it would stay pinned over the default
            # of the motor the joint turns out to have.
            entry.pop("stribeck_gain", None)
        for field, value in stribeck.items():
            entry[field] = float(value)
    if com is not None:
        if len(com) != 3:
            raise ValueError(f"com must have 3 components, got {len(com)}")
        entry["com"] = [float(v) for v in com]
    if mass is not None:
        entry["mass"] = float(mass)
    entry["updated_at"] = (
        datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(raw, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)
    return path
