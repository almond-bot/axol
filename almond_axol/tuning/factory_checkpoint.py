"""The checkpoint a factory calibration run leaves, so a stopped run resumes.

``axol tune.factory`` sweeps 14 joints over about 1.5 hours and already saves
each joint's fit to ``~/.almond/calibration.json`` before the next joint
sweeps. What it could not do is pick up where it stopped. This module holds
the record that makes that safe: which joints finished, what they fitted, and
every input the run was started with.

Why the inputs are part of the record. Each arm runs distal to proximal
because a proximal joint's gravity fit runs against the CoMs the distal
joints already saved (see ``tune.factory``). Skipping a joint on resume is
therefore only sound when the joints before it were fitted under the same
conditions: the same robot, the same sweep profile and speeds, the same link
masses and CoMs, the same gravity policy. Resume with any of those changed
and the proximal fits are attributed against the wrong distal model, and
nothing downstream would catch it. So :func:`blockers` refuses rather than
warns, and it names every reason it found.

The saved fits are checked too. ``tune.friction --save``, ``tune.gravity
--save`` and a hand-edited file can all replace what a finished joint wrote
to ``~/.almond/calibration.json``, which would leave the resumed proximal
sweeps running against numbers this run never measured. A finished joint
whose values are no longer in the calibration file, or no longer match,
blocks the resume.

Age blocks it as well. Friction depends on how warm a motor is, so a run
picked up the next morning measures cold joints into a set of warm ones.
:data:`RESUME_MAX_AGE_H` is how long a checkpoint stays resumable.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

CHECKPOINT_VERSION = 1
CHECKPOINT_PATH = Path.home() / ".almond" / "tune_factory_checkpoint.json"
# How long a stopped run stays resumable (hours). Past this the joints that
# finished were measured at a different temperature from the ones left.
RESUME_MAX_AGE_H = 8.0
# How far two saved numbers may drift and still count as the same fit. The
# calibration file rounds what it stores, so this is a rounding tolerance,
# not a physical one.
_SAME = 1e-6

_SIDES = ("left", "right")


class CheckpointError(RuntimeError):
    """The checkpoint file exists but cannot be read as one."""


@dataclass(frozen=True)
class RunInputs:
    """Everything about a run that the joints already fitted depend on.

    Two runs with equal inputs produce fits that can be mixed; two runs
    without cannot (see the module docstring).
    """

    hub_serial: str
    arms: str
    profile: str
    velocities_deg: tuple[float, ...]
    stribeck_gain: float | None
    keep_gravity: bool
    # ``{side: {joint: {"mass": float, "com": [x, y, z]}}}``, the operator's
    # custom-link numbers, already written to the calibration file.
    overrides: dict[str, dict[str, dict[str, Any]]] = field(default_factory=dict)

    def as_json(self) -> dict[str, Any]:
        return {
            "hub_serial": self.hub_serial,
            "arms": self.arms,
            "profile": self.profile,
            "velocities_deg": [_round(v) for v in self.velocities_deg],
            "stribeck_gain": (
                None if self.stribeck_gain is None else _round(self.stribeck_gain)
            ),
            "keep_gravity": self.keep_gravity,
            "overrides": _normalize_overrides(self.overrides),
        }

    @classmethod
    def from_json(cls, data: Any) -> RunInputs:
        if not isinstance(data, dict):
            raise CheckpointError("the run's inputs are not an object")
        try:
            velocities = tuple(float(v) for v in data["velocities_deg"])
        except (KeyError, TypeError, ValueError) as exc:
            raise CheckpointError(f"the run's sweep speeds are unreadable: {exc}")
        gain = data.get("stribeck_gain")
        return cls(
            hub_serial=str(data.get("hub_serial", "")),
            arms=str(data.get("arms", "")),
            profile=str(data.get("profile", "")),
            velocities_deg=velocities,
            stribeck_gain=None if gain is None else float(gain),
            keep_gravity=bool(data.get("keep_gravity", False)),
            overrides=_normalize_overrides(data.get("overrides") or {}),
        )

    def differences(self, other: RunInputs) -> list[str]:
        """What a resume would change about this run, in the operator's words."""
        out: list[str] = []
        if self.hub_serial != other.hub_serial:
            out.append(
                f"it was run on robot {self.hub_serial or 'unknown'}, this is "
                f"{other.hub_serial or 'unknown'}"
            )
        if self.arms != other.arms:
            out.append(f"it ran arms {self.arms}, this run asks for {other.arms}")
        if self.profile != other.profile:
            out.append(
                f"it used the {self.profile} profile, this run asks for {other.profile}"
            )
        if _rounded(self.velocities_deg) != _rounded(other.velocities_deg):
            out.append(
                f"it swept at {_speeds(self.velocities_deg)} deg/s, this run asks "
                f"for {_speeds(other.velocities_deg)}"
            )
        if _opt_round(self.stribeck_gain) != _opt_round(other.stribeck_gain):
            out.append(
                f"its Stribeck share was {_shown(self.stribeck_gain)}, this run "
                f"asks for {_shown(other.stribeck_gain)}"
            )
        if self.keep_gravity != other.keep_gravity:
            out.append(
                "it fitted the gravity model and this run keeps it"
                if other.keep_gravity
                else "it kept the gravity model and this run fits it"
            )
        if _normalize_overrides(self.overrides) != _normalize_overrides(
            other.overrides
        ):
            out.append("its link masses or centres of mass differ from this run's")
        return out


@dataclass
class Checkpoint:
    """A factory calibration run, as far as it got."""

    inputs: RunInputs
    started_at: str
    updated_at: str
    # ``{side: [joint, ...]}`` in the order they finished. A joint is here
    # once its sweep is over, whether or not a fit came out of it: a resume
    # has to leave the robot where an uninterrupted run would have left it.
    finished: dict[str, list[str]] = field(default_factory=dict)
    # ``{side: {joint: entry}}`` for the joints that did fit something.
    entries: dict[str, dict[str, dict[str, Any]]] = field(default_factory=dict)

    def as_json(self) -> dict[str, Any]:
        return {
            "version": CHECKPOINT_VERSION,
            "started_at": self.started_at,
            "updated_at": self.updated_at,
            "inputs": self.inputs.as_json(),
            "finished": {s: list(j) for s, j in self.finished.items()},
            "entries": {
                s: {j: dict(e) for j, e in joints.items()}
                for s, joints in self.entries.items()
            },
        }

    @classmethod
    def from_json(cls, data: Any) -> Checkpoint:
        if not isinstance(data, dict):
            raise CheckpointError("the top level is not an object")
        version = data.get("version")
        if version != CHECKPOINT_VERSION:
            raise CheckpointError(
                f"it was written by another version (found {version!r}, "
                f"this one writes {CHECKPOINT_VERSION})"
            )
        finished = data.get("finished") or {}
        entries = data.get("entries") or {}
        if not isinstance(finished, dict) or not isinstance(entries, dict):
            raise CheckpointError("its finished joints are unreadable")
        return cls(
            inputs=RunInputs.from_json(data.get("inputs")),
            started_at=str(data.get("started_at", "")),
            updated_at=str(data.get("updated_at", "")),
            finished={
                str(s): [str(j) for j in joints]
                for s, joints in finished.items()
                if isinstance(joints, list)
            },
            entries={
                str(s): {
                    str(j): dict(e) for j, e in joints.items() if isinstance(e, dict)
                }
                for s, joints in entries.items()
                if isinstance(joints, dict)
            },
        )

    def finished_on(self, side: str) -> list[str]:
        return list(self.finished.get(side, ()))

    def entries_on(self, side: str) -> dict[str, dict[str, Any]]:
        return {j: dict(e) for j, e in self.entries.get(side, {}).items()}

    def total_finished(self) -> int:
        return sum(len(j) for j in self.finished.values())


def start(inputs: RunInputs, *, now: datetime | None = None) -> Checkpoint:
    """A checkpoint for a run that is about to sweep its first joint."""
    stamp = _utc_text(now)
    return Checkpoint(inputs=inputs, started_at=stamp, updated_at=stamp)


def record(
    checkpoint: Checkpoint,
    side: str,
    joint: str,
    entry: dict[str, Any] | None,
    *,
    path: Path | None = None,
    now: datetime | None = None,
) -> None:
    """Note that ``joint`` finished sweeping, and save the checkpoint.

    ``entry`` is what the joint fitted, or ``None`` when no fit came out of
    it. Either way the joint counts as finished.
    """
    finished = checkpoint.finished.setdefault(side, [])
    if joint not in finished:
        finished.append(joint)
    if entry:
        checkpoint.entries.setdefault(side, {})[joint] = dict(entry)
    checkpoint.updated_at = _utc_text(now)
    write(checkpoint, path=path)


def write(checkpoint: Checkpoint, *, path: Path | None = None) -> Path:
    """Save the checkpoint, replacing it in one step."""
    path = path or CHECKPOINT_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f"{path.suffix}.tmp")
    tmp.write_text(json.dumps(checkpoint.as_json(), indent=2) + "\n")
    os.replace(tmp, path)
    return path


def read(path: Path | None = None) -> Checkpoint | None:
    """The saved checkpoint, or ``None`` when there is no file.

    Raises:
        CheckpointError: There is a file and it is not a checkpoint this
            version can resume from.
    """
    path = path or CHECKPOINT_PATH
    try:
        raw = json.loads(path.read_text())
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        raise CheckpointError(f"{path} could not be read: {exc}")
    return Checkpoint.from_json(raw)


def clear(path: Path | None = None) -> None:
    """Drop the checkpoint; a finished run has nothing to resume."""
    path = path or CHECKPOINT_PATH
    path.unlink(missing_ok=True)


def age_hours(checkpoint: Checkpoint, *, now: datetime | None = None) -> float | None:
    """Hours since the last joint finished, or ``None`` on an unreadable time."""
    try:
        then = datetime.fromisoformat(checkpoint.updated_at)
    except ValueError:
        return None
    if then.tzinfo is None:
        then = then.replace(tzinfo=UTC)
    moment = now or datetime.now(UTC)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return (moment - then).total_seconds() / 3600.0


def blockers(
    checkpoint: Checkpoint,
    inputs: RunInputs,
    saved: dict[str, dict[str, Any]],
    *,
    now: datetime | None = None,
    max_age_h: float = RESUME_MAX_AGE_H,
) -> list[str]:
    """Every reason this checkpoint must not be resumed into ``inputs``.

    An empty list means the joints it finished can be skipped. ``saved`` is
    the calibration file as :func:`~almond_axol.robot.calibration.load_calibration`
    returns it, for this robot.
    """
    out = [
        f"The stopped run is not this one: {why}."
        for why in checkpoint.inputs.differences(inputs)
    ]
    age = age_hours(checkpoint, now=now)
    if age is None:
        out.append("The stopped run does not say when it last finished a joint.")
    elif age > max_age_h:
        out.append(
            f"The stopped run last finished a joint {age:.1f} hours ago, over the "
            f"{max_age_h:g} hour limit. Motors cool down, so its friction fits no "
            "longer match what the remaining joints would measure."
        )
    out.extend(_saved_problems(checkpoint, saved))
    return out


def _saved_problems(
    checkpoint: Checkpoint, saved: dict[str, dict[str, Any]]
) -> list[str]:
    """Finished joints whose fits are no longer in the calibration file."""
    out: list[str] = []
    for side in _SIDES:
        for joint, entry in sorted(checkpoint.entries.get(side, {}).items()):
            stored = (saved.get(side) or {}).get(joint)
            if stored is None:
                out.append(
                    f"The calibration file no longer holds the {side} {joint} fit "
                    "the stopped run saved."
                )
                continue
            changed = _changed_fields(entry, stored)
            if changed:
                out.append(
                    f"The {side} {joint} values in the calibration file are not the "
                    f"ones the stopped run saved ({', '.join(changed)} differ). "
                    "Something saved over them, such as tune.friction --save, "
                    "tune.gravity --save or a hand edit."
                )
    return out


def _changed_fields(entry: dict[str, Any], stored: dict[str, Any]) -> list[str]:
    """Which of a finished joint's saved numbers no longer match."""
    out: list[str] = []
    friction = entry.get("friction")
    if isinstance(friction, dict):
        have = stored.get("friction")
        if not isinstance(have, dict) or not _same_map(friction, have):
            out.append("friction")
    com = entry.get("com")
    if com is not None and not _same_seq(com, stored.get("com")):
        out.append("centre of mass")
    mass = entry.get("mass")
    if mass is not None and not _same_number(mass, stored.get("mass")):
        out.append("mass")
    stribeck = {k: v for k, v in entry.items() if k.startswith("stribeck")}
    if stribeck and not _same_map(stribeck, stored):
        out.append("Stribeck")
    return out


def _same_map(want: dict[str, Any], have: dict[str, Any]) -> bool:
    return all(_same_number(v, have.get(k)) for k, v in want.items())


def _same_seq(want: Any, have: Any) -> bool:
    try:
        wanted = [float(v) for v in want]
        found = [float(v) for v in have]
    except (TypeError, ValueError):
        return False
    return len(wanted) == len(found) and all(
        abs(a - b) <= _SAME for a, b in zip(wanted, found, strict=True)
    )


def _same_number(want: Any, have: Any) -> bool:
    try:
        return abs(float(want) - float(have)) <= _SAME
    except (TypeError, ValueError):
        return False


def _normalize_overrides(
    overrides: Any,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Link overrides in one shape, so two runs' numbers compare as written."""
    out: dict[str, dict[str, dict[str, Any]]] = {}
    if not isinstance(overrides, dict):
        return out
    for side, joints in sorted(overrides.items()):
        if not isinstance(joints, dict):
            continue
        side_out: dict[str, dict[str, Any]] = {}
        for joint, values in sorted(joints.items()):
            if not isinstance(values, dict):
                continue
            entry: dict[str, Any] = {}
            mass = values.get("mass")
            if mass is not None:
                entry["mass"] = _round(float(mass), 6)
            com = values.get("com")
            if com is not None:
                entry["com"] = [_round(float(v), 6) for v in com]
            if entry:
                side_out[str(joint)] = entry
        if side_out:
            out[str(side)] = side_out
    return out


def _rounded(values: tuple[float, ...]) -> tuple[float, ...]:
    return tuple(_round(v) for v in values)


def _opt_round(value: float | None) -> float | None:
    return None if value is None else _round(value)


def _round(value: float, places: int = 3) -> float:
    return round(float(value), places)


def _speeds(values: tuple[float, ...]) -> str:
    return " ".join(f"{v:g}" for v in values) or "none"


def _shown(value: float | None) -> str:
    return "per joint" if value is None else f"{value:g}"


def _utc_text(now: datetime | None = None) -> str:
    moment = now or datetime.now(UTC)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return moment.astimezone(UTC).replace(microsecond=0).isoformat()
