"""The measured correction of a motor that pushes unevenly.

Some RMD-X8-P20 shoulder motors deliver a torque that differs from the one
they report, once and twice per electrical cycle, and read their output angle
slightly wrong in a pattern fixed to the angle. ``axol tune.motor`` measures
both and saves a :class:`MotorCorrection` under the joint's
``motor_correction`` in the calibration file. At bring-up
:class:`almond_axol.rt.Axol` sends it to the realtime core, which applies it
(``rust/axol-rt/src/correction.rs``).

It belongs to one motor, told by its :class:`MotorIdentity`: applied to
another motor it would add the shake it is there to remove. The pattern is
fixed to the motor, not to its zero, so the zero it was measured with is saved
too, and a joint zeroed again since gets it moved by the difference
(:meth:`MotorIdentity.zero_moved`). A joint without a correction runs exactly
as it would have without this module.

Angles here are in the joint frame, so a reading that comes back a full turn
off after a motor reset changes nothing.
"""

from __future__ import annotations

import cmath
import math
from dataclasses import asdict, dataclass, field, fields
from typing import Any

#: The core's limits (``correction.rs``): it refuses a table beyond them.
MAX_READING_ERROR_RAD = 0.0105
MAX_PUSH_NM = 8.0

#: Furthest a joint's zero may have moved since its correction was measured.
MAX_ZERO_MOVE_RAD = math.radians(10.0)

DIRECTIONS = ("up", "down")  # falling, rising angle
HARMONICS = 2

#: Gain fields a correction may set, and the range each may take.
_GAIN_RANGES = {"kd": (0.0, 5.0), "kd_host": (0.0, 140.0), "kd_host_q": (0.5, 5.0)}


@dataclass(frozen=True)
class MotorIdentity:
    """What tells one motor from another, and where its zero is.

    Two are equal when they are the same motor, whatever its zero.
    """

    firmware: int
    built: int  # factory date, yymmdd
    encoder_calibration: int  # set per motor at the factory
    direction: int  # a motor set to turn the other way has other angles
    encoder_zero: int = field(compare=False)  # counts, set by zeroing the joint
    encoder_counts: int = field(compare=False)  # counts in one output turn

    @property
    def key(self) -> str:
        """The motor in a file name."""
        return (
            f"{self.firmware}-{self.built}-{self.encoder_calibration}-{self.direction}"
        )

    def zero_moved(self, since: MotorIdentity) -> float | None:
        """How far (rad) the zero moved ``since`` then, or None when it is too far.

        A joint is zeroed at one end stop, so its zero only moves by how
        exactly the stop was met. More than that means the motor was mounted
        in another position, or is another one after all.
        """
        turns = (self.encoder_zero - since.encoder_zero) / self.encoder_counts
        moved = math.tau * (turns - round(turns))
        return moved if abs(moved) <= MAX_ZERO_MOVE_RAD else None


@dataclass(frozen=True)
class MotorCorrection:
    """One joint's correction, in the joint frame.

    ``push[direction][speed][harmonic][load]`` is a complex amplitude ``c``
    (Nm), added as ``Re[c e^{i h N q}]`` at joint angle ``q``.
    """

    motor: MotorIdentity
    cycles_per_turn: float
    delay_s: float
    speeds_deg: tuple[float, ...]  # rising
    loads_nm: tuple[float, ...]  # rising, signed as the gravity torque
    push: tuple[tuple[tuple[tuple[complex, ...], ...], ...], ...]
    reading_start: float = 0.0  # rad
    reading_step: float = 0.0  # rad
    reading_error: tuple[float, ...] = ()  # rad
    gains: dict[str, float] = field(default_factory=dict)
    measured_at: str = ""
    shake: dict[str, Any] = field(default_factory=dict)  # what it did, for people

    def __post_init__(self) -> None:
        def require(ok: bool, what: str) -> None:
            if not ok:
                raise ValueError(f"motor correction: {what}")

        def rising(values: tuple[float, ...]) -> bool:
            return (
                bool(values)
                and all(map(math.isfinite, values))
                and all(a < b for a, b in zip(values, values[1:]))
            )

        require(100.0 <= self.cycles_per_turn < 400.0, "bad cycles per turn")
        require(0.0 <= self.delay_s <= 0.02, "bad delay")
        require(rising(self.speeds_deg) and self.speeds_deg[0] > 0, "bad speeds")
        require(rising(self.loads_nm), "bad loads")
        require(
            len(self.push) == len(DIRECTIONS)
            and all(len(d) == len(self.speeds_deg) for d in self.push)
            and all(len(s) == HARMONICS for d in self.push for s in d)
            and all(
                len(h) == len(self.loads_nm) for d in self.push for s in d for h in s
            ),
            "the push table has the wrong shape",
        )
        require(
            all(
                math.isfinite(abs(c)) and abs(c) <= MAX_PUSH_NM
                for d in self.push
                for s in d
                for h in s
                for c in h
            ),
            f"a push is over {MAX_PUSH_NM:g} Nm",
        )
        if self.reading_error:
            err = self.reading_error
            require(len(err) >= 2 and self.reading_step > 0.0, "bad reading map")
            require(math.isfinite(self.reading_start), "bad reading map")
            require(
                all(math.isfinite(e) and abs(e) <= MAX_READING_ERROR_RAD for e in err),
                "a reading error is too large",
            )
            require(err[0] == 0.0 == err[-1], "the reading map must end at zero")
        for name, value in self.gains.items():
            lo, hi = _GAIN_RANGES.get(name, (1.0, 0.0))
            require(lo <= value <= hi, f"bad gain {name}={value}")

    def suits(self, slow_calibrated: bool) -> bool:
        """Whether the joint still runs the gains this was measured on.

        A joint takes stiffer gains with its slow friction calibration. A
        correction measured before that carries its own ``gains``; one
        measured after has none.
        """
        return slow_calibrated != bool(self.gains)

    def message(self, side: int, motor_id: int, offset: float) -> str:
        """The core's ``M`` lines for this joint, ``joint = motor + offset``.

        For a joint zeroed again since, add :meth:`MotorIdentity.zero_moved` to
        ``offset``: the motor reads that much less at the same place.
        """
        lines = [f"motor {side} {motor_id}"]
        if self.reading_error:
            errors = " ".join(f"{e:.7f}" for e in self.reading_error)
            lines.append(
                f"reading {self.reading_start - offset:.9f} "
                f"{self.reading_step:.9f} {errors}"
            )
        if any(c for d in self.push for s in d for h in s for c in h):
            lines.append(f"push {self.cycles_per_turn} {self.delay_s}")
            for key, by_speed in zip(("up", "dn"), self.push):
                for h in range(HARMONICS):
                    turn = cmath.exp(1j * (h + 1) * self.cycles_per_turn * offset)
                    for speed, harmonics in zip(self.speeds_deg, by_speed):
                        for load, c in zip(self.loads_nm, harmonics[h]):
                            c *= turn
                            lines.append(
                                f"{key} {h + 1} {speed} {load} {c.real:.5f} {c.imag:.5f}"
                            )
        return "\n".join(lines) + "\n"

    def to_json(self) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "motor": asdict(self.motor),
            "cycles_per_turn": self.cycles_per_turn,
            "delay_s": self.delay_s,
            "speeds_deg": list(self.speeds_deg),
            "loads_nm": list(self.loads_nm),
            "push": {
                name: [
                    [[[round(c.real, 5), round(c.imag, 5)] for c in h] for h in s]
                    for s in d
                ]
                for name, d in zip(DIRECTIONS, self.push)
            },
            "gains": dict(self.gains),
            "measured_at": self.measured_at,
            "shake": self.shake,
        }
        if self.reading_error:
            doc["reading"] = {
                "start": round(self.reading_start, 9),
                "step": round(self.reading_step, 9),
                "error": [round(e, 7) for e in self.reading_error],
            }
        return doc

    @classmethod
    def from_json(cls, doc: Any) -> MotorCorrection:
        """Parse a stored correction; raises ``ValueError`` on anything unusable."""
        try:
            reading = doc.get("reading") or {}
            return cls(
                motor=MotorIdentity(
                    **{f.name: int(doc["motor"][f.name]) for f in fields(MotorIdentity)}
                ),
                cycles_per_turn=float(doc["cycles_per_turn"]),
                delay_s=float(doc["delay_s"]),
                speeds_deg=tuple(map(float, doc["speeds_deg"])),
                loads_nm=tuple(map(float, doc["loads_nm"])),
                push=tuple(
                    tuple(
                        tuple(tuple(complex(re, im) for re, im in h) for h in s)
                        for s in doc["push"][name]
                    )
                    for name in DIRECTIONS
                ),
                reading_start=float(reading.get("start", 0.0)),
                reading_step=float(reading.get("step", 0.0)),
                reading_error=tuple(map(float, reading.get("error", ()))),
                gains={k: float(v) for k, v in (doc.get("gains") or {}).items()},
                measured_at=str(doc.get("measured_at", "")),
                shake=dict(doc.get("shake") or {}),
            )
        except (AttributeError, KeyError, TypeError) as exc:
            raise ValueError(f"motor correction: {exc!r}") from exc
