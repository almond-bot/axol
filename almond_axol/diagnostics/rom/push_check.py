"""
Push check of the arm cycle (``diag.arm-cycle``).

Some RMD-X8-P20 shoulder motors push unevenly as they turn and shake the arm.
The motor can't tell: the torque it reports is smooth. Its speed can. While a
shoulder sweeps, its speed ripples in step with the motor's electrical cycle,
and :func:`~almond_axol.tuning.motor_push.unevenness` reads how much. The
first cycle is sampled at the core's full rate and judged when it ends.

``axol tune.motor`` measures and saves the correction of a motor that fails.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from ...constants import Joint
from ...tuning.motor_push import UNEVEN_LIMIT, unevenness

_CHECKED = (Joint.SHOULDER_1, Joint.SHOULDER_2)
_JOINTS_PER_ARM = len(Joint)


@dataclass(frozen=True)
class PushReading:
    """How unevenly one shoulder motor pushes."""

    side: str
    joint: Joint
    level: float  # rad/s of speed ripple
    corrected: bool = False  # it already runs a saved correction

    @property
    def ok(self) -> bool:
        return self.level < UNEVEN_LIMIT

    @property
    def name(self) -> str:
        return f"{self.side} {self.joint.value}"


class UnevenPush(RuntimeError):
    """A shoulder motor pushes unevenly."""

    def __init__(self, readings: list[PushReading]) -> None:
        self.off = [r for r in readings if not r.ok]
        names = " and ".join(r.name for r in self.off)
        verb = "push" if len(self.off) > 1 else "pushes"
        super().__init__(f"{names[:1].upper()}{names[1:]} {verb} unevenly.")

    def advice(self) -> str:
        """What the operator does next."""
        again = [r for r in self.off if r.corrected]
        if again:
            names = " and ".join(r.name for r in again)
            return f"The saved correction of {names} is not enough. Contact Almond."
        commands = " and ".join(
            f"`axol tune.motor --{r.side[0]} --joint {r.joint.value}`" for r in self.off
        )
        return (
            f"Run {commands} (Tuning → Motor in the control panel), then run this "
            "test again."
        )


class PushSampler:
    """Records every joint position the core reports through one cycle."""

    def __init__(
        self, sides: Iterable[str], corrected: Iterable[tuple[str, str]] = ()
    ) -> None:
        self._sides = tuple(sides)
        self._corrected = set(corrected)
        self._t: list[float] = []
        self._q: list[np.ndarray] = []

    def __call__(self, perf_ts: float, positions: np.ndarray, *_: object) -> None:
        """A state listener of :class:`almond_axol.rt.Axol`."""
        self._t.append(perf_ts)
        self._q.append(np.array(positions))

    def readings(self) -> list[PushReading]:
        """One reading per shoulder that swept long enough to judge."""
        out: list[PushReading] = []
        if len(self._t) < 2:
            return out
        t, q = np.array(self._t), np.array(self._q)
        for side in self._sides:
            for joint in _CHECKED:
                column = list(Joint).index(joint)
                column += 0 if side == "left" else _JOINTS_PER_ARM
                good = np.isfinite(q[:, column]) & np.isfinite(t)
                if good.sum() < 2:
                    continue
                level = unevenness(t[good], q[good, column].astype(float))
                if level is not None:
                    corrected = (side, joint.value) in self._corrected
                    out.append(PushReading(side, joint, level, corrected))
        return out


def print_push_readings(readings: list[PushReading]) -> None:
    """Print one line per motor checked."""
    print("\n=== PUSH CHECK ===")
    if not readings:
        print("No shoulder swept long enough to check its push.")
    for r in readings:
        verdict = "OK" if r.ok else "UNEVEN"
        note = "  (corrected)" if r.corrected else ""
        print(f"  {r.name:<18} {r.level:.2f} (limit {UNEVEN_LIMIT:g})  {verdict}{note}")
