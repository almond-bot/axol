"""
Torque check of the arm cycle (``diag.arm-cycle``).

A MyActuator scales the current it measures by its CURRENT_SAMPLE_RES setting
(mOhm), which has to match the resistor its drive is built with. A wrong
setting scales every torque the motor delivers while it still reports the
torque it was asked for: set to 2 with a 1 mOhm resistor, it pushes twice as
hard as commanded. The model name doesn't tell the resistor. RMD-X8-P20-120s
have come with 2 mOhm, and a batch on firmware 2026051001 with 1.

The arm's weight does tell it. While a joint sweeps slowly, the torque it
really delivers is gravity plus friction, so the *reported* torque follows the
gravity model with a slope of ``fitted resistor / setting``: 1 when they match.
Replayed over the ROM runs of four robots, correct joints read 0.84-1.08, and
three RMD-X8-P20-120s set to 2 with a 1 mOhm resistor 0.54-0.56.

The first cycle is sampled and judged when it ends (:class:`TorqueSampler`,
:func:`joint_readings`). When a joint is off, the test stops, and once the
motors are disabled :func:`correct_motors` writes the setting the measurement
points at. Anything else that throws the gravity model off (a wrong
``--payload-kg``, an unmodelled end-effector) also moves the slope, so a
setting is only written when the rest of the arm agrees with the model; see
:func:`refusal`.
"""

from __future__ import annotations

import asyncio
import math
import time
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass

import numpy as np

from ...constants import ARM_JOINTS, Joint
from ...motor import CanBus, Motor, MotorError
from ...motor.config import MyActuatorParam
from ...robot.gravity import GravityCompensator

SAMPLE_PERIOD_S = 0.05  # s

# A joint is judged on the samples where it sweeps and every other one holds.
SWEEP_MIN_SPEED = 0.15  # rad/s
HELD_MAX_SPEED = 0.08  # rad/s
SPEED_HALF_WINDOW_S = 0.1  # s — each speed spans this far either side
MIN_SAMPLES = 25
# Less gravity than this over the sweep, and friction decides the slope. Only
# the shoulder_1, shoulder_2 and elbow sweeps clear it.
MIN_GRAVITY_SPAN_NM = 4.0
MIN_R2 = 0.8  # share of the torque the fit has to explain

# Half-way to the closest wrong pair (a 2 mOhm drive set to 3 reads 0.67, a 3
# mOhm one set to 2 reads 1.5), and clear of the correct joints' 0.84-1.08.
OK_RATIO = (0.75, 1.25)

# The resistors MyActuator drives on Axol are built with (mOhm), and how far
# the measurement may sit from one to count as it.
RESISTORS_MOHM = (1.0, 2.0, 3.0)
RESISTOR_TOLERANCE = 0.2

_CHECKED = (Joint.SHOULDER_1, Joint.SHOULDER_2, Joint.ELBOW)


@dataclass(frozen=True)
class TorqueReading:
    """One joint's reported torque against the gravity model."""

    side: str
    joint: Joint
    ratio: float  # reported / expected

    @property
    def ok(self) -> bool:
        return OK_RATIO[0] <= self.ratio <= OK_RATIO[1]

    @property
    def name(self) -> str:
        return f"{self.side} {self.joint.value}"


class TorqueCheckFailed(RuntimeError):
    """A joint's reported torque doesn't match the arm's weight."""

    def __init__(self, readings: list[TorqueReading]) -> None:
        names = ", ".join(r.name for r in readings if not r.ok)
        super().__init__(f"Wrong torque on {names}.")
        self.readings = readings


def joint_readings(
    side: str,
    t: np.ndarray,  # (n,) s
    q: np.ndarray,  # (n, 7) rad, joint frame
    torque: np.ndarray,  # (n, 7) Nm as reported
    gravity: Callable[[np.ndarray], np.ndarray],  # (7,) rad -> (7,) Nm
) -> list[TorqueReading]:
    """Fit each joint's reported torque to ``a*gravity + b*sign(speed) + c``.

    ``a`` is the reading; ``b`` absorbs friction and ``c`` a constant offset.
    Joints whose sweep can't settle it (not swept, too little gravity, a poor
    fit) are left out.
    """
    if len(t) < MIN_SAMPLES:
        return []
    k = max(1, round(SPEED_HALF_WINDOW_S / float(np.median(np.diff(t)))))
    if len(t) <= 2 * k:
        return []
    dt = t[2 * k :] - t[: -2 * k]
    speed = (q[2 * k :] - q[: -2 * k]) / dt[:, None]
    q, torque = q[k:-k], torque[k:-k]
    usable = np.isfinite(speed).all(axis=1) & np.isfinite(torque).all(axis=1)

    out: list[TorqueReading] = []
    for joint in _CHECKED:
        i = ARM_JOINTS.index(joint)
        others = np.abs(np.delete(speed, i, axis=1)).max(axis=1)
        rows = usable & (np.abs(speed[:, i]) > SWEEP_MIN_SPEED)
        rows &= others < HELD_MAX_SPEED
        if rows.sum() < MIN_SAMPLES:
            continue
        g = np.array([gravity(pose)[i] for pose in q[rows]])
        if np.ptp(g) < MIN_GRAVITY_SPAN_NM:
            continue
        y = torque[rows, i]
        a = np.column_stack((g, np.sign(speed[rows, i]), np.ones(len(g))))
        coef = np.linalg.lstsq(a, y, rcond=None)[0]
        spread = float(np.var(y))
        if spread <= 0.0 or 1.0 - float(np.var(y - a @ coef)) / spread < MIN_R2:
            continue
        out.append(TorqueReading(side, joint, float(coef[0])))
    return out


class TorqueSampler:
    """Records both arms' positions and reported torques through one cycle."""

    def __init__(
        self,
        gravity: GravityCompensator,
        read: Callable[
            [],
            Awaitable[
                tuple[
                    tuple[np.ndarray | None, np.ndarray | None],
                    tuple[np.ndarray | None, np.ndarray | None],
                ]
            ],
        ],
        sides: Iterable[str],
    ) -> None:
        self._gravity = gravity
        self._read = read
        self._rows: dict[str, list[tuple[float, np.ndarray, np.ndarray]]] = {
            side: [] for side in sides
        }

    async def run(self) -> None:
        """Sample until cancelled. Cached state only: no CAN traffic."""
        n = len(ARM_JOINTS)
        while True:
            now = time.monotonic()
            positions, torques = await self._read()
            for side, q, tau in zip(("left", "right"), positions, torques):
                if side in self._rows and q is not None and tau is not None:
                    self._rows[side].append((now, np.array(q[:n]), np.array(tau[:n])))
            await asyncio.sleep(SAMPLE_PERIOD_S)

    def readings(self) -> list[TorqueReading]:
        out: list[TorqueReading] = []
        for side, rows in self._rows.items():
            if not rows:
                continue
            t, q, tau = (np.array(column) for column in zip(*rows))
            is_left = side == "left"
            out += joint_readings(
                side,
                t,
                q,
                tau,
                lambda pose, is_left=is_left: self._gravity.gravity_arm(
                    pose, is_left=is_left
                ),
            )
        return out


def matching_resistor(setting: float, ratio: float) -> float | None:
    """The resistor (mOhm) a motor on ``setting`` reading ``ratio`` is built
    with, or None when the measurement isn't close to one."""
    fitted = setting * ratio
    best = min(RESISTORS_MOHM, key=lambda r: abs(fitted / r - 1.0))
    return best if abs(fitted / best - 1.0) <= RESISTOR_TOLERANCE else None


def refusal(
    reading: TorqueReading, readings: list[TorqueReading], payload_kg: float
) -> str | None:
    """Why ``reading`` can't be put down to its motor's setting, or None.

    A wrong item mass moves every joint of the arm, the elbow the most: it
    carries the least of the arm's own weight. So a shoulder is only corrected
    when the same arm's elbow reads right, and an elbow only when a shoulder
    does and the grippers are empty.
    """
    arm = {r.joint: r for r in readings if r.side == reading.side}
    if reading.joint is Joint.ELBOW:
        if payload_kg > 0.0:
            return "Run the test again with empty grippers and a payload of 0 kg"
        shoulders = (arm.get(Joint.SHOULDER_1), arm.get(Joint.SHOULDER_2))
        if any(r is not None and r.ok for r in shoulders):
            return None
    else:
        elbow = arm.get(Joint.ELBOW)
        if elbow is not None and elbow.ok:
            return None
    return (
        f"The rest of the {reading.side} arm doesn't confirm it. Check that the "
        "payload matches what the grippers hold, then run the test again with "
        "all joints selected"
    )


async def _correct_motor(bus: CanBus, reading: TorqueReading) -> str:
    """Write one disabled motor's CURRENT_SAMPLE_RES; returns the change."""
    motor = Motor(bus, reading.joint)
    if await motor.is_holding():
        # The setting scales a live hold's torque the moment it is written.
        raise MotorError("the motor is still enabled")
    param = MyActuatorParam.CURRENT_SAMPLE_RES
    setting = await motor.read_config(param)
    fitted = matching_resistor(setting, reading.ratio)
    if fitted is None or math.isclose(fitted, setting, abs_tol=1e-3):
        raise MotorError(
            f"a setting of {setting:g} mOhm doesn't explain {reading.ratio:.2f}x"
        )
    await motor.write_config(param, fitted)
    stored = await motor.read_config(param)
    if not math.isclose(stored, fitted, abs_tol=1e-3):
        raise MotorError(f"it reads {stored:g} mOhm after writing {fitted:g}")
    return f"from {setting:g} to {fitted:g} mOhm"


async def correct_motors(
    readings: list[TorqueReading], channels: Mapping[str, str], payload_kg: float
) -> bool:
    """Correct every joint that is off, printing each result.

    Call with the motors disabled and the buses free. Returns whether every
    one of them was corrected.
    """
    all_corrected = True
    for side, channel in channels.items():
        off = [r for r in readings if r.side == side and not r.ok]
        if not off:
            continue
        bus = CanBus(channel)
        await bus.start()
        try:
            for reading in off:
                reason = refusal(reading, readings, payload_kg)
                if reason is None:
                    try:
                        change = await _correct_motor(bus, reading)
                    except (MotorError, asyncio.TimeoutError, OSError) as exc:
                        reason = f"{exc}. Contact Almond"
                    else:
                        print(
                            f"  Changed {reading.name}'s current sample "
                            f"resistor {change}."
                        )
                        continue
                all_corrected = False
                print(f"  Did not change {reading.name}. {reason}.")
        finally:
            await bus.close()
    return all_corrected


def print_readings(readings: list[TorqueReading]) -> None:
    """Print one line per joint checked."""
    print("\n=== TORQUE CHECK ===")
    if not readings:
        print("No joint moved enough weight to check its torque.")
    for r in readings:
        verdict = "OK" if r.ok else "WRONG"
        print(f"  {r.name:<18} {r.ratio:.2f}x the expected torque  {verdict}")
