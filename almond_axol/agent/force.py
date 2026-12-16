"""What pushes on a gripper, from its arm's joint torques.

Axol has no force sensor at the wrist. Each joint reports its torque, and
what is left of it after gravity (the residual, Nm) is friction, the model's
error and whatever pushes on the arm. :class:`Wrench` turns the seven
residuals into the force and the turning force on the gripper at a point:
its fingertips, the tip of what it holds, or any other point that moves
with it.

**How.** A force ``f`` and a moment ``m`` on the gripper at a point cost the
joints ``-J.T @ [f, m]``, ``J`` being the Jacobian of that point. Seven
readings, six unknowns: they are solved by least squares with each joint
weighted by its noise. The moment at a contact is small (a fingertip carries
little of it), so it starts out as zero give or take :attr:`Wrench.moment_sd`
and only the readings move it. That keeps a push sideways from being told as
a moment.

**Friction.** Most of a residual with nothing touching is the joints' own
friction, about 1 Nm at the shoulders, and it points the way each joint turns:
in descents recorded on a robot the sign of every joint's residual was its
direction's. So it is followed joint by joint (it turns round within
:data:`SETTLE_RAD` of the joint turning back, and stays where it was while the
joint stands) and taken out. How much it is comes from the arm itself, each
time it moves freely (:meth:`Wrench.zero`).

**The baseline.** What is left is the model's error. It is taken out with
readings from moments before, when nothing touched, and drifts as the arm goes
on. Every figure comes with its own uncertainty, which grows with that and
with friction that isn't sure (:data:`DRIFT_NM`). An axis the posture can't
tell (:meth:`Reading.known`) says so instead of reading zero.

**What to expect.** The wrist joints feel a push across the fingers (0.2 m
away, with little friction); along the fingers only the shoulder and the
elbow do. :func:`resolution` gives the figures for a posture, and
``docs/guides/agent.mdx`` what they mean for a task.

The signs: a reading is what the surroundings do to the gripper. A table
under the fingertips reads as a force up.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np

ARM_JOINTS = 7
GRAVITY = 9.81
# Each joint's noise from one reading to the next (Nm), shoulder to wrist:
# from descents on a robot, both arms.
WHITE_NM = np.array([0.26, 0.26, 0.10, 0.09, 0.06, 0.05, 0.05])
# How much a joint's residual wanders in free air over DRIFT_M of slow travel
# after its baseline (Nm, one standard deviation), and over any distance
# (DRIFT_MAX).
DRIFT_NM = np.array([0.60, 0.50, 0.20, 0.20, 0.11, 0.09, 0.09])
DRIFT_M = 0.03
# ... with this much of it there at once (m).
DRIFT_FROM_M = 0.004
DRIFT_MAX = 1.6
# Each joint's friction (Nm), from the same descents: how far its residual was
# off zero, always the way it turned. An arm's own may be between these shares
# of it.
FRICTION_NM = np.array([1.1, 0.9, 0.75, 0.4, 0.5, 0.2, 0.27])
FRICTION_SHARES = (0.3, 2.0)
# Friction has turned round once the joint has by twice this (rad).
SETTLE_RAD = 0.0008
# How sure friction is (shares of it): of its size, while it turns round, and
# of a joint that hasn't moved yet.
FRICTION_SIZE_SD = 0.2
FRICTION_TURNING_SD = 0.35
FRICTION_UNKNOWN_SD = 0.6
# Readings are smoothed over this long (s).
SMOOTH_S = 0.04
# What a force and a moment are taken to be before any reading (N, Nm).
FORCE_SD = 40.0
MOMENT_SD = 0.5
# ... and a moment about an axis the gripper turns something about (Nm).
TURNING_SD = 4.0
# An axis whose uncertainty is more than this can't be told (N, Nm).
TELL_N = 5.0
TELL_NM = 0.5
# A baseline is made of this much of a history (s) and at least this many
# readings. One that follows the arm in free air (Wrench.roll) leaves out the
# last LAG_S (s), so a push rising now isn't in it, and stays within
# ROLL_SDS of what the joints drift by of the first one.
BASELINE_S = 0.5
BASELINE_MIN = 4
LAG_S = 0.35
ROLL_SDS = 1.0


@dataclass(frozen=True)
class Load:
    """What a gripper holds: its weight, and its centre in the tip frame."""

    kg: float
    centre: np.ndarray = field(default_factory=lambda: np.zeros(3))
    """Where it is, from the fingertips (tip frame, m)."""
    sd_kg: float = 0.0
    sd_m: float = 0.0

    @property
    def weight(self) -> float:
        return self.kg * GRAVITY

    def torques(self, frames: Any) -> np.ndarray:
        """What holding it up costs each joint (Nm)."""
        position, rotation = frames.tip
        at = np.asarray(position) + np.asarray(rotation) @ self.centre
        return frames.jacobian(at)[2] * self.weight


@dataclass(frozen=True)
class Reading:
    """The push on the gripper at :attr:`point` (torso frame)."""

    t: float
    point: np.ndarray
    force: np.ndarray
    """N, on the gripper."""
    moment: np.ndarray
    """Nm about :attr:`point`, on the gripper."""
    cov: np.ndarray
    """Their covariance ``(6, 6)``."""
    share: np.ndarray
    """How much of a true push along each combination the estimate keeps
    ``(6, 6)``: the rest is put down to not being able to tell."""
    leftover: np.ndarray
    """Each joint's torque no push on the gripper explains (Nm)."""

    def along(self, axis: Any) -> tuple[float, float]:
        """The force along ``axis`` (unit) and its uncertainty (N)."""
        return self._one(np.concatenate([np.asarray(axis, np.float64), np.zeros(3)]))

    def about(self, axis: Any) -> tuple[float, float]:
        """The moment about ``axis`` (unit) and its uncertainty (Nm)."""
        return self._one(np.concatenate([np.zeros(3), np.asarray(axis, np.float64)]))

    def _one(self, a: np.ndarray) -> tuple[float, float]:
        wrench = np.concatenate([self.force, self.moment])
        kept = float(a @ self.share @ a)
        sd = math.sqrt(max(float(a @ self.cov @ a), 0.0))
        if kept < 0.2:
            return float(a @ wrench), sd
        # As least squares alone would put it along this axis.
        return float(a @ wrench) / kept, sd / math.sqrt(kept)

    def known(self, axis: Any) -> bool:
        """Whether this posture can tell a force along ``axis``."""
        return self.along(axis)[1] <= TELL_N

    def across(self, axis: Any) -> tuple[float, float]:
        """The force across ``axis`` (N) and its largest uncertainty."""
        a = np.asarray(axis, np.float64)
        P = np.eye(3) - np.outer(a, a)
        side = P @ self.force
        values = np.linalg.eigvalsh(P @ self.cov[:3, :3] @ P)
        return float(np.linalg.norm(side)), math.sqrt(max(float(values[-1]), 0.0))


def solve(
    jacobian: np.ndarray,
    torques: np.ndarray,
    noise: np.ndarray,
    *,
    force_sd: float = FORCE_SD,
    moment_sd: float = MOMENT_SD,
    turning: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The wrench behind ``torques`` (``(7,)``, baseline taken out; NaN: no
    reading), its covariance, the share of a true one kept, and what is left
    of each joint's torque. ``turning``: an axis a large moment may be about
    (:data:`TURNING_SD`)."""
    good = np.isfinite(torques)
    y = np.where(good, torques, 0.0)
    w = np.where(good, 1.0 / np.maximum(noise, 1e-3) ** 2, 0.0)
    J = np.asarray(jacobian, np.float64)
    info = (J * w) @ J.T
    spread = np.diag([force_sd**2.0] * 3 + [moment_sd**2.0] * 3)
    if turning is not None:
        spread[3:, 3:] += np.outer(turning, turning) * TURNING_SD**2
    prior = np.linalg.inv(spread)
    cov = np.linalg.inv(info + prior)
    wrench = -cov @ ((J * w) @ y)
    leftover = np.where(good, y + J.T @ wrench, 0.0)
    return wrench, cov, cov @ info, leftover


class Wrench:
    """The push on one arm's gripper, reading by reading (module docs).

    Args:
        kinematics: ``frames(q_arm, side)`` with a tip and a Jacobian.
        side:       ``"left"`` or ``"right"``.
        offset:     The point it is told at, from the fingertips (tip frame,
                    m): the tip of what the gripper holds.
        load:       What the gripper holds, taken out of the readings.
        moment_sd:  How large a moment at the point may be (Nm): more for a
                    firm grip on something fixed, less for a bare fingertip.
        turning:    The axis the gripper turns something about (tip frame,
                    unit), or None.
        friction:   Each joint's friction (Nm), as an earlier move of the arm
                    measured it (:attr:`friction`).
    """

    def __init__(
        self,
        kinematics: Any,
        side: str,
        *,
        offset: Any = None,
        load: Load | None = None,
        moment_sd: float = MOMENT_SD,
        turning: Any = None,
        smooth_s: float = SMOOTH_S,
        friction: np.ndarray | None = None,
    ) -> None:
        self._kin = kinematics
        self.side = side
        self.offset = (
            np.zeros(3) if offset is None else np.asarray(offset, np.float64).copy()
        )
        self.load = load
        self.moment_sd = float(moment_sd)
        self.turning = None if turning is None else np.asarray(turning, np.float64)
        self._smooth = float(smooth_s)
        self._r: np.ndarray | None = None
        self._last_t: float | None = None
        self._history: deque[tuple[float, np.ndarray, np.ndarray, np.ndarray]] = deque()
        self._base: np.ndarray | None = None
        self._first: np.ndarray | None = None
        self._base_noise = WHITE_NM / 2.0
        # Since the baseline: how far the point went.
        self._from: np.ndarray | None = None
        self._far = 0.0
        self.friction = (FRICTION_NM if friction is None else friction).copy()
        # Which way friction points at each joint (-1..1), whether it is
        # known, how far the joint went, and how it was at the baseline.
        self._way = np.zeros(ARM_JOINTS)
        self._gone = np.zeros(ARM_JOINTS)
        self._way_then = np.zeros(ARM_JOINTS)
        self._q: np.ndarray | None = None
        self.reading: Reading | None = None

    @property
    def zeroed(self) -> bool:
        return self._base is not None

    def point(self, frames: Any) -> np.ndarray:
        position, rotation = frames.tip
        return np.asarray(position, np.float64) + np.asarray(rotation) @ self.offset

    def feed(self, q_arm: Any, residual: Any, now: float) -> bool:
        """Take one reading: the measured joints and their residuals. False
        when it can't be used."""
        r = np.asarray(residual, np.float64).reshape(-1)[:ARM_JOINTS]
        q = np.asarray(q_arm, np.float64).reshape(-1)[:ARM_JOINTS]
        if r.shape != (ARM_JOINTS,) or q.shape != (ARM_JOINTS,):
            return False
        if not np.all(np.isfinite(q)) or np.count_nonzero(np.isfinite(r)) < 6:
            return False
        frames = self._kin.frames(q, self.side)
        if self.load is not None:
            r = r - self.load.torques(frames)
        if self._q is not None:
            step = q - self._q
            self._way = np.clip(self._way + step / SETTLE_RAD, -1.0, 1.0)
            self._gone = self._gone + np.abs(step)
        self._q = q.copy()
        dt = 0.0 if self._last_t is None else max(0.0, now - self._last_t)
        self._last_t = now
        if self._r is None:
            self._r = r
        else:
            alpha = 1.0 - math.exp(-dt / self._smooth) if self._smooth > 0 else 1.0
            self._r = np.where(
                np.isfinite(r) & np.isfinite(self._r),
                self._r + alpha * (r - self._r),
                r,
            )
        point = self.point(frames)
        self._history.append((now, r, self._way.copy(), point))
        while now - self._history[0][0] > BASELINE_S + LAG_S:
            self._history.popleft()
        if self._from is not None:
            self._far = max(self._far, float(np.linalg.norm(point - self._from)))
        if self._base is not None:
            self.reading = self._solve(frames, point, now)
        return True

    @property
    def sure(self) -> np.ndarray:
        """Which joints' friction is known: they moved since the start."""
        return self._gone >= 2.0 * SETTLE_RAD

    def zero(self, *, seconds: float = BASELINE_S) -> bool:
        """Take the last ``seconds`` of readings as nothing touching. False
        without enough of them."""
        if not self._history:
            return False
        end = self._history[-1][0]
        kept = [h for h in self._history if end - h[0] <= seconds]
        if len(kept) < BASELINE_MIN:
            return False
        self._learn(kept)
        self._take(kept)
        self._first = self._base
        return True

    def roll(self) -> None:
        """Nothing touches now, as far as one can tell: let the baseline
        follow the arm, :data:`LAG_S` behind. It stays near the first one, so
        a push that grows slowly still shows."""
        if self._first is None or not self._history:
            return
        end = self._history[-1][0]
        kept = [h for h in self._history if end - h[0] >= LAG_S]
        if len(kept) < BASELINE_MIN:
            return
        self._take(kept)
        most = ROLL_SDS * DRIFT_NM
        assert self._base is not None
        self._base = self._first + np.clip(self._base - self._first, -most, most)

    def _learn(self, kept: list[Any]) -> None:
        """Each joint's friction from an arm moving freely: what its residual
        is off zero the way it turns, half of it the usual."""
        way = np.asarray([h[2] for h in kept]).mean(0)
        r = np.asarray([h[1] for h in kept])
        mean = np.where(np.isfinite(r), r, 0.0).mean(0)
        low, high = FRICTION_SHARES
        seen = np.clip(mean * np.sign(way), low * FRICTION_NM, high * FRICTION_NM)
        moving = np.abs(way) > 0.9
        self.friction = np.where(moving, 0.5 * (self.friction + seen), self.friction)

    def _take(self, kept: list[Any]) -> None:
        r = np.asarray([h[1] for h in kept])
        way = np.asarray([h[2] for h in kept])
        good = np.isfinite(r)
        rest = np.where(good, r, 0.0) - self.friction * way
        self._base = np.median(rest, 0)
        n = max(1.0, len(kept) / 3.0)  # neighbours aren't independent
        spread = np.where(good, rest, self._base).std(0)
        self._base_noise = np.maximum(spread, WHITE_NM) / math.sqrt(n)
        self._way_then = way.mean(0)
        self._from = kept[-1][3]
        self._far = float(np.linalg.norm(self._history[-1][3] - kept[-1][3]))

    def noise(self) -> np.ndarray:
        """Each joint's uncertainty now (Nm)."""
        tau = max(self._smooth, 0.01)
        # Readings come about every 20 ms.
        white = WHITE_NM * math.sqrt(min(1.0, 0.02 / (2.0 * tau)))
        drift = DRIFT_NM * min(
            DRIFT_MAX, math.sqrt((self._far + DRIFT_FROM_M) / DRIFT_M)
        )
        sure = self.sure
        size = FRICTION_SIZE_SD * np.abs(self._way - self._way_then)
        turning = FRICTION_TURNING_SD * (1.0 - np.abs(self._way))
        rub = np.where(sure, np.hypot(size, turning), FRICTION_UNKNOWN_SD)
        return np.sqrt(
            white**2 + drift**2 + self._base_noise**2 + (rub * self.friction) ** 2
        )

    def _solve(self, frames: Any, point: np.ndarray, now: float) -> Reading:
        assert self._r is not None and self._base is not None
        wrench, cov, share, leftover = solve(
            frames.jacobian(point),
            self._r - self.friction * self._way - self._base,
            self.noise(),
            moment_sd=self.moment_sd,
            turning=None
            if self.turning is None
            else np.asarray(frames.tip[1], np.float64) @ self.turning,
        )
        return Reading(now, point, wrench[:3], wrench[3:], cov, share, leftover)


def resolution(
    kinematics: Any,
    side: str,
    q_arm: Any,
    *,
    offset: Any = None,
    far_m: float = DRIFT_M,
    moment_sd: float = MOMENT_SD,
) -> dict[str, float]:
    """The smallest push one can tell from none (two standard deviations)
    with the arm at ``q_arm``, ``far_m`` after its baseline: N across the
    jaws (``closing``), across the fingers the other way (``across``) and
    ``along`` them, and Nm about the fingers (``twist``)."""
    frames = kinematics.frames(np.asarray(q_arm, np.float64), side)
    rotation = np.asarray(frames.tip[1], np.float64)
    point = np.asarray(frames.tip[0], np.float64)
    if offset is not None:
        point = point + rotation @ np.asarray(offset, np.float64)
    white = WHITE_NM * 0.5
    noise = np.sqrt(white**2 + (DRIFT_NM * math.sqrt(far_m / DRIFT_M)) ** 2)
    wrench, cov, share, left = solve(
        frames.jacobian(point),
        np.zeros(ARM_JOINTS),
        noise,
        moment_sd=moment_sd,
        turning=rotation[:, 2],
    )
    reading = Reading(0.0, point, wrench[:3], wrench[3:], cov, share, left)
    out = {
        name: 2.0 * reading.along(rotation[:, i])[1]
        for i, name in enumerate(("closing", "across", "along"))
    }
    out["twist"] = 2.0 * reading.about(rotation[:, 2])[1]
    return out
