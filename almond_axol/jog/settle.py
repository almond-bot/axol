"""Settling an arm on its target after a planned move.

The arms run an impedance law: each joint is a spring toward its command,
with gravity and friction fed forward. Where the gravity model is off, or
friction catches the joint as it slows, the joint stops a little short: on
one robot 0.3 to 0.75 degrees on an elbow, which put that arm's fingertip
6 mm below where the plan sent it. The planner, the scene and the page all
take the command as where the arm is, so the error is invisible to them.

After a move ends, :class:`Settle` closes the loop on the joint encoders:
once the arm is still, it measures each joint's error and moves an offset
onto that joint's command (ramped, so the arm feels no step), then waits
for the arm to come still again, until every joint is within
:attr:`SettleConfig.tolerance_rad` or the rounds run out. The offset is
added only to what is sent to the motors: the command the planner and the
page see stays the target. The controller fades the offset out while the
next move runs, and a new settle starts from what is left of it.

It acts only at rest and only on the joint encoders, so it works on every
robot, with or without cameras. An error bigger than
:attr:`SettleConfig.give_up_rad` is the arm pushing on something (a contact,
a held load against a surface), not lag, and is left alone, as is an arm
the controller says is working in contact.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

ARM_DOF = 7


@dataclass(frozen=True)
class SettleConfig:
    """How a settle decides and how far it may go."""

    tolerance_rad: float = math.radians(0.03)
    """Settled once every joint is this close to its target."""
    still_rad: float = math.radians(0.01)
    """The arm is still when no joint's mean moved more than this between
    the two halves of ``still_s`` (a mean, so encoder noise doesn't count)."""
    ring_rad: float = math.radians(0.1)
    """... and no joint swung more than this over ``still_s``."""
    still_s: float = 0.25
    ramp_s: float = 0.3
    """How long one correction takes to ramp onto the command."""
    rounds: int = 4
    """Corrections at most (friction can catch a joint short again)."""
    gain: float = 1.0
    max_offset_rad: float = math.radians(1.0)
    """The largest offset on any joint's command."""
    give_up_rad: float = math.radians(1.0)
    """An error this big is a push, not lag: no correction."""
    timeout_s: float = 6.0
    fade_s: float = 0.5
    """How long the next move takes to fade a full offset out."""
    reading_gap_s: float = 0.5
    """Without a joint reading for this long, the settle stops."""


DEFAULT = SettleConfig()

# How a settle ended.
SETTLED = "settled"
ROUNDS = "rounds"
PUSHED = "pushed"
TIMEOUT = "timeout"
NO_READING = "no reading"


@dataclass
class Settle:
    """One settle of some arms on ``target`` (``(14,)`` joints, the command)."""

    target: np.ndarray
    joints: np.ndarray
    """Indices into the ``(14,)`` joints this settle corrects."""
    started: float
    config: SettleConfig = DEFAULT
    rounds: int = 0
    error_rad: float | None = None
    """The largest joint error at the last still look."""
    _history: deque = field(default_factory=deque)
    _read_at: float | None = None
    _ramp: tuple[float, np.ndarray, np.ndarray] | None = None

    @classmethod
    def of_arms(
        cls,
        arms: list[str],
        target: np.ndarray,
        now: float,
        config: SettleConfig = DEFAULT,
    ) -> Settle:
        """Settle ``arms`` (``"left"`` / ``"right"``) on ``target``."""
        joints = [
            i
            for arm in arms
            for i in (range(ARM_DOF) if arm == "left" else range(ARM_DOF, 2 * ARM_DOF))
        ]
        return cls(
            np.asarray(target, np.float64).copy(),
            np.asarray(joints, int),
            now,
            config,
        )

    def step(
        self, now: float, measured: np.ndarray | None, offset: np.ndarray
    ) -> tuple[np.ndarray, str | None]:
        """One control tick: the offset to send now, and how the settle
        ended (None while it runs). ``measured`` is the ``(14,)`` joints as
        the robot reports them, None without a fresh reading."""
        cfg = self.config
        offset = np.asarray(offset, np.float64)
        if self._ramp is not None:
            begun, start, end = self._ramp
            f = min(1.0, (now - begun) / cfg.ramp_s) if cfg.ramp_s > 0 else 1.0
            if f >= 1.0:
                self._ramp = None
                self._history.clear()
            return start + (end - start) * f, None
        if now - self.started > cfg.timeout_s:
            return offset, TIMEOUT
        if measured is None:
            last = self.started if self._read_at is None else self._read_at
            if now - last > cfg.reading_gap_s:
                return offset, NO_READING
            return offset, None
        self._read_at = now
        q = np.asarray(measured, np.float64)[self.joints]
        history = self._history
        history.append((now, q))
        while len(history) > 1 and now - history[1][0] >= cfg.still_s:
            history.popleft()
        if now - history[0][0] < cfg.still_s:
            return offset, None
        window = np.array([h[1] for h in history])
        half = len(window) // 2
        drift = window[half:].mean(axis=0) - window[:half].mean(axis=0)
        span = window.max(axis=0) - window.min(axis=0)
        if (
            half == 0
            or float(np.max(np.abs(drift))) > cfg.still_rad
            or float(np.max(span)) > cfg.ring_rad
        ):
            return offset, None
        error = self.target[self.joints] - window.mean(axis=0)
        worst = float(np.max(np.abs(error)))
        self.error_rad = worst
        if worst <= cfg.tolerance_rad:
            return offset, SETTLED
        if worst > cfg.give_up_rad:
            return offset, PUSHED
        if self.rounds >= cfg.rounds:
            return offset, ROUNDS
        self.rounds += 1
        end = offset.copy()
        end[self.joints] = np.clip(
            offset[self.joints] + cfg.gain * error,
            -cfg.max_offset_rad,
            cfg.max_offset_rad,
        )
        self._ramp = (now, offset.copy(), end)
        return offset, None


def fade(offset: np.ndarray, dt: float, config: SettleConfig = DEFAULT) -> np.ndarray:
    """``offset`` faded by one tick of ``dt`` seconds while a move runs: a
    full offset is gone in ``config.fade_s``."""
    if not np.any(offset):
        return offset
    step = config.max_offset_rad * max(dt, 0.0) / config.fade_s
    return np.sign(offset) * np.maximum(np.abs(offset) - step, 0.0)
