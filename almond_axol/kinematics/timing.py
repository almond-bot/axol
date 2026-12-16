"""Timing for planned joint moves: jerk-limited, with a blend at each corner.

A planner hands over the way a move goes (joint configurations from the
start to the goal, checked for clearance) and :func:`retime` decides when
the arm is where along it. The result is sampled at the control rate and:

- starts and ends at rest, with no acceleration at either end;
- keeps every joint's velocity, acceleration and jerk within
  :class:`MotionLimits`;
- passes a corner of the way without stopping: the corner is rounded
  (``blend``) and the arm slows for it as far as the acceleration limit
  asks;
- is never shorter than ``MotionLimits.min_duration``, and the joint that
  moves most never averages more than ``MotionLimits.speed`` along the way;
- peaks no faster than a smoothstep over the same way did (one and a half
  times its average speed over that shortest duration), and along a
  straight way accelerates no harder than that smoothstep did either, so a
  short move is as slow and as soft as it was.

The way is followed as given, except within ``blend`` of a corner, where
the rounded way cuts inside it. The caller checks the result's clearance
and asks again with a smaller blend when it needs to (``blend=0`` follows
the way to within a millimetre of joint travel).

How it works: the way becomes a smooth curve over its length (a cubic
spline through evenly spaced points). The speed along it comes from a
forward and a backward pass that keep the velocity and acceleration limits
at every point (the acceleration a bend needs counts too). A moving average
over that speed then bounds the jerk. Where the sampled result still asks
too much (the jerk of a bend), the speed is held down there and planned
again, a few times. A last uniform stretch of time then makes the sampled
result keep every limit, so the limits hold whatever the way looks like.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# A corner of the way is rounded within this much joint travel of it (rad,
# over all joints) unless the caller says otherwise.
BLEND_RAD = 0.12
# The way is resampled this far apart (rad of joint travel), into at least
# and at most this many pieces.
_STEP_RAD = 2.5e-3
_MIN_PIECES = 96
_MAX_PIECES = 1200
# Share of the acceleration limit the speed plan uses (the smoothing for
# jerk moves a little of it around), and of that, the most a bend may take.
_PLAN_SHARE = 0.8
_BEND_SHARE = 0.9
# The speed plan is smoothed and measured at this many times the rate.
_OVERSAMPLE = 4
# How many times the speed is planned again, held down where the sampled
# result asked for too much, before the whole move is stretched instead.
_ROUNDS = 5
# A way is straight when its length is within this factor of the distance
# between its ends (the travel of the joint that moves most).
_STRAIGHT = 1.02
# Two points of the way closer than this (rad) are one.
_SAME_RAD = 1e-9


@dataclass(frozen=True)
class MotionLimits:
    """What a planned move keeps, per arm joint."""

    velocity: float
    """Fastest any joint turns (rad/s)."""
    acceleration: float
    """Most any joint accelerates (rad/s^2)."""
    jerk: float
    """Most any joint's acceleration changes (rad/s^3)."""
    speed: float = math.inf
    """The joint that moves most averages at most this (rad/s): the move
    lasts at least its travel over this."""
    min_duration: float = 0.0
    """Shortest move (s)."""

    def slower(self, factor: float) -> MotionLimits:
        """These limits for a move played ``factor`` times slower."""
        f = max(float(factor), 1.0)
        return MotionLimits(
            velocity=self.velocity / f,
            acceleration=self.acceleration / f**2,
            jerk=self.jerk / f**3,
            speed=self.speed / f,
            min_duration=self.min_duration * f,
        )


# How long the acceleration takes to build (s): the jerk limit is the
# acceleration limit over this.
JERK_TIME_S = 0.125
# The acceleration limit, as a share of the hardest start the smoothstep
# timing these limits replace could ask for (``6 * speed / min_duration``).
_ACCELERATION_SHARE = 2.0 / 3.0
# ``min_duration`` below this (s) doesn't raise the acceleration limit.
_MIN_DURATION_FLOOR_S = 0.5


def limits_for(speed: float, min_duration: float) -> MotionLimits:
    """The limits of a planned move from its two settings: ``speed`` (the
    average speed of the joint that moves most, rad/s) and ``min_duration``
    (the shortest move, s).

    No joint turns faster than ``1.5 * speed`` (the peak of the smoothstep
    timing this replaces) or accelerates harder than ``4 * speed /
    min_duration`` (two thirds of that timing's hardest start), and no move
    is shorter than it was: at least ``min_duration``, and at least the
    travel over ``speed``.
    """
    speed = float(speed)
    floor = max(float(min_duration), _MIN_DURATION_FLOOR_S)
    acceleration = _ACCELERATION_SHARE * 6.0 * speed / floor
    return MotionLimits(
        velocity=1.5 * speed,
        acceleration=acceleration,
        jerk=acceleration / JERK_TIME_S,
        speed=speed,
        min_duration=float(min_duration),
    )


def _box(values: np.ndarray, half: int) -> np.ndarray:
    """``values`` (rows) averaged over ``2 * half + 1`` rows; ``2 * half``
    rows shorter."""
    width = 2 * half + 1
    total = np.cumsum(np.vstack([np.zeros((1, values.shape[1])), values]), axis=0)
    return (total[width:] - total[:-width]) / width


def _resample(points: np.ndarray, step: float) -> tuple[np.ndarray, np.ndarray]:
    """``points`` (a polyline) at even spacing of about ``step`` along its
    length, and each new point's place among the old ones (a row index,
    with a fraction)."""
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    at = np.r_[0.0, np.cumsum(lengths)]
    count = min(_MAX_PIECES, max(_MIN_PIECES, math.ceil(at[-1] / step))) + 1
    s = np.linspace(0.0, at[-1], count)
    out = np.column_stack(
        [np.interp(s, at, points[:, j]) for j in range(points.shape[1])]
    )
    out[0], out[-1] = points[0], points[-1]
    return out, np.interp(s, at, np.arange(len(points), dtype=np.float64))


def _rounded(
    points: np.ndarray, place: np.ndarray, half: int
) -> tuple[np.ndarray, np.ndarray]:
    """Evenly spaced ``points`` with each corner rounded over ``3 * half``
    points either side (three moving averages: the curve bends smoothly),
    still from the first point to the last. ``place`` goes along."""
    if half < 1:
        return points, place
    pad = 6 * half
    padded = np.vstack(
        [np.repeat(points[:1], pad, axis=0), points, np.repeat(points[-1:], pad, 0)]
    )
    where = np.r_[np.full(pad, place[0]), place, np.full(pad, place[-1])][:, None]
    for _ in range(3):
        padded = _box(padded, half)
        where = _box(where, half)
    padded[0], padded[-1] = points[0], points[-1]
    return padded, where[:, 0]


def _speed_plan(
    d1: np.ndarray,
    d2: np.ndarray,
    step: float,
    velocity: float,
    acceleration: float,
    cap: np.ndarray,
) -> np.ndarray:
    """The fastest speed along the way at each of its points (from rest to
    rest) that keeps every joint within ``velocity`` and ``acceleration``.
    ``d1`` / ``d2``: the way's first and second derivative over its length.
    ``cap``: a further limit on the speed squared at each point.
    """
    lean = np.maximum(np.abs(d1).max(axis=1), 1e-9)
    bend = np.abs(d2).max(axis=1)
    x = np.minimum(
        (velocity / lean) ** 2,
        _BEND_SHARE * acceleration / np.maximum(bend, 1e-12),
    )
    x = np.minimum(x, cap)
    x[0] = x[-1] = 0.0
    # The most the speed squared may build or drop along the way at a point,
    # moving at ``x`` there, is the smallest over the joints of
    # ``(acceleration - sign * lean * x) / |d1|``: worked out per joint
    # first, then walked in plain Python (a point at a time, the arrays are
    # too short for NumPy to help). Only joints that can be the smallest at
    # some speed up to the limit there are walked.
    a1 = np.maximum(np.abs(d1), 1e-9)
    room = acceleration / a1
    pull = np.sign(d1) * d2 / a1
    off = np.abs(pull) * x[:, None]
    able = room - off <= (room + off).min(axis=1, keepdims=True)
    order = np.argsort(~able, axis=1, kind="stable")[:, : int(able.sum(1).max())]
    room = np.take_along_axis(room, order, 1).tolist()
    pull = np.take_along_axis(pull, order, 1).tolist()
    speeds = x.tolist()
    for i in range(len(speeds) - 1):
        xi = speeds[i]
        spare = min([r - p * xi for r, p in zip(room[i], pull[i])])
        speeds[i + 1] = min(speeds[i + 1], xi + 2.0 * step * max(spare, 0.0))
    for i in range(len(speeds) - 1, 0, -1):
        xi = speeds[i]
        spare = min([r + p * xi for r, p in zip(room[i], pull[i])])
        speeds[i - 1] = min(speeds[i - 1], xi + 2.0 * step * max(spare, 0.0))
    x = np.asarray(speeds)
    return np.sqrt(np.maximum(x, 0.0))


def _peaks(q: np.ndarray, dt: float) -> tuple[float, float, float]:
    """The largest joint velocity, acceleration and jerk of ``q`` sampled
    ``dt`` apart, held still before and after."""
    q = np.vstack([q[:1], q[:1], q[:1], q, q[-1:], q[-1:], q[-1:]])
    v = np.diff(q, axis=0) / dt
    a = np.diff(v, axis=0) / dt
    j = np.diff(a, axis=0) / dt
    return float(np.abs(v).max()), float(np.abs(a).max()), float(np.abs(j).max())


def _over(q: np.ndarray, dt: float, limits: MotionLimits) -> np.ndarray:
    """For each sample of ``q`` (``dt`` apart, held still before and after),
    how far over ``limits`` the move is around it: the factor to slow down
    by there (1 or less: within them)."""
    pad = np.vstack([q[:1], q[:1], q, q[-1:], q[-1:]])
    v = np.abs(np.diff(pad, axis=0)).max(axis=1) / dt
    a = np.abs(np.diff(pad, 2, axis=0)).max(axis=1) / dt**2
    j = np.abs(np.diff(pad, 3, axis=0)).max(axis=1) / dt**3
    n = len(q)
    out = np.zeros(n)
    for values, limit, power, width in (
        (v, limits.velocity, 1.0, 2),
        (a, limits.acceleration, 0.5, 3),
        (j, limits.jerk, 1.0 / 3.0, 4),
    ):
        ratio = (values / limit) ** power
        # Each difference spans ``width`` samples: it counts for all of them.
        for shift in range(width):
            lo = max(0, 2 - shift)
            hi = min(len(ratio), n + 2 - shift)
            part = ratio[lo:hi]
            start = lo + shift - 2
            out[start : start + len(part)] = np.maximum(
                out[start : start + len(part)], part
            )
    return out


def measure(
    trajectory: np.ndarray, rate: float, start: np.ndarray | None = None
) -> dict[str, float]:
    """A sampled trajectory's duration (s) and largest joint velocity
    (rad/s), acceleration (rad/s^2) and jerk (rad/s^3), from ``start`` (the
    pose held before it; default: its first sample) and held at its end."""
    q = np.asarray(trajectory, dtype=np.float64)
    if start is not None:
        q = np.vstack([np.asarray(start, dtype=np.float64)[None], q])
    velocity, acceleration, jerk = _peaks(q, 1.0 / rate)
    return {
        "duration": len(trajectory) / rate,
        "velocity": velocity,
        "acceleration": acceleration,
        "jerk": jerk,
    }


def retime(
    points: np.ndarray,
    *,
    rate: float,
    limits: MotionLimits,
    blend: float = BLEND_RAD,
    with_place: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """The move along ``points`` sampled at ``rate`` Hz (see the module
    docs).

    ``points`` are the way's joint configurations, the start first, one per
    row. The result leaves the start out (its first row is one tick into
    the move) and ends on the last point. ``blend`` is how far from a
    corner (rad of joint travel) the way is rounded; 0 follows it as given.
    ``with_place`` also returns each sample's place along ``points`` (a row
    index, with a fraction), for a caller that checks the result against
    the part of the way it rounds.
    """
    from scipy.interpolate import CubicSpline

    raw = np.asarray(points, dtype=np.float64)
    if raw.ndim != 2 or len(raw) < 1:
        raise ValueError("retime needs the way's points, one per row")
    # Leave out points that repeat the one before.
    index = [0]
    for i in range(1, len(raw)):
        if float(np.max(np.abs(raw[i] - raw[index[-1]]))) > _SAME_RAD:
            index.append(i)
    if index[-1] != len(raw) - 1:
        index[-1] = len(raw) - 1
    way = raw[index]
    length = (
        float(np.linalg.norm(np.diff(way, axis=0), axis=1).sum())
        if len(way) > 1
        else 0.0
    )
    if length <= _SAME_RAD:
        # Nowhere to go: hold the goal for the shortest move.
        hold = max(1, round(limits.min_duration * rate))
        out = np.repeat(raw[-1:], hold, axis=0).astype(np.float32)
        return (out, np.full(hold, len(raw) - 1.0)) if with_place else out

    # The way as a smooth curve over its length.
    step = min(_STEP_RAD, length / _MIN_PIECES)
    even, place = _resample(way, step)
    place = np.interp(place, np.arange(len(index)), np.asarray(index, np.float64))
    spacing = length / (len(even) - 1)
    half = int(round(min(float(blend), length / 4.0) / spacing / 3.0))
    even, place = _rounded(even, place, half)
    lengths = np.linalg.norm(np.diff(even, axis=0), axis=1)
    keep = np.r_[True, lengths > 1e-12]
    even, place_at = _resample(even[keep], _STEP_RAD)
    place_at = np.interp(place_at, np.arange(int(keep.sum())), place[keep])
    length = float(np.linalg.norm(np.diff(even, axis=0), axis=1).sum())
    s = np.linspace(0.0, length, len(even))
    step = length / (len(even) - 1)
    curve = CubicSpline(s, even, axis=0, bc_type="natural")

    # The speed along it, within the velocity and acceleration limits, then
    # smoothed over time so the acceleration builds and fades. Where the
    # sampled result still asks too much (the jerk of a bend), the speed is
    # held down there and planned again.
    d1, d2 = curve(s, 1), curve(s, 2)
    cheb = float(np.abs(np.diff(curve(s), axis=0)).max(axis=1).sum())
    shortest = limits.min_duration
    if math.isfinite(limits.speed):
        shortest = max(shortest, cheb / limits.speed)
    # No faster at its peak than a smoothstep over the shortest duration,
    # and along a straight way no harder than its start.
    top, hardest = limits.velocity, limits.acceleration
    # How long the acceleration takes to build: set by the limits as given,
    # so a soft move builds its acceleration as gently as a hard one.
    ramp = 2.0 * _PLAN_SHARE * limits.acceleration / limits.jerk
    if shortest > 0.0:
        top = min(top, 1.5 * cheb / shortest)
        if cheb <= _STRAIGHT * float(np.max(np.abs(way[-1] - way[0]))) + _SAME_RAD:
            hardest = min(hardest, 6.0 * cheb / shortest**2)
    limits = MotionLimits(top, hardest, limits.jerk, limits.speed, limits.min_duration)
    plan_acc = _PLAN_SHARE * limits.acceleration
    fine = 1.0 / (rate * _OVERSAMPLE)
    widths = [max(1, int(round(w / fine))) for w in (ramp, ramp / 2.0)]
    cap = np.full(len(s), math.inf)
    out = place_out = None
    for attempt in range(_ROUNDS + 1):
        speed = _speed_plan(d1, d2, step, limits.velocity, plan_acc, cap)
        mid = np.maximum(speed[:-1] + speed[1:], 1e-12)
        t = np.r_[0.0, np.cumsum(2.0 * step / mid)]
        ticks = max(2, math.ceil(t[-1] / fine))
        travelled = np.interp(np.arange(ticks + 1) * fine, t, s)
        travelled[-1] = length
        pace = np.diff(travelled)
        for n in widths:
            pace = np.convolve(pace, np.full(n, 1.0 / n))
        travelled = np.r_[0.0, np.cumsum(pace)]
        travelled *= length / travelled[-1]
        duration = (len(travelled) - 1) * fine
        law = CubicSpline(
            np.arange(len(travelled)) * fine, travelled, bc_type="clamped"
        )
        # Never shorter than the limits' shortest move.
        stretch = max(1.0, shortest / duration)
        last = attempt == _ROUNDS
        for _ in range(8):
            samples = max(1, math.ceil(duration * stretch * rate - 1e-9))
            when = np.minimum(np.arange(1, samples + 1) / rate / stretch, duration)
            along = np.clip(law(when), 0.0, length)
            along[-1] = length
            out = curve(along)
            out[-1] = raw[-1]
            over = _over(np.vstack([raw[:1], out]), 1.0 / rate, limits)
            worst = float(over.max())
            if worst <= 1.0 or not last:
                break
            # The last round: stretch the whole move until it keeps them.
            stretch *= worst * 1.005
        place_out = np.interp(along, s, place_at)
        if worst <= 1.0:
            break
        # Hold the speed down where the result asked too much.
        reach = sum(widths) // _OVERSAMPLE + 2
        wide = np.array(
            [over[max(0, k - reach) : k + reach + 1].max() for k in range(len(over))]
        )
        spots = np.r_[0.0, along]
        order = np.argsort(spots, kind="stable")
        ratio = np.interp(s, spots[order], wide[order])
        held = ratio > 1.0
        cap[held] = np.minimum(cap[held], (speed[held] / (ratio[held] * 1.03)) ** 2)
    assert out is not None and place_out is not None
    out = out.astype(np.float32)
    return (out, place_out) if with_place else out


def resample(trajectory: np.ndarray, speed: float) -> np.ndarray:
    """``trajectory`` (samples at a steady rate) played ``speed`` times as
    fast (below 1: slower) at the same rate, along a smooth curve through
    its samples, from its first sample to its last."""
    from scipy.interpolate import CubicSpline

    q = np.asarray(trajectory, dtype=np.float64)
    if len(q) < 2:
        return q.astype(np.float32)
    count = max(2, round((len(q) - 1) / speed) + 1)
    at = np.linspace(0.0, len(q) - 1, count)
    if len(q) < 4:
        low = np.minimum(np.floor(at).astype(int), len(q) - 2)
        out = q[low] + (q[low + 1] - q[low]) * (at - low)[:, None]
    else:
        out = CubicSpline(np.arange(len(q)), q, axis=0, bc_type="natural")(at)
    out[0], out[-1] = q[0], q[-1]
    return out.astype(np.float32)
