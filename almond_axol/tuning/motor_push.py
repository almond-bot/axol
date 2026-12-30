"""Measure how unevenly a shoulder motor pushes, and the push that evens it out.

Some RMD-X8-P20 motors deliver a torque that differs from the one they report,
in a pattern that repeats once and twice per electrical cycle. Their own torque
reading is clean, so nothing inside the motor corrects it, and the arm shakes
at 10-55 Hz whenever the joint moves. The same motors read their output angle
up to ~0.4 deg wrong, in a pattern fixed to the angle, which the position loop
follows as steps.

Everything here works on the realtime core's recording of a sweep (``rt``
trace, 240 Hz) and is pure numpy: nothing in this module talks to a robot.

- :func:`fit_reading_error`: the angle error, from the reading against the
  integral of the motor's own speed.
- :func:`ripple_places`: the speed ripple, and the correction that was applied,
  in short windows along each sweep, as complex amplitudes at the motor's
  electrical angle.
- :func:`propose`: the push that should leave the least ripple, from any set of
  recordings with different pushes. The arm answers a small push in proportion,
  so ``ripple = ripple_without + response * push`` at every place.
- :func:`pick_best`: per direction, the push that measured best. The
  straight-line answer above does not hold everywhere, so what is kept is
  always a push that has run on this arm, or none.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

RATE = 240.0  # Hz, the core's impedance rate and the trace's

#: Electrical cycles per joint turn of an RMD-X8-P20: 10 pole pairs behind its
#: 19.61 gearing.
CYCLES_PER_TURN = 196.1
HARMONICS = (1, 2)
#: Seconds from the core's position sample to its torque acting on the arm.
APPLY_DELAY_S = 0.0055
#: The same for the reading correction (the core's ``READING_LEAD``).
READING_LEAD_S = 0.00705
#: Seconds the reported motor speed trails the reported position.
MOTOR_SPEED_DELAY_S = 0.003

#: The sweep speeds measured (deg/s), and the loads (Nm) a push is given at.
SPEEDS_DEG = (50.0, 37.0, 25.0)
#: Gravity torque on the joint. Signed: past straight down or straight up the
#: arm pulls the other way, and so does the push that is off.
#: The arm alone gives up to about 21; the rest is for what it carries.
LOADS_NM = tuple(float(x) for x in range(-40, 41, 4))
#: Largest push amplitude (Nm) at one harmonic. The core refuses more than 8.
MAX_AMPLITUDE_NM = 6.0

UP, DOWN = 0, 1  # falling and rising motor angle

_WINDOW = 48  # samples (0.2 s) a ripple amplitude is fitted over
_HOP = 36
_MOVING_DEG_S = 6.0
_MIN_SWEEP = 300  # samples


@dataclass(frozen=True)
class JointTrace:
    """One joint's rows of a realtime core recording."""

    t: np.ndarray  # s
    reading: np.ndarray  # rad, raw motor frame, uncorrected
    speed_cmd: np.ndarray  # rad/s
    motor_speed: np.ndarray  # rad/s, as the motor reports it
    gravity: np.ndarray  # Nm feedforward
    other_ff: np.ndarray  # Nm, every other feedforward but the correction's
    total_ff: np.ndarray  # Nm
    kp: float

    @classmethod
    def load(cls, path, side: int, motor_id: int, kp: float) -> JointTrace:
        with np.load(path) as z:
            rows = (z["side"] == side) & (z["motor_id"] == motor_id)
            if not rows.any():
                raise ValueError(f"{path} holds no rows of motor {motor_id}")
            col = {
                k: z[k][rows].astype(float)
                for k in z.files
                if z[k].shape == z["side"].shape
            }
        other = sum(
            col[f"{name}_ff"]
            for name in (
                "friction",
                "inertia",
                "damping",
                "stiction",
                "dither",
                "stribeck",
            )
        )
        return cls(
            col["t"],
            col["meas_p"],
            col["cmd_v_fast"],
            col["motor_v"],
            col["gravity_ff"],
            other,
            col["total_ff"],
            kp,
        )


@dataclass(frozen=True)
class ReadingMap:
    """The reading's error (rad) at evenly spaced readings (rad), 0 at the ends."""

    start: float
    step: float
    error: np.ndarray

    def at(self, reading: np.ndarray) -> np.ndarray:
        grid = self.start + self.step * np.arange(len(self.error))
        return np.interp(reading, grid, self.error, left=0.0, right=0.0)

    @property
    def peak(self) -> float:
        return float(np.abs(self.error).max())


# Per direction, [harmonic][load] complex Nm. The same at every speed.
Table = dict[int, np.ndarray]


@dataclass(frozen=True)
class Place:
    """The ripple in one window of one sweep."""

    direction: int  # UP / DOWN
    speed: float  # deg/s, the sweep's nominal
    window: int  # index along the sweep: the same angle in every recording
    harmonic: int
    push: complex  # Nm, what the correction added
    ripple: complex  # rad/s
    load: float  # Nm
    velocity: float  # rad/s, signed
    steady: bool


def sweeps(speed_cmd: np.ndarray) -> list[tuple[int, int]]:
    """Sample ranges of each continuous move."""
    deg = np.abs(np.convolve(np.degrees(speed_cmd), np.ones(25) / 25, "same"))
    edges = np.flatnonzero(np.diff(np.r_[0, (deg > _MOVING_DEG_S).astype(int), 0]))
    return [(a, b) for a, b in zip(edges[::2], edges[1::2]) if b - a > _MIN_SWEEP]


def _nominal(speed_deg: float, speeds: Sequence[float]) -> float | None:
    best = min(speeds, key=lambda s: abs(s - speed_deg))
    return best if abs(best - speed_deg) < 0.12 * best else None


def ripple_places(
    trace: JointTrace,
    reading: ReadingMap | None,
    speeds: Sequence[float] = SPEEDS_DEG,
) -> list[Place]:
    """The ripple and the applied push in windows along every sweep."""
    v = trace.speed_cmd
    dt = float(np.median(np.diff(trace.t)))
    off = reading.at if reading is not None else (lambda x: np.zeros_like(x))
    pos = trace.reading - off(trace.reading)
    # A tick's torque is computed from the reply to the tick before it.
    seen = np.r_[trace.reading[0], trace.reading[:-1]]
    seen_pos = np.r_[pos[0], pos[:-1]]
    push = trace.total_ff - trace.gravity - trace.other_ff
    if reading is not None:
        push = push - trace.kp * reading.at(seen + v * READING_LEAD_S)
    ripple = np.diff(pos, prepend=pos[0]) / dt - v
    speed = np.abs(np.convolve(np.degrees(v), np.ones(25) / 25, "same"))
    q = np.arange(_WINDOW) - (_WINDOW - 1) / 2

    def amplitudes(angle: np.ndarray, y: np.ndarray) -> list[complex]:
        columns = [np.ones(_WINDOW), q, q * q]
        for h in HARMONICS:
            phase = h * CYCLES_PER_TURN * angle
            columns += [np.cos(phase), -np.sin(phase)]
        c = np.linalg.lstsq(np.column_stack(columns), y, rcond=None)[0]
        return [complex(c[1 + 2 * h], c[2 + 2 * h]) for h in HARMONICS]

    out: list[Place] = []
    flown: dict[tuple[int, float], int] = {}  # windows so far, per move
    for a, b in sweeps(v):
        nominal = _nominal(float(np.percentile(speed[a:b], 70)), speeds)
        if nominal is None:
            continue
        direction = DOWN if v[(a + b) // 2] > 0 else UP
        first = flown.get((direction, nominal), 0)
        starts = range(a + 1, b - _WINDOW + 1, _HOP)
        flown[direction, nominal] = first + len(starts)
        for n, k in enumerate(starts, first):
            w = slice(k, k + _WINDOW)
            pushes = amplitudes(seen_pos[w] + v[w] * APPLY_DELAY_S, push[w])
            ripples = amplitudes(pos[w] - 0.5 * v[w] * dt, ripple[w])
            mean_v = float(v[w].mean())
            hz = CYCLES_PER_TURN * abs(mean_v) / (2 * math.pi)
            for h, u, r in zip(HARMONICS, pushes, ripples):
                if h * hz > 6.0:  # under that a window holds no whole cycle
                    out.append(
                        Place(
                            direction,
                            nominal,
                            n,
                            h,
                            u,
                            r,
                            float(trace.gravity[w].mean()),
                            mean_v,
                            bool(speed[w].std() < 1.0),
                        )
                    )
    return out


#: Speed ripple at the motor's electrical cycle (rad/s RMS of its amplitude) at
#: or above which a motor needs a correction. Sweeps at 20-55 deg/s: a bad
#: right shoulder_1 read 0.21-0.51, the same joint corrected 0.04-0.09 at arm
#: cycle speeds, and a good arm at most 0.08.
UNEVEN_LIMIT = 0.15
_CHECK_SPEEDS_DEG = (20.0, 55.0)
_MIN_CHECK_WINDOWS = 20


def unevenness(t: np.ndarray, position: np.ndarray) -> float | None:
    """How strongly a joint's speed ripples with its motor's electrical cycle.

    ``position`` (rad) is the joint's own reading over time, at 100 Hz or
    more, in any frame. Only steady motion at 20-55 deg/s counts; ``None``
    when there is too little of it.
    """
    grid = np.arange(t[0], t[-1], 1 / RATE)
    if len(grid) < 2 * _WINDOW:
        return None
    x = np.interp(grid, t, position)
    speed = np.gradient(x) * RATE
    smooth = np.degrees(np.convolve(speed, np.ones(25) / 25, "same"))
    q = np.arange(_WINDOW) - (_WINDOW - 1) / 2
    lo, hi = _CHECK_SPEEDS_DEG
    squares = []
    for k in range(0, len(grid) - _WINDOW, _WINDOW // 4):
        w = slice(k, k + _WINDOW)
        if not lo <= abs(smooth[w].mean()) <= hi or smooth[w].std() > 3.0:
            continue
        columns = [np.ones(_WINDOW), q, q * q]
        for h in HARMONICS:
            phase = h * CYCLES_PER_TURN * x[w]
            columns += [np.cos(phase), np.sin(phase)]
        c = np.linalg.lstsq(np.column_stack(columns), speed[w], rcond=None)[0]
        squares.append(float((c[3:] ** 2).sum()))
    if len(squares) < _MIN_CHECK_WINDOWS:
        return None
    return math.sqrt(float(np.mean(squares)))


def _load_weights(load: float) -> np.ndarray:
    return np.array([np.interp(load, LOADS_NM, row) for row in np.eye(len(LOADS_NM))])


def _quietness(pair: Mapping[int, Place]) -> float:
    """How much one recording of a place counts: the arm answers a push in
    proportion only while it is quiet."""
    return (0.05 + sum(abs(p.ripple) for p in pair.values())) ** -2


def _responses(
    recordings: Sequence[Sequence[Place]],
    direction: int,
    speed: float,
    harmonic: int,
    near: Mapping[int, np.ndarray] | None = None,
) -> tuple[complex, complex]:
    """How the ripple of one move answers a push (rad/s per Nm).

    Returns the gain of the push at its own harmonic and that of the push at
    the other one. The harmonics can't be fitted one by one: the other one's
    push moves this ripple too, both straight and by beating with the ripple
    already there.

    ``near`` holds the push meant for each place (by window, one per
    harmonic). An arm that shakes hard answers out of proportion, so a
    recording counts less the further its push was from that one.
    """
    places: dict[int, dict[int, dict[int, Place]]] = {}
    for i, recording in enumerate(recordings):
        for p in recording:
            if p.direction == direction and p.speed == speed:
                places.setdefault(p.window, {}).setdefault(i, {})[p.harmonic] = p
    other = 3 - harmonic
    rows, answers = [], []
    for window, by_recording in places.items():
        runs = [m for m in by_recording.values() if len(m) == len(HARMONICS)]
        if len(runs) < 3:
            continue
        r = np.array([m[harmonic].ripple for m in runs])
        if harmonic == 1:
            beat = [m[2].push * m[1].ripple.conjugate() for m in runs]
        else:
            beat = [m[1].push * m[1].ripple for m in runs]
        u = np.column_stack(
            [[m[harmonic].push for m in runs], [m[other].push for m in runs], beat]
        )
        # The quieter a recording, the closer it is to the answer.
        w = np.array([_quietness(m) for m in runs])
        if near is not None and window in near:
            away = [
                sum(abs(m[h].push - near[window][h - 1]) ** 2 for h in HARMONICS)
                for m in runs
            ]
            w /= 1.0 + np.array(away) / _NEAR_NM**2
        w /= w.sum()
        root = np.sqrt(w)
        rows.append((u - w @ u) * root[:, None])
        answers.append((r - w @ r) * root)
    if not rows:
        return 0j, 0j
    a = np.concatenate(rows)
    size = 0.2 * np.linalg.norm(a[:, 0])
    ridge = np.diag([0.3 * size, size, size])
    gain = np.linalg.lstsq(
        np.vstack([a, ridge]), np.r_[np.concatenate(answers), np.zeros(3)], rcond=None
    )[0]
    return complex(gain[0]), complex(gain[1])


@dataclass(frozen=True)
class Try:
    """One swing flown with a push table: what it measured and how it did."""

    table: Table
    places: Sequence[Place]
    buzz: Mapping[tuple[int, float], float]  # of the arm, per direction and speed


#: What a push is assumed not to do as measured (rad/s per Nm). A step has to
#: promise more than this, so the noise in a weak response can't ask for a
#: large push that shakes the arm.
_DOUBT = 0.06
#: Distance (Nm) at which a recording counts half as much for the answer.
_NEAR_NM = 1.0
#: Largest change of a push from the best one flown so far (Nm).
_MAX_STEP_NM = 2.0


def propose(tries: Sequence[Try]) -> Table:
    """The push table to fly next: a careful step from the best of each move.

    Solved first with every swing counting alike, then twice more with the
    ones close to the answer counting most.
    """
    table = _solve(tries, None)
    for _ in range(2):
        table = _solve(tries, table)
    return table


def _solve(tries: Sequence[Try], near: Table | None) -> Table:
    """The table that takes the ripple off every place of every speed together.

    The fault sits in the motor, so it is the same at every speed. Solving the
    speeds as one keeps a speed at which the arm barely shows a harmonic from
    asking for a push that is only noise.
    """
    recordings = [t.places for t in tries]
    nl, nh = len(LOADS_NM), len(HARMONICS)
    table = {}
    for d in (UP, DOWN):
        quiet = _quietest(tries, d)
        # speed -> window -> the harmonics of every try there, the quietest first
        moves: dict[float, dict[int, list[dict[int, Place]]]] = {}
        for attempt in (quiet, *(t for t in tries if t is not quiet)):
            found: dict[tuple[float, int], dict[int, Place]] = {}
            for p in attempt.places:
                if p.direction == d:
                    found.setdefault((p.speed, p.window), {})[p.harmonic] = p
            for (speed, window), pair in found.items():
                if len(pair) == nh:
                    moves.setdefault(speed, {}).setdefault(window, []).append(pair)
        rows, wants = [], []
        for s, places in moves.items():
            meant = near and {
                w: near[d] @ _load_weights(m[0][1].load) for w, m in places.items()
            }
            for h in HARMONICS:
                own, cross = _responses(recordings, d, s, h, meant)
                for flown in places.values():
                    pair = flown[0]
                    at = _load_weights(pair[h].load)
                    row = np.zeros((nh, nl), complex)
                    row[h - 1], row[2 - h] = own * at, cross * at
                    rows.append(row.ravel())
                    wants.append(
                        np.average(
                            [
                                own * m[h].push + cross * m[3 - h].push - m[h].ripple
                                for m in flown
                            ],
                            weights=[_quietness(m) for m in flown],
                        )
                    )
                    for k in HARMONICS:
                        stay = np.zeros((nh, nl), complex)
                        stay[k - 1] = _DOUBT * at
                        rows.append(stay.ravel())
                        wants.append(_DOUBT * pair[k].push)
        best = quiet.table[d]
        table[d] = best.copy()
        if not rows:
            continue
        a = np.array(rows)
        size = np.linalg.norm(a)
        smooth = 0.03 * size * np.kron(np.eye(nh), np.diff(np.eye(nl), 2, axis=0))
        small = 0.002 * size * np.eye(nh * nl)
        zeros = np.zeros(len(smooth) + len(small))
        x = np.linalg.lstsq(
            np.vstack([a, smooth, small]), np.r_[wants, zeros], rcond=None
        )[0].reshape(nh, nl)
        table[d] = _capped(best + _capped(x - best, _MAX_STEP_NM), MAX_AMPLITUDE_NM)
    return table


def _capped(x: np.ndarray, limit: float) -> np.ndarray:
    return x * np.minimum(1.0, limit / np.maximum(np.abs(x), 1e-9))


def _direction_buzz(attempt: Try, direction: int) -> float:
    return float(np.mean([b for (d, _), b in attempt.buzz.items() if d == direction]))


def _quietest(tries: Sequence[Try], direction: int) -> Try:
    return min(tries, key=lambda t: _direction_buzz(t, direction))


def pick_best(tries: Sequence[Try]) -> tuple[Table, float]:
    """The table of each direction's quietest try, and the mean buzz those had."""
    best = {d: _quietest(tries, d) for d in (UP, DOWN)}
    return (
        {d: t.table[d] for d, t in best.items()},
        float(np.mean([_direction_buzz(t, d) for d, t in best.items()])),
    )


def no_push() -> Table:
    return {d: np.zeros((len(HARMONICS), len(LOADS_NM)), complex) for d in (UP, DOWN)}


def fit_reading_error(traces: Sequence[JointTrace]) -> ReadingMap | None:
    """The angle-fixed error of the output reading, from its motor's speed.

    The motor turns smoothly past the places where the reading jumps, so the
    reading minus the integral of the motor speed is the error plus a slow
    drift. Both are solved together over every sweep of ``traces``.
    """
    import scipy.sparse as sp
    from scipy.signal import firwin
    from scipy.sparse.linalg import spsolve

    step_deg, knot_s = 0.25, 0.5
    lo = min(math.degrees(t.reading.min()) for t in traces)
    hi = max(math.degrees(t.reading.max()) for t in traces)
    grid = np.arange(math.floor(lo) - 1, math.ceil(hi) + 1 + step_deg / 2, step_deg)
    n = len(grid)
    rows, cols, vals, wants = [], [], [], []
    row0, col0 = 0, n
    for tr in traces:
        t = np.arange(tr.t[0] + 0.05, tr.t[-1] - 0.05, 1 / RATE)
        deg = np.degrees(np.interp(t, tr.t, tr.reading))
        speed = np.degrees(np.interp(t + MOTOR_SPEED_DELAY_S, tr.t, tr.motor_speed))
        moving = np.abs(np.degrees(np.interp(t, tr.t, tr.speed_cmd))) > 12.0
        edges = np.flatnonzero(np.diff(np.r_[0, moving.astype(int), 0]))
        for a, b in zip(edges[::2], edges[1::2]):
            if b - a <= _MIN_SWEEP:
                continue
            y = deg[a:b] - np.cumsum(speed[a:b]) / RATE
            x = (deg[a:b] - grid[0]) / step_deg
            i = np.clip(np.floor(x).astype(int), 0, n - 2)
            fx = np.clip(x - i, 0, 1)
            u = np.arange(b - a) / RATE / knot_s
            j = np.floor(u).astype(int)
            fu = u - j
            r = np.arange(row0, row0 + b - a)
            for c, w in (
                (i, 1 - fx),
                (i + 1, fx),
                (col0 + j, 1 - fu),
                (col0 + j + 1, fu),
            ):
                rows.append(r)
                cols.append(c)
                vals.append(w)
            wants.append(y - y.mean())
            row0 += b - a
            col0 += int(j.max()) + 2
    if not wants:
        return None
    a = sp.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        (row0, col0),
    )
    drift = sp.csr_matrix((n - 2, col0 - n))
    curve = sp.hstack([3.0 * sp.diags([1.0, -2.0, 1.0], [0, 1, 2], (n - 2, n)), drift])
    small = sp.hstack([0.3 * sp.eye(n), sp.csr_matrix((n, col0 - n))])
    normal = a.T @ a + curve.T @ curve + small.T @ small + 1e-6 * sp.eye(col0)
    err = spsolve(normal.tocsc(), a.T @ np.concatenate(wants))[:n]
    err = err - err.mean()
    # Keep the encoder's own pattern (under ~110 per turn), not the ripple.
    taps = firwin(61, 110, width=40, fs=360 / step_deg)
    err = np.convolve(np.pad(err, 30, mode="edge"), taps, "valid")
    # Zero at both ends, so the correction can't jump where the map stops.
    err = err * np.clip((grid - lo) / 4, 0, 1) * np.clip((hi - grid) / 4, 0, 1)
    return ReadingMap(math.radians(grid[0]), math.radians(step_deg), np.radians(err))


_SHAKE_BANDS = {"low": (2.0, 15.0), "buzz": (15.0, 65.0)}


@dataclass(frozen=True)
class Shake:
    """Shake (deg RMS) of the whole arm in one move, by band."""

    low: float
    buzz: float
    stop: float  # buzz while slowing to a stop


def arm_shake(path, side: int, motor_id: int) -> dict[tuple[int, float], Shake]:
    """How much the arm shook in each move of one recording.

    Per direction and speed: the root sum square over the arm's joints of
    each joint's position in the band, over the steady part of the move.
    """
    from scipy.signal import butter, sosfiltfilt

    with np.load(path) as z:
        rows = z["side"] == side
        ids, times = z["motor_id"][rows], z["t"][rows]
        reading, speed = z["meas_p"][rows], z["cmd_v_fast"][rows]
    own = ids == motor_id
    t = np.arange(times[own][1], times[own][-2], 1 / RATE)
    v = np.interp(t, times[own], speed[own].astype(float))
    squares = {name: np.zeros(len(t)) for name in _SHAKE_BANDS}
    for i in np.unique(ids[ids <= 7]):
        x = np.degrees(np.interp(t, times[ids == i], reading[ids == i].astype(float)))
        for name, band in _SHAKE_BANDS.items():
            sos = butter(3, band, "band", fs=RATE, output="sos")
            squares[name] += sosfiltfilt(sos, x) ** 2
    out: dict[tuple[int, float], list[Shake]] = {}
    deg = np.abs(np.degrees(v))
    for a, b in sweeps(v):
        top = float(np.median(deg[a:b]))
        speed_key = _nominal(top, SPEEDS_DEG)
        if speed_key is None:
            continue
        steady = np.flatnonzero(deg[a:b] > 0.97 * top) + a
        key = (DOWN if v[(a + b) // 2] > 0 else UP, speed_key)
        rms = lambda name, w: float(np.sqrt(squares[name][w].mean()))  # noqa: E731
        out.setdefault(key, []).append(
            Shake(
                rms("low", steady),
                rms("buzz", steady),
                rms("buzz", slice(int(steady[-1]), b + 1)),
            )
        )
    return {key: mean_shake(found) for key, found in out.items()}


def mean_shake(shakes: Sequence[Shake]) -> Shake:
    return Shake(
        *(
            float(np.mean([getattr(s, f) for s in shakes]))
            for f in ("low", "buzz", "stop")
        )
    )


@dataclass(frozen=True)
class Verdict:
    better: bool
    reason: str  # why not, or what it gained
    change: float  # buzz over all moves, corrected / before - 1


def judge(
    before: Sequence[Mapping[tuple[int, float], Shake]],
    after: Sequence[Mapping[tuple[int, float], Shake]],
    ways: Mapping[int, str],
) -> Verdict:
    """Whether the correction earned its place, from interleaved rounds.

    It must take a quarter off the buzz of all moves together, in every round,
    and leave no single move worse. ``ways`` names the directions.
    """
    total = lambda run: float(np.mean([s.buzz for s in run.values()]))  # noqa: E731
    change = (
        float(np.mean([total(r) for r in after]) / np.mean([total(r) for r in before]))
        - 1
    )
    if any(total(a) >= total(b) for a, b in zip(after, before)):
        return Verdict(False, "it did not help in every round", change)
    if change > -0.25:
        return Verdict(False, "it helped too little", change)
    for direction, speed in before[0]:
        old = mean_shake([r[direction, speed] for r in before])
        new = mean_shake([r[direction, speed] for r in after])
        worse = (
            new.buzz > 1.1 * old.buzz + 0.003
            or new.low > 1.15 * old.low + 0.003
            or new.stop > 1.2 * old.stop + 0.005
        )
        if worse:
            return Verdict(
                False, f"moving {ways[direction]} at {speed:g} deg/s got worse", change
            )
    return Verdict(True, f"{-100 * change:.0f}% less vibration", change)
