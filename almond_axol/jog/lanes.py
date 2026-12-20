"""Both arms moving at once, each on its own clock.

:class:`~almond_axol.jog.controller.JogController` plays one move at a time,
or two: one per arm, each a :class:`Lane`. The arms then share space, and
this module keeps them apart:

- :class:`Crossing` holds how close the arms come for every pair of places
  along the two moves: not only where they would be at the same moment, so
  it stays true whatever either arm's clock does. It allows for what the arms
  do between the places looked at, with the fingers wide open.
- :func:`agree` settles who goes first through each place where they would
  come closer than :data:`TWO_ARM_M`. The other arm gets a :class:`Gate`: it
  may not pass that point of its move until the first arm is past. It plays
  both moves out to the end to see that this works before anything moves.
- A lane that meets a closed gate slows to a stop before it and goes on when
  it opens. It never leaves its path, so what was checked is what runs. The
  slowing is as gentle as the move itself (:func:`stop_time`): the velocity,
  acceleration and jerk limits it was planned with hold all the way.
- Every tick the controller looks the two places up in the crossing
  (:meth:`Crossing.close`). They are never too close when the gates did their
  work; if they ever are, both arms stop.

A :class:`Zone` is space one gripper has to itself, such as the opening of a
container (:meth:`JogController.reserve`): a gate for the other arm's
gripper.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..kinematics.timing import MotionLimits, measure

# The arms keep this far apart (m) while both have a move. When they start
# closer than that they keep the gap they start with, less START_SLACK_M,
# and closer than TWO_ARM_LEAST_M they move one after the other instead.
TWO_ARM_M = 0.05
TWO_ARM_LEAST_M = 0.02
START_SLACK_M = 0.004
# The places looked at along a move: no part of the arm moves further than
# this from one to the next (m).
PLACE_STEP_M = 0.02
# Of two arms that pass the same place, one is well clear of it when it is
# gone this long (s) before the other gets there.
CLEAR_S = 0.7
# The shortest and longest a lane takes to stop or to start again (s).
STOP_S = (0.6, 3.0)
# A stop begins at least this long (s) before it must.
STOP_EARLY_S = 0.05
# How finely two moves are played out in advance (s), and for how long.
PLAY_STEP_S = 0.02
PLAY_LIMIT_S = 180.0

OTHER = {"left": "right", "right": "left"}


@dataclass(frozen=True)
class Gate:
    """A point of a lane's move it may not pass yet."""

    at: float
    """Where (s along the move)."""
    past: float = math.inf
    """Open once the other arm is this far along its move (s)."""
    zone: int | None = None
    """Open once this zone is free (:class:`Zone`), instead."""
    ends: bool = False
    """The move was planned for after the other arm's: when that one stops
    short, this one is called off."""


@dataclass(frozen=True)
class Zone:
    """Space only one gripper may be in: everything within ``radius`` of
    ``centre`` seen from above, above ``floor`` (torso frame, m)."""

    id: int
    arm: str
    """The arm whose gripper may be there."""
    centre: tuple[float, float]
    radius: float
    floor: float = -math.inf
    name: str = ""

    def overlaps(self, other: Zone) -> bool:
        return math.dist(self.centre, other.centre) < self.radius + other.radius


@dataclass
class Lane:
    """One arm's move, played on its own clock."""

    id: int
    arm: str
    trajectory: list[np.ndarray]
    """The joint trajectory, ``(14,)`` rows; only this arm's joints count."""
    rate: float
    stop_s: float
    """How long it takes to slow to a stop, and to start again (s)."""
    touch: bool = False
    settle: bool = True
    """Settle on its end once done (see JogController's settle)."""
    t: float = 0.0
    """How far along it is (s)."""
    phase: str = "run"
    """``"run"``, ``"stop"``, ``"held"`` or ``"start"``."""
    k: float = 0.0
    """How long it has been stopping or starting (s)."""
    gates: list[Gate] = field(default_factory=list)
    cancelled: bool = False
    own: np.ndarray = field(init=False)
    curve: Any = field(init=False, repr=False)

    def __post_init__(self) -> None:
        span = slice(0, 7) if self.arm == "left" else slice(7, 14)
        self.own = np.asarray(self.trajectory, dtype=np.float64)[:, span]
        self.curve = _curve(self.own, self.rate)

    @property
    def end(self) -> float:
        return (len(self.own) - 1) / self.rate

    @property
    def done(self) -> bool:
        return self.t >= self.end - 1e-9

    @property
    def index(self) -> int:
        """The last sample reached."""
        return min(len(self.own) - 1, int(self.t * self.rate + 1e-6))

    def joints(self) -> np.ndarray:
        """The arm's joints now, ``(7,)``: on the smooth curve through the
        samples, so a lane that slows down or starts again does so evenly."""
        if self.curve is None or self.done:
            return self.own[self.index].copy()
        return np.asarray(self.curve(self.t))

    def limit(self, other: float | None, held: set[int]) -> float:
        """The first point ahead it may not pass now (s; inf for none).
        ``other``: how far the other arm is (None without a move of its
        own: no gate that waits for it opens). ``held``: the zones that are
        not free."""
        out = math.inf
        for gate in self.gates:
            if gate.zone is not None:
                closed = gate.zone in held
            else:
                closed = other is None or other <= gate.past
            if closed and gate.at >= self.t - 1e-9:
                out = min(out, gate.at)
        return out

    def advance(self, dt: float, limit: float) -> None:
        """Play ``dt`` seconds on, without passing ``limit``."""
        stop, before = self.stop_s, self.t
        if self.phase == "held" and limit > self.t + 1e-9:
            if self.t <= 1e-9:
                self.phase = "run"  # the move itself starts from a stop
            elif limit >= self.end or limit - self.t >= stop + 2.0 * STOP_EARLY_S:
                self.phase, self.k = "start", 0.0
        if self.phase == "run":
            # A whole stop takes the move on by half of what it lasts.
            need = stop / 2.0 + STOP_EARLY_S + 2.0 * dt
            if limit < self.end and self.t + (need if self.t > 1e-9 else dt) >= limit:
                self.phase, self.k = ("stop" if self.t > 1e-9 else "held"), 0.0
            else:
                self.t += dt
        if self.phase in ("stop", "start"):
            k = min(self.k + dt, stop)
            eased = stop * (_eased(k / stop) - _eased(self.k / stop))
            self.t += eased if self.phase == "start" else (k - self.k) - eased
            if k >= stop:
                if self.phase == "start":
                    # What is left of the tick is at full pace already.
                    self.t += self.k + dt - k
                self.phase = "held" if self.phase == "stop" else "run"
            self.k = k
        # A gate that closed too late to slow down for is never passed.
        self.t = min(self.t, self.end, max(limit, before))


def _curve(q: np.ndarray, rate: float) -> Any:
    from scipy.interpolate import CubicSpline

    if len(q) < 4:
        return None
    return CubicSpline(np.arange(len(q)) / rate, q, axis=0, bc_type="natural")


def _eased(x: float) -> float:
    """The share of a unit of time gained by ``x`` of a smooth start (the
    integral of ``6x^5 - 15x^4 + 10x^3``)."""
    return x**6 - 3.0 * x**5 + 2.5 * x**4


def stop_time(trajectory: np.ndarray, rate: float, limits: MotionLimits) -> float:
    """How long a lane on ``trajectory`` (``(n, 7)``) takes to stop, so
    that stopping anywhere along it, and starting again, stays within
    ``limits`` (or within what the move itself asks, where that is more)."""
    q = np.asarray(trajectory, dtype=np.float64)
    if len(q) < 4:
        return STOP_S[0]
    move = measure(q, rate)
    allowed = (
        max(limits.velocity, move["velocity"]) * 1.001,
        max(limits.acceleration, move["acceleration"]) * 1.001,
        max(limits.jerk, move["jerk"]) * 1.001,
    )
    end = (len(q) - 1) / rate
    curve = _curve(q, rate)
    stop = STOP_S[0]
    while stop < STOP_S[1]:
        ok = True
        for at in np.arange(0.1, end, max(0.15, end / 24.0)):
            got = measure(_stopped(curve, end, rate, float(at), stop), rate)
            if any(
                got[key] > most
                for key, most in zip(
                    ("velocity", "acceleration", "jerk"), allowed, strict=True
                )
            ):
                ok = False
                break
        if ok:
            return stop
        stop += 0.2
    return STOP_S[1]


def _stopped(curve: Any, end: float, rate: float, at: float, stop: float) -> np.ndarray:
    """The move along ``curve`` from its start, stopping from ``at`` (s) and
    starting again."""
    dt = 1.0 / rate
    x = np.arange(1, math.ceil(stop / dt) + 1) * dt
    x = x.clip(max=stop) / stop
    eased = stop * (x**6 - 3.0 * x**5 + 2.5 * x**4)
    before = np.arange(0.0, at + dt / 2.0, dt)
    slow = before[-1] + x * stop - eased
    again = slow[-1] + eased
    t = np.concatenate([before, slow, again, np.arange(again[-1] + dt, end, dt), [end]])
    return curve(t.clip(max=end))


class Crossing:
    """How close the arms come, for every pair of places along their moves.

    Args:
        kinematics:  The arm kinematics.
        left, right: Each arm's joints along its move, ``(n, 7)``: one row
                     for an arm that holds still.
        margin:      How far apart they keep (m).
    """

    def __init__(
        self, kinematics: Any, left: np.ndarray, right: np.ndarray, margin: float
    ) -> None:
        self.margin = float(margin)
        batch = kinematics.batch
        self._places: dict[str, np.ndarray] = {}  # the sample of each place
        self._of: dict[str, np.ndarray] = {}  # each sample's place
        ends, pads = {}, {}
        for arm, q in (("left", left), ("right", right)):
            q = np.asarray(q, dtype=np.float64).reshape(-1, 7)
            frames = batch.frames(q, arm, open_fingers=True)
            both = np.concatenate([frames.cap_a, frames.cap_b], axis=1)
            hop = np.linalg.norm(np.diff(both, axis=0), axis=-1).max(axis=1)
            went = np.r_[0.0, np.cumsum(hop)]
            marks = np.floor(went / PLACE_STEP_M)
            places = np.unique(np.r_[0, np.flatnonzero(np.diff(marks)) + 1, len(q) - 1])
            middle = (went[places[:-1]] + went[places[1:]]) / 2.0
            of = np.searchsorted(middle, went, side="right")
            off = np.abs(went - went[places[of]])
            pad = np.zeros(len(places))
            np.maximum.at(pad, of, off)
            # Between two samples the arm is at most a hop from either.
            pad += hop.max(initial=0.0)
            self._places[arm], self._of[arm] = places, of
            ends[arm], pads[arm] = frames[places], pad
        self.gap = batch.arm_gaps(ends["left"], ends["right"], self.margin + 0.05)
        self.gap -= pads["left"][:, None] + pads["right"][None, :]
        self.bad = self.gap < self.margin

    def place(self, arm: str, index: int) -> int:
        """The place of sample ``index`` of ``arm``'s move."""
        of = self._of[arm]
        return int(of[min(max(index, 0), len(of) - 1)])

    def samples(self, arm: str, first: int, last: int) -> tuple[int, int]:
        """The first and last sample of ``arm``'s places ``first``..``last``."""
        at = np.flatnonzero((self._of[arm] >= first) & (self._of[arm] <= last))
        return int(at[0]), int(at[-1])

    def close(self, left: int, right: int) -> bool:
        """Whether the arms are too close at those samples of their moves."""
        return bool(self.bad[self.place("left", left), self.place("right", right)])

    def regions(self, left: int, right: int) -> list[tuple[int, int, int, int]]:
        """Where they come too close from samples ``left`` and ``right`` on:
        each a range of the left arm's samples and one of the right's."""
        from scipy.ndimage import find_objects, label

        i, j = self.place("left", left), self.place("right", right)
        bad = self.bad.copy()
        bad[:i] = False
        bad[:, :j] = False
        marked, _count = label(bad, structure=np.ones((3, 3)))
        return [
            (
                *self.samples("left", rows.start, rows.stop - 1),
                *self.samples("right", cols.start, cols.stop - 1),
            )
            for rows, cols in find_objects(marked)
        ]


@dataclass
class Agreement:
    """Who waits where, for two moves (:func:`agree`)."""

    gates: dict[str, list[Gate]]
    finish: dict[str, float]
    """When each arm is at its end (s from now; inf: it waits at a gate the
    other arm's move doesn't open)."""
    waits: dict[str, float]
    """How long each arm holds still on the way (s)."""


def agree(
    lanes: dict[str, Lane],
    crossing: Crossing,
    *,
    first: str,
    alongside: str | None = None,
    zones: set[int] | None = None,
) -> Agreement | None:
    """Gates for the two ``lanes`` from where they are, so that they never
    come too close: an arm well past a place before the other gets there
    goes first, and where they would meet ``first`` does. When that leaves
    them both waiting, one arm goes first everywhere. None when no such
    order works.

    ``alongside``: the arm whose path was planned with the other one standing
    at the end of its move. It may come as close to it there as any arm to
    one that stands still, once it does. ``zones``: the zones that are not
    free."""
    left, right = lanes["left"], lanes["right"]
    if crossing.close(left.index, right.index):
        return None
    regions = crossing.regions(left.index, right.index)
    best: Agreement | None = None
    for order in ("natural", first, OTHER[first]):
        gates: dict[str, list[Gate]] = {
            arm: [g for g in lane.gates if g.zone is not None]
            for arm, lane in lanes.items()
        }
        for l0, l1, r0, r1 in regions:
            ends = {"left": (l0, l1), "right": (r0, r1)}
            times = {
                arm: (
                    max(0.0, (a - 1) / lanes[arm].rate - lanes[arm].t),
                    (b + 1) / lanes[arm].rate - lanes[arm].t,
                )
                for arm, (a, b) in ends.items()
            }
            goes = first if order == "natural" else order
            if order == "natural":
                for arm in ("left", "right"):
                    if times[arm][1] + CLEAR_S <= times[OTHER[arm]][0]:
                        goes = arm
            waits = OTHER[goes]
            past = (ends[goes][1] + 1) / lanes[goes].rate
            if ends[goes][1] >= len(lanes[goes].own) - 1:
                # It ends there: the other waits until it stands still, or
                # for good.
                past = lanes[goes].end - 1e-6 if waits == alongside else math.inf
            gates[waits].append(
                Gate(
                    # One sample short of the first that is too close.
                    at=max(0.0, (ends[waits][0] - 1) / lanes[waits].rate),
                    past=past,
                )
            )
        got = _play(lanes, gates, crossing, alongside, zones or set())
        if got is None:
            continue
        if best is None or _order(got, first) < _order(best, first):
            best = got
        if order == "natural" and all(math.isfinite(v) for v in got.finish.values()):
            break
    return best


def _order(agreement: Agreement, first: str) -> tuple[int, bool, float]:
    """How good an agreement is: both arms get there, else ``first`` does,
    then how soon."""
    stuck = [v for v in agreement.finish.values() if not math.isfinite(v)]
    done = [v for v in agreement.finish.values() if math.isfinite(v)]
    alone = not math.isfinite(agreement.finish[first])
    return len(stuck), alone, max(done, default=0.0)


def _play(
    lanes: dict[str, Lane],
    gates: dict[str, list[Gate]],
    crossing: Crossing,
    alongside: str | None,
    zones: set[int],
) -> Agreement | None:
    """Play both lanes to the end with ``gates``: None when they come too
    close, or when both end up waiting."""
    play = {}
    for arm, lane in lanes.items():
        copy = object.__new__(Lane)
        copy.__dict__.update(lane.__dict__)
        copy.gates = gates[arm]
        play[arm] = copy
    finish = {arm: math.inf for arm in lanes}
    waits = {arm: 0.0 for arm in lanes}
    still = 0.0
    now = 0.0
    while now < PLAY_LIMIT_S:
        before = {arm: lane.t for arm, lane in play.items()}
        for arm, lane in play.items():
            if lane.done:
                finish[arm] = min(finish[arm], now)
                continue
            lane.advance(PLAY_STEP_S, lane.limit(before[OTHER[arm]], zones))
            if lane.t - before[arm] < 1e-9:
                waits[arm] += PLAY_STEP_S
        now += PLAY_STEP_S
        stands = alongside is not None and play[OTHER[alongside]].done
        if not stands and crossing.close(play["left"].index, play["right"].index):
            return None
        if all(lane.done for lane in play.values()):
            for arm in play:
                finish[arm] = min(finish[arm], now)
            break
        moved = any(abs(lane.t - before[arm]) > 1e-9 for arm, lane in play.items())
        still = 0.0 if moved else still + PLAY_STEP_S
        if still > 0.5:
            break
    if all(not math.isfinite(v) for v in finish.values()):
        return None
    return Agreement(gates, finish, waits)


def zone_gate(kinematics: Any, lane: Lane, zone: Zone) -> Gate | None:
    """The gate that keeps ``lane``'s gripper out of ``zone``, or None when
    the rest of its move doesn't enter it. ``at`` is where the gripper
    enters (now, when it is in it already)."""
    q = lane.own[lane.index :]
    frames = kinematics.batch.frames(q, lane.arm, open_fingers=True)
    inside = gripper_in_zone(kinematics, lane.arm, frames, zone)
    if not inside.any():
        return None
    first = lane.index + int(np.argmax(inside))
    return Gate(at=max(lane.t, (first - 1) / lane.rate), zone=zone.id)


def gripper_in_zone(kinematics: Any, arm: str, frames: Any, zone: Zone) -> np.ndarray:
    """Whether ``arm``'s gripper is in ``zone`` at each configuration."""
    hand = kinematics._hand[arm]
    radius = kinematics._cap_radius[arm][hand]
    a, b = frames.cap_a[:, hand], frames.cap_b[:, hand]
    ab = (b - a)[..., :2]
    centre = np.asarray(zone.centre, dtype=np.float64)
    t = ((centre - a[..., :2]) * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-12)
    near = a[..., :2] + ab * np.clip(t, 0.0, 1.0)[..., None]
    off = np.linalg.norm(near - centre, axis=-1) - radius
    above = np.maximum(a[..., 2], b[..., 2]) + radius > zone.floor
    return ((off < zone.radius) & above).any(axis=1)
