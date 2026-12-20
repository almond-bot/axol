"""Which of the things a camera shows is which kept item.

A wrist camera sees several things on the desk, some of them alike (six
screws), and the arm's aim is off: everything it sees is the same few
centimetres from where the survey kept it. :func:`match` solves both at
once. It tries every shift that puts one kept item on one seen thing, pairs
the rest under it (the cheapest one-to-one pairing), and keeps the shift
that explains the most:

- A pair counts when the thing is within :data:`TOLERANCE_M` of the item's
  shifted place, its size is possible for it, and it looks like it did in
  the survey (:func:`~almond_axol.servo.things.look_distance`).
- A long item lies the way it did in the survey, within :data:`TURN_MAX_DEG`.
- An item that should be in view and has no pair counts against the shift,
  and so does a shift far from the one the arm is known to have: the more,
  the better the arm's aim is known (``aim_m``).

**Honest about a far shift.** A layout whose shift is further than ``aim_m``
from the known one is an exception to explain, not an answer: it takes
:data:`FAR_PAIRS` pairs to be sure, and at most half as many items missing.
The camera's pose, not the arm's aim, may be what is wrong. An item that is the
only one of its kind needs no layout: the only thing like it in view, which a
phrase for it found, is it, wherever it went.

The layout is what tells identical items apart. With one of them in view,
or two layouts that fit as well, the answer is not ``sure``.

The shift is the arm's aim error: where its camera sees things, less where
the survey's camera did (torso frame, m).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..servo.things import Thing, look_distance

# The largest aim error looked for (m).
MAX_SHIFT_M = 0.10
# A thing is at an item's place within this (m): what is left after the
# common shift. A thing the image cuts off has its middle further off.
TOLERANCE_M = 0.015
CUT_TOLERANCE_M = 0.035
# The most a size may differ (a factor) and a look (look_distance).
SIZE_FACTOR = 2.3
LOOK_MAX = 0.9
# A phrase's find counts for an item it describes from this score: under it
# SAM 3 also finds what only looks like it.
SURE_WORDS = 0.5
# What an item without a pair costs: in view, and out of view (a pair earns
# up to 1). Two screws that touch can show as one thing: an item whose place
# is this close to the edge of a paired thing costs as one out of view.
MISSING_COST = 0.35
UNSEEN_COST = 0.15
BESIDE_M = 0.008
# What a shift as far from the known one as the arm's aim may be off costs.
SHIFT_COST = 0.5
# A long thing (this many times longer than wide) lies within this of the way
# the item lay (degrees), and what that much costs a pair.
LONG = 1.6
TURN_MAX_DEG = 40.0
TURN_COST = 0.3
# A layout further than the arm's aim may be off needs this many pairs.
FAR_PAIRS = 3
# The best layout is sure when it beats the next one, which has the item on
# another thing, by this.
MARGIN = 0.2
# The next thing like a moved item is this much further away than the one
# taken for it (a factor).
STRAY_CLEAR = 1.5


@dataclass(frozen=True)
class Kept:
    """What is known of one kept item. Lengths in metres, torso frame."""

    name: str
    at: np.ndarray
    """Its middle."""
    width: float = 0.0
    length: float = 0.0
    """Its size; 0 is unknown."""
    look: Sequence[float] | None = None
    phrases: Sequence[str] = ()
    """The phrases that describe it, for a thing a phrase found."""
    across: np.ndarray | None = None
    """The way across its narrow side (a line), when known."""


@dataclass
class Layout:
    """How the kept items lie on the seen things."""

    shift: np.ndarray
    """The common shift (x, y, m): seen less kept."""
    pairs: dict[str, int] = field(default_factory=dict)
    """Each matched item's thing (its index)."""
    score: float = 0.0
    missing: list[str] = field(default_factory=list)
    """Items that should be in view and aren't."""


@dataclass
class Match:
    """Where one item is among the things seen."""

    thing: int | None
    layout: Layout | None
    sure: bool
    why: str = ""


def alike(kept: Kept, thing: Thing) -> float | None:
    """How well ``thing`` could be ``kept`` by its size and look: 1 the
    same, near 0 barely. None: it can't be."""
    cost = 0.0
    worst = 0.0
    for seen, known in ((thing.width_m, kept.width), (thing.length_m, kept.length)):
        if known <= 0.0:
            continue
        ratio = max(seen, 1e-4) / known
        if thing.cut and ratio < 1.0:
            # Only part of it shows.
            continue
        worst = max(worst, abs(math.log(ratio)) / math.log(SIZE_FACTOR))
    if worst > 1.0:
        return None
    cost += 0.4 * worst
    look = look_distance(kept.look, thing.look)
    if look is None:
        cost += 0.1
    elif look > LOOK_MAX:
        return None
    else:
        cost += 0.4 * look / LOOK_MAX
    said = max((thing.words.get(p, 0.0) for p in kept.phrases), default=0.0)
    if said >= SURE_WORDS:
        cost -= 0.15
    elif thing.words and said == 0.0 and kept.phrases:
        # Only other items' phrases found it.
        cost += 0.15
    return max(0.05, 1.0 - cost)


def turned(kept: Kept, thing: Thing) -> float | None:
    """How far (degrees) ``thing`` lies turned from ``kept``, about the
    vertical; None when either is too round to say, or not known."""
    if kept.across is None or thing.cut:
        return None
    if kept.length < LONG * kept.width or thing.length_m < LONG * thing.width_m:
        return None
    a = np.asarray(kept.across, np.float64)[:2]
    b = np.asarray(thing.grasp_axis, np.float64)[:2]
    size = float(np.linalg.norm(a) * np.linalg.norm(b))
    if size < 1e-9:
        return None
    return math.degrees(math.acos(min(1.0, abs(float(a @ b)) / size)))


def _fit(kept: Kept, thing: Thing) -> float:
    """:func:`alike`, less for the way it lies; 0: it can't be it there."""
    like = alike(kept, thing) or 0.0
    by = turned(kept, thing)
    if by is None or like <= 0.0:
        return like
    if by > TURN_MAX_DEG:
        return 0.0
    return max(0.05, like - TURN_COST * by / TURN_MAX_DEG)


def _lay(
    kept: Sequence[Kept],
    places: np.ndarray,
    things: Sequence[Thing],
    spots: np.ndarray,
    fit: np.ndarray,
    shift: np.ndarray,
    prior: np.ndarray,
    in_view: Callable[[np.ndarray], bool] | None,
    ignore: Callable[[Thing, np.ndarray], bool] | None,
    aim_m: float,
) -> Layout:
    """The best pairing under one shift, and what it is worth."""
    from scipy.optimize import linear_sum_assignment  # noqa: PLC0415

    away = np.linalg.norm(spots[None, :, :] - (places + shift)[:, None, :], axis=2)
    limit = np.array([CUT_TOLERANCE_M if t.cut else TOLERANCE_M for t in things])
    gain = np.where(
        (away <= limit) & (fit > 0.0), fit * (1.0 - 0.5 * away / limit), 0.0
    )
    if ignore is not None:
        for j, thing in enumerate(things):
            if gain[:, j].any() and ignore(thing, shift):
                gain[:, j] = 0.0
    rows, cols = linear_sum_assignment(-gain)
    out = Layout(shift=shift)
    for i, j in zip(rows, cols):
        if gain[i, j] > 0.0:
            out.pairs[kept[i].name] = int(j)
            out.score += float(gain[i, j])
    for i, item in enumerate(kept):
        if item.name in out.pairs or in_view is None:
            continue
        if not in_view(np.r_[places[i] + shift, item.at[2]]) or any(
            float(np.linalg.norm(spots[j] - places[i] - shift))
            <= things[j].length_m / 2.0 + BESIDE_M
            for j in out.pairs.values()
        ):
            out.score -= UNSEEN_COST
        else:
            out.missing.append(item.name)
            out.score -= MISSING_COST
    out.score -= SHIFT_COST * float(np.linalg.norm(shift - prior)) / aim_m
    return out


def layouts(
    kept: Sequence[Kept],
    things: Sequence[Thing],
    *,
    prior: Any = None,
    max_shift: float = MAX_SHIFT_M,
    in_view: Callable[[np.ndarray], bool] | None = None,
    ignore: Callable[[Thing, np.ndarray], bool] | None = None,
    aim_m: float = MAX_SHIFT_M,
) -> list[Layout]:
    """Every distinct way the kept items lie on the things, the best first.
    ``prior`` is the shift the arm is known to have, ``in_view`` says
    whether a torso-frame point shows in the image, and ``ignore`` which
    things don't count under a shift (those in a container). ``aim_m`` is how
    far from ``prior`` the arm's aim may be."""
    if not kept or not things:
        return []
    known = np.zeros(2) if prior is None else np.asarray(prior, np.float64)[:2]
    places = np.array([np.asarray(k.at, np.float64)[:2] for k in kept])
    spots = np.array([t.top[:2] for t in things], np.float64)
    fit = np.array([[_fit(k, t) for t in things] for k in kept])
    args = (kept, places, things, spots, fit)
    found: dict[tuple[tuple[str, int], ...], Layout] = {}
    tried: set[tuple[int, int]] = set()
    for i, j in np.argwhere(fit > 0.0):
        shift = spots[j] - places[i]
        if float(np.linalg.norm(shift)) > max_shift:
            continue
        # Shifts 2 mm apart pair the same things.
        cell = (round(float(shift[0]) * 500), round(float(shift[1]) * 500))
        if cell in tried:
            continue
        tried.add(cell)
        layout = _lay(*args, shift, known, in_view, ignore, aim_m)
        if not layout.pairs:
            continue
        # The shift that fits every pair, not only the first. Things cut
        # off by the image's edge don't say where their middle is.
        index = {k.name: n for n, k in enumerate(kept)}
        offs = [
            spots[t] - places[index[name]]
            for name, t in layout.pairs.items()
            if not things[t].cut
        ]
        if offs:
            mean = np.mean(offs, axis=0)
            if float(np.linalg.norm(mean)) <= max_shift:
                layout = _lay(*args, mean, known, in_view, ignore, aim_m)
        key = tuple(sorted(layout.pairs.items()))
        if key and (key not in found or layout.score > found[key].score):
            found[key] = layout
    return sorted(found.values(), key=lambda a: -a.score)


def _alone(kept: Sequence[Kept], things: Sequence[Thing], name: str, j: int) -> bool:
    """Whether item ``name`` and thing ``j`` are like each other and like
    nothing else here, and the item's own words found the thing."""
    like = {
        (k.name, n)
        for k in kept
        for n, t in enumerate(things)
        if (k.name == name or n == j) and alike(k, t) is not None
    }
    mine = next(k for k in kept if k.name == name)
    said = max((things[j].words.get(p, 0.0) for p in mine.phrases[:2]), default=0.0)
    return like == {(name, j)} and said >= SURE_WORDS


def match(
    kept: Sequence[Kept],
    things: Sequence[Thing],
    name: str,
    **how: Any,
) -> Match:
    """Which of ``things`` is the kept item ``name`` (see the module docs;
    ``how`` goes to :func:`layouts`)."""
    ways = layouts(kept, things, **how)
    if not ways:
        return Match(None, None, False, "nothing in view looks like it")
    best = ways[0]
    mine = best.pairs.get(name)
    prior = how.get("prior")
    known = np.zeros(2) if prior is None else np.asarray(prior, np.float64)[:2]
    off = float(np.linalg.norm(best.shift - known))
    if off > how.get("aim_m", MAX_SHIFT_M) and (
        len(best.pairs) < FAR_PAIRS or 2 * len(best.missing) > len(best.pairs)
    ):
        if mine is not None and _alone(kept, things, name, mine):
            return Match(mine, best, True)
        return Match(
            mine,
            best,
            False,
            f"what it shows would only fit the survey {off * 100:.0f} cm away from "
            "where this arm aims",
        )
    if mine is None:
        if name in best.missing:
            return Match(
                None, best, len(best.pairs) >= 2, "its place is in view and empty"
            )
        return Match(None, best, False, "its place is out of view")
    other = next((w for w in ways[1:] if w.pairs.get(name) != mine), None)
    if other is not None and best.score - other.score < MARGIN:
        return Match(mine, best, False, "more than one thing in view could be it")
    return Match(mine, best, True)


def strays(
    missing: Sequence[Kept],
    things: Sequence[Thing],
    layout: Layout | None,
    reach: float,
) -> dict[str, int]:
    """Where items that aren't at their place went: for each of
    ``missing``, the nearest thing like it that no item is paired with, at
    most ``reach`` (m) away. An item with two such things about as near
    stays missing, and one thing is only one item."""
    taken = set() if layout is None else set(layout.pairs.values())
    shift = np.zeros(2) if layout is None else layout.shift
    near: list[tuple[float, str, int]] = []
    for item in missing:
        ways = sorted(
            (float(np.linalg.norm(np.asarray(t.top[:2]) - item.at[:2] - shift)), j)
            for j, t in enumerate(things)
            if j not in taken and not t.cut and alike(item, t) is not None
        )
        ways = [w for w in ways if w[0] <= reach]
        if ways and (len(ways) == 1 or ways[1][0] >= STRAY_CLEAR * ways[0][0]):
            near.append((ways[0][0], item.name, ways[0][1]))
    out: dict[str, int] = {}
    for _far, name, j in sorted(near):
        if j not in out.values():
            out[name] = j
    return out
