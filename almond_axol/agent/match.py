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
- An item that should be in view and has no pair counts against the shift,
  and so does a shift far from the one the arm is known to have.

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
# What the largest allowed shift away from the known one costs.
SHIFT_COST = 0.5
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
    out.score -= SHIFT_COST * float(np.linalg.norm(shift - prior)) / MAX_SHIFT_M
    return out


def layouts(
    kept: Sequence[Kept],
    things: Sequence[Thing],
    *,
    prior: Any = None,
    max_shift: float = MAX_SHIFT_M,
    in_view: Callable[[np.ndarray], bool] | None = None,
    ignore: Callable[[Thing, np.ndarray], bool] | None = None,
) -> list[Layout]:
    """Every distinct way the kept items lie on the things, the best first.
    ``prior`` is the shift the arm is known to have, ``in_view`` says
    whether a torso-frame point shows in the image, and ``ignore`` which
    things don't count under a shift (those in a container)."""
    if not kept or not things:
        return []
    known = np.zeros(2) if prior is None else np.asarray(prior, np.float64)[:2]
    places = np.array([np.asarray(k.at, np.float64)[:2] for k in kept])
    spots = np.array([t.top[:2] for t in things], np.float64)
    fit = np.array([[alike(k, t) or 0.0 for t in things] for k in kept])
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
        layout = _lay(*args, shift, known, in_view, ignore)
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
                layout = _lay(*args, mean, known, in_view, ignore)
        key = tuple(sorted(layout.pairs.items()))
        if key and (key not in found or layout.score > found[key].score):
            found[key] = layout
    return sorted(found.values(), key=lambda a: -a.score)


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
