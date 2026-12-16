"""Whether a gripper holds something, from where its jaws stopped.

The only thing the robot measures is how far apart the jaws are. That says
"yes", "no" or "unsure", and nothing here turns an "unsure" into a "yes":
the agent has to look at the wrist image for that.

- **The empty reading.** Jaws that close on nothing stop a few millimetres
  apart (:data:`EMPTY_M`), and not always at the same place. :func:`empty`
  takes the median of the recent empty closes of both arms (they carry the
  same gripper), without the outliers, and a margin from their spread. One
  odd reading moves neither.
- **The close** (:func:`judge`). The gap is compared with the empty reading
  and with the width the object should have between the jaws. Next to the
  empty reading a thin part can't be told from nothing: unsure. Much wider
  than the object is a poor grip, on a tab or a corner.
- **Afterwards** (:func:`lost`). A gap that falls to the empty reading, or
  well below what was gripped, means the object is gone.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

import numpy as np

Verdict = Literal["yes", "no", "unsure"]

# Where the jaws stop on nothing (m) until an arm has closed empty often
# enough to say: the parallel fingers' usual reading on the robot.
EMPTY_M = 0.003
# How many readings the median needs. Fewer are filled up with EMPTY_M, so
# the first odd reading doesn't become the empty one.
EMPTY_FEW = 5
# A reading further than this many standard deviations from the median is
# left out, and so many above the median is still a close on nothing. The
# deviation is the median one (robust), which one outlier doesn't move.
EMPTY_SIGMAS = 3.0
# The margin over the empty reading stays within these (m).
EMPTY_MARGIN_M = (0.001, 0.0025)
# This much above the empty band the jaws may still have closed on nothing
# (m), when nothing says how wide the object is, or it is wider than that.
UNSURE_M = 0.0015
# An object at most this wide between the jaws (m) is a thin one: a screw, a
# wire. Its gap is close to the empty reading.
THIN_M = 0.010
# Jaws that stop narrower than this share of the object's width (whose points
# may be marked a little outside it) hold a thin
# edge of it, if anything.
THIN_SHARE = 0.4
# A gap wider than the object by this factor and by this much (m) is a poor
# grip: the jaws are on a tab, a lead or a corner.
POOR_SHARE = 1.25
POOR_M = 0.004
# Jaws that closed by this share of what they gripped, and at least this
# much (m), since the grip have lost the object.
LOST_SHARE = 0.3
LOST_M = 0.003


@dataclass
class Grip:
    """What an arm's jaws closed on, kept until they open."""

    gap: float | None
    """How far apart the jaws stopped (m); None when the robot doesn't say."""
    width: float | None
    """The object's width between the jaws as planned (m), when known."""
    verdict: Verdict
    item: str | None = None
    """The workspace item the jaws closed over, when one was."""
    looked: bool = False
    """The agent saw the object between the fingers (an unsure close)."""

    @property
    def held(self) -> bool:
        return self.verdict == "yes" or (self.verdict == "unsure" and self.looked)


def _spread(values: np.ndarray, middle: float) -> float:
    """The robust standard deviation of ``values`` about ``middle``."""
    return 1.4826 * float(np.median(np.abs(values - middle)))


def empty(readings: Iterable[float], default: float = EMPTY_M) -> tuple[float, float]:
    """Where jaws stop on nothing (m) from recent empty closes, and how far
    above that still counts as nothing (m)."""
    values = [float(v) for v in readings if np.isfinite(v) and v >= 0.0]
    values += [default] * max(0, EMPTY_FEW - len(values))
    kept = np.asarray(values)
    middle = float(np.median(kept))
    # At least the smallest margin, so equal readings don't reject the rest.
    reach = max(EMPTY_SIGMAS * _spread(kept, middle), EMPTY_MARGIN_M[0])
    kept = kept[np.abs(kept - middle) <= reach]
    middle = float(np.median(kept))
    margin = float(np.clip(EMPTY_SIGMAS * _spread(kept, middle), *EMPTY_MARGIN_M))
    return middle, margin


def judge(
    gap: float | None, width: float | None, at: tuple[float, float]
) -> tuple[Verdict, str]:
    """What jaws that stopped ``gap`` apart hold, and why in a word:
    ``nothing``, ``thin`` (can't be told from nothing), ``edge``, ``poor``,
    ``firm`` or ``unread``. ``width``: the object's width between the jaws,
    when known. ``at``: the empty reading and its margin (:func:`empty`)."""
    if gap is None:
        return "unsure", "unread"
    base, margin = at
    top = base + margin
    if gap <= top:
        if width is not None and width <= THIN_M:
            # Thinner than the jaws can tell, or a little above the usual
            # empty reading: it may be the part.
            if width <= top or gap > base + margin / 2.0:
                return "unsure", "thin"
        return "no", "nothing"
    if width is None:
        return ("unsure", "thin") if gap <= top + UNSURE_M else ("yes", "firm")
    if gap < THIN_SHARE * width:
        return "unsure", "edge"
    if gap > max(POOR_SHARE * width, width + POOR_M):
        return "yes", "poor"
    return "yes", "firm"


def lost(grip: Grip, gap: float | None, at: tuple[float, float]) -> bool:
    """Whether jaws now ``gap`` apart lost what ``grip`` closed on."""
    if gap is None or grip.gap is None or grip.verdict == "no":
        return False
    fell = grip.gap - gap
    if fell >= max(LOST_M, LOST_SHARE * grip.gap):
        return True
    top = sum(at)
    # A part gripped next to the empty reading is lost only once the jaws
    # close further; anything wider, when they reach the empty reading.
    return gap <= top if grip.gap > top else fell > EMPTY_MARGIN_M[0]
