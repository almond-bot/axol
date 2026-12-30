"""Text an OCR read, and the line that best matches a label.

OCR (:mod:`.models`) gives lines of text, each with its box. A label is
often on two or three lines ("Cafe Jelly" over "Estop"), and OCR slips a
letter now and then ("Cafe JeIly Estap"). :func:`best_match` compares the
label with every line and every run of up to :data:`MAX_JOIN` lines stacked
under each other, ignoring case, spaces and punctuation, and takes the
closest. A label inside a longer line ("Box 3: Cafe Jelly Estop") matches
too, and so do lines side by side on one row. Digits OCR reads for letters
(``1`` for ``l``, ``5`` for ``s``, ``0`` for ``o``) count as those letters.

Handwriting reads poorly (a handwritten "Cafe Jelly Estop" came back as "COf
Te15 Est", similarity about 0.5), printed labels well (above 0.85). So a
match needs :data:`MIN_MATCH` and to beat the next best text by
:data:`MARGIN`; the result says how close it was.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass
from typing import Any

# Lines joined into one label at most.
MAX_JOIN = 3
# The least similarity (0..1) that counts as the label, and how far it must
# beat the next best text that isn't part of it.
MIN_MATCH = 0.45
MARGIN = 0.1
# What OCR reads for a letter it took for a digit.
_LOOKALIKE = str.maketrans({"0": "o", "1": "l", "5": "s", "8": "b", "6": "g", "2": "z"})


@dataclass(frozen=True)
class TextLine:
    text: str
    box: tuple[float, float, float, float]
    """``(x1, y1, x2, y2)``, pixels."""
    score: float

    @property
    def pixel(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.box
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "box": [round(v, 1) for v in self.box],
            "pixel": [round(v, 1) for v in self.pixel],
            "score": round(self.score, 3),
        }


@dataclass(frozen=True)
class Match:
    line: TextLine
    """The matched text: one line, or several joined (their box spans all)."""
    similarity: float

    def to_dict(self) -> dict[str, Any]:
        return {**self.line.to_dict(), "similarity": round(self.similarity, 3)}


def norm(text: str) -> str:
    """Lower case, letters and digits only."""
    return re.sub(r"[^0-9a-z]+", "", text.lower())


def _letters(text: str) -> str:
    return norm(text).translate(_LOOKALIKE)


def similarity(want: str, got: str) -> float:
    """How close ``got`` is to ``want`` (0..1): the best window of ``got`` as
    long as ``want``, so the label may sit inside a longer line."""
    a, b = norm(want), norm(got)
    if not a or not b:
        return 0.0
    if not any(c.isdigit() for c in a):
        # The label has no digits: a digit read is a letter misread.
        a, b = _letters(want), _letters(got)
    if len(b) <= len(a):
        return difflib.SequenceMatcher(None, a, b).ratio()
    best = 0.0
    for start in range(len(b) - len(a) + 1):
        window = b[start : start + len(a)]
        best = max(best, difflib.SequenceMatcher(None, a, window).ratio())
        if best >= 1.0:
            break
    return best


def _beside(left: TextLine, right: TextLine) -> bool:
    """``right`` goes on from ``left`` on the same row: overlapping it in
    height, starting just after it."""
    lx1, ly1, lx2, ly2 = left.box
    rx1, ry1, rx2, ry2 = right.box
    height = max(min(ly2, ry2) - max(ly1, ry1), 0.0)
    tall = max(min(ly2 - ly1, ry2 - ry1), 1.0)
    gap = rx1 - lx2
    return height >= 0.5 * tall and -0.5 * tall <= gap <= 2.0 * tall


def _stacked(upper: TextLine, lower: TextLine) -> bool:
    """``lower`` is the next line of the same block as ``upper``: just
    under it, overlapping it sideways."""
    ux1, uy1, ux2, uy2 = upper.box
    lx1, ly1, lx2, ly2 = lower.box
    height = max(uy2 - uy1, ly2 - ly1, 1.0)
    gap = ly1 - uy2
    overlap = min(ux2, lx2) - max(ux1, lx1)
    return -0.5 * height <= gap <= 1.2 * height and overlap > 0.0


def _join(lines: list[TextLine]) -> TextLine:
    xs1, ys1, xs2, ys2 = zip(*(line.box for line in lines))
    return TextLine(
        text=" ".join(line.text for line in lines),
        box=(min(xs1), min(ys1), max(xs2), max(ys2)),
        score=min(line.score for line in lines),
    )


def candidates(lines: list[TextLine]) -> list[tuple[TextLine, frozenset[int]]]:
    """Every line, and every run of up to :data:`MAX_JOIN` lines that read on
    from each other (beside on a row, or stacked), each with the indices of
    the lines in it."""
    out: list[tuple[TextLine, frozenset[int]]] = [
        (line, frozenset({i})) for i, line in enumerate(lines)
    ]

    def grow(run: list[int]) -> None:
        if len(run) >= MAX_JOIN:
            return
        last = lines[run[-1]]
        for j, nxt in enumerate(lines):
            if j in run:
                continue
            if _beside(last, nxt) or _stacked(last, nxt):
                longer = [*run, j]
                out.append((_join([lines[k] for k in longer]), frozenset(longer)))
                grow(longer)

    for i in range(len(lines)):
        grow([i])
    return out


def best_match(
    lines: list[TextLine],
    want: str,
    *,
    least: float = MIN_MATCH,
    margin: float = MARGIN,
) -> Match | None:
    """The text closest to ``want`` (a line, or lines joined), when it is
    close enough and clearly closer than any text that isn't part of it.
    Ties go to the shorter text, then the surer read."""
    scored = [
        (similarity(want, line.text), line, used) for line, used in candidates(lines)
    ]
    if not scored:
        return None
    scored.sort(key=lambda c: (-c[0], len(c[1].text), -c[1].score))
    s, line, used = scored[0]
    if s < least:
        return None
    others = [o for o, _, u in scored[1:] if not (u & used)]
    if others and s - max(others) < margin:
        return None
    return Match(line, s)
