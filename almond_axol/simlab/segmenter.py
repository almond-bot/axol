"""The vision model, answered from the renderer's masks.

:class:`SimSegmenter` stands where SAM 3 does (``servo/segmenter.Segmenter``):
it starts on a point, a box or a few words and follows the thing from frame to
frame, lists every thing under some pixels (``everything``) and every instance
of what words describe (``concept``). It finds the frame's masks by the time
the frame was taken (:class:`~.cameras.Masks`).

Words are matched against each thing's phrases and colour. "the red block"
finds red blocks, "block" every block, "part" every small thing.

**Mistakes** (:class:`Mistakes`): a thing may be missed, taken together with
what touches it, or answered for another of the same colour. A thing mostly
hidden isn't found. Each is drawn per thing, camera and a few seconds of time,
so asking again at once gives the same answer, as with a real model.

``servo/things.py`` hands a segmenter a cut-out of the frame without saying
which. :func:`watch_cutouts` notes that as it makes one.
"""

from __future__ import annotations

import logging
import threading
import weakref
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..servo.types import Prompt, Segmentation, ServoFrame
from .builder import COLOURS
from .cameras import Masks

_logger = logging.getLogger(__name__)

SMALL_WORDS = {"object", "objects", "part", "parts", "thing", "things", "item", "items"}
PLAIN_WORDS = {"the", "a", "an", "of", "on", "in", "at", "to", "small", "big", "large",
               "little", "tiny", "long", "short", "round", "flat", "plastic", "metal",
               "and", "with", "its", "one"}  # fmt: skip
ALIASES = {"gray": "grey", "metallic": "silver", "steel": "silver"}


@dataclass(frozen=True)
class Mistakes:
    """How often the vision model is wrong (shares, 0 to 1)."""

    miss: float = 0.01
    """A thing isn't found."""
    merge: float = 0.01
    """A thing's mask takes in one that touches it in the image."""
    wrong: float = 0.005
    """Words find another thing of that colour instead."""
    hidden: float = 0.25
    """Less of a thing than this in view isn't found."""
    least_px: int = 30
    """Nor is one with fewer pixels than this in the whole image."""
    ragged_px: int = 1
    """A mask's edge is off by up to this many pixels."""
    seconds: float = 2.0

    @classmethod
    def none(cls) -> Mistakes:
        return cls(miss=0.0, merge=0.0, wrong=0.0, hidden=0.0, least_px=8, ragged_px=0)


@dataclass
class _Cut:
    """Where a cut-out of a frame came from."""

    slot: str
    t: float
    image: tuple[int, int]
    box: tuple[float, float, float, float]
    """x0, y0 and the frame's pixels per cut-out pixel across and down."""


_cuts: dict[int, tuple[Any, _Cut]] = {}
_cuts_lock = threading.Lock()


def watch_cutouts() -> None:
    """Note which frame each cut-out of ``servo/things.py`` is from, for
    :meth:`SimSegmenter.concept` and ``everything``. Once per process."""
    from ..servo import things  # noqa: PLC0415

    make = getattr(things, "_work", None)
    if make is None:
        raise RuntimeError(
            "servo/things.py no longer cuts a frame with _work(frame, region). "
            "Update simlab/segmenter.py's watch_cutouts."
        )
    if getattr(make, "simlab", False):
        return

    def noted(frame: ServoFrame, region: Any) -> Any:
        work, box = make(frame, region)
        cut = _Cut(frame.slot, frame.t, frame.image_size, tuple(box))
        key = id(work.rgb)
        with _cuts_lock:
            for old in [k for k, (ref, _c) in _cuts.items() if ref() is None]:
                del _cuts[old]
            _cuts[key] = (weakref.ref(work.rgb), cut)
        return work, box

    noted.simlab = True  # type: ignore[attr-defined]
    things._work = noted  # noqa: SLF001


def _cut_of(rgb: np.ndarray) -> _Cut | None:
    with _cuts_lock:
        held = _cuts.get(id(rgb))
    return None if held is None or held[0]() is None else held[1]


class SimSegmenter:
    """See the module docs. ``world`` gives the things and their parts."""

    name = "simlab"
    knows_words = True

    def __init__(
        self, world: Any, masks: Masks, mistakes: Mistakes | None = None, seed: int = 0
    ) -> None:
        self._masks = masks
        self.mistakes = mistakes or Mistakes()
        self._seed = seed
        self._names = list(world.thing_names)
        self._things = [world.things[n] for n in self._names]
        # By the renderer's number: the shapes, then none, then the flexes from
        # the end (it writes flex i as -2 - i).
        self._geom_thing = np.concatenate(
            [world.geom_thing, [-1], world.flex_thing[::-1], [-1]]
        ).astype(np.int32)
        number = {n: i for i, n in enumerate(self._names)}
        # What each thing is part of, the thing itself first.
        self._whole: list[list[int]] = []
        for thing in self._things:
            chain, at = [], thing
            while at is not None:
                chain.append(number[at.name])
                at = self._things[number[at.within]] if at.within else None
            self._whole.append(chain)
        self._target: int | None = None
        self._last: np.ndarray | None = None

    # -- what a frame shows -------------------------------------------------------------

    def _shapes(self, slot: str, t: float, size: tuple[int, int]) -> np.ndarray | None:
        """Which thing each pixel of a frame shows (-1: none), at ``size``."""
        import cv2  # noqa: PLC0415

        ids = self._masks.get(slot, t)
        if ids is None:
            _logger.info("vision: no shapes kept of the %s frame at %.3f", slot, t)
            return None
        if (ids.shape[1], ids.shape[0]) != size:
            ids = cv2.resize(ids, size, interpolation=cv2.INTER_NEAREST)
        return self._geom_thing[ids]

    def _mask(self, shown: np.ndarray, thing: int) -> np.ndarray:
        """Every pixel of ``thing``, its parts included."""
        parts = [i for i, chain in enumerate(self._whole) if thing in chain]
        return np.isin(shown, parts)

    def _chance(self, kind: str, thing: int, slot: str, t: float) -> float:
        bucket = int(t / self.mistakes.seconds)
        key = [self._seed, hash_of(kind), thing, hash_of(slot), bucket]
        return float(np.random.default_rng(key).random())

    def _seen(
        self, shown: np.ndarray, thing: int, slot: str, t: float
    ) -> tuple[np.ndarray | None, float]:
        """``thing``'s mask as the model gives it, with its mistakes, and how
        sure it is."""
        import cv2  # noqa: PLC0415

        m = self.mistakes
        mask = self._mask(shown, thing)
        area = int(mask.sum())
        name = self._names[thing]
        if area < m.least_px:
            _logger.info("vision: %s shows on %d pixels only (%s)", name, area, slot)
            return None, 0.0
        if self._chance("miss", thing, slot, t) < m.miss:
            _logger.info("vision: missed %s by mistake (%s)", name, slot)
            return None, 0.0
        score = 0.93
        # A hull a good deal larger than the mask: something is in front.
        ys, xs = np.nonzero(mask)
        points = np.column_stack([xs, ys]).astype(np.int32)
        hull = cv2.contourArea(cv2.convexHull(points)) + 1.0
        full = min(1.0, area / hull)
        if full < m.hidden:
            _logger.info("vision: %s is mostly hidden (%s)", name, slot)
            return None, 0.0
        score *= 0.6 + 0.4 * min(1.0, full * 1.4)
        if self._chance("merge", thing, slot, t) < m.merge:
            near = cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            others = [
                int(k) for k in np.unique(shown[near & ~mask])
                if k >= 0 and not self._things[int(k)].fixed
            ]  # fmt: skip
            if others:
                mask = mask | self._mask(shown, others[0])
                score *= 0.8
        if m.ragged_px:
            k = m.ragged_px
            size = np.ones((2 * k + 1, 2 * k + 1), np.uint8)
            grow = self._chance("edge", thing, slot, t) < 0.15
            if grow:
                mask = cv2.dilate(mask.astype(np.uint8), size) > 0
            elif area > 400:
                mask = cv2.erode(mask.astype(np.uint8), size) > 0
        return mask, float(score)

    # -- words ------------------------------------------------------------------------------

    def matches(self, words: str) -> list[int]:
        """The things ``words`` describe."""
        said = [ALIASES.get(w, w) for w in _split(words)]
        colours = {w for w in said if w in COLOURS}
        rest = [w for w in said if w not in COLOURS and w not in PLAIN_WORDS]
        out = []
        for i, thing in enumerate(self._things):
            if colours and thing.colour not in colours:
                continue
            known = {w for phrase in (*thing.words, thing.name) for w in _split(phrase)}
            heads = {_split(p)[-1] for p in thing.words if _split(p)}
            if not rest:
                if colours and thing.solid:
                    out.append(i)
                continue
            if all(w in SMALL_WORDS for w in rest):
                if thing.solid and not thing.fixed:
                    out.append(i)
                continue
            last = rest[-1]
            plain = last[:-1] if last.endswith("s") else last
            if not ({last, plain} & heads or " ".join(rest) in thing.words):
                continue
            # "oven door" isn't the cupboard's: a qualifier this thing hasn't,
            # and another thing has, rules it out.
            off = [w for w in rest[:-1] if w not in known]
            if off and any(
                all(
                    w in {v for p in (*o.words, o.name) for v in _split(p)} for w in off
                )
                for o in self._things
            ):
                continue
            out.append(i)
        return out

    def _answer(self, words: str, slot: str, t: float) -> list[int]:
        """:meth:`matches`, now and then with the wrong thing."""
        found = self.matches(words)
        _logger.info("vision: %r means %s", words, [self._names[k] for k in found])
        out = []
        for k in found:
            if self._chance("wrong", k, slot, t) < self.mistakes.wrong:
                twins = [
                    i for i, o in enumerate(self._things)
                    if o.colour == self._things[k].colour and i != k and o.solid
                ]  # fmt: skip
                if twins:
                    _logger.info("vision: took %s for %s by mistake",
                                 self._names[twins[0]], self._names[k])  # fmt: skip
                    out.append(twins[0])
                    continue
            out.append(k)
        return out

    # -- the segmenter's calls -------------------------------------------------------------------

    def start(self, frame: ServoFrame, prompt: Prompt) -> Segmentation:
        self._target = None
        shown = self._shapes(frame.slot, frame.t, frame.image_size)
        if shown is None:
            return Segmentation(None, 0.0)
        if prompt.text is not None:
            best: tuple[float, int] | None = None
            for k in self._answer(prompt.text, frame.slot, frame.t):
                mask, score = self._seen(shown, k, frame.slot, frame.t)
                if mask is None:
                    continue
                size = score * float(np.sqrt(mask.sum()))
                if best is None or size > best[0]:
                    best = (size, k)
            if best is None:
                return Segmentation(None, 0.0)
            self._target = best[1]
        elif prompt.point is not None:
            x, y = prompt.point
            self._target = self._under(shown, x, y)
        else:
            assert prompt.box is not None
            self._target = self._in_box(shown, prompt.box)
        if self._target is None:
            return Segmentation(None, 0.0)
        return self.track(frame)

    @staticmethod
    def _under(shown: np.ndarray, x: float, y: float) -> int | None:
        """The thing at a pixel, or within a couple of pixels of it."""
        h, w = shown.shape
        xi, yi = min(w - 1, max(0, round(x))), min(h - 1, max(0, round(y)))
        if shown[yi, xi] >= 0:
            return int(shown[yi, xi])
        near = shown[max(0, yi - 2) : yi + 3, max(0, xi - 2) : xi + 3]
        there = near[near >= 0]
        return int(np.bincount(there).argmax()) if there.size else None

    def _in_box(self, shown: np.ndarray, box: Any) -> int | None:
        """The thing that fills a box best."""
        x1, y1, x2, y2 = (int(round(float(v))) for v in box)
        part = shown[max(0, y1) : y2 + 1, max(0, x1) : x2 + 1]
        best, found = 0.15, None
        for k in {i for j in np.unique(part) if j >= 0 for i in self._whole[int(j)]}:
            mask = self._mask(shown, k)
            inside = int(mask[max(0, y1) : y2 + 1, max(0, x1) : x2 + 1].sum())
            fit = inside / max(1.0, part.size + float(mask.sum()) - inside)
            if fit > best:
                best, found = fit, k
        return found

    def track(self, frame: ServoFrame) -> Segmentation:
        if self._target is None:
            return Segmentation(None, 0.0)
        shown = self._shapes(frame.slot, frame.t, frame.image_size)
        if shown is None:
            return Segmentation(None, 0.0)
        return Segmentation(*self._seen(shown, self._target, frame.slot, frame.t))

    def _cut_shapes(
        self, rgb: np.ndarray, size: tuple[int, int]
    ) -> tuple[np.ndarray, _Cut] | None:
        cut = _cut_of(rgb)
        if cut is None:
            return None
        shown = self._shapes(cut.slot, cut.t, cut.image)
        if shown is None:
            return None
        x0, y0, sx, sy = cut.box
        h, w = rgb.shape[:2]
        u = (np.arange(size[0]) + 0.5) * w / size[0] * sx + x0 - 0.5
        v = (np.arange(size[1]) + 0.5) * h / size[1] * sy + y0 - 0.5
        col = np.clip(np.round(u), 0, shown.shape[1] - 1).astype(int)
        row = np.clip(np.round(v), 0, shown.shape[0] - 1).astype(int)
        return shown[np.ix_(row, col)], cut

    def everything(
        self,
        rgb: np.ndarray,
        points: Sequence[tuple[float, float]],
        size: tuple[int, int],
    ) -> list[tuple[int, np.ndarray, float]]:
        got = self._cut_shapes(rgb, size)
        if got is None:
            return []
        shown, cut = got
        h, w = rgb.shape[:2]
        first: dict[int, int] = {}
        for i, (x, y) in enumerate(points):
            xi = min(size[0] - 1, max(0, round((x + 0.5) * size[0] / w - 0.5)))
            yi = min(size[1] - 1, max(0, round((y + 0.5) * size[1] / h - 0.5)))
            k = int(shown[yi, xi])
            if k >= 0:
                first.setdefault(k, i)
        out = []
        for k, i in first.items():
            mask, score = self._seen(shown, k, cut.slot, cut.t)
            if mask is not None:
                out.append((i, mask, score))
        return out

    def concept(
        self, rgb: np.ndarray, words: str, size: tuple[int, int]
    ) -> list[tuple[np.ndarray, float]]:
        got = self._cut_shapes(rgb, size)
        if got is None:
            return []
        shown, cut = got
        out = []
        for k in self._answer(words, cut.slot, cut.t):
            mask, score = self._seen(shown, k, cut.slot, cut.t)
            if mask is not None:
                out.append((mask, score))
        return out

    def close(self) -> None:
        self._target = None


def _split(words: str) -> list[str]:
    return [
        w for w in "".join(c if c.isalnum() else " " for c in words.lower()).split()
    ]


def hash_of(text: str) -> int:
    """A number for ``text`` that is the same in every process."""
    import zlib  # noqa: PLC0415

    return zlib.crc32(text.encode())
