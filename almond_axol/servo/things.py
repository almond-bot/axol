"""Every thing one camera frame shows, with its place, size and look.

:func:`find_things` runs in the tracker process (:mod:`.worker`), in front
of the same segmenter the servo follows objects with. It answers "what is
on this part of the desk?", where the tracker answers "where is this one
thing now?". Nothing is followed from one call to the next.

1. The caller's ``region`` of the image is cut out and enlarged, so a screw
   the head camera sees 8 pixels wide still covers enough of the network's
   input.
2. The segmenter is asked for every instance of some phrases (``concept``),
   when it takes words, and about a grid of pixels (``everything``), dense
   enough for the smallest thing looked for and only where the image isn't
   plain desk, plus the pixels the caller expects something at. A phrase finds every
   instance of what it describes, also of what only looks like it (a
   resistor's mounting hole is no screw), or nothing at all ("resistor"):
   its answers go through the same checks as the grid's.
3. Masks of the wrong size, or at the wrong height, are dropped. Of masks
   that cover each other one stays: the whole thing rather than its parts
   (:func:`_whole`).
4. Each mask is placed with the frame's depth as the servo places its
   target (:func:`~.geometry.place_target`), and its look is measured.

**Look.** :func:`look_of` is four numbers that say how a thing differs from
what is right around it: how bright it is against its surroundings, its
colour's difference from theirs, and how uneven it is. Two cameras under
two lights agree on these far better than on the colours themselves.
:func:`look_distance` compares two.

**Between a gripper's fingers** (``at_depth``). What a gripper holds is cut
out of a wrist camera's depth together with the gripper, and it has dark
fingers round it instead of the desk. It is placed at the fingertips' depth
then, and its look isn't judged. A mask with depth behind that is something
seen past the fingers, and is left out.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, replace
from typing import Any

import numpy as np

from .geometry import mask_box, place_target, unit
from .types import ServoFrame

# Longest side (pixels) the cut-out region's masks are made at.
WORK_SIDE = 640
# Most grid pixels one call asks the segmenter about.
MAX_POINTS = 256
# Grid pixels are this share of the smallest thing apart.
GRID_SHARE = 0.8
# A grid pixel is asked about when the image has an edge this strong (grey
# levels a pixel) within the grid's step of it. Plain desk and the soft
# edges of most shadows have none.
PLAIN_GRADIENT = 8.0
# A mask that has this share of a smaller mask in it covers it.
COVER = 0.7
# Parts that are each about a size looked for (a share of a perfect fit) and
# together make up this share of a mask are things of their own.
PART_FIT = 0.4
MADE_OF = 0.6
# A mask whose look differs from what is round it by less than this is a
# patch of the desk.
PLAIN_LOOK = 0.15
# A mask with parts in it is a thing when it fits a size looked for and
# stands out from the desk at least this much (shares).
WHOLE_FIT = 0.02
WHOLE_CONTRAST = 0.3
# Two masks overlapping by this much (intersection over union) are one.
SAME = 0.85
# A mask's sides are within these shares of the smallest and largest size
# looked for.
SIZE_LOW, SIZE_HIGH = 0.4, 2.0
MIN_MASK_PX = 12
# With ``at_depth``: depth this much further (m), on more than this share of a
# mask, is what lies behind the fingers.
BEHIND_M = 0.03
BEHIND_SHARE = 0.25
# The longest a thing of unknown size is taken to be (m).
UNKNOWN_M = 0.15


@dataclass(frozen=True)
class ThingsRequest:
    """What :func:`find_things` is asked."""

    sizes: tuple[tuple[float, float], ...] = ()
    """The (width, length) of what is looked for (m); a 0 is unknown."""
    points: tuple[tuple[float, float], ...] = ()
    """Pixels of the frame's image where something is expected."""
    region: tuple[float, float, float, float] | None = None
    """The part of the image to look in (``x1, y1, x2, y2``); None: all."""
    words: tuple[str, ...] = ()
    """Also ask for every instance of each of these phrases ("screw", "black
    metal part"), from a segmenter that takes words (``knows_words``). The
    image isn't encoded again for them."""
    grid: bool = True
    """Whether to look everywhere in ``region``, or only at ``points``."""
    heights: tuple[float, float] | None = None
    """The lowest and highest a thing's top may be (m, along ``axis``)."""
    axis: tuple[float, float, float] = (0.0, 0.0, 1.0)
    at_depth: float | None = None
    """What is looked for is this far along the optical axis (m), where the
    frame may have no depth: held between the fingers (module docs)."""


@dataclass
class Thing:
    """One thing a frame shows. Lengths in metres, torso frame."""

    box: list[float]
    """``x1, y1, x2, y2`` in the frame's image."""
    pixel: list[float]
    """The middle of its mask."""
    top: list[float]
    grasp_axis: list[float]
    width_m: float
    length_m: float
    look: list[float]
    score: float
    asked: list[int] = field(default_factory=list)
    """Which of the request's ``points`` are on it."""
    words: dict[str, float] = field(default_factory=dict)
    """Which of the request's phrases found it, and how surely (0..1)."""
    cut: bool = False
    """Whether the edge of the image cuts it off, so its size and middle
    aren't known."""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Thing:
        return cls(**data)


# -- the look -------------------------------------------------------------------------


def look_of(rgb: np.ndarray, mask: np.ndarray) -> list[float] | None:
    """How the thing under ``mask`` differs from what is around it:
    brightness (natural log of the ratio), the two colour differences (CIE
    Lab, over 20, levelling off at 1: red is red) and unevenness (its brightness's deviation over the
    surroundings' brightness). None without surroundings in view."""
    import cv2  # noqa: PLC0415

    m = np.asarray(mask, bool)
    box = mask_box(m)
    if box is None:
        return None
    reach = int(max(4, round(0.35 * math.sqrt(float(m.sum())))))
    h, w = m.shape
    x1, y1 = max(0, int(box[0]) - 2 * reach), max(0, int(box[1]) - 2 * reach)
    x2, y2 = min(w, int(box[2]) + 2 * reach + 1), min(h, int(box[3]) + 2 * reach + 1)
    part = m[y1:y2, x1:x2].astype(np.uint8)
    lab = cv2.cvtColor(
        np.ascontiguousarray(rgb[y1:y2, x1:x2]).astype(np.float32) / 255.0,
        cv2.COLOR_RGB2Lab,
    )
    gap = cv2.dilate(part, np.ones((3, 3), np.uint8))
    ring = cv2.dilate(part, np.ones((2 * reach + 1,) * 2, np.uint8)) > gap
    inside = lab[part > 0]
    around = lab[ring]
    if len(around) < 8 or not len(inside):
        return None
    here, there = np.median(inside, axis=0), np.median(around, axis=0)
    light = float(there[0]) + 5.0
    return [
        math.log((float(here[0]) + 5.0) / light),
        math.tanh(float(here[1] - there[1]) / 20.0),
        math.tanh(float(here[2] - there[2]) / 20.0),
        float(inside[:, 0].std()) / light,
    ]


def spot_contrast(
    rgb: np.ndarray, x: float, y: float, inner: float, outer: float
) -> float | None:
    """How much the image at pixel ``(x, y)``, within ``inner`` pixels, differs
    from what lies ``outer`` to twice that away: as :func:`look_distance` to a
    plain surface, without a mask. None at the image's edge."""
    import cv2  # noqa: PLC0415

    h, w = rgb.shape[:2]
    reach = math.ceil(2.0 * outer)
    if not (reach <= x < w - reach and reach <= y < h - reach):
        return None
    x0, y0 = round(x) - reach, round(y) - reach
    part = rgb[y0 : y0 + 2 * reach + 1, x0 : x0 + 2 * reach + 1]
    lab = cv2.cvtColor(
        np.ascontiguousarray(part).astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab
    )
    v, u = np.mgrid[0 : lab.shape[0], 0 : lab.shape[1]]
    far = np.hypot(u + x0 - x, v + y0 - y)
    here = np.median(lab[far <= max(inner, 1.0)], axis=0)
    there = np.median(lab[far >= outer], axis=0)
    return math.hypot(
        math.log((float(here[0]) + 5.0) / (float(there[0]) + 5.0)),
        math.tanh(float(here[1] - there[1]) / 20.0),
        math.tanh(float(here[2] - there[2]) / 20.0),
    )


def look_distance(a: Any, b: Any) -> float | None:
    """How different two looks are: 0 the same, about 1 clearly another
    thing. None when one isn't known."""
    if not a or not b or len(a) != len(b):
        return None
    d = np.asarray(a, np.float64) - np.asarray(b, np.float64)
    # Unevenness depends on how close the camera is, so it counts least.
    return float(np.linalg.norm(d * np.array([1.0, 1.0, 1.0, 0.5])))


# -- finding ----------------------------------------------------------------------------


def _work(frame: ServoFrame, region: Any) -> tuple[ServoFrame, tuple[float, ...]]:
    """``region`` of ``frame`` as a frame of its own, image and depth on one
    grid of at most :data:`WORK_SIDE`, and what turns its pixels back into
    the frame's image: ``(x0, y0, pixels a pixel)``."""
    import cv2  # noqa: PLC0415

    iw, ih = frame.image_size
    gw, gh = frame.grid_size
    x1, y1, x2, y2 = region or (0, 0, iw, ih)
    x1, y1 = max(0, math.floor(min(x1, x2))), max(0, math.floor(min(y1, y2)))
    x2, y2 = (
        min(iw, math.ceil(max(region[0], region[2]) if region else iw)),
        min(ih, math.ceil(max(region[1], region[3]) if region else ih)),
    )
    cw, ch = max(8, x2 - x1), max(8, y2 - y1)
    x1, y1 = min(x1, iw - cw), min(y1, ih - ch)
    scale = WORK_SIDE / max(cw, ch)
    ww, wh = max(8, round(cw * scale)), max(8, round(ch * scale))
    rgb = cv2.resize(
        np.ascontiguousarray(frame.rgb[y1 : y1 + ch, x1 : x1 + cw]),
        (ww, wh),
        interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC,
    )
    # Each work pixel's depth cell.
    u = x1 + (np.arange(ww) + 0.5) * cw / ww - 0.5
    v = y1 + (np.arange(wh) + 0.5) * ch / wh - 0.5
    col = np.clip(np.round((u + 0.5) * gw / iw - 0.5), 0, gw - 1).astype(int)
    row = np.clip(np.round((v + 0.5) * gh / ih - 0.5), 0, gh - 1).astype(int)
    depth = np.asarray(frame.depth, np.float32)[np.ix_(row, col)]
    fx, fy, cx, cy = (float(k) for k in frame.K)
    K = (
        fx * iw / gw * ww / cw,
        fy * ih / gh * wh / ch,
        ((cx + 0.5) * iw / gw - x1) * ww / cw - 0.5,
        ((cy + 0.5) * ih / gh - y1) * wh / ch - 0.5,
    )
    work = ServoFrame(
        slot=frame.slot, seq=frame.seq, t=frame.t, rgb=rgb, depth=depth, K=K,
        T_torso_cam=frame.T_torso_cam,
    )  # fmt: skip
    return work, (float(x1), float(y1), cw / ww, ch / wh)


def _grid_points(work: ServoFrame, smallest: float) -> list[tuple[float, float]]:
    """The work pixels to ask about: a grid fine enough for something
    ``smallest`` metres wide, without the ones on plain surface."""
    import cv2  # noqa: PLC0415

    h, w = work.rgb.shape[:2]
    seen = work.depth[np.isfinite(work.depth) & (work.depth > 0.05)]
    far = float(np.median(seen)) if len(seen) else 0.5
    step = max(8.0, GRID_SHARE * smallest * float(work.K[0]) / far)
    grey = cv2.cvtColor(np.ascontiguousarray(work.rgb), cv2.COLOR_RGB2GRAY)
    grey = cv2.GaussianBlur(grey.astype(np.float32), (0, 0), 1.2)
    edges = np.hypot(
        cv2.Sobel(grey, cv2.CV_32F, 1, 0, scale=1 / 8),
        cv2.Sobel(grey, cv2.CV_32F, 0, 1, scale=1 / 8),
    )
    # At the densest grid that fits: an image full of edges gets a coarser one.
    while True:
        k = max(3, round(step))
        busy = cv2.dilate(edges, np.ones((k, k), np.uint8))
        xs = np.arange(step / 2, w, step)
        ys = np.arange(step / 2, h, step)
        points = [
            (float(x), float(y))
            for y in ys
            for x in xs
            if busy[min(h - 1, int(y)), min(w - 1, int(x))] > PLAIN_GRADIENT
        ]
        if len(points) <= MAX_POINTS:
            return points
        step *= 1.15


def _placed(
    mask: np.ndarray, work: ServoFrame, axis: np.ndarray
) -> dict[str, Any] | None:
    """:func:`~.geometry.place_target`, and for a thing with too little
    depth on it (a screw from far, bare metal) the rays through its mask to
    the depth right around it."""
    import cv2  # noqa: PLC0415

    placed = place_target(mask, work, axis)
    if placed is not None:
        return placed
    around = cv2.dilate(mask.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    z = work.depth[around]
    z = z[np.isfinite(z) & (z > 0.05)]
    if len(z) < 8:
        return None
    depth = np.where(mask, np.float32(np.median(z)), 0.0)
    flat = ServoFrame(
        slot=work.slot, seq=work.seq, t=work.t, rgb=work.rgb, depth=depth,
        K=work.K, T_torso_cam=work.T_torso_cam,
    )  # fmt: skip
    return place_target(mask, flat, axis)


def _size_fit(width: float, length: float, sizes: Any) -> float:
    """How well a thing's size matches the closest of ``sizes``: 1 the
    same, 0 twice or half of it."""
    best = 0.0
    for w, n in sizes:
        pairs = [(a, b) for a, b in ((width, w), (length, n)) if b > 0]
        if not pairs:
            best = max(best, 0.5)
            continue
        off = max(abs(math.log2(max(a, 1e-4) / b)) for a, b in pairs)
        best = max(best, 1.0 - min(1.0, off))
    return best


_Mask = tuple[np.ndarray, float, dict[str, float]]
"""A mask, its score, and the phrases that found it with theirs."""


def _different(masks: list[_Mask]) -> list[_Mask]:
    """``masks`` without the ones that repeat a surer one: neighbouring
    grid pixels on one thing all give its mask, and so do phrases."""
    if len(masks) < 2:
        return masks
    order = sorted(masks, key=lambda m: -m[1])
    flat = np.stack([m[0][::3, ::3].ravel() for m in order]).astype(np.float32)
    area = flat.sum(1)
    shared = flat @ flat.T
    both = shared / np.maximum(area[:, None] + area[None, :] - shared, 1.0)
    out: list[int] = []
    words = [dict(m[2]) for m in order]
    for i in range(len(order)):
        twin = next((k for k in out if both[i, k] > SAME), None)
        if twin is None:
            out.append(i)
            continue
        for phrase, score in words[i].items():
            words[twin][phrase] = max(score, words[twin].get(phrase, 0.0))
    return [(order[i][0], order[i][1], words[i]) for i in out]


def find_things(
    segmenter: Any, frame: ServoFrame, request: ThingsRequest
) -> list[Thing]:
    """The things ``frame`` shows (see the module docs). Raises
    ``RuntimeError`` with a segmenter that can't list them."""
    if not hasattr(segmenter, "everything"):
        raise RuntimeError("This vision model can't list what an image shows.")
    work, (x0, y0, sx, sy) = _work(frame, request.region)
    h, w = work.rgb.shape[:2]
    axis = unit(np.asarray(request.axis, np.float64))
    assert axis is not None
    known = [(a, b) for a, b in request.sizes if a > 0 or b > 0]
    sides = [v for pair in known for v in pair if v > 0]
    smallest = min(sides) if sides else 0.01
    largest = max(sides) if sides else 0.0
    if any(a <= 0 or b <= 0 for a, b in known) or not known:
        largest = max(largest, UNKNOWN_M)

    asked = [((x - x0 + 0.5) / sx - 0.5, (y - y0 + 0.5) / sy - 0.5)
             for x, y in request.points]  # fmt: skip
    inside = [(i, p) for i, p in enumerate(asked) if 0 <= p[0] < w and 0 <= p[1] < h]
    points = [p for _, p in inside]
    if request.grid:
        points += _grid_points(work, smallest)
    masks: list[_Mask] = []
    if points:
        for _i, mask, score in segmenter.everything(work.rgb, points, (w, h)):
            masks.append((mask, score, {}))
    if getattr(segmenter, "knows_words", False):
        for phrase in request.words:
            for mask, score in segmenter.concept(work.rgb, phrase, (w, h)):
                masks.append((mask, score, {phrase: float(score)}))

    kept: list[_Candidate] = []
    for mask, score, words in _different(masks):
        area = int(np.count_nonzero(mask))
        if area < MIN_MASK_PX:
            continue
        # From here only the part of the image round the mask.
        ys, xs = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
        box = [int(xs[0]), int(ys[0]), int(xs[-1]), int(ys[-1])]
        pad = 12 + int(math.sqrt(area))
        left, upper = max(0, box[0] - pad), max(0, box[1] - pad)
        part = np.s_[upper : box[3] + pad + 1, left : box[2] + pad + 1]
        near = ServoFrame(
            slot=work.slot, seq=work.seq, t=work.t, rgb=work.rgb[part],
            depth=work.depth[part],
            K=(work.K[0], work.K[1], work.K[2] - left, work.K[3] - upper),
            T_torso_cam=work.T_torso_cam,
        )  # fmt: skip
        shape = mask[part]
        if request.at_depth is not None:
            behind = near.depth[shape] > request.at_depth + BEHIND_M
            if float(np.mean(behind)) > BEHIND_SHARE:
                continue
            flat = np.where(shape, np.float32(request.at_depth), np.float32(0.0))
            near = replace(near, depth=flat)
        placed = _placed(shape, near, axis)
        if placed is None:
            continue
        width, length = float(placed["width_m"]), float(placed["length_m"])
        if length < SIZE_LOW * smallest or length > SIZE_HIGH * largest + 0.01:
            continue
        top = np.asarray(placed["top"])
        if request.heights is not None:
            lo, hi = request.heights
            if not lo <= float(top @ axis) <= hi:
                continue
        look = look_of(near.rgb, shape)
        if request.at_depth is not None:
            look, stands_out = look or [0.0] * 4, 1.0
        elif look is None:
            continue
        else:
            stands_out = look_distance(look, [0.0] * 4) or 0.0
        if stands_out < PLAIN_LOOK:
            continue

        def image(x: float, y: float) -> list[float]:
            return [(x + 0.5) * sx - 0.5 + x0, (y + 0.5) * sy - 0.5 + y0]

        rows, cols = np.nonzero(shape)
        thing = Thing(
            box=[*image(box[0], box[1]), *image(box[2], box[3])],
            pixel=image(float(cols.mean()) + left, float(rows.mean()) + upper),
            top=[float(v) for v in top],
            grasp_axis=[float(v) for v in np.asarray(placed["grasp_axis"])],
            width_m=width,
            length_m=length,
            look=look,
            score=float(score),
            asked=[i for i, (x, y) in inside if mask[int(y), int(x)]],
            words=words,
            cut=bool(box[0] <= 1 or box[1] <= 1 or box[2] >= w - 2 or box[3] >= h - 2),
        )
        # A thing stands out from what it lies on: patches of desk don't.
        contrast = min(1.0, stands_out / 0.5)
        fit = _size_fit(width, length, known)
        kept.append(_Candidate(mask, area, score + fit + contrast,
                               fit, contrast, thing))  # fmt: skip
    return [c.thing for c in _whole(kept)]


@dataclass
class _Candidate:
    mask: np.ndarray
    area: int
    rank: float
    fit: float
    contrast: float
    thing: Thing


def _whole(found: list[_Candidate]) -> list[_Candidate]:
    """One candidate for each thing. A mask that covers others is the thing
    and they are its parts (a resistor's tabs), unless they make up most of
    it (two screws that touch) or it is nothing looked for (a patch of desk
    with a screw on it)."""
    found = sorted(found, key=lambda c: -c.area)
    gone: set[int] = set()
    for i, whole in enumerate(found):
        if i in gone:
            continue
        parts = []
        for k in range(i + 1, len(found)):
            if k in gone:
                continue
            shared = np.count_nonzero(whole.mask & found[k].mask)
            if shared > COVER * found[k].area:
                parts.append(k)
        if not parts:
            continue
        apart: list[int] = []
        for k in sorted(parts, key=lambda k: -found[k].rank):
            if found[k].fit >= PART_FIT and not any(
                (found[k].mask & found[j].mask).any() for j in apart
            ):
                apart.append(k)
        made_of = sum(found[k].area for k in apart) / whole.area
        if len(apart) == 1 and made_of > COVER:
            # The same thing twice, one a little larger: the better one.
            alone = apart[0]
            split = found[alone].rank > whole.rank
        else:
            split = len(apart) > 1 and made_of >= MADE_OF
        if split or whole.fit < WHOLE_FIT or whole.contrast < WHOLE_CONTRAST:
            gone.add(i)
        else:
            for k in parts:
                for phrase, score in found[k].thing.words.items():
                    if found[k].area > SAME * whole.area:
                        mine = whole.thing.words
                        mine[phrase] = max(score, mine.get(phrase, 0.0))
            gone.update(parts)
    return [c for i, c in enumerate(found) if i not in gone]
