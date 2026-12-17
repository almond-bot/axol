"""The surface at a place, from one camera's depth: this far along this axis.

Of a desk, a shelf, a tray's floor, the top of another object, a wall come at
from the side. A pick, a place, an insertion or a press all need it, so it is
one function: :func:`surface_at` takes depth frames, the camera's intrinsics
and pose, a point and an axis, and gives the surface's point there, its
normal, how sure that is and what was assumed (:class:`At`), or why there is
none. :func:`measure` is the same for a gripper, told as the distance from its
fingertips: the wrist camera sits on the gripper, so that needs neither the
arm's joints nor the head camera, and their errors drop out.

**Nothing is taken as flat or level.** The normal is the surface's own,
however it leans to the axis. Round the point, the widest of :data:`REACHES`
that is flat gives the plane: the more of it, the surer. When none is, a
curved patch is fitted, and when that doesn't fit either (a cloth, a bag), the
highest of what is right there counts, as surely as it is even. What held is
in ``shape`` (``flat``, ``curved`` or ``uneven``) and ``reach``.

**What is there itself.** With depth on the point, the surface must be where
that is: the top of a block, not the desk it stands on. ``part`` says that
something stands there whose support is asked for: its pixels are left out,
and what is round it is carried on under it.

**The fit.** Random hypotheses (pixels near the point count most) find the
surface, then reweighted least squares fit it, so parts, smeared edges and
holes don't pull it.

**Uncertainty.** ``sigma`` is this measurement's own (one standard
deviation): the fit's, the frames', how far the pixels are from the point, how
much a lean turns a sideways error into height, and :data:`REPEAT_M` for what
the stereo matcher does differently from one place to the next. The bias that
all of one camera's measurements share isn't in it (:mod:`.corrections`).

Coordinates in :func:`measure` are *level* with the axis: from the point
between the fingertips, x along the line the fingers close on, z back along
the axis (up, for a pick from above).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Any

import numpy as np

from .jaws import FINGERS

# Depth nearer than a wrist camera gives, or so far that its error is a
# centimetre, isn't read (m).
NEAR_M = 0.10
FAR_M = 0.60
# How far round the point a flat surface is looked for, the widest first (m).
# At 12 cm a wrist camera over a surface sees little else; the narrowest is
# about a fingertip.
REACHES = (0.12, 0.06, 0.03, 0.015)
# Pixels count less with their distance: a standard deviation of this share of
# the reach.
WEIGHT_SHARE = 0.42
# With a height to expect, the surface is looked for within this of it (m):
# the head camera and an arm's model were up to 4 cm apart.
EXPECT_M = 0.045
HYPOTHESES = 200
SAMPLE = 3000
# The depth's noise at this distance (m): these cameras on a robot, 17 cm
# from a desk. A stereo camera's grows with the square of the distance.
NOISE_M = 0.0005
NOISE_AT_M = 0.17
# Flat: the pixels' robust spread about the plane is within this many times
# that noise, and these bounds (m).
FLAT_TIMES = 4.0
FLAT_M = (0.0012, 0.004)
# Fewest pixels on the surface, over all frames, and fewest frames.
MIN_PIXELS = 300
MIN_FRAMES = 2
# The plane's share of the pixels that aren't well above it.
MIN_SHARE = 0.4
# The furthest a surface may lean from the axis (degrees): past it the camera
# sees it edge on.
LEAN_MAX_DEG = 60.0
# How well the point's place across the axis is known (m): a lean turns that
# into height.
ACROSS_M = 0.002
# The frames' own heights are at most this far apart (m). On a robot: 0.04 mm.
FRAMES_M = 0.002
# Under a part, another surface this much further (m) with this share of the
# support makes it unclear which one the part stands on.
LOWER_M = 0.005
LOWER_SHARE = 0.3
# What is at the point itself: the pixels this near it across (m), at least so
# many, and how far from the surface they may be (times the noise): more, and
# the patch blends two things, such as a washer and what it lies on.
HERE_M = 0.005
HERE_PIXELS = 20
HERE_TIMES = 2.0
# The pixels' middle is at most this share of the reach from the point: more,
# and the height there is a guess.
ASIDE_SHARE = 0.55
# One standard deviation of what a second measurement at another place or time
# adds that the frames of one don't show (m): how the matcher does on another
# texture or light. To be checked on the robot (scripts/wrist_depth_bench.py).
REPEAT_M = 0.0006
# How well the surface's lean is known (rad), for pixels that aren't round the
# point.
LEAN_DOUBT = 0.009
# Pixels of one frame that are fitted, picked at random, the near ones all:
# far more than the fit needs, in a fifth of a second.
FIT_PIXELS = 6000
# Neighbouring pixels share their error: this many make one that counts.
PATCH_PX = 50.0
# An uneven surface is taken as high as this share of the pixels within this
# of the point (m) lie under, and not at all when they spread more than this.
UNEVEN_SHARE = 90.0
UNEVEN_M = 0.012
UNEVEN_MOST_M = 0.010
# The robot itself is cut out of a wrist camera's depth with this band round
# it (scene/posing.py's WRIST_CLOUD_MARGIN_M).
FINGER_BAND_M = 0.015
# How far the middle of what the camera still sees may be from the point (m).
SEES_ASIDE_M = 0.065

# A part's top: this share of its pixels lie below it; fewest pixels; the
# thinnest and tallest it can be told (m). Thinner is within three times the
# noise.
TOP_SHARE = 90.0
PART_PIXELS = 60
PART_MIN_M = 0.003
PART_MAX_M = 0.12
# The part's pixels are read on this share of its width and length.
PART_INNER = 0.7


@dataclass(frozen=True)
class Frame:
    """One depth frame, placed in a gripper's tip frame."""

    depth: np.ndarray
    """``[h, w]`` metres along the camera's axis, 0: none."""
    K: tuple[float, float, float, float]
    T: np.ndarray
    """``T_tip_cam``: the camera's optical frame in the tip frame."""
    seq: int = 0


@dataclass(frozen=True)
class Surface:
    """The surface past a gripper's fingertips (see the module docs). Metres,
    level coordinates."""

    height: float = 0.0
    """How far the fingertips are from it along the axis, as the depth says:
    from the nearest of it under the fingers."""
    sigma: float = math.inf
    normal: tuple[float, float, float] = (0.0, 0.0, 1.0)
    coef: tuple[float, ...] = (0.0, 0.0, 0.0)
    """``z = a x + b y + c``, and for a curved one ``+ d x² + e x y + f y²``,
    about :attr:`about`."""
    about: tuple[float, float] = (0.0, 0.0)
    shape: str = ""
    """``flat``, ``curved`` or ``uneven``: what was assumed, since it held."""
    reach: float = 0.0
    """How far round the point it held."""
    lean_deg: float = 0.0
    """How far its normal is from the axis."""
    spread: float = 0.0
    """The pixels' robust standard deviation about it."""
    frames_apart: float = 0.0
    """The largest difference between two frames' heights."""
    pixels: int = 0
    frames: int = 0
    seen: bool = True
    """Whether there is depth on the point itself; else the surface round it
    was carried on to it."""
    why: str = ""
    """Why it isn't trusted; empty when it is."""

    @property
    def ok(self) -> bool:
        return not self.why

    def at(self, x: Any, y: Any) -> Any:
        """Its height at ``(x, y)``."""
        x, y = np.asarray(x) - self.about[0], np.asarray(y) - self.about[1]
        z = self.coef[0] * x + self.coef[1] * y + self.coef[2]
        if len(self.coef) > 3:
            z = z + self.coef[3] * x * x + self.coef[4] * x * y + self.coef[5] * y * y
        return z

    def summary(self) -> dict[str, Any]:
        """For a result and the log."""
        out: dict[str, Any] = {"pixels": self.pixels, "frames": self.frames}
        if self.pixels:
            out.update(
                from_fingertips_mm=round(self.height * 1000.0, 1),
                shape=self.shape,
                within_cm=round(self.reach * 100.0, 1),
                lean_deg=round(self.lean_deg, 1),
                spread_mm=round(self.spread * 1000.0, 2),
                frames_apart_mm=round(self.frames_apart * 1000.0, 2),
            )
        if self.why:
            out["why_not"] = self.why
        return out


@dataclass(frozen=True)
class Part:
    """How thick the part between the fingers is (m), along the axis."""

    height: float
    spread: float
    pixels: int


def level_axes(up: np.ndarray) -> np.ndarray:
    """The level axes (rows: x, y, z) in the tip frame, where ``up`` is the
    axis back from the surface."""
    z = np.asarray(up, np.float64)
    z = z / np.linalg.norm(z)
    x = np.array([1.0, 0.0, 0.0]) - z * z[0]
    if float(np.linalg.norm(x)) < 1e-3:
        x = np.array([0.0, 1.0, 0.0]) - z * z[1]
    x = x / np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z])


def points(
    frame: Frame, axes: np.ndarray, past: float, far: float = FAR_M, every: int = 1
) -> Any:
    """``frame``'s depth as level points. ``past``: how far the fingertips
    are past the tip frame (m). ``every``: read only every n-th row and column."""
    d = np.asarray(frame.depth, np.float32)[::every, ::every]
    v, u = np.nonzero((d >= NEAR_M) & (d <= far))
    z = d[v, u].astype(np.float64)
    v, u = v * every, u * every
    fx, fy, cx, cy = (float(k) for k in frame.K)
    cam = np.stack([(u - cx) / fx * z, (v - cy) / fy * z, z], axis=1)
    T = np.asarray(frame.T, np.float64)
    R = axes @ T[:3, :3]
    t = axes @ (T[:3, 3] - np.array([0.0, 0.0, -float(past)]))
    return np.einsum("kj,ij->ki", cam, R) + t


def _times(X: np.ndarray, c: np.ndarray) -> np.ndarray:
    """``X @ c`` for few columns, on this thread alone: a matrix library
    spreads it over every core, and waits for them on a busy computer."""
    return np.einsum("ij,j->i", X, np.asarray(c, np.float64))


def _normal(X: np.ndarray, w: np.ndarray) -> np.ndarray:
    """``Xᵀ diag(w) X``, the same way."""
    return np.einsum("ki,k,kj->ij", X, w, X, optimize=False)


def _hypotheses(
    pts: np.ndarray, w: np.ndarray, rng: np.random.Generator, band: float
) -> tuple[np.ndarray, float] | None:
    """The plane ``(a, b, c)`` most of ``pts``' weight lies on, and that
    weight."""
    if len(pts) < 50 or not float(w.sum()) > 0.0:
        return None
    p = pts[rng.choice(len(pts), size=(HYPOTHESES, 3), p=w / w.sum())]
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    size = np.linalg.norm(n, axis=1)
    good = size > 1e-9
    n, p = n[good] / size[good, None], p[good]
    level = np.abs(n[:, 2]) > math.cos(math.radians(LEAN_MAX_DEG))
    n, p = n[level], p[level]
    if not len(n):
        return None
    planes = np.stack(
        [
            -n[:, 0] / n[:, 2],
            -n[:, 1] / n[:, 2],
            np.einsum("ij,ij->i", n, p[:, 0]) / n[:, 2],
        ],
        axis=1,
    )
    x, y, z = (pts[:, i].astype(np.float32) for i in range(3))
    a, b, c = (planes[:, i : i + 1].astype(np.float32) for i in range(3))
    off = np.abs(z - (a * x + b * y + c)) * np.abs(n[:, 2:3]).astype(np.float32)
    score = np.einsum("ij,j->i", off < band, w)
    best = int(np.argmax(score))
    return planes[best], float(score[best])


def _basis(x: np.ndarray, y: np.ndarray, curved: bool) -> np.ndarray:
    flat = [x, y, np.ones_like(x)]
    return np.column_stack([*flat, x * x, x * y, y * y] if curved else flat)


class _Fit:
    """The pixels of all frames round the point, and the fits to them."""

    def __init__(
        self,
        kept: list[np.ndarray],
        target: tuple[float, float],
        half: float,
        part: tuple[float, float] | None,
        far: float,
        frames: int,
        share: float,
    ) -> None:
        self.share = share
        self.target, self.half, self.part = target, half, part
        self.frames = frames
        counts = [len(p) for p in kept]
        self.pts = np.concatenate(kept) if kept else np.zeros((0, 3))
        self.which = np.repeat(np.arange(len(kept)), counts)
        self.x = self.pts[:, 0] - target[0]
        self.y = self.pts[:, 1] - target[1]
        self.away = np.hypot(self.x, self.y)
        self.out = np.ones(len(self.pts), bool)
        if part is not None:
            self.out = (np.abs(self.x) > part[0] / 2.0 + 0.008) | (
                np.abs(self.y) > part[1] / 2.0 + 0.008
            )
        noise = NOISE_M * (far / NOISE_AT_M) ** 2
        self.noise = noise
        self.flat = min(FLAT_M[1], max(FLAT_M[0], FLAT_TIMES * noise))
        here = self.away < HERE_M
        self.here: float | None = None
        if part is None and int(here.sum()) >= HERE_PIXELS:
            self.here = float(np.median(self.pts[here, 2]))

    def _no(self, why: str, **kw: Any) -> Surface:
        return Surface(why=why, frames=self.frames, **kw)

    def fit(self, reach: float, curved: bool) -> Surface:
        """The plane or curved patch within ``reach``."""
        use = self.out & (self.away < reach)
        each = np.bincount(self.which[use], minlength=self.frames)
        if int(use.sum()) < MIN_PIXELS or int((each > MIN_PIXELS // 8).sum()) < 2:
            return self._no(
                "the camera shows too little of it there", pixels=int(use.sum())
            )
        x, y, z = self.x[use], self.y[use], self.pts[use, 2]
        which = self.which[use]
        w = np.exp(-(self.away[use] ** 2) / (2.0 * (WEIGHT_SHARE * reach) ** 2))
        rng = np.random.default_rng(0)
        some = rng.choice(len(x), min(SAMPLE, len(x)), replace=False)
        ps = np.column_stack([x, y, z])[some]
        band = max(0.0015, min(0.003, 4.0 * self.noise))
        if curved:
            band *= 3.0
        found = _hypotheses(ps, w[some], rng, band)
        if found is None:
            return self._no("the depth shows no surface there", pixels=len(x))
        plane, support = found
        if self.part is not None:
            # What else lies under it: the part may be wide and stand on that.
            under = ps[:, 2] - (ps[:, :2] @ plane[:2] + plane[2]) < -LOWER_M
            if int(under.sum()) > 50:
                lower = _hypotheses(ps[under], w[some][under], rng, band)
                if lower is not None and lower[1] > LOWER_SHARE * support:
                    return self._no("the depth shows two surfaces there", pixels=len(x))
        X = _basis(x, y, curved)
        coef = np.zeros(X.shape[1])
        coef[:3] = plane
        slope = 1.0 / math.sqrt(plane[0] ** 2 + plane[1] ** 2 + 1.0)
        spread = band
        on, tukey = np.ones(len(x), bool), np.ones(len(x))
        for _ in range(12):
            r = (z - _times(X, coef)) * slope
            near = np.abs(r) < max(2.5 * band, 4.0 * spread)
            if int(near.sum()) < 50:
                return self._no("the depth shows no surface there", pixels=len(x))
            spread = max(1.4826 * float(np.median(np.abs(r[near]))), 2e-4)
            s = r / (4.0 * spread)
            on = np.abs(s) < 1.0
            tukey = np.where(on, (1.0 - np.minimum(s * s, 1.0)) ** 2, 0.0)
            ww = w * tukey
            A = _normal(X, ww) + 1e-12 * np.eye(X.shape[1])
            new = np.linalg.solve(A, np.einsum("ki,k->i", X, ww * z))
            done = float(np.abs(X[:200] @ (new - coef)).max()) < 1e-6
            coef = new
            slope = 1.0 / math.sqrt(coef[0] ** 2 + coef[1] ** 2 + 1.0)
            if done:
                break
        r = (z - _times(X, coef)) * slope
        # Things on it stand well above it: not its fault.
        fair = float(w[r < 2.0 * LOWER_M].sum())
        normal = np.array([-coef[0], -coef[1], 1.0]) * slope
        lean = math.degrees(math.acos(min(1.0, float(normal[2]))))
        own = [
            float(np.average(r[mine], weights=w[mine]))
            for mine in (on & (which == i) for i in range(self.frames))
            if int(mine.sum()) > MIN_PIXELS // 8
        ]
        apart = max(own) - min(own) if own else 0.0
        ww = w * tukey
        total = max(float(ww.sum()), 1e-9)
        aside = math.hypot(float(ww @ x) / total, float(ww @ y) / total)
        A = _normal(X, ww) + 1e-12 * np.eye(X.shape[1])
        x0 = np.zeros(X.shape[1])
        x0[2] = 1.0
        stat = spread / slope * math.sqrt(
            max(0.0, float(x0 @ np.linalg.solve(A, x0))) * max(1.0, PATCH_PX * self.share)
        )  # fmt: skip
        sigma = math.sqrt(
            stat**2
            + (float(np.std(own)) if own else 0.0) ** 2
            + (LEAN_DOUBT * aside) ** 2
            + (ACROSS_M * math.tan(math.radians(lean))) ** 2
            + REPEAT_M**2
        )
        out = Surface(
            sigma=sigma, normal=tuple(float(v) for v in normal),  # type: ignore[arg-type]
            coef=tuple(float(v) for v in coef), about=self.target,
            shape="curved" if curved else "flat", reach=reach, lean_deg=lean,
            spread=spread, frames_apart=apart, pixels=round(int(on.sum()) / self.share),
            frames=self.frames, seen=self.here is not None,
        )  # fmt: skip
        # Under the fingers, as far as this patch reaches: the nearest of it
        # is touched first.
        fingers = self.half if self.half <= reach else 0.0
        tops = [
            float(out.at(self.target[0] + dx, self.target[1]))
            for dx in (-fingers, 0.0, fingers)
        ]
        out = replace(out, height=-max(tops))
        if int(on.sum()) < MIN_PIXELS or len(own) < MIN_FRAMES:
            return replace(out, why="the camera shows too little of it there")
        # A curved patch follows more, so it has to fit better.
        even = self.flat / 2.0 if curved else self.flat
        if spread > even or float(w[on].sum()) < MIN_SHARE * fair:
            return replace(out, why="the depth there isn't even")
        if apart > FRAMES_M:
            return replace(out, why="the depth changes from frame to frame")
        if aside > max(ASIDE_SHARE * reach, HERE_M):
            return replace(out, why="it shows only beside the place")
        if self.here is not None:
            off = abs(self.here - float(out.at(*self.target))) * slope
            if off > HERE_TIMES * self.noise:
                return replace(out, why="something else is at the place itself")
            out = replace(out, sigma=math.hypot(out.sigma, off))
        return out

    def uneven(self) -> Surface:
        """The highest of what is right at the place, or right round the
        part."""
        ring = UNEVEN_M
        if self.part is not None:
            ring += math.hypot(*self.part) / 2.0 + 0.008
        use = self.out & (self.away < ring)
        z = self.pts[use, 2]
        which = self.which[use]
        own = [
            float(np.percentile(z[which == i], UNEVEN_SHARE))
            for i in range(self.frames)
            if int((which == i).sum()) > HERE_PIXELS
        ]
        if len(own) < MIN_FRAMES:
            return self._no("the camera shows too little of it there",
                            pixels=len(z))  # fmt: skip
        spread = 1.4826 * float(np.median(np.abs(z - np.median(z))))
        out = Surface(
            height=-float(np.mean(own)), coef=(0.0, 0.0, float(np.mean(own))),
            sigma=math.sqrt(spread**2 + float(np.var(own)) + REPEAT_M**2),
            about=self.target, shape="uneven", reach=ring, spread=spread,
            frames_apart=max(own) - min(own), pixels=len(z), frames=self.frames,
            seen=self.here is not None,
        )  # fmt: skip
        if out.frames_apart > FRAMES_M:
            return replace(out, why="the depth changes from frame to frame")
        if spread > UNEVEN_MOST_M:
            return replace(out, why="what is there is too uneven to tell its height")
        return out


def measure(
    frames: Sequence[Frame],
    *,
    up: np.ndarray,
    past: float,
    gap: float = 0.0,
    target: tuple[float, float] = (0.0, 0.0),
    part: tuple[float, float] | None = None,
    expected: float | None = None,
    within: float = EXPECT_M,
    reach: float = REACHES[0],
    far: float = FAR_M,
) -> Surface:
    """The surface past a gripper's fingertips (see the module docs).

    ``up`` is the axis back from the surface, in the tip frame, ``past`` how
    far the fingertips are past it, ``gap`` how far apart the jaws are (0: the
    point alone counts). ``target`` is the point, level coordinates. ``part``:
    the width (along x) and length of what stands there, left out.
    ``expected``: how far from the fingertips the surface should be, when
    something else says so (``within`` m)."""
    if len(frames) < MIN_FRAMES:
        return Surface(why="the camera gave no depth", frames=len(frames))
    axes = level_axes(up)
    kept: list[np.ndarray] = []
    far_off: list[float] = []
    shown = 0
    rng = np.random.default_rng(0)
    for frame in frames:
        # A wrist camera's whole image is a quarter of a million pixels.
        every = 2 if np.size(frame.depth) > 16 * FIT_PIXELS else 1
        p = points(frame, axes, past, far, every)
        x, y = p[:, 0] - target[0], p[:, 1] - target[1]
        keep = (np.hypot(x, y) < reach) & (p[:, 2] < -0.004)
        if expected is not None:
            keep &= np.abs(p[:, 2] + expected) < within
        kept.append(p[keep])
        shown += int(keep.sum()) * every**2
        if len(kept[-1]) > FIT_PIXELS:
            near = np.hypot(x[keep], y[keep]) < REACHES[-1]
            some = rng.random(len(near)) < FIT_PIXELS / len(near)
            kept[-1] = kept[-1][near | some]
        eye = axes @ (np.asarray(frame.T)[:3, 3] + [0.0, 0.0, past])
        if keep.any():
            far_off.append(float(np.median(np.linalg.norm(p[keep] - eye, axis=1))))
    half = gap / 2.0 + FINGERS[0][2] / 2.0 if gap > 0 else 0.0
    distance = float(np.median(far_off)) if far_off else NOISE_AT_M
    share = sum(map(len, kept)) / max(1, shown)
    fit = _Fit(kept, target, half, part, distance, len(frames), max(share, 1e-3))
    first: Surface | None = None
    least = 0.0 if part is None else math.hypot(*part) / 2.0 + 0.015
    reaches = [r for r in REACHES if r <= reach and r >= least]
    if not reaches:
        reaches = [reach]
    for curved, sizes in ((False, reaches), (True, reaches[-2:])):
        for r in sizes:
            found = fit.fit(r, curved)
            if found.ok:
                return found
            if first is None or not first.pixels:
                first = found
    found = fit.uneven()
    if found.ok:
        return found
    assert first is not None
    # The widest look's reason says most; its numbers go with it.
    return first if first.why else found


def measure_part(
    frames: Sequence[Frame],
    under: Surface,
    *,
    up: np.ndarray,
    past: float,
    width: float,
    length: float,
    target: tuple[float, float] = (0.0, 0.0),
) -> Part | None:
    """How thick the part at ``target`` is, above the surface ``under`` it:
    its highest pixels within its ``width`` (along x) and ``length``. None
    when too few pixels are on it, or it is too thin for the depth to tell."""
    axes = level_axes(up)
    tall: list[np.ndarray] = []
    half_x = max(0.002, width * PART_INNER / 2.0)
    half_y = max(0.002, max(width, length) * PART_INNER / 2.0)
    for frame in frames:
        p = points(frame, axes, past)
        on = (np.abs(p[:, 0] - target[0]) < half_x) & (
            np.abs(p[:, 1] - target[1]) < half_y
        )
        p = p[on]
        tall.append(p[:, 2] - under.at(p[:, 0], p[:, 1]))
    h = np.concatenate(tall) if tall else np.zeros(0)
    h = h[(h > -0.01) & (h < PART_MAX_M)]
    if len(h) < PART_PIXELS:
        return None
    top = float(np.percentile(h, TOP_SHARE))
    if top < PART_MIN_M:
        return None
    upper = h[h > top - 0.006]
    spread = 1.4826 * float(np.median(np.abs(upper - np.median(upper))))
    return Part(height=top, spread=spread, pixels=len(h))


# -- from any camera ------------------------------------------------------------------------


@dataclass(frozen=True)
class At:
    """The surface at a place (:func:`surface_at`), in the caller's frame."""

    point: np.ndarray
    """On the surface, straight along the axis from the place asked about."""
    normal: np.ndarray
    """Its own, unit, on the axis's side."""
    sigma: float
    """One standard deviation of where it is along the axis (m)."""
    shape: str
    """What was assumed, since it held: ``flat``, ``curved`` or ``uneven``."""
    reach: float
    """How far round the place it held (m)."""
    lean_deg: float
    """How far the normal is from the axis."""
    seen: bool
    """Whether there is depth on the place itself."""
    spread: float
    pixels: int
    why: str = ""
    """Why it isn't to be trusted; empty when it is."""


def surface_at(
    depths: Sequence[np.ndarray],
    K: tuple[float, float, float, float],
    T: np.ndarray,
    point: np.ndarray,
    axis: Any,
    *,
    part: float = 0.0,
    within: float = EXPECT_M,
    reach: float = REACHES[0],
    far: float = FAR_M,
) -> At:
    """The surface at ``point`` along ``axis``, from depth frames of one still
    camera (at least :data:`MIN_FRAMES`).

    ``T`` puts the camera's optical frame in the frame of ``point``, ``axis``
    and the answer, any frame. ``axis`` is the way back from the surface, the
    way something comes to it. The surface is looked for within ``within`` (m)
    of ``point`` along it, and ``reach`` (m) round it. ``part``: something
    this far across stands there, and the surface it stands on is asked for.
    ``far``: the deepest depth used (m)."""
    z = np.asarray(axis, np.float64)
    z = z / np.linalg.norm(z)
    at = np.asarray(point, np.float64)
    # measure's origin is off the surface: 30 cm off it here.
    over = 0.3
    moved = np.array(T, np.float64)
    moved[:3, 3] -= at + z * over
    found = measure(
        [Frame(np.asarray(d), K, moved, i) for i, d in enumerate(depths)],
        up=z, past=0.0, part=(part, part) if part > 0 else None, expected=over,
        within=within, reach=reach, far=far,
    )  # fmt: skip
    axes = level_axes(z)
    return At(
        point=at + z * (over + float(found.at(0.0, 0.0))),
        normal=axes.T @ np.asarray(found.normal),
        sigma=found.sigma,
        shape=found.shape,
        reach=found.reach,
        lean_deg=found.lean_deg,
        seen=found.seen,
        spread=found.spread,
        pixels=found.pixels,
        why=found.why,
    )


# -- what the camera can see from where --------------------------------------------------


def _behind_fingers(
    eye: np.ndarray, at: np.ndarray, gap: float, band: float
) -> np.ndarray:
    """Which of ``at`` (tip frame) the fingers hide from ``eye``, each grown
    by ``band``."""
    hidden = np.zeros(len(at), bool)
    way = at - eye
    way = np.where(np.abs(way) < 1e-9, 1e-9, way)
    for side in (-1.0, 1.0):
        for z0, z1, back, half in FINGERS:
            inner, outer = gap / 2.0, gap / 2.0 + back
            low = np.array([min(side * inner, side * outer), -half, z0]) - band
            high = np.array([max(side * inner, side * outer), half, z1]) + band
            t0, t1 = (low - eye) / way, (high - eye) / way
            enter = np.minimum(t0, t1).max(1)
            leave = np.maximum(t0, t1).min(1)
            hidden |= (enter < leave) & (leave > 0.0) & (enter < 1.0)
    return hidden


def sees_from(
    T_tip_cam: np.ndarray,
    K: tuple[float, float, float, float],
    grid: tuple[int, int],
    gap: float,
    past: float,
    *,
    band: float = FINGER_BAND_M,
) -> float:
    """The lowest the fingertips can be over a surface (m) with the camera
    still seeing enough of it near the point: a quarter of the ring 2 to 8
    cm round it, in view, no nearer than :data:`NEAR_M`, not behind a finger,
    and its middle within half its reach. Coming at it squarely."""
    key = (
        tuple(np.asarray(T_tip_cam, np.float64)[:3].round(5).ravel().tolist()),
        tuple(round(float(k), 1) for k in K), tuple(grid),
        round(float(gap), 3), round(float(past), 4), round(float(band), 4),
    )  # fmt: skip
    return _sees_from(*key)


@lru_cache(maxsize=64)
def _sees_from(
    flat: tuple[float, ...],
    K: tuple[float, ...],
    grid: tuple[int, int],
    gap: float,
    past: float,
    band: float,
) -> float:
    T = np.eye(4)
    T[:3] = np.asarray(flat).reshape(3, 4)
    inv = np.linalg.inv(T)
    r, t = np.meshgrid(np.linspace(0.02, 0.08, 13), np.linspace(0, 2 * np.pi, 48))
    ring = np.stack([r * np.cos(t), r * np.sin(t), np.zeros_like(r)], -1).reshape(-1, 3)
    area = r.ravel()
    fx, fy, cx, cy = K
    lowest = math.inf
    for mm in range(120, -1, -2):
        at = ring + [0.0, 0.0, -past - mm / 1000.0]
        cam = at @ inv[:3, :3].T + inv[:3, 3]
        z = np.maximum(cam[:, 2], 1e-6)
        u, v = cam[:, 0] / z * fx + cx, cam[:, 1] / z * fy + cy
        ok = (cam[:, 2] >= NEAR_M) & (u >= 0) & (v >= 0)
        ok &= (u <= grid[0] - 1) & (v <= grid[1] - 1)
        ok &= ~_behind_fingers(T[:3, 3], at, gap, band)
        # The band cut out round the fingertips takes the surface under them.
        for side in (-1.0, 1.0):
            x = np.abs(at[:, 0] - side * (gap / 2.0 + FINGERS[0][2] / 2.0))
            over = np.hypot(
                np.maximum(x - FINGERS[0][2] / 2.0, 0.0),
                np.maximum(np.abs(at[:, 1]) - FINGERS[0][3], 0.0),
            )
            ok &= np.hypot(over, mm / 1000.0) > band
        share = float(area[ok].sum() / area.sum())
        if share < 0.25:
            break
        aside = float(np.linalg.norm((area[ok] @ ring[ok, :2]) / area[ok].sum()))
        if aside > SEES_ASIDE_M:
            break
        lowest = mm / 1000.0
    return lowest
