"""The fused scene: a sparse voxel grid in chunks, updated by projective carving.

Cells are ``VOXEL`` (2 cm) cubes grouped into ``CHUNK``^3 (32^3, 0.64 m)
chunks keyed by integer chunk coordinates, the same keys the SCN1 protocol
uses at both LODs (:mod:`almond_axol.scene.protocol`). Each chunk keeps only
its occupied cells, as parallel arrays sorted by cell index:

``idx``  u16  cell index ``x + 32y + 1024z``
``rgb``  u8x3 running-average color (weight capped at ``RGB_WEIGHT_CAP``)
``hits`` u8   confidence: ``HIT_STEP`` per observation, capped at
             ``HITS_MAX`` (low 6 bits); the top bit (``SHOWN``) marks a
             confirmed cell, and ``PROVEN`` one seen with the robot away
             from it
``seen`` u16  whole seconds since the session started, last observed

:meth:`ChunkedScene.integrate` fuses one depth frame:

1. **Carve.** Occupied cells inside the camera's view that lie more than a
   margin in front of the measured surface lose ``CARVE_STEP`` hits, and
   ``CARVE_STRONG`` past twice the margin; a cell at 0 is removed. The margin
   is the larger of ``CARVE_MARGIN_M``, ``CARVE_MARGIN_FRAC * depth`` and
   ``CARVE_NOISE * depth**2``: stereo depth error grows with the square of
   the distance, and a narrower margin lets far surfaces carve themselves.
   The comparison uses the nearest depth in each block of a ~160 x 100 grid,
   so only space the camera saw through is cleared. Pixels without depth
   clear nothing. Neither does a block with a pixel on the robot itself
   (``blocked``): the camera can't see what the arm covers. A proven cell
   in the band around the robot (``keep``) is never carved: the depth there
   is cut out, so no camera can tell whether the cell is still full. A
   camera that may not carve at all (``carve=False``) only adds cells.
   This is how new data replaces old: a moved object's old cells fade within
   a few frames of looking at where it was, while a cell needs many frames of
   marginal misses (noise) to go.
2. **Insert.** Depth pixels in ``[min_range, max_range]`` add a hit and their
   color to their cell. Where pixels are much finer than the cells (near the
   camera), only every 2nd, 4th or 8th pixel each way is used, still
   ``INSERT_PER_CELL`` samples along each side of a cell; farther away every
   pixel is (:func:`insert_thresholds`). That bounds the cost of a large map
   without losing a cell the full map would fill.

**Shown cells.** A cell is created by a single depth sample, and depth noise
near a surface creates and carves such cells every frame. Only confirmed
cells are sent to viewers: a cell is shown once it reaches ``SHOW_HITS`` hits
and stays shown until carving removes it, so noise never flickers in and out
of the view. A cell not yet shown that no sample hits for ``UNCONFIRMED_S``
is dropped: carving can't reach behind a surface, where stray samples would
otherwise pile up hits until they show.

**Proven cells.** A cell hit by a sample taken with the robot well away from
it (``away``) is marked ``PROVEN`` for as long as it lives: it is a thing in
the room, not the smear neural depth leaves around the arm's outline.
:meth:`ChunkedScene.unproven` lists the shown cells without the mark, so arm
planning can tell the two apart near the arm (``SceneHub.obstacles``).

Each changed chunk takes a new version (a scene-wide counter) and goes into
the dirty set that :meth:`ChunkedScene.take_dirty` drains.
:meth:`ChunkedScene.encode_update` turns a dirty chunk into a message only
when what viewers see of it changed: shown cells added or removed, colors
moved past ``RESEND_RGB``, or ``RESEND_SEEN_S`` since it was last sent (so its
age stays fresh). A parked camera otherwise touches every chunk in view each
frame. Past ``max_voxels``, the least recently changed chunks are evicted (reported as
deleted). Picking (:meth:`ChunkedScene.pick`) marches a ray through the
occupied cells and fits a normal to the cells around the hit.

The class works at any cell size: the fine level near the grippers
(:mod:`almond_axol.scene.fine`) is a second ``ChunkedScene`` with 1 cm cells
(32^3 chunks of 0.32 m, one octant of a 2 cm chunk each), a smaller carve
margin, and an ``insert_filter`` that keeps it to its zone.

Everything is vectorized NumPy; Python loops run over touched chunks only.
Large arrays are worked on per axis in float32, with no matrix products, so
nothing wakes the BLAS thread pool.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .protocol import (
    CHUNK,
    FLAG_REPLACE_ALL,
    SEEN_MAX,
    VOXEL,
    encode_chunk,
    encode_clear,
    encode_delete,
)
from .types import PickHit

HITS_MAX = 16
HIT_STEP = 2
SHOW_HITS = 6
SHOWN = 0x80
# The cell was seen with the robot away from it (see the module docstring).
PROVEN = 0x40
_FLAGS = SHOWN | PROVEN
_LOW = 0x3F
UNCONFIRMED_S = 2
# A chunk is sent again when a shown cell's color moved this much (mean, max,
# 0-255) or this long after it was last sent (s): the panel's "Live" scene age
# hides cells not seen for 5 s.
RESEND_RGB = (2.0, 16)
RESEND_SEEN_S = 3
RGB_WEIGHT_CAP = 8
# Hits a cell loses when the camera sees past it: a little when just past
# the noise margin (noise does that now and then), a lot when well past it
# (an object moved away).
CARVE_STEP = 1
CARVE_STRONG = 4
CARVE_MARGIN_M = 0.03
CARVE_MARGIN_FRAC = 0.02
# Stereo depth error grows with the square of the distance: on the head
# camera's neural depth, 99 % of samples fall within this times depth^2 (m).
CARVE_NOISE = 0.025
MAX_VOXELS = 2_000_000
CARVE_RAYS = (160, 100)
# Samples kept along each side of a cell where the pixels are finer than that.
INSERT_PER_CELL = 1.5
# The widest pixel stride used near the camera (a power of 2).
MAX_INSERT_STRIDE = 8

_S = CHUNK
_S3 = CHUNK**3
_BYTES_PER_CELL = 8  # idx 2 + rgb 3 + hits 1 + seen 2
_CHUNK_OVERHEAD = 400  # dict entry, object, array headers


class _Chunk:
    __slots__ = ("hits", "idx", "rgb", "seen", "touched", "version")

    def __init__(self) -> None:
        self.idx = np.zeros(0, np.uint16)
        self.rgb = np.zeros((0, 3), np.uint8)
        self.hits = np.zeros(0, np.uint8)
        self.seen = np.zeros(0, np.uint16)
        self.version = 0
        self.touched = 0.0

    @property
    def n(self) -> int:
        return int(self.idx.shape[0])


@dataclass(frozen=True, slots=True)
class IntegrateStats:
    inserted: int
    """Depth samples that landed in a cell."""
    carved: int
    """Cells that lost hits."""
    removed: int
    """Cells removed (hits reached 0)."""
    chunks: int
    """Chunks changed."""


_CBITS = 16
_COFF = 1 << (_CBITS - 1)
_CMASK = (1 << _CBITS) - 1


def _cell_key(v: np.ndarray) -> np.ndarray:
    """``(n, 3)`` int64 cell coordinates to ``chunk << 15 | cell index`` keys.

    Sorting these groups cells by chunk, cell indices ascending within each.
    Chunk coordinates take 16 bits each (+-21 km of 0.64 m chunks).
    """
    c = (v >> 5) + _COFF
    loc = v & (_S - 1)
    lidx = loc[:, 0] + _S * loc[:, 1] + _S * _S * loc[:, 2]
    return (((c[:, 0] << (2 * _CBITS)) | (c[:, 1] << _CBITS) | c[:, 2]) << 15) | lidx


def _chunk_unkey(cp: np.ndarray) -> np.ndarray:
    """Chunk parts of :func:`_cell_key` (``key >> 15``) back to ``(n, 3)``."""
    return np.stack(
        [
            ((cp >> (2 * _CBITS)) & _CMASK) - _COFF,
            ((cp >> _CBITS) & _CMASK) - _COFF,
            (cp & _CMASK) - _COFF,
        ],
        axis=1,
    )


def _cell_key3(vx: np.ndarray, vy: np.ndarray, vz: np.ndarray) -> np.ndarray:
    """:func:`_cell_key` of three int64 coordinate arrays."""
    key = ((vx >> 5) + _COFF) << (2 * _CBITS)
    key |= ((vy >> 5) + _COFF) << _CBITS
    key |= (vz >> 5) + _COFF
    key <<= 15
    key |= (vx & (_S - 1)) + _S * (vy & (_S - 1)) + (_S * _S) * (vz & (_S - 1))
    return key


def _to_cam(p: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """World points ``(n, 3)`` into a camera at ``(R, t)``: ``R^T (p - t)``."""
    q = p - t
    out = np.empty_like(q)
    for i in range(3):
        out[:, i] = q[:, 0] * R[0, i] + q[:, 1] * R[1, i] + q[:, 2] * R[2, i]
    return out


@lru_cache(maxsize=8)
def _pixel_rays(
    K: tuple[float, float, float, float], w: int, h: int
) -> tuple[np.ndarray, np.ndarray]:
    """``((u - cx) / fx for each column, (v - cy) / fy for each row)``, float32."""
    fx, fy, cx, cy = K
    rx = ((np.arange(w) - cx) / fx).astype(np.float32)
    ry = ((np.arange(h) - cy) / fy).astype(np.float32)
    rx.flags.writeable = False
    ry.flags.writeable = False
    return rx, ry


@lru_cache(maxsize=8)
def insert_thresholds(
    w: int, h: int, f: float, voxel: float, per_cell: float
) -> np.ndarray:
    """``f32[h, w]``: the depth past which each pixel is inserted.

    A pixel on the stride-``s`` grid (both coordinates multiples of ``s``) is
    needed once ``s`` pixels span more than ``voxel / per_cell`` at its depth,
    i.e. past ``voxel * f / (per_cell * 2 s)``, where ``s`` is the widest
    power-of-2 grid it is on (up to :data:`MAX_INSERT_STRIDE`, whose pixels
    are always inserted). ``f`` is the focal length in pixels.
    """
    levels = int(math.log2(MAX_INSERT_STRIDE))
    u = np.arange(w)
    v = np.arange(h)
    g = np.full((h, w), levels, np.int64)
    for k in range(levels):
        on = ((u % (2 << k)) == 0)[None, :] & ((v % (2 << k)) == 0)[:, None]
        g = np.where(on, g, np.minimum(g, k))
    base = voxel * f / per_cell
    zmin = np.where(g >= levels, 0.0, base / (2.0 ** (g + 1))).astype(np.float32)
    zmin.flags.writeable = False
    return zmin


def _local_xyz(idx: np.ndarray) -> np.ndarray:
    i = idx.astype(np.int64)
    return np.stack([i % _S, (i // _S) % _S, i // (_S * _S)], axis=1)


class ChunkedScene:
    """A session's fused voxel scene (see the module docstring)."""

    def __init__(
        self,
        *,
        voxel: float = VOXEL,
        max_voxels: int = MAX_VOXELS,
        hits_max: int = HITS_MAX,
        carve_step: int = CARVE_STEP,
        carve_strong: int = CARVE_STRONG,
        carve_rays: tuple[int, int] = CARVE_RAYS,
        insert_per_cell: float | None = INSERT_PER_CELL,
        carve_margin: float = CARVE_MARGIN_M,
        epoch: int = 1,
        show_hits: int = SHOW_HITS,
        hit_step: int = HIT_STEP,
        carve_noise: float = CARVE_NOISE,
    ) -> None:
        self.voxel = float(voxel)
        self.show_hits = int(show_hits)
        self.hit_step = int(hit_step)
        self.carve_noise = float(carve_noise)
        self.max_voxels = int(max_voxels)
        self.hits_max = int(hits_max)
        self.carve_step = int(carve_step)
        self.carve_strong = max(int(carve_strong), self.carve_step)
        self.carve_margin = float(carve_margin)
        self.carve_rays = carve_rays
        self.insert_per_cell = insert_per_cell
        """Samples kept along each side of a cell (None: every pixel)."""
        self.epoch = int(epoch)
        self._chunks: dict[tuple[int, int, int], _Chunk] = {}
        self._version = 0
        self._dirty: set[tuple[int, int, int]] = set()
        self._deleted: set[tuple[int, int, int]] = set()
        self._voxels = 0
        self._cache: dict[tuple[tuple[int, int, int], int], tuple[int, bytes]] = {}
        # What viewers were last sent per (chunk, lod): (idx, rgb, newest seen).
        self._sent: dict[
            tuple[tuple[int, int, int], int], tuple[np.ndarray, np.ndarray, int]
        ] = {}
        self._expired_at = -1

    # -- bookkeeping -----------------------------------------------------------

    @property
    def voxel_count(self) -> int:
        return self._voxels

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    @property
    def memory_bytes(self) -> int:
        return self._voxels * _BYTES_PER_CELL + len(self._chunks) * _CHUNK_OVERHEAD

    def keys(self) -> list[tuple[int, int, int]]:
        return list(self._chunks)

    def version_of(self, key: tuple[int, int, int]) -> int:
        c = self._chunks.get(key)
        return c.version if c is not None else 0

    def clear(self, *, new_epoch: bool = True) -> None:
        """Drop every cell. A new epoch tells clients to drop theirs too."""
        self._chunks.clear()
        self._dirty.clear()
        self._deleted.clear()
        self._cache.clear()
        self._sent.clear()
        self._voxels = 0
        if new_epoch:
            self.epoch += 1

    def _bump(self, key: tuple[int, int, int], chunk: _Chunk, now_s: float) -> None:
        self._version += 1
        chunk.version = self._version
        chunk.touched = now_s
        self._dirty.add(key)
        self._deleted.discard(key)

    def _drop(self, key: tuple[int, int, int]) -> None:
        chunk = self._chunks.pop(key, None)
        if chunk is None:
            return
        self._voxels -= chunk.n
        self._version += 1
        self._dirty.discard(key)
        self._deleted.add(key)

    def _expire_unconfirmed(self, seen: int) -> int:
        """Drop cells not yet shown that nothing hit for ``UNCONFIRMED_S``."""
        cutoff = seen - UNCONFIRMED_S
        if cutoff < 0:
            return 0
        dropped = 0
        for key, chunk in list(self._chunks.items()):
            if chunk.touched < cutoff - 1:
                continue  # checked when it was last changed
            drop = ((chunk.hits & SHOWN) == 0) & (chunk.seen.astype(np.int32) <= cutoff)
            n = int(drop.sum())
            if not n:
                continue
            keep = ~drop
            chunk.idx, chunk.rgb = chunk.idx[keep], chunk.rgb[keep]
            chunk.hits, chunk.seen = chunk.hits[keep], chunk.seen[keep]
            self._voxels -= n
            dropped += n
            if chunk.n == 0:
                self._drop_empty(key)
            else:
                self._bump(key, chunk, chunk.touched)
        return dropped

    def _drop_empty(self, key: tuple[int, int, int]) -> None:
        """Drop a chunk whose cells were already taken off the count."""
        if self._chunks.pop(key, None) is not None:
            self._version += 1
            self._dirty.discard(key)
            self._deleted.add(key)

    def drop_chunks(self, keys: list[tuple[int, int, int]]) -> None:
        """Remove these chunks (reported as deleted by :meth:`take_dirty`)."""
        for key in keys:
            self._drop(key)

    def take_dirty(
        self,
    ) -> tuple[list[tuple[int, int, int]], list[tuple[int, int, int]]]:
        """``(changed, deleted)`` chunk keys since the last call."""
        changed = [k for k in self._dirty if k in self._chunks]
        deleted = list(self._deleted)
        self._dirty.clear()
        self._deleted.clear()
        return changed, deleted

    # -- fusion ------------------------------------------------------------------

    def integrate(
        self,
        depth: np.ndarray,
        rgb: np.ndarray,
        K: tuple[float, float, float, float],
        T_world_cam: np.ndarray,
        seen_s: float,
        *,
        min_range: float = 0.3,
        max_range: float = 4.0,
        insert_filter: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]
        | None = None,
        carve: bool = True,
        blocked: np.ndarray | None = None,
        keep: Callable[[np.ndarray], np.ndarray] | None = None,
        away: np.ndarray | bool = False,
    ) -> IntegrateStats:
        """Fuse one depth frame (metres, optical frame) taken at ``T_world_cam``.

        ``seen_s`` is the frame's time in seconds since the session started.
        ``insert_filter(vx, vy, vz)`` (int64 cell coordinates) returns which
        samples to insert; carving still uses the whole frame.

        ``carve`` False: the frame only adds cells. ``blocked`` (bool, shaped
        like ``depth``): pixels the robot itself covers, which nothing is
        carved through. ``keep(points)`` (scene-frame cell centres ``(n, 3)``)
        returns the cells that must not be carved when proven (those in the
        band around the robot). ``away`` (bool, shaped like ``depth``, or one bool for
        every pixel): the pixels taken with the robot well away from what
        they show, whose cells become ``PROVEN``.
        """
        h, w = depth.shape
        fx, fy, cx, cy = (float(v) for v in K)
        R = np.asarray(T_world_cam[:3, :3], np.float64)
        t = np.asarray(T_world_cam[:3, 3], np.float64)
        d = np.ascontiguousarray(depth, np.float32)
        seen = int(min(max(seen_s, 0.0), SEEN_MAX))

        carved, removed, touched = 0, 0, set()
        if carve:
            carved, removed, touched = self._carve(
                d, (fx, fy, cx, cy), R, t, seen_s, min_range, max_range, blocked, keep
            )
        if seen != self._expired_at:
            self._expired_at = seen
            removed += self._expire_unconfirmed(seen)

        def done(inserted: int) -> IntegrateStats:
            if self._voxels > self.max_voxels:
                self._evict()
            return IntegrateStats(inserted, carved, removed, len(touched))

        # NaN fails both tests.
        keep = (d >= np.float32(min_range)) & (d <= np.float32(max_range))
        if self.insert_per_cell:
            keep &= d > insert_thresholds(
                w, h, round(min(fx, fy), 3), self.voxel, float(self.insert_per_cell)
            )
        idx = np.flatnonzero(keep)
        if idx.size == 0:
            return done(0)
        z = d.ravel()[idx]
        vv, uu = np.divmod(idx, w)
        rx, ry = _pixel_rays((fx, fy, cx, cy), w, h)
        x = rx[uu] * z
        y = ry[vv] * z
        inv = 1.0 / self.voxel
        cells = []
        for i in range(3):
            c = (
                np.float32(R[i, 0] * inv) * x
                + np.float32(R[i, 1] * inv) * y
                + np.float32(R[i, 2] * inv) * z
            )
            c += np.float32(t[i] * inv)
            cells.append(np.floor(c, out=c).astype(np.int64))
        colors = np.asarray(rgb).reshape(h * w, -1)[idx, :3]
        # Per sample, whether it proves its cell (None: none, True: all).
        proof: np.ndarray | bool | None = None
        if isinstance(away, np.ndarray):
            proof = np.asarray(away, bool).ravel()[idx]
        elif away:
            proof = True
        if insert_filter is not None:
            ok = np.asarray(insert_filter(*cells), bool)
            if not ok.any():
                return done(0)
            cells = [c[ok] for c in cells]
            colors = colors[ok]
            if isinstance(proof, np.ndarray):
                proof = proof[ok]
        raw = _cell_key3(*cells)
        n = len(raw)
        # Neighbouring pixels of a row often share a cell: sum those runs
        # first, so the sort below has fewer keys. Same means either way.
        run = np.flatnonzero(raw[1:] != raw[:-1]) + 1
        if len(run) < 0.75 * n:
            starts = np.r_[0, run]
            weight = np.diff(np.r_[starts, n]).astype(np.float64)
            colsum = np.add.reduceat(colors, starts, axis=0, dtype=np.float64)
            raw = raw[starts]
            if isinstance(proof, np.ndarray):
                proof = np.logical_or.reduceat(proof, starts)
        else:
            weight = None
            colsum = colors.astype(np.float64)
        # One sort groups cells by chunk with cell indices ascending inside.
        order = np.argsort(raw)  # introsort: much faster than unique()'s stable sort
        raw = raw[order]
        starts = np.flatnonzero(np.r_[True, raw[1:] != raw[:-1]])
        keys = raw[starts]
        sums = np.add.reduceat(colsum[order], starts, axis=0)
        if weight is None:
            counts = np.diff(np.r_[starts, len(raw)]).astype(np.float64)
        else:
            counts = np.add.reduceat(weight[order], starts)
        mean = sums / counts[:, None]
        if isinstance(proof, np.ndarray):
            proven = np.logical_or.reduceat(proof[order], starts)
        else:
            proven = np.full(len(keys), bool(proof))
        cpack = keys >> 15
        lidx = (keys & (_S3 - 1)).astype(np.uint16)
        first = np.r_[True, cpack[1:] != cpack[:-1]]
        rank = np.cumsum(first) - 1
        ckeys = [tuple(int(v) for v in k) for k in _chunk_unkey(cpack[first])]
        self._merge(ckeys, rank, lidx, mean, seen, seen_s, proven)
        touched.update(ckeys)
        return done(n)

    def _merge(
        self,
        keys: list[tuple[int, int, int]],
        rank: np.ndarray,
        lidx: np.ndarray,
        color: np.ndarray,
        seen: int,
        now_s: float,
        proven: np.ndarray | None = None,
    ) -> None:
        """Add one frame's cells to their chunks, all chunks at once.

        ``rank[i]`` is the position in ``keys`` of cell ``i``'s chunk; cells
        are sorted by ``(rank, lidx)`` and unique. The touched chunks' arrays
        are concatenated, merged with one ``searchsorted``, and split back.
        ``proven[i]``: cell ``i`` was seen with the robot away from it.
        """
        mark = (
            np.zeros(len(lidx), np.uint8)
            if proven is None
            else np.where(proven, np.uint8(PROVEN), np.uint8(0))
        )
        chunks = []
        for key in keys:
            chunk = self._chunks.get(key)
            if chunk is None:
                chunk = self._chunks[key] = _Chunk()
            chunks.append(chunk)
        old_n = np.array([c.n for c in chunks], np.int64)
        e_idx = np.concatenate([c.idx for c in chunks])
        e_rgb = np.concatenate([c.rgb for c in chunks])
        e_hits = np.concatenate([c.hits for c in chunks])
        e_seen = np.concatenate([c.seen for c in chunks])
        e_comp = (
            np.repeat(np.arange(len(chunks), dtype=np.int64), old_n) << 15
        ) | e_idx
        n_comp = (rank.astype(np.int64) << 15) | lidx
        pos = np.searchsorted(e_comp, n_comp)
        found = np.zeros(len(n_comp), bool)
        if len(e_comp):
            inside = pos < len(e_comp)
            found[inside] = e_comp[pos[inside]] == n_comp[inside]
        if found.any():
            p = pos[found]
            low = (e_hits[p] & _LOW).astype(np.int16)
            wgt = np.minimum(low // self.hit_step, RGB_WEIGHT_CAP)
            wgt = wgt.astype(np.float64)[:, None]
            e_rgb[p] = np.clip(
                np.rint((e_rgb[p] * wgt + color[found]) / (wgt + 1.0)), 0, 255
            ).astype(np.uint8)
            low = np.minimum(low + self.hit_step, self.hits_max)
            shown = (e_hits[p] & _FLAGS) | np.where(low >= self.show_hits, SHOWN, 0)
            e_hits[p] = (low | shown | mark[found]).astype(np.uint8)
            e_seen[p] = seen
        new = ~found
        added = np.bincount(rank[new], minlength=len(chunks))
        if new.any():
            p = pos[new]
            e_idx = np.insert(e_idx, p, lidx[new])
            e_rgb = np.insert(
                e_rgb, p, np.clip(np.rint(color[new]), 0, 255).astype(np.uint8), axis=0
            )
            first = self.hit_step | (SHOWN if self.show_hits <= self.hit_step else 0)
            e_hits = np.insert(e_hits, p, np.uint8(first) | mark[new])
            e_seen = np.insert(e_seen, p, np.uint16(seen))
            self._voxels += int(new.sum())
        offs = np.r_[0, np.cumsum(old_n + added)]
        for j, (key, chunk) in enumerate(zip(keys, chunks, strict=True)):
            a, b = offs[j], offs[j + 1]
            # Copies, so no chunk keeps the whole frame's buffer alive.
            chunk.idx = e_idx[a:b].copy()
            chunk.rgb = e_rgb[a:b].copy()
            chunk.hits = e_hits[a:b].copy()
            chunk.seen = e_seen[a:b].copy()
            self._bump(key, chunk, now_s)

    def _carve(
        self,
        d: np.ndarray,
        K: tuple[float, float, float, float],
        R: np.ndarray,
        t: np.ndarray,
        now_s: float,
        min_range: float,
        max_range: float,
        blocked: np.ndarray | None = None,
        keep: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> tuple[int, int, set[tuple[int, int, int]]]:
        touched: set[tuple[int, int, int]] = set()
        if not self._chunks:
            return 0, 0, touched
        h, w = d.shape
        fx, fy, cx, cy = K
        # Nearest valid depth per block of a ~carve_rays grid.
        bw = max(1, w // self.carve_rays[0])
        bh = max(1, h // self.carve_rays[1])
        gw, gh = w // bw, h // bh
        blk = d[: gh * bh, : gw * bw].reshape(gh, bh, gw, bw)
        blk = np.where(blk > 0, np.minimum(blk, max_range), np.inf)
        near = blk.min(axis=(1, 3))
        if blocked is not None:
            # A block with a pixel on the robot, and the blocks around it
            # (the mask's edge), see nothing behind: depth 0 carves nothing.
            cut = np.asarray(blocked, bool)[: gh * bh, : gw * bw]
            cut = cut.reshape(gh, bh, gw, bw).any(axis=(1, 3))
            if cut.any():
                grown = cut.copy()
                grown[1:] |= cut[:-1]
                grown[:-1] |= cut[1:]
                rows = grown.copy()
                grown[:, 1:] |= rows[:, :-1]
                grown[:, :-1] |= rows[:, 1:]
                near = np.where(grown, 0.0, near)
        if not np.isfinite(near).any():
            return 0, 0, touched
        # Candidate chunks: centre inside the view cone, padded by the chunk's
        # half-diagonal.
        keys = np.array(list(self._chunks), dtype=np.int64)
        size = _S * self.voxel
        centres = (keys + 0.5) * size
        pc = _to_cam(centres, R, t)
        rad = size * math.sqrt(3) / 2
        zc = pc[:, 2]
        cand = (zc > -rad) & (zc < max_range + rad)
        zs = np.maximum(zc, 1e-3)
        half_u = max(cx + 0.5, w - cx - 0.5) / fx
        half_v = max(cy + 0.5, h - cy - 0.5) / fy
        cand &= np.abs(pc[:, 0]) <= half_u * zs + rad * math.sqrt(1 + half_u**2)
        cand &= np.abs(pc[:, 1]) <= half_v * zs + rad * math.sqrt(1 + half_v**2)
        sel = np.flatnonzero(cand)
        if sel.size == 0:
            return 0, 0, touched
        cks = [tuple(int(v) for v in keys[i]) for i in sel]
        chunks = [self._chunks[k] for k in cks]
        counts = np.array([c.n for c in chunks])
        total = int(counts.sum())
        if total == 0:
            return 0, 0, touched
        local = _local_xyz(np.concatenate([c.idx for c in chunks]))
        base = np.repeat(keys[sel] * _S, counts, axis=0)
        world = (base + local + 0.5) * self.voxel
        p = _to_cam(world, R, t)
        z = p[:, 2]
        front = z > 0.05
        zf = np.where(front, z, 1.0)
        u = fx * p[:, 0] / zf + cx
        v = fy * p[:, 1] / zf + cy
        bu = np.floor((u + 0.5) / bw).astype(np.int64)
        bv = np.floor((v + 0.5) / bh).astype(np.int64)
        inside = front & (bu >= 0) & (bu < gw) & (bv >= 0) & (bv < gh)
        meas = np.full(total, np.inf)
        meas[inside] = near[bv[inside], bu[inside]]
        finite = np.isfinite(meas)
        meas = np.where(finite, meas, 0.0)
        margin = np.maximum(
            np.maximum(self.carve_margin, CARVE_MARGIN_FRAC * meas),
            self.carve_noise * meas * meas,
        )
        carve = inside & finite & (z < meas - margin)
        if keep is not None and carve.any():
            # A proven cell in the robot's band keeps its state. One never
            # proven there is the arm's own smear, and may go.
            at = np.flatnonzero(carve)
            flags = np.concatenate([c.hits for c in chunks])[at]
            at = at[(flags & PROVEN) != 0]
            if at.size:
                carve[at[np.asarray(keep(world[at]), bool)]] = False
        strong = carve & (z < meas - 2.0 * margin)
        n_carved = int(carve.sum())
        if not n_carved:
            return 0, 0, touched
        # Write back only the chunks that lost hits, all at once: concatenate
        # them, decrement, drop the dead cells, split the survivors back.
        cid = np.repeat(np.arange(len(chunks)), counts)
        hit_chunks = np.flatnonzero(np.bincount(cid[carve], minlength=len(chunks)))
        sub = [chunks[j] for j in hit_chunks]
        offs = np.r_[0, np.cumsum(counts)]
        mask = np.concatenate([carve[offs[j] : offs[j + 1]] for j in hit_chunks])
        hits = np.concatenate([c.hits for c in sub]).astype(np.int16)
        shown = hits & _FLAGS
        hits &= _LOW
        hits[mask] -= self.carve_step
        smask = np.concatenate([strong[offs[j] : offs[j + 1]] for j in hit_chunks])
        hits[smask] -= self.carve_strong - self.carve_step
        alive = hits > 0
        hits |= shown
        sub_n = counts[hit_chunks]
        kept_n = np.add.reduceat(
            alive.astype(np.int64), np.r_[0, np.cumsum(sub_n)[:-1]]
        )
        removed = int(len(alive) - alive.sum())
        idx = np.concatenate([c.idx for c in sub])
        rgb = np.concatenate([c.rgb for c in sub])
        seen = np.concatenate([c.seen for c in sub])
        if removed:
            idx, rgb, seen, hits = idx[alive], rgb[alive], seen[alive], hits[alive]
        hits = hits.astype(np.uint8)
        self._voxels -= removed
        out = np.r_[0, np.cumsum(kept_n)]
        for k, j in enumerate(hit_chunks):
            key, chunk = cks[j], chunks[j]
            lo, hi = out[k], out[k + 1]
            if hi == lo:
                self._drop_empty(key)
                continue
            # Copies, so no chunk keeps the whole frame's buffer alive.
            chunk.idx = idx[lo:hi].copy()
            chunk.rgb = rgb[lo:hi].copy()
            chunk.hits = hits[lo:hi].copy()
            chunk.seen = seen[lo:hi].copy()
            self._bump(key, chunk, now_s)
            touched.add(key)
        return n_carved, removed, touched

    def _evict(self) -> None:
        target = int(self.max_voxels * 0.9)
        by_age = sorted(self._chunks.items(), key=lambda kv: kv[1].touched)
        for key, _chunk in by_age:
            if self._voxels <= target:
                break
            self._drop(key)

    # -- output ------------------------------------------------------------------

    def chunk_arrays(
        self, key: tuple[int, int, int], lod: int = 0
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """``(idx, rgb, seen)`` of a chunk's shown cells at ``lod``, or None
        if it shows none."""
        chunk = self._chunks.get(key)
        if chunk is None or chunk.n == 0:
            return None
        keep = (chunk.hits & SHOWN) != 0
        if not keep.any():
            return None
        if keep.all():
            idx, rgb, seen = chunk.idx, chunk.rgb, chunk.seen
        else:
            idx, rgb, seen = chunk.idx[keep], chunk.rgb[keep], chunk.seen[keep]
        if lod == 0:
            return idx, rgb, seen
        return downsample(idx, rgb, seen)

    def encode_update(self, key: tuple[int, int, int], lod: int = 0) -> bytes | None:
        """The SCN1 message for a dirty chunk, or None when viewers see no
        change (see the module docstring)."""
        arrays = self.chunk_arrays(key, lod)
        sent = self._sent.get((key, lod))
        if arrays is None:
            if sent is None:
                return None
            del self._sent[(key, lod)]
            return encode_delete(self.epoch, key, lod, self._version)
        idx, rgb, seen = arrays
        newest = int(seen.max())
        if sent is not None and np.array_equal(sent[0], idx):
            moved = np.abs(rgb.astype(np.int16) - sent[1])
            if (
                float(moved.mean()) <= RESEND_RGB[0]
                and int(moved.max()) <= RESEND_RGB[1]
                and newest - sent[2] < RESEND_SEEN_S
            ):
                return None
        self._sent[(key, lod)] = (idx.copy(), rgb.astype(np.int16), newest)
        return self.encode(key, lod)

    def forget_sent(self) -> None:
        """Viewers start over (a clear or a snapshot): send every chunk again."""
        self._sent.clear()

    def encode(self, key: tuple[int, int, int], lod: int = 0, flags: int = 0) -> bytes:
        """The SCN1 message for one chunk (a delete if it shows nothing)."""
        chunk = self._chunks.get(key)
        if chunk is None or chunk.n == 0 or not np.any(chunk.hits & SHOWN):
            return encode_delete(self.epoch, key, lod, self._version)
        if not flags:
            hit = self._cache.get((key, lod))
            if hit is not None and hit[0] == chunk.version:
                return hit[1]
        arrays = self.chunk_arrays(key, lod)
        assert arrays is not None
        idx, rgb, seen = arrays
        msg = encode_chunk(
            self.epoch, key, lod, chunk.version, idx, rgb, seen, flags=flags
        )
        if not flags:
            self._cache[(key, lod)] = (chunk.version, msg)
        return msg

    def snapshot(self, lod: int = 0) -> list[bytes]:
        """Every chunk that shows cells, the first flagged replace-all (a clear
        when none does)."""
        keys = [k for k, c in self._chunks.items() if np.any(c.hits & SHOWN)]
        if not keys:
            return [encode_clear(self.epoch, lod)]
        out = [self.encode(keys[0], lod, FLAG_REPLACE_ALL)]
        out.extend(self.encode(k, lod) for k in keys[1:])
        return out

    # -- what the robot may have left ---------------------------------------------

    def unproven(self, centre: np.ndarray, radius: float) -> np.ndarray:
        """The shown cells within ``radius`` of ``centre`` (scene frame, m)
        that were never seen with the robot away from them, as ``(n, 3)``
        integer cell coordinates: the cells that may be the robot's own
        outline rather than a thing in the room."""
        c = np.asarray(centre, np.float64).reshape(3)
        size = _S * self.voxel
        reach = float(radius) + size * math.sqrt(3.0) / 2.0
        out = []
        for key, chunk in self._chunks.items():
            origin = np.asarray(key, np.float64) * size
            if float(np.linalg.norm(origin + size / 2.0 - c)) > reach:
                continue
            maybe = (chunk.hits & _FLAGS) == SHOWN
            if not maybe.any():
                continue
            cells = _local_xyz(chunk.idx[maybe]) + np.asarray(key, np.int64) * _S
            near = (((cells + 0.5) * self.voxel - c) ** 2).sum(1) <= radius * radius
            if near.any():
                out.append(cells[near])
        return np.concatenate(out) if out else np.zeros((0, 3), np.int64)

    def gap_filter(
        self, reach: int = 3
    ) -> Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]:
        """An ``insert_filter`` for a camera that may only fill gaps: a
        sample goes in where its cell already exists, or where no shown cell
        lies within ``reach`` cells of it along any axis. A surface the scene
        already holds is not given a second copy a few centimetres off."""
        steps = [
            np.array(o, np.int64) * k
            for k in range(1, int(reach) + 1)
            for o in (
                (1, 0, 0),
                (-1, 0, 0),
                (0, 1, 0),
                (0, -1, 0),
                (0, 0, 1),
                (0, 0, -1),
            )
        ]

        def allow(vx: np.ndarray, vy: np.ndarray, vz: np.ndarray) -> np.ndarray:
            cells = np.stack([vx, vy, vz], axis=1)
            keys = _cell_key(cells)
            uniq, first, inverse = np.unique(
                keys, return_index=True, return_inverse=True
            )
            cells = cells[first]
            state, _seen = self.lookup(cells)
            ok = state >= 0
            free = np.flatnonzero(~ok)
            if free.size:
                crowded = np.zeros(free.size, bool)
                for step in steps:
                    todo = np.flatnonzero(~crowded)
                    if not todo.size:
                        break
                    near, _s = self.lookup(cells[free[todo]] + step)
                    crowded[todo[near == 1]] = True
                ok[free[~crowded]] = True
            return ok[inverse]

        return allow

    # -- picking -----------------------------------------------------------------

    def occupied(self, cells: np.ndarray) -> np.ndarray:
        """Which ``(n, 3)`` integer cell coordinates hold a cell."""
        cells = np.asarray(cells, np.int64).reshape(-1, 3)
        out = np.zeros(len(cells), bool)
        if not len(cells) or not self._chunks:
            return out
        keys = _cell_key(cells)
        cp = keys >> 15
        lidx = keys & (_S3 - 1)
        for c in np.unique(cp):
            k = _chunk_unkey(np.array([c]))[0]
            chunk = self._chunks.get((int(k[0]), int(k[1]), int(k[2])))
            if chunk is None or chunk.n == 0:
                continue
            m = cp == c
            pos = np.minimum(np.searchsorted(chunk.idx, lidx[m]), chunk.n - 1)
            out[m] = chunk.idx[pos] == lidx[m]
        return out

    def lookup(self, cells: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(state, seen)`` of ``(n, 3)`` integer cell coordinates.

        ``state`` is int8: -1 for no cell, 0 for a cell not yet shown, 1 for
        a shown cell. ``seen`` is int32: the cell's ``seen`` (whole seconds
        since the session started), -1 for no cell.
        """
        cells = np.asarray(cells, np.int64).reshape(-1, 3)
        state = np.full(len(cells), -1, np.int8)
        seen = np.full(len(cells), -1, np.int32)
        if not len(cells) or not self._chunks:
            return state, seen
        keys = _cell_key(cells)
        cp = keys >> 15
        lidx = keys & (_S3 - 1)
        uniq, inverse = np.unique(cp, return_inverse=True)
        order = np.argsort(inverse, kind="stable")
        bounds = np.r_[0, np.cumsum(np.bincount(inverse, minlength=len(uniq)))]
        for j, k in enumerate(_chunk_unkey(uniq)):
            chunk = self._chunks.get((int(k[0]), int(k[1]), int(k[2])))
            if chunk is None or chunk.n == 0:
                continue
            m = order[bounds[j] : bounds[j + 1]]
            pos = np.minimum(np.searchsorted(chunk.idx, lidx[m]), chunk.n - 1)
            found = chunk.idx[pos] == lidx[m]
            at = m[found]
            p = pos[found]
            state[at] = np.where((chunk.hits[p] & SHOWN) != 0, 1, 0)
            seen[at] = chunk.seen[p]
        return state, seen

    def pick(
        self, origin: np.ndarray, direction: np.ndarray, max_range: float = 10.0
    ) -> PickHit | None:
        """Where a ray first meets an occupied cell, with a fitted normal."""
        o = np.asarray(origin, np.float64).reshape(3)
        d = np.asarray(direction, np.float64).reshape(3)
        norm = np.linalg.norm(d)
        if norm < 1e-9 or not self._chunks:
            return None
        d = d / norm
        step = self.voxel * 0.25
        n = int(max_range / step)
        batch = 1024
        for start in range(0, n, batch):
            s = (np.arange(start, min(n, start + batch)) + 0.5) * step
            cells = np.floor((o + s[:, None] * d) / self.voxel).astype(np.int64)
            keep = np.r_[True, np.any(cells[1:] != cells[:-1], axis=1)]
            cells, s = cells[keep], s[keep]
            occ = self.occupied(cells)
            if occ.any():
                cell = cells[int(np.argmax(occ))]
                point, face = self._entry(o, d, cell)
                return PickHit(point=point, normal=self._normal(cell, d, face))
        return None

    def _entry(
        self, o: np.ndarray, d: np.ndarray, cell: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        lo = cell * self.voxel
        hi = lo + self.voxel
        with np.errstate(divide="ignore", invalid="ignore"):
            t0 = (lo - o) / d
            t1 = (hi - o) / d
        tn = np.where(np.isfinite(t0), np.minimum(t0, t1), -np.inf)
        axis = int(np.argmax(tn))
        tnear = max(float(tn[axis]), 0.0)
        face = np.zeros(3)
        face[axis] = -np.sign(d[axis]) or 1.0
        return o + d * tnear, face

    def _normal(self, cell: np.ndarray, d: np.ndarray, face: np.ndarray) -> np.ndarray:
        r = 2
        g = np.arange(-r, r + 1)
        offs = np.stack(np.meshgrid(g, g, g, indexing="ij"), axis=-1).reshape(-1, 3)
        nb = cell + offs
        pts = nb[self.occupied(nb)].astype(np.float64)
        normal = face
        if len(pts) >= 6:
            c = pts - pts.mean(axis=0)
            _w, vecs = np.linalg.eigh(c.T @ c)
            cand = vecs[:, 0]
            if np.linalg.norm(cand) > 0.5:
                normal = cand
        if float(np.dot(normal, d)) > 0:
            normal = -normal
        return normal / (np.linalg.norm(normal) or 1.0)

    # -- persistence ---------------------------------------------------------------

    def to_arrays(self) -> dict[str, np.ndarray]:
        """The scene's shown cells as flat arrays (for :func:`numpy.savez`)."""
        keys, chunks = [], []
        for k, c in self._chunks.items():
            keep = (c.hits & SHOWN) != 0
            if not keep.any():
                continue
            if not keep.all():
                shown = _Chunk()
                shown.idx, shown.rgb, shown.hits = (
                    c.idx[keep],
                    c.rgb[keep],
                    c.hits[keep],
                )
                c = shown
            keys.append(k)
            chunks.append(c)
        return {
            "voxel": np.array([self.voxel]),
            "keys": np.array(keys, np.int32).reshape(-1, 3),
            "counts": np.array([c.n for c in chunks], np.int64),
            "idx": np.concatenate([c.idx for c in chunks])
            if chunks
            else np.zeros(0, np.uint16),
            "rgb": np.concatenate([c.rgb for c in chunks])
            if chunks
            else np.zeros((0, 3), np.uint8),
            "hits": np.concatenate([c.hits for c in chunks])
            if chunks
            else np.zeros(0, np.uint8),
        }

    def from_arrays(self, data: dict[str, np.ndarray]) -> None:
        """Replace the scene with saved arrays. Loaded cells count as seen at
        the session's start (``seen`` 0) and as shown, and every chunk is
        dirty."""
        if abs(float(data["voxel"][0]) - self.voxel) > 1e-9:
            raise ValueError("saved scene uses a different voxel size")
        self.clear(new_epoch=True)
        offs = np.r_[0, np.cumsum(data["counts"])]
        for j, key in enumerate(data["keys"]):
            s, e = offs[j], offs[j + 1]
            if e <= s:
                continue
            chunk = _Chunk()
            chunk.idx = data["idx"][s:e].astype(np.uint16)
            chunk.rgb = data["rgb"][s:e].astype(np.uint8).reshape(-1, 3)
            chunk.hits = data["hits"][s:e].astype(np.uint8) | np.uint8(SHOWN)
            chunk.seen = np.zeros(e - s, np.uint16)
            k = (int(key[0]), int(key[1]), int(key[2]))
            self._chunks[k] = chunk
            self._voxels += chunk.n
            self._bump(k, chunk, 0.0)


def downsample(
    idx: np.ndarray, rgb: np.ndarray, seen: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """LOD-0 cells of one chunk to LOD 1 (2x2x2 averaged: mean color, newest
    ``seen``)."""
    xyz = _local_xyz(np.asarray(idx)) >> 1
    h = _S >> 1
    i1 = xyz[:, 0] + h * xyz[:, 1] + h * h * xyz[:, 2]
    order = np.argsort(i1, kind="stable")
    i1 = i1[order]
    starts = np.flatnonzero(np.r_[True, i1[1:] != i1[:-1]])
    counts = np.diff(np.r_[starts, len(i1)]).astype(np.float64)
    c = np.asarray(rgb)[order].astype(np.float64)
    mean = np.add.reduceat(c, starts, axis=0) / counts[:, None]
    newest = np.maximum.reduceat(np.asarray(seen)[order], starts)
    return (
        i1[starts].astype(np.uint16),
        np.clip(np.rint(mean), 0, 255).astype(np.uint8),
        newest.astype(np.uint16),
    )
