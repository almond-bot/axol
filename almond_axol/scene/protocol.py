"""The "SCN1" binary message: one chunk of the fused voxel scene.

The scene is a sparse grid of ``VOXEL`` (2 cm) cells grouped into cubic chunks
of ``CHUNK`` (32) cells per side, 0.64 m. The server streams whole chunks; a
chunk message replaces everything the client has for that chunk key (at LOD
-1, for that octant of it). Layout, all little-endian::

    b"SCN1" | epoch u32 | flags u32 | cx i16 | cy i16 | cz i16 | lod i8 | sub u8
            | version u32 | n u32 | idx u16[n] | rgb u8[n*3] | seen u16[n]

That is a 28-byte header followed by ``7 * n`` bytes, and nothing after.

Fields
──────
``epoch``
    The scene epoch. A client drops chunks of any other epoch. It follows the
    lidar map's epoch when there is a lidar; a map reset bumps it.
``flags``
    ``FLAG_REPLACE_ALL`` (1): drop every chunk you hold, then apply this one.
    ``FLAG_DELETE_CHUNK`` (2): drop this chunk (``n`` must be 0). At LOD 0 or 1
    that drops the whole chunk, its fine octants included; at LOD -1 only that
    octant. Both set with ``n == 0`` clears the whole scene (see
    :func:`encode_clear`). Unknown bits are kept and ignored, so a newer
    server can add flags.
``cx, cy, cz``
    The chunk key: integer chunk coordinates in the scene frame.
``lod``
    Level of detail, a signed byte: -1, 0 or 1. LOD 1 averages 2x2x2 cells
    into one 4 cm cell, so the chunk holds ``CHUNK >> lod`` = 16 cells per
    side. LOD -1 is the fine level (see below).
``sub``
    0 at LOD 0 and 1. At LOD -1, the octant of the chunk the message covers,
    ``ox + 2*oy + 4*oz`` (0..7). (This byte was padding before the fine level;
    it was always 0.)
``version``
    Bumped by the server each time the chunk changes. Lets a sender skip a
    chunk the client already has.
``idx``
    Occupied cells, ``x + S*y + S*S*z`` with ``S = side(lod)`` and
    ``0 <= x, y, z < S``.
``rgb``
    sRGB color per cell.
``seen``
    Whole seconds since the session started when each cell was last observed,
    saturating at 65535 (about 18 hours).

The fine level (LOD -1)
───────────────────────
Near the grippers the server also keeps ``VOXEL / 2`` (1 cm) cells. A whole
chunk at 1 cm would have 64^3 cells, more than a u16 index holds, so each LOD
-1 message carries one octant of the chunk: 32^3 cells of 1 cm, a 0.32 m cube
at ``chunk_origin + (ox, oy, oz) * (CHUNK / 2) * VOXEL``, with
``idx = x + 32y + 1024z`` inside it.

A server sends LOD -1 only to a client that asks for it (``"fine": true`` in
its view message); its status says it can (``fineVoxel``). For such a client
a chunk is held as coarse cells (LOD 0 or 1) plus up to 8 fine octants, and
the two never overlap: an LOD 0/1 message for a chunk with fine octants leaves
those octants' cells out. The client's rules:

* An LOD 0/1 message (cells, or empty without the delete flag) replaces the
  chunk's coarse cells and keeps its fine octants.
* An LOD 0/1 delete drops the chunk: coarse cells and fine octants.
* An LOD -1 message replaces that octant; an empty one or a delete drops it.

A client that never asks gets the same stream as before the fine level: LOD 0
or 1 with ``sub`` 0. An older decoder rejects an LOD -1 message (its lod
byte reads 255), so a mix-up fails loudly rather than drawing cells in the
wrong place.

Contract notes (choices made where the plan's section 3.2 was ambiguous)
───────────────────────────────────────────────────────────────────────
* **A chunk key is the same at every LOD.** The chunk's origin is
  ``(cx, cy, cz) * CHUNK * VOXEL`` whatever the LOD, and an LOD-1 chunk covers
  the same 0.64 m cube with 16^3 cells of 4 cm. (The plan's
  ``c * 32 * voxel * 2^lod`` origin contradicts its "16^3 at lod 1" index
  rule; keeping one key per cube lets the server track changes and versions
  once for both LODs.) :func:`chunk_origin` keeps its ``lod`` argument; the
  origin depends on it only at LOD -1, through the octant.
* Cell ``(x, y, z)`` spans ``origin + [x, x+1) * cell`` with
  ``cell = VOXEL * 2**lod``; its centre is ``origin + (x + 0.5) * cell``.
* ``seen`` starts at byte ``28 + 5n``, which is odd when ``n`` is odd. Readers
  that need aligned ``u16`` access (JavaScript typed arrays) copy it.
* An empty chunk without ``FLAG_DELETE_CHUNK`` is valid and means the same as
  a delete for a client without the fine level: the chunk now holds nothing.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray

MAGIC = b"SCN1"
FLAG_REPLACE_ALL = 1
FLAG_DELETE_CHUNK = 2

CHUNK = 32
"""Cells per chunk side at LOD 0."""

VOXEL = 0.02
"""LOD-0 cell size in metres."""

MAX_LOD = 1
MIN_LOD = -1
FINE_LOD = -1
"""The fine level: ``VOXEL / 2`` cells, one octant of a chunk per message."""
SUBS = 8
"""Octants per chunk at the fine level."""
SEEN_MAX = 0xFFFF

_HEADER = struct.Struct("<4sIIhhhbBII")
HEADER_SIZE = _HEADER.size  # 28
_I16 = (-(1 << 15), (1 << 15) - 1)


@dataclass(frozen=True, slots=True, eq=False)
class SceneChunk:
    """One decoded SCN1 message (see the module docstring for each field)."""

    epoch: int
    flags: int
    cx: int
    cy: int
    cz: int
    lod: int
    version: int
    idx: NDArray[np.uint16]
    """``(n,)`` cell indices at ``lod``."""
    rgb: NDArray[np.uint8]
    """``(n, 3)`` sRGB colors."""
    seen: NDArray[np.uint16]
    """``(n,)`` seconds since session start when last observed."""
    sub: int = 0
    """The octant at LOD -1 (0..7), else 0."""

    @property
    def n(self) -> int:
        return int(self.idx.shape[0])

    @property
    def key(self) -> tuple[int, int, int]:
        return (self.cx, self.cy, self.cz)

    @property
    def replace_all(self) -> bool:
        return bool(self.flags & FLAG_REPLACE_ALL)

    @property
    def delete_chunk(self) -> bool:
        return bool(self.flags & FLAG_DELETE_CHUNK)


def side(lod: int) -> int:
    """Cells per side of one message's cube at ``lod`` (32 at LOD 0 and -1,
    16 at LOD 1)."""
    _check_lod(lod)
    return CHUNK >> max(lod, 0)


def cell_size(lod: int, voxel: float = VOXEL) -> float:
    """Edge length of one cell at ``lod`` in metres (``voxel * 2**lod``)."""
    _check_lod(lod)
    return voxel * 2.0**lod


def octant(sub: int) -> NDArray[np.int64]:
    """``(ox, oy, oz)`` of the octant numbered ``ox + 2*oy + 4*oz``."""
    if not 0 <= sub < SUBS:
        raise ValueError(f"octant must be 0..{SUBS - 1}, got {sub}")
    return np.array([sub & 1, (sub >> 1) & 1, (sub >> 2) & 1], dtype=np.int64)


def chunk_origin(
    cx: int, cy: int, cz: int, lod: int = 0, voxel: float = VOXEL, sub: int = 0
) -> NDArray[np.float64]:
    """Scene-frame corner (minimum x, y, z) of chunk ``(cx, cy, cz)`` in metres.

    The same at LOD 0 and 1 (see the module docstring). At LOD -1, the corner
    of octant ``sub``.
    """
    _check_lod(lod)
    origin = np.array([cx, cy, cz], dtype=np.float64) * (CHUNK * voxel)
    if lod == FINE_LOD:
        origin += octant(sub) * (CHUNK // 2 * voxel)
    return origin


def idx_to_xyz(idx: ArrayLike, lod: int = 0) -> NDArray[np.int64]:
    """Cell indices to ``(n, 3)`` integer cell coordinates at ``lod``.

    Raises :class:`ValueError` for an index outside the chunk.
    """
    s = side(lod)
    i = np.asarray(idx, dtype=np.int64).reshape(-1)
    if i.size and (i.min() < 0 or i.max() >= s * s * s):
        raise ValueError(f"cell index out of range for lod {lod}")
    return np.stack([i % s, (i // s) % s, i // (s * s)], axis=1)


def xyz_to_idx(xyz: ArrayLike, lod: int = 0) -> NDArray[np.uint16]:
    """``(n, 3)`` integer cell coordinates at ``lod`` to cell indices.

    Raises :class:`ValueError` for a coordinate outside ``[0, side(lod))``.
    """
    s = side(lod)
    c = np.asarray(xyz, dtype=np.int64).reshape(-1, 3)
    if c.size and (c.min() < 0 or c.max() >= s):
        raise ValueError(f"cell coordinate out of range for lod {lod}")
    return (c[:, 0] + s * c[:, 1] + s * s * c[:, 2]).astype(np.uint16)


def chunk_points(chunk: SceneChunk, voxel: float = VOXEL) -> NDArray[np.float32]:
    """``(n, 3)`` scene-frame centres of a chunk's cells, in metres."""
    xyz = idx_to_xyz(chunk.idx, chunk.lod)
    origin = chunk_origin(chunk.cx, chunk.cy, chunk.cz, chunk.lod, voxel, chunk.sub)
    return (origin + (xyz + 0.5) * cell_size(chunk.lod, voxel)).astype(np.float32)


def encode_chunk(
    epoch: int,
    key: tuple[int, int, int],
    lod: int,
    version: int,
    idx: ArrayLike,
    rgb: ArrayLike,
    seen: ArrayLike,
    *,
    flags: int = 0,
    sub: int = 0,
) -> bytes:
    """Pack one chunk (at LOD -1, octant ``sub`` of it) as an SCN1 message.

    ``rgb`` is ``(n, 3)`` or flat ``(n*3,)`` uint8; ``seen`` is clipped to
    ``[0, 65535]``. Raises :class:`ValueError` on mismatched lengths, an index
    outside the chunk, a chunk key outside int16, a delete with cells, or an
    octant that doesn't fit the LOD.
    """
    _check_lod(lod)
    _check_sub(lod, sub)
    cx, cy, cz = (int(v) for v in key)
    for v in (cx, cy, cz):
        if not _I16[0] <= v <= _I16[1]:
            raise ValueError(f"chunk key {key} does not fit int16")
    i = np.asarray(idx).reshape(-1)
    n = int(i.shape[0])
    if n and (i.min() < 0 or i.max() >= side(lod) ** 3):
        raise ValueError(f"cell index out of range for lod {lod}")
    c = np.asarray(rgb).reshape(-1)
    s = np.asarray(seen).reshape(-1)
    if c.shape[0] != n * 3 or s.shape[0] != n:
        raise ValueError(
            f"chunk arrays disagree: {n} cells, {c.shape[0]} rgb bytes, "
            f"{s.shape[0]} seen values"
        )
    if flags & FLAG_DELETE_CHUNK and n:
        raise ValueError("a delete-chunk message carries no cells")
    header = _HEADER.pack(
        MAGIC,
        epoch & 0xFFFFFFFF,
        flags & 0xFFFFFFFF,
        cx,
        cy,
        cz,
        lod,
        sub,
        version & 0xFFFFFFFF,
        n,
    )
    return b"".join(
        (
            header,
            i.astype("<u2").tobytes(),
            c.astype(np.uint8).tobytes(),
            np.clip(s, 0, SEEN_MAX).astype("<u2").tobytes(),
        )
    )


def encode_delete(
    epoch: int,
    key: tuple[int, int, int],
    lod: int = 0,
    version: int = 0,
    sub: int = 0,
) -> bytes:
    """A message that drops one chunk (at LOD -1, one octant of it)."""
    empty = np.zeros(0, np.uint16)
    return encode_chunk(
        epoch,
        key,
        lod,
        version,
        empty,
        empty,
        empty,
        flags=FLAG_DELETE_CHUNK,
        sub=sub,
    )


def encode_clear(epoch: int, lod: int = 0) -> bytes:
    """A message that drops every chunk (a scene reset or a new epoch)."""
    empty = np.zeros(0, np.uint16)
    return encode_chunk(
        epoch,
        (0, 0, 0),
        lod,
        0,
        empty,
        empty,
        empty,
        flags=FLAG_REPLACE_ALL | FLAG_DELETE_CHUNK,
    )


def is_scene_chunk(buf: bytes | bytearray | memoryview) -> bool:
    """Whether ``buf`` starts with the SCN1 magic (cheap; does not validate)."""
    return bytes(buf[:4]) == MAGIC


def decode_chunk(buf: bytes | bytearray | memoryview) -> SceneChunk:
    """Unpack an SCN1 message. The arrays are copies, safe to keep.

    Raises :class:`ValueError` when ``buf`` is not a well-formed SCN1 message:
    wrong magic, short header, a length that is not exactly ``28 + 7n``, an
    unknown LOD, an octant that doesn't fit the LOD, an index outside the
    chunk, or a delete with cells.
    """
    mv = memoryview(buf).cast("B")
    if len(mv) < HEADER_SIZE:
        raise ValueError("SCN1 message shorter than its header")
    magic, epoch, flags, cx, cy, cz, lod, sub, version, n = _HEADER.unpack_from(mv)
    if magic != MAGIC:
        raise ValueError("not an SCN1 message")
    if not MIN_LOD <= lod <= MAX_LOD:
        raise ValueError(f"unknown SCN1 lod {lod}")
    if sub and (lod != FINE_LOD or sub >= SUBS):
        raise ValueError(f"SCN1 octant {sub} does not fit lod {lod}")
    if len(mv) != HEADER_SIZE + 7 * n:
        raise ValueError(
            f"SCN1 message is {len(mv)} bytes, expected {HEADER_SIZE + 7 * n} "
            f"for {n} cells"
        )
    if flags & FLAG_DELETE_CHUNK and n:
        raise ValueError("SCN1 delete-chunk message carries cells")
    off = HEADER_SIZE
    idx = np.frombuffer(mv, "<u2", n, off).astype(np.uint16)
    off += 2 * n
    rgb = np.frombuffer(mv, np.uint8, 3 * n, off).reshape(n, 3).copy()
    off += 3 * n
    seen = np.frombuffer(mv, "<u2", n, off).astype(np.uint16)
    if n and int(idx.max()) >= side(lod) ** 3:
        raise ValueError(f"SCN1 cell index out of range for lod {lod}")
    return SceneChunk(epoch, flags, cx, cy, cz, lod, version, idx, rgb, seen, sub)


def _check_lod(lod: int) -> None:
    if not MIN_LOD <= lod <= MAX_LOD:
        raise ValueError(f"lod must be {MIN_LOD}..{MAX_LOD}, got {lod}")


def _check_sub(lod: int, sub: int) -> None:
    if sub and (lod != FINE_LOD or not 0 <= sub < SUBS):
        raise ValueError(f"octant {sub} does not fit lod {lod}")
