"""Stereo pairs from the video relay to the scene worker, through shared memory.

The relay subprocess (the only process that may open the cameras) writes a
small, slow stereo pair per depth camera with :class:`StereoPairWriter`. The
scene worker subprocess attaches with :class:`StereoPairReader` from the
picklable ``meta`` dict the writer describes itself with. That dict travels in
the relay's ready message (``depth_meta``) and on to
:attr:`almond_axol.scene.types.DepthSourceSpec.shm_meta`.

Images are unrectified: the reader rectifies with the factory calibration.
Left is RGB ``u8[h, w, 3]`` (or GRAY8 ``u8[h, w]``, see ``meta``), right is
GRAY8 ``u8[h, w]``. ``cap_ts`` is the left eye's capture time in host
``time.perf_counter`` seconds, comparable across processes.

Layout and synchronization
--------------------------
The block holds a header and two pair slots. The writer fills the slot the
reader is not pointed at, then publishes its sequence number in the header.
Each slot carries its sequence number twice, written before and after the
pixels; the reader copies the pixels between reading those two in the opposite
order, so a copy torn by a concurrent write is detected and retried. No lock
is shared, so the two processes need nothing from each other at spawn time:
the ``meta`` dict alone is enough to attach.

Demand
------
The reader stamps the header with ``time.monotonic()`` on every read (and on
:meth:`StereoPairReader.request`). The relay keeps a camera's depth branch
open only while that stamp is recent (:meth:`StereoPairWriter.demand_age`), so
a camera nobody reads depth from spends nothing on it.
"""

from __future__ import annotations

import secrets
import struct
import time
from multiprocessing import shared_memory
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

_MAGIC = 0x31525053  # b"SPR1" little-endian
_VERSION = 1
# magic u32, version u32, width u32, height u32, left channels u32, closed u32,
# latest seq u64, demand (time.monotonic) f64, padding to 64 bytes.
_HEADER = struct.Struct("<IIIIIIQd")
_HEADER_SIZE = 64
_OFF_CLOSED = 20
_OFF_SEQ = 24
_OFF_DEMAND = 32
# Per slot: seq_begin u64, seq_end u64, cap_ts f64, padding to 32 bytes.
_SLOT_HEAD = 32
_U64 = struct.Struct("<Q")
_F64 = struct.Struct("<d")
_U32 = struct.Struct("<I")
# A copy torn by a concurrent write is retried this many times; the writer
# publishes a few pairs a second, so one retry is already rare.
_READ_RETRIES = 4


def _slot_bytes(width: int, height: int, left_channels: int) -> int:
    pixels = width * height
    body = pixels * left_channels + pixels
    # Keep each slot 64-byte aligned.
    return _SLOT_HEAD + ((body + 63) // 64) * 64


def _block_size(width: int, height: int, left_channels: int) -> int:
    return _HEADER_SIZE + 2 * _slot_bytes(width, height, left_channels)


def to_gray(image: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """GRAY8 of an RGB(A) or already gray ``u8`` image (BT.601 luma)."""
    if image.ndim == 2:
        return image
    try:
        import cv2

        code = cv2.COLOR_RGBA2GRAY if image.shape[2] == 4 else cv2.COLOR_RGB2GRAY
        return cv2.cvtColor(np.ascontiguousarray(image), code)
    except ImportError:  # pragma: no cover - cv2 ships with the project
        rgb = image[..., :3].astype(np.uint16)
        luma = (77 * rgb[..., 0] + 150 * rgb[..., 1] + 29 * rgb[..., 2]) >> 8
        return luma.astype(np.uint8)


def split_sbs(
    sbs: NDArray[np.uint8], eye_width: int, *, color_left: bool = True
) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
    """``(left, right)`` from a side-by-side RGBA frame ``u8[h, 2*eye_width, 4]``.

    Left is an RGB view (or GRAY8 when ``color_left`` is off), right is GRAY8.
    """
    left = sbs[:, :eye_width]
    right = sbs[:, eye_width : 2 * eye_width]
    left_out = left[..., :3] if color_left else to_gray(left)
    return left_out, to_gray(right)


class StereoPairWriter:
    """Relay side: publishes the newest stereo pair of one camera.

    ``width`` x ``height`` is the size of each eye. ``color_left`` stores the
    left eye as RGB, otherwise GRAY8.
    """

    def __init__(
        self, slot: str, width: int, height: int, *, color_left: bool = True
    ) -> None:
        if width <= 0 or height <= 0:
            raise ValueError(f"pair size must be positive, got {width}x{height}")
        self.slot = slot
        self.width = int(width)
        self.height = int(height)
        self.color_left = bool(color_left)
        self._left_channels = 3 if self.color_left else 1
        self._slot_size = _slot_bytes(self.width, self.height, self._left_channels)
        size = _block_size(self.width, self.height, self._left_channels)
        # POSIX shm names are short on macOS (31 chars); keep it under that.
        name = f"axsp_{secrets.token_hex(8)}"
        self._shm: shared_memory.SharedMemory | None = shared_memory.SharedMemory(
            name=name, create=True, size=size
        )
        buf = self._shm.buf
        _HEADER.pack_into(
            buf,
            0,
            _MAGIC,
            _VERSION,
            self.width,
            self.height,
            self._left_channels,
            0,
            0,
            0.0,
        )
        self._seq = 0
        self._views = [self._slot_views(i) for i in range(2)]

    def _slot_views(self, index: int) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
        assert self._shm is not None
        return _pixel_views(
            self._shm.buf,
            _HEADER_SIZE + index * self._slot_size,
            self.width,
            self.height,
            self._left_channels,
        )

    @property
    def name(self) -> str:
        """The shared-memory block's name."""
        if self._shm is None:
            raise RuntimeError("the stereo pair writer is closed")
        return self._shm.name

    @property
    def meta(self) -> dict[str, Any]:
        """Picklable description a :class:`StereoPairReader` attaches with."""
        return {
            "slot": self.slot,
            "shm_name": self.name,
            "width": self.width,
            "height": self.height,
            "left": "rgb" if self.color_left else "gray",
            "right": "gray",
            "version": _VERSION,
        }

    def publish(
        self, left: NDArray[np.uint8], right: NDArray[np.uint8], cap_ts: float
    ) -> None:
        """Store a pair captured at ``cap_ts``, replacing the previous one.

        ``left`` is ``u8[h, w, 3]`` RGB, ``u8[h, w, 4]`` RGBA (alpha dropped)
        or ``u8[h, w]`` GRAY8; ``right`` is GRAY8 or RGB(A), stored as GRAY8.
        Color inputs are RGB order. Views are fine: the pixels are copied.
        """
        if self._shm is None:
            return
        h, w = self.height, self.width
        if left.shape[:2] != (h, w) or right.shape[:2] != (h, w):
            raise ValueError(
                f"pair must be {w}x{h} per eye, got left {left.shape} "
                f"right {right.shape}"
            )
        if self.color_left:
            if left.ndim != 3:
                raise ValueError("this writer stores a color left eye")
            left = left[..., :3]
        else:
            left = to_gray(left)
        right = to_gray(right)
        seq = self._seq + 1
        index = seq % 2
        base = _HEADER_SIZE + index * self._slot_size
        buf = self._shm.buf
        left_view, right_view = self._views[index]
        _U64.pack_into(buf, base, seq)
        np.copyto(left_view, left)
        np.copyto(right_view, right)
        _F64.pack_into(buf, base + 16, float(cap_ts))
        _U64.pack_into(buf, base + 8, seq)
        _U64.pack_into(buf, _OFF_SEQ, seq)
        self._seq = seq

    def demand_age(self) -> float:
        """Seconds since a reader last read or asked (inf when never)."""
        if self._shm is None:
            return float("inf")
        (stamp,) = _F64.unpack_from(self._shm.buf, _OFF_DEMAND)
        if stamp <= 0.0:
            return float("inf")
        return max(0.0, time.monotonic() - stamp)

    def close(self) -> None:
        """Release and unlink the shared memory."""
        shm, self._shm = self._shm, None
        if shm is None:
            return
        self._views = []
        try:
            _U32.pack_into(shm.buf, _OFF_CLOSED, 1)
        except (TypeError, ValueError):  # pragma: no cover - buffer gone
            pass
        try:
            shm.close()
        finally:
            try:
                shm.unlink()
            except FileNotFoundError:
                pass


class StereoPairReader:
    """Worker side: reads the newest pair a :class:`StereoPairWriter` published."""

    def __init__(self, meta: dict[str, Any]) -> None:
        # track=False: the writer owns the block, so this process's resource
        # tracker must not unlink it when the worker exits.
        self._shm: shared_memory.SharedMemory | None = shared_memory.SharedMemory(
            name=str(meta["shm_name"]), track=False
        )
        magic, version, width, height, channels, *_ = _HEADER.unpack_from(
            self._shm.buf, 0
        )
        if magic != _MAGIC or version != _VERSION:
            self._shm.close()
            self._shm = None
            raise RuntimeError(f"{meta['shm_name']} is not a stereo pair block")
        self.slot = str(meta.get("slot", ""))
        self.width = int(width)
        self.height = int(height)
        self.color_left = channels == 3
        self._slot_size = _slot_bytes(self.width, self.height, channels)
        self._views = [
            _pixel_views(
                self._shm.buf,
                _HEADER_SIZE + i * self._slot_size,
                self.width,
                self.height,
                channels,
            )
            for i in range(2)
        ]
        self.seq = 0
        """Sequence number of the pair the last :meth:`read_latest` returned."""

    def request(self) -> None:
        """Tell the relay a pair is wanted, without reading one."""
        if self._shm is not None:
            _F64.pack_into(self._shm.buf, _OFF_DEMAND, time.monotonic())

    def latest_seq(self) -> int:
        """Sequence number of the newest published pair (0: none yet)."""
        if self._shm is None:
            return 0
        (seq,) = _U64.unpack_from(self._shm.buf, _OFF_SEQ)
        return int(seq)

    def read_latest(self) -> tuple[NDArray[np.uint8], NDArray[np.uint8], float]:
        """``(left, right, cap_ts)``: copies of the newest pair.

        ``left`` is ``u8[h, w, 3]`` RGB or ``u8[h, w]``; ``right`` is
        ``u8[h, w]``. Raises :class:`RuntimeError` when no pair has been
        published yet or the writer closed.
        """
        shm = self._shm
        if shm is None:
            raise RuntimeError("the stereo pair reader is closed")
        buf = shm.buf
        _F64.pack_into(buf, _OFF_DEMAND, time.monotonic())
        for _ in range(_READ_RETRIES):
            (closed,) = _U32.unpack_from(buf, _OFF_CLOSED)
            if closed:
                raise RuntimeError("the camera's stereo pair closed")
            (seq,) = _U64.unpack_from(buf, _OFF_SEQ)
            if seq == 0:
                raise RuntimeError("no stereo pair yet")
            index = seq % 2
            base = _HEADER_SIZE + index * self._slot_size
            (end,) = _U64.unpack_from(buf, base + 8)
            left_view, right_view = self._views[index]
            left = left_view.copy()
            right = right_view.copy()
            (cap_ts,) = _F64.unpack_from(buf, base + 16)
            (begin,) = _U64.unpack_from(buf, base)
            if begin == end == seq:
                self.seq = int(seq)
                return left, right, float(cap_ts)
        raise RuntimeError("the stereo pair kept changing while it was read")

    def close(self) -> None:
        """Detach (does not unlink; the writer owns the memory)."""
        shm, self._shm = self._shm, None
        self._views = []
        if shm is not None:
            shm.close()


def _pixel_views(
    buf: Any, base: int, width: int, height: int, left_channels: int
) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
    """``(left, right)`` numpy views over one slot's pixels."""
    pixels = width * height
    left_shape: tuple[int, ...] = (
        (height, width, 3) if left_channels == 3 else (height, width)
    )
    left = np.ndarray(left_shape, dtype=np.uint8, buffer=buf, offset=base + _SLOT_HEAD)
    right = np.ndarray(
        (height, width),
        dtype=np.uint8,
        buffer=buf,
        offset=base + _SLOT_HEAD + pixels * left_channels,
    )
    return left, right


# -- depth maps from the ZED SDK ------------------------------------------------

_SDM_MAGIC = 0x314D4453  # b"SDM1" little-endian
_SDM_VERSION = 1
# magic, version, width, height, closed, state (u32 each), latest seq u64,
# demand (time.monotonic) f64, rectified left K f32[4], baseline (m) f32,
# reserved u32: 64 bytes. Must match zed-gstreamer-depth-shm.patch.
_SDM_HEADER = struct.Struct("<IIIIIIQd4ffI")
_SDM_OFF_CLOSED = 16
_SDM_OFF_STATE = 20
_SDM_OFF_K = 40
_SDM_K = struct.Struct("<4ff")
# Per slot: seq_begin u64, seq_end u64, cap_ts f64, SDK timestamp (ns) u64,
# compute time (ms) f32, padding to 64 bytes. Then depth f32[h, w] (metres,
# 0 where there is none) and the rectified left eye u8[h, w, 3] (RGB).
_SDM_SLOT_HEAD = 64
_F32 = struct.Struct("<f")

SDM_WAITING = 0
"""Depth block state: nothing written yet."""
SDM_WRITING = 1
"""Depth block state: the camera is writing depth maps."""
SDM_REJECTED = 2
"""Depth block state: the camera found the block unusable and writes nothing."""


def _sdm_slot_bytes(width: int, height: int) -> int:
    body = width * height * 4 + width * height * 3
    return _SDM_SLOT_HEAD + ((body + 63) // 64) * 64


def _sdm_block_size(width: int, height: int) -> int:
    return _HEADER_SIZE + 2 * _sdm_slot_bytes(width, height)


def _sdm_views(
    buf: Any, base: int, width: int, height: int
) -> tuple[NDArray[np.float32], NDArray[np.uint8]]:
    """``(depth, rgb)`` numpy views over one depth slot."""
    depth = np.ndarray(
        (height, width), dtype=np.float32, buffer=buf, offset=base + _SDM_SLOT_HEAD
    )
    rgb = np.ndarray(
        (height, width, 3),
        dtype=np.uint8,
        buffer=buf,
        offset=base + _SDM_SLOT_HEAD + width * height * 4,
    )
    return depth, rgb


class DepthMapWriter:
    """Relay side: owns the shared memory a camera writes its depth maps into.

    The patched ``zedsrc`` (``depth-shm``, see
    :func:`almond_axol.video.gst_zed.zedsrc_exports_depth`) attaches to the
    block by :attr:`name` and fills it: each slot holds the ZED SDK's depth
    (metres) and the rectified left eye it was computed for, both
    ``width`` x ``height``. It computes depth only while a
    :class:`DepthMapReader` keeps reading. :meth:`publish` writes a map from
    Python in the same layout (tests use it).
    """

    def __init__(self, slot: str, width: int, height: int) -> None:
        if width <= 0 or height <= 0:
            raise ValueError(f"depth size must be positive, got {width}x{height}")
        self.slot = slot
        self.width = int(width)
        self.height = int(height)
        self._slot_size = _sdm_slot_bytes(self.width, self.height)
        name = f"axdm_{secrets.token_hex(8)}"
        self._shm: shared_memory.SharedMemory | None = shared_memory.SharedMemory(
            name=name, create=True, size=_sdm_block_size(self.width, self.height)
        )
        _SDM_HEADER.pack_into(
            self._shm.buf,
            0,
            _SDM_MAGIC,
            _SDM_VERSION,
            self.width,
            self.height,
            0,
            SDM_WAITING,
            0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0,
        )
        self._seq = 0

    @property
    def name(self) -> str:
        """The shared-memory block's name (``zedsrc depth-shm`` takes it)."""
        if self._shm is None:
            raise RuntimeError("the depth map writer is closed")
        return self._shm.name

    @property
    def meta(self) -> dict[str, Any]:
        """Picklable description a :class:`DepthMapReader` attaches with."""
        return {
            "slot": self.slot,
            "shm_name": self.name,
            "width": self.width,
            "height": self.height,
            "format": "depth",
            "version": _SDM_VERSION,
        }

    @property
    def state(self) -> int:
        """:data:`SDM_WAITING`, :data:`SDM_WRITING` or :data:`SDM_REJECTED`."""
        if self._shm is None:
            return SDM_WAITING
        (state,) = _U32.unpack_from(self._shm.buf, _SDM_OFF_STATE)
        return int(state)

    def latest_seq(self) -> int:
        """Sequence number of the newest depth map (0: none yet)."""
        if self._shm is None:
            return 0
        (seq,) = _U64.unpack_from(self._shm.buf, _OFF_SEQ)
        return int(seq)

    def request(self) -> None:
        """Ask the camera for depth without reading it (the first-map check)."""
        if self._shm is not None:
            _F64.pack_into(self._shm.buf, _OFF_DEMAND, time.monotonic())

    def demand_age(self) -> float:
        """Seconds since a reader last read or asked (inf when never)."""
        if self._shm is None:
            return float("inf")
        (stamp,) = _F64.unpack_from(self._shm.buf, _OFF_DEMAND)
        if stamp <= 0.0:
            return float("inf")
        return max(0.0, time.monotonic() - stamp)

    def publish(
        self,
        depth: NDArray[np.floating],
        rgb: NDArray[np.uint8],
        cap_ts: float,
        K: tuple[float, float, float, float],
        baseline_m: float = 0.0,
        compute_ms: float = 0.0,
    ) -> None:
        """Store a depth map (metres) and its rectified RGB left eye.

        Writes what the patched ``zedsrc`` writes, in the same layout.
        """
        if self._shm is None:
            return
        h, w = self.height, self.width
        if depth.shape != (h, w) or rgb.shape[:2] != (h, w):
            raise ValueError(
                f"depth map must be {w}x{h}, got depth {depth.shape} rgb {rgb.shape}"
            )
        buf = self._shm.buf
        _SDM_K.pack_into(buf, _SDM_OFF_K, *(float(v) for v in K), float(baseline_m))
        seq = self._seq + 1
        base = _HEADER_SIZE + (seq % 2) * self._slot_size
        depth_view, rgb_view = _sdm_views(buf, base, w, h)
        _U64.pack_into(buf, base, seq)
        np.copyto(depth_view, np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0))
        np.copyto(rgb_view, rgb[..., :3])
        _F64.pack_into(buf, base + 16, float(cap_ts))
        _F32.pack_into(buf, base + 32, float(compute_ms))
        _U64.pack_into(buf, base + 8, seq)
        _U64.pack_into(buf, _OFF_SEQ, seq)
        _U32.pack_into(buf, _SDM_OFF_STATE, SDM_WRITING)
        self._seq = seq

    def close(self) -> None:
        """Mark the block closed, then release and unlink it."""
        shm, self._shm = self._shm, None
        if shm is None:
            return
        try:
            _U32.pack_into(shm.buf, _SDM_OFF_CLOSED, 1)
        except (TypeError, ValueError):  # pragma: no cover - buffer gone
            pass
        try:
            shm.close()
        finally:
            try:
                shm.unlink()
            except FileNotFoundError:
                pass


class DepthMapReader:
    """Worker side: reads the newest map from a :class:`DepthMapWriter` block."""

    def __init__(self, meta: dict[str, Any]) -> None:
        self._shm: shared_memory.SharedMemory | None = shared_memory.SharedMemory(
            name=str(meta["shm_name"]), track=False
        )
        magic, version, width, height, *_ = _SDM_HEADER.unpack_from(self._shm.buf, 0)
        if magic != _SDM_MAGIC or version != _SDM_VERSION:
            self._shm.close()
            self._shm = None
            raise RuntimeError(f"{meta['shm_name']} is not a depth map block")
        self.slot = str(meta.get("slot", ""))
        self.width = int(width)
        self.height = int(height)
        self._slot_size = _sdm_slot_bytes(self.width, self.height)
        self._views = [
            _sdm_views(
                self._shm.buf,
                _HEADER_SIZE + i * self._slot_size,
                self.width,
                self.height,
            )
            for i in range(2)
        ]
        self.seq = 0
        """Sequence number of the map the last :meth:`read_latest` returned."""
        self.compute_ms = 0.0
        """How long the camera took to compute that map (ms)."""

    @property
    def K(self) -> tuple[float, float, float, float] | None:
        """Rectified left intrinsics ``(fx, fy, cx, cy)`` at the map size."""
        if self._shm is None:
            return None
        fx, fy, cx, cy, _b = _SDM_K.unpack_from(self._shm.buf, _SDM_OFF_K)
        if fx <= 0.0 or fy <= 0.0:
            return None
        return (float(fx), float(fy), float(cx), float(cy))

    @property
    def baseline_m(self) -> float | None:
        """The camera's lens spacing (m), as the SDK reports it."""
        if self._shm is None:
            return None
        *_k, baseline = _SDM_K.unpack_from(self._shm.buf, _SDM_OFF_K)
        return float(baseline) if baseline > 0.0 else None

    def request(self) -> None:
        """Tell the camera depth is wanted, without reading a map."""
        if self._shm is not None:
            _F64.pack_into(self._shm.buf, _OFF_DEMAND, time.monotonic())

    def latest_seq(self) -> int:
        """Sequence number of the newest depth map (0: none yet)."""
        if self._shm is None:
            return 0
        (seq,) = _U64.unpack_from(self._shm.buf, _OFF_SEQ)
        return int(seq)

    def read_latest(self) -> tuple[NDArray[np.float32], NDArray[np.uint8], float]:
        """``(depth, rgb, cap_ts)``: copies of the newest map.

        ``depth`` is ``f32[h, w]``, metres along the optical axis of the
        rectified left eye (0: none), ``rgb`` that eye ``u8[h, w, 3]``.
        Raises :class:`RuntimeError` when no map has been written yet or the
        writer closed.
        """
        shm = self._shm
        if shm is None:
            raise RuntimeError("the depth map reader is closed")
        buf = shm.buf
        _F64.pack_into(buf, _OFF_DEMAND, time.monotonic())
        for _ in range(_READ_RETRIES):
            (closed,) = _U32.unpack_from(buf, _SDM_OFF_CLOSED)
            if closed:
                raise RuntimeError("the camera's depth closed")
            (seq,) = _U64.unpack_from(buf, _OFF_SEQ)
            if seq == 0:
                raise RuntimeError("no depth map yet")
            index = seq % 2
            base = _HEADER_SIZE + index * self._slot_size
            (end,) = _U64.unpack_from(buf, base + 8)
            depth_view, rgb_view = self._views[index]
            depth = depth_view.copy()
            rgb = rgb_view.copy()
            (cap_ts,) = _F64.unpack_from(buf, base + 16)
            (compute_ms,) = _F32.unpack_from(buf, base + 32)
            (begin,) = _U64.unpack_from(buf, base)
            if begin == end == seq:
                self.seq = int(seq)
                self.compute_ms = float(compute_ms)
                return depth, rgb, float(cap_ts)
        raise RuntimeError("the depth map kept changing while it was read")

    def close(self) -> None:
        """Detach (does not unlink; the writer owns the memory)."""
        shm, self._shm = self._shm, None
        self._views = []
        if shm is not None:
            shm.close()
