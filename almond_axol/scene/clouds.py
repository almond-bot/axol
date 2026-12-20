"""Live point clouds: what each depth camera sees right now, in its own color.

The fused voxels (:mod:`almond_axol.scene.voxels`) keep history at 2 cm for
planning, picks and coverage. The page draws the cameras' own depth instead:
each depth camera's newest frame as points, every point colored from the
rectified left image the depth was computed for. Depth and color come from
the same exposure and line up pixel for pixel, so edges stay where the camera
saw them and text reads as in the camera image, even while the camera moves.

For each depth-camera frame (the robot's arms cut out, below-floor pixels
dropped, the pose as the live view finds it: :mod:`almond_axol.scene.live`)
the worker hands the depth and the image to a :class:`CloudPublisher`. It
samples the depth onto a grid at most :data:`GRID_WIDTH` columns wide, fills
hairline cracks and steadies a still camera's depth
(:class:`~almond_axol.scene.live.LiveSteady`), scales the image to at most
:data:`IMAGE_WIDTH` columns and emits one binary message, little-endian:

``LPC1``: a live point cloud frame::

    b"LPC1" | epoch u32 | seq u32 | flags u32 | t f64 | w u16 | h u16
            | iw u16 | ih u16 | fx fy cx cy f32 | m f32[12] | slot 16s
            | dn u32 | jn u32 | zlib(u16 depth)[dn] | jpeg[jn]

``epoch`` is the scene epoch (the hub restamps it). ``t`` is the capture time
(host ``perf_counter`` seconds). ``w`` x ``h`` is the depth grid and ``K``
its rectified pinhole intrinsics (grid pixel ``(0, 0)`` is the centre of the
top-left cell). The depth is millimetres along +Z (0: none), gradient-coded
and zlib'd as the live view's. The JPEG is ``iw`` x ``ih`` and covers the same
field of view: image pixel ``(u, v)`` sits at grid position
``((u + 0.5) * w / iw - 0.5, (v + 0.5) * h / ih - 0.5)``. ``m`` is
``T_scene_cam`` (top three rows of the 4x4, row-major, optical frame).
``flags`` is 0 (reserved).

The browser draws a point per depth cell, sized to cover the cell's patch of
surface as seen from the view and showing the image over that patch
(``web/app/src/lib/cloud-points.ts``). The cloud shows the image at twice
the depth's resolution while the depth costs a quarter of the bytes.

Sizes on a real head-camera frame of a cluttered table (960 x 600 depth
map): a 480 x 300 depth is about 75 KB, the 960 x 600 JPEG about 55 KB.
A camera's frames go out at most :data:`MAX_HZ`, and all cameras' together
at most :data:`TOTAL_HZ`; the hub decides how many
each viewer gets (``serve/scene_link.py``).

Old clients never see these messages: a viewer opts in (``"clouds": true``).
"""

from __future__ import annotations

import struct
import threading
import time
import zlib
from dataclasses import dataclass

import numpy as np

from .live import (
    LiveSteady,
    _pack_planes,
    _unpack_planes,
    depth_to_mm,
    fill_cracks,
    grid_depth,
)
from .types import HEAD_SLOT
from .views import encode_jpeg

MAGIC = b"LPC1"
GRID_WIDTH = 640
"""Most depth grid columns a cloud has: 640 x 400 from the 1920 x 1200 depth
map a Thor computes at HD1200, a ninth of its points. The whole map was
280 to 780 KB a frame and 2.3 million points for the browser to draw, which
lagged the view over a remote link."""
IMAGE_WIDTH = 1280
"""Most image columns a cloud has: the agent looks at images this wide
(``agent/robot.py``'s ``LOOK_WIDTH``), and the browser shows the image over
each depth cell's patch, so the cloud reads finer than its depth."""
JPEG_QUALITY = 80
WRIST_STILL_M = 0.001
WRIST_STILL_RAD = 0.0013
"""A wrist camera that moved less than this since the frame before stands
still, so its depth may be averaged with the frames before. On a gripper that
comes down at 1 cm/s it moves 2 mm a frame: averaged, its depth would show the
table where it was a second ago."""
MAX_HZ = 10.0
"""Most frames a second one camera's cloud is made at."""
TOTAL_HZ = 15.0
"""Most clouds a second made across all cameras: what one thread compresses
at :data:`GRID_WIDTH` on a Thor. A viewer gets them as fast as its link takes them
(``serve/scene_link.py``)."""

_CLOUD = struct.Struct("<4sIIIdHHHH4f12f16sII")
HEADER = _CLOUD.size  # 120
_EPOCH_AT = 4
_T_AT = 16
_SLOT_AT = 96


@dataclass(frozen=True, eq=False)
class CloudFrame:
    """A decoded ``LPC1``."""

    epoch: int
    seq: int
    flags: int
    t: float
    slot: str
    K: tuple[float, float, float, float]
    T_scene_cam: np.ndarray
    """4x4 float64."""
    depth: np.ndarray
    """``[h, w]`` float32 metres, 0: none."""
    jpeg: bytes
    image_size: tuple[int, int]


def encode_cloud(
    epoch: int,
    seq: int,
    t: float,
    slot: str,
    K: tuple[float, float, float, float],
    T_scene_cam: np.ndarray,
    depth: np.ndarray,
    jpeg: bytes,
    image_size: tuple[int, int],
    flags: int = 0,
) -> bytes:
    """An ``LPC1`` message from depth in metres (0 or NaN: none) and a JPEG."""
    mm = depth_to_mm(depth)
    h, w = mm.shape
    payload = _pack_planes([mm])
    m = np.asarray(T_scene_cam, np.float64)[:3, :4].reshape(-1)
    head = _CLOUD.pack(
        MAGIC, int(epoch) & 0xFFFFFFFF, int(seq) & 0xFFFFFFFF, int(flags),
        float(t), w, h, int(image_size[0]), int(image_size[1]),
        *(float(v) for v in K), *(float(v) for v in m),
        slot.encode("utf-8")[:16], len(payload), len(jpeg),
    )  # fmt: skip
    return head + payload + bytes(jpeg)


def decode_cloud(buf: bytes | bytearray | memoryview) -> CloudFrame:
    buf = bytes(buf)
    if len(buf) < HEADER or buf[:4] != MAGIC:
        raise ValueError("not a live point cloud")
    f = _CLOUD.unpack_from(buf)
    epoch, seq, flags, t, w, h, iw, ih = f[1:9]
    K = tuple(float(v) for v in f[9:13])
    m = f[13:25]
    slot = f[25].rstrip(b"\0").decode("utf-8")
    dn, jn = f[26:28]
    if len(buf) != HEADER + dn + jn:
        raise ValueError("live point cloud has the wrong length")
    (mm,) = _unpack_planes(buf[HEADER : HEADER + dn], 1, h, w)
    T = np.eye(4)
    T[:3, :4] = np.asarray(m, np.float64).reshape(3, 4)
    return CloudFrame(
        epoch, seq, flags, t, slot, K, T,  # type: ignore[arg-type]
        mm.astype(np.float32) / 1000.0, buf[HEADER + dn :], (iw, ih),
    )  # fmt: skip


@dataclass(frozen=True, eq=False)
class CloudInfo:
    """An ``LPC1``'s header: everything but the depth and the image."""

    epoch: int
    seq: int
    t: float
    slot: str
    K: tuple[float, float, float, float]
    T_scene_cam: np.ndarray
    grid: tuple[int, int]
    """The depth grid's ``(w, h)``."""


def cloud_info(buf: bytes) -> CloudInfo:
    """The header of an ``LPC1``, without decoding its depth."""
    if len(buf) < HEADER or bytes(buf[:4]) != MAGIC:
        raise ValueError("not a live point cloud")
    f = _CLOUD.unpack_from(buf)
    epoch, seq, _flags, t, w, h = f[1:7]
    T = np.eye(4)
    T[:3, :4] = np.asarray(f[13:25], np.float64).reshape(3, 4)
    return CloudInfo(
        epoch, seq, t, f[25].rstrip(b"\0").decode("utf-8"),
        tuple(float(v) for v in f[9:13]), T, (w, h),  # type: ignore[arg-type]
    )  # fmt: skip


def cloud_depth_window(
    buf: bytes, rows: tuple[int, int], cols: tuple[int, int]
) -> np.ndarray:
    """Part of an ``LPC1``'s depth (metres, 0: none): grid rows
    ``rows[0]:rows[1]`` and columns ``cols[0]:cols[1]``. Cheaper than
    :func:`decode_cloud` for a small part near the top left of a big grid:
    the running sums stop at the window."""
    f = _CLOUD.unpack_from(buf)
    w, h = f[5], f[6]
    dn = f[26]
    v0, v1 = max(0, int(rows[0])), min(h, int(rows[1]))
    u0, u1 = max(0, int(cols[0])), min(w, int(cols[1]))
    if v1 <= v0 or u1 <= u0:
        return np.zeros((0, 0), np.float32)
    raw = zlib.decompress(bytes(buf[HEADER : HEADER + dn]))
    if len(raw) != h * w * 2:
        raise ValueError("live point cloud has the wrong size")
    coded = np.frombuffer(raw, "<u2").reshape(h, w)[:v1, :u1]
    # The 2-D running sum of gradient_decode, modulo 2^16, up to the window.
    mm = np.cumsum(np.cumsum(coded, axis=1, dtype=np.uint16), axis=0, dtype=np.uint16)
    return mm[v0:v1, u0:u1].astype(np.float32) / 1000.0


def is_cloud(buf: bytes | bytearray | memoryview) -> bool:
    return bytes(buf[:4]) == MAGIC


def cloud_slot(msg: bytes) -> str:
    return msg[_SLOT_AT : _SLOT_AT + 16].rstrip(b"\0").decode("utf-8", "replace")


def cloud_time(msg: bytes) -> float:
    """The capture time of an ``LPC1`` (host ``perf_counter`` seconds)."""
    return float(struct.unpack_from("<d", msg, _T_AT)[0])


def restamp_epoch(msg: bytes, epoch: int) -> bytes:
    """An ``LPC1`` with its epoch replaced (the hub owns the epoch)."""
    out = bytearray(msg)
    struct.pack_into("<I", out, _EPOCH_AT, int(epoch) & 0xFFFFFFFF)
    return bytes(out)


class CloudPublisher:
    """Turns depth-camera frames into ``LPC1`` messages (see the module
    docstring). One per scene engine; :meth:`publish` runs on the camera's
    thread as a frame arrives, :meth:`take` hands out each camera's newest
    message (older ones never taken are dropped).

    Thread-safe: each camera may publish from a thread of its own while
    another takes. A camera's frames must come from one thread at a time;
    the encoding runs outside the lock, so cameras encode in parallel.
    """

    def __init__(
        self,
        *,
        grid_width: int = GRID_WIDTH,
        image_width: int = IMAGE_WIDTH,
        max_hz: float = MAX_HZ,
        total_hz: float = TOTAL_HZ,
    ) -> None:
        self.grid_width = int(grid_width)
        self.image_width = int(image_width)
        self.min_gap = 1.0 / max_hz if max_hz > 0 else 0.0
        self.total_hz = float(total_hz)
        self._steady: dict[str, LiveSteady] = {}
        self._last: dict[str, float] = {}
        self._frames: dict[str, bytes] = {}
        self._seq = 0
        self._lock = threading.Lock()
        self.frames = 0
        self.last_ms = 0.0

    def due(self, slot: str, t: float) -> bool:
        """Whether a frame captured at ``t`` should become a cloud: each
        camera at most :data:`MAX_HZ`, and all cameras that sent a cloud in
        the last second together at most :data:`TOTAL_HZ`."""
        with self._lock:
            return self._due(slot, t)

    def _due(self, slot: str, t: float) -> bool:
        gap = self.min_gap
        if self.total_hz > 0:
            active = {s for s, last in self._last.items() if t - last < 1.0}
            active.add(slot)
            gap = max(gap, len(active) / self.total_hz)
        return t - self._last.get(slot, -np.inf) >= 0.9 * gap

    def publish(
        self,
        slot: str,
        depth: np.ndarray,
        rgb: np.ndarray,
        K: tuple[float, float, float, float],
        T_scene_cam: np.ndarray,
        t: float,
        epoch: int,
        cut: np.ndarray | None = None,
    ) -> bool:
        """Queue a frame from ``slot``'s camera. False when it isn't due yet
        (:data:`MAX_HZ`). ``rgb`` is the image the depth belongs to, pixel for
        pixel; ``cut`` marks the depth pixels where the robot was cut out."""
        with self._lock:
            if not self._due(slot, t):
                return False
            # Claimed now, so another camera's thread counts this frame.
            self._last[slot] = t
            self._seq += 1
            seq = self._seq
            steady = self._steady.get(slot)
            if steady is None:
                steady = (
                    LiveSteady()
                    if slot == HEAD_SLOT
                    else LiveSteady(WRIST_STILL_M, WRIST_STILL_RAD)
                )
                self._steady[slot] = steady
        start = time.perf_counter()
        grid, Kg = grid_depth(depth, K, self.grid_width)
        cut_grid = None
        if cut is not None:
            cut_grid = grid_depth(np.asarray(cut, np.float32), K, self.grid_width)[0]
            cut_grid = cut_grid > 0.5
        grid = fill_cracks(grid, cut_grid)
        T_shown, grid = steady.update(T_scene_cam, grid, cut_grid)
        jpeg, size = encode_jpeg(rgb, self.image_width, JPEG_QUALITY)
        msg = encode_cloud(epoch, seq, t, slot, Kg, T_shown, grid, jpeg, size)
        with self._lock:
            held = self._frames.get(slot)
            # A frame another call finished first stays when it is newer.
            if held is None or cloud_time(held) <= t:
                self._frames[slot] = msg
            self.frames += 1
            self.last_ms = (time.perf_counter() - start) * 1e3
        return True

    def take(self) -> list[bytes]:
        """Each camera's newest message since the last call."""
        with self._lock:
            out = list(self._frames.values())
            self._frames.clear()
        return out

    def forget(self, slot: str) -> None:
        """Drop what is held for a camera that went away."""
        with self._lock:
            self._steady.pop(slot, None)
            self._last.pop(slot, None)
            self._frames.pop(slot, None)
