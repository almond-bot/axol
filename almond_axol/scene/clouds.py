"""Live point clouds: what each depth camera sees right now, in its own color.

The fused voxels (:mod:`almond_axol.scene.voxels`) keep history at 2 cm for
planning, picks and coverage. The page draws the cameras' own depth instead:
each depth camera's newest frame as points, every point colored from the
camera's image of the same moment. The color comes one of two ways:

* **From the camera's video**, which the page already plays (H.264 from the
  camera's hardware encoder over WebRTC). The cloud then carries no image,
  only the depth and the lens model that maps each depth cell into the raw
  video frame. The page matches each cloud to the video frame of the same
  exposure by capture time (the video's RTP timestamps are the exposure
  times: :mod:`almond_axol.video.video`).
* **From a JPEG in the message**: the rectified left image the depth was
  computed for, which lines up with the depth pixel for pixel. Sim cameras,
  a camera without a lens model or video, and a page that can't read the
  video's frames get this.

For each depth-camera frame (the robot's arms cut out, below-floor pixels
dropped, the pose as the live view finds it: :mod:`almond_axol.scene.live`)
the worker hands the depth and the image to a :class:`CloudPublisher`. It
samples the depth onto a grid at most :data:`GRID_WIDTH` columns wide, fills
hairline cracks and steadies a still camera's depth
(:class:`~almond_axol.scene.live.LiveSteady`), scales the image to at most
:data:`IMAGE_WIDTH` columns and emits one binary message, little-endian:

``LPC2``: a live point cloud frame::

    b"LPC2" | epoch u32 | seq u32 | flags u32 | t f64 | w u16 | h u16
            | iw u16 | ih u16 | fx fy cx cy f32 | m f32[12] | slot 16s
            | dn u32 | jn u32 | [lens f32[24]] | depth[dn] | jpeg[jn]

``epoch`` is the scene epoch (the hub restamps it). ``t`` is the capture
time (host ``perf_counter`` seconds: the sensor exposure). ``w`` x ``h`` is
the depth grid and ``K`` its rectified pinhole intrinsics (grid pixel
``(0, 0)`` is the centre of the top-left cell). ``m`` is ``T_scene_cam``
(top three rows of the 4x4, row-major, optical frame).

``flags`` bit 0 (:data:`FLAG_LENS`): a lens block follows the header, and
the cloud may be colored from the video. The block is 24 f32: the raw left
eye's size ``W H``, its intrinsics ``fx fy cx cy`` (pixels at that size), its
distortion ``k1 k2 p1 p2 k3 k4 k5 k6`` (OpenCV's rational model),
``R_lens_rect`` (3x3, row-major: rectified rays into the lens frame) and
``max_r2``, the largest squared normalized radius the distortion holds to.
A grid position ``(x, y)`` maps to the video as :func:`video_uv` does:
``R_lens_rect @ ((x - cx) / fx, (y - cy) / fy, 1)``, divided by its z, then
distorted and projected with the lens, as a fraction of ``W`` x ``H``. A
side-by-side stereo track holds this eye in its left half.

The JPEG (``jn`` > 0) is ``iw`` x ``ih`` and covers the grid's field of
view: image pixel ``(u, v)`` sits at grid position
``((u + 0.5) * w / iw - 0.5, (v + 0.5) * h / ih - 0.5)``. ``jn`` = 0 (and
``iw`` = ``ih`` = 0): no image, color from the video. The hub keeps every
message whole (the agent's ``look`` reads its image) and leaves the image out
of what it sends a viewer that colors that camera from its video
(:func:`strip_image`).

The depth (:func:`encode_depth`) is quantized in steps of a millimetre out to
:data:`NEAR_MM` and growing as the square of the depth beyond it, the steps
coded with the gradient predictor (each value minus ``left + up - up_left``,
missing neighbours 0, modulo 2^16), each residual zigzagged
(``(r << 1) ^ (r >> 15)``), then split into a plane of low bytes and a plane
of high bytes, all zlib'd (RFC 1950, level 1). Decoding: inflate, join the
bytes, undo the zigzag, a running sum along each row then down each column
(modulo 2^16), then the steps to metres (:func:`dequantize_depth`).

Sizes and times (``scripts/cloud_codec_bench.py``, a rendered table scene
with stereo-like noise, 99% of cells with depth; one x86 core): a 960 x 600
head grid is about 175 KB (300 KB as plain gradient-coded millimetres) and
takes 17 ms to encode; 1920 x 1200 is about 580 KB (960 KB). The JPEG of the
image is 55-80 KB at 960 x 600 and 200-330 KB at 1920 x 1200.

A camera's frames go out at most :data:`MAX_HZ`, and all cameras' together
at most :data:`TOTAL_HZ`; the hub decides how many each viewer gets
(``serve/scene_link.py``).

Old clients never see these messages: a viewer opts in (``"clouds": true``).
"""

from __future__ import annotations

import struct
import time
import zlib
from collections.abc import Collection
from dataclasses import dataclass

import numpy as np

from .live import (
    LiveSteady,
    fill_cracks,
    grid_depth,
)
from .views import encode_jpeg

MAGIC = b"LPC2"
GRID_WIDTH = 1920
"""Most depth grid columns a cloud has: the whole 1920 x 1200 depth map a
Thor computes at HD1200 (a smaller one is sent at its own size)."""
IMAGE_WIDTH = 1920
"""Most image columns a cloud has: one point per image pixel."""
JPEG_QUALITY = 80
MAX_HZ = 15.0
"""Most frames a second one camera's cloud is made at: every depth frame of
a camera computing depth at 15 Hz."""
TOTAL_HZ = 30.0
"""Most clouds a second made across all cameras: what one thread prepares at
full size on a Thor, with room to spare (a frame costs about a third of what
it did with the millimetre code, a JPEG every frame and the slower crack
fill, when 15 a second was the limit). A viewer gets them as fast as its
link takes them (``serve/scene_link.py``)."""
LOOK_IMAGE_S = 0.5
"""A camera whose clouds are all colored from the video still gets an image
at least this often, for the agent's ``look``."""

FLAG_LENS = 1
"""``flags`` bit: a lens block follows the header."""

_CLOUD = struct.Struct("<4sIIIdHHHH4f12f16sII")
HEADER = _CLOUD.size  # 120
_LENS = struct.Struct("<24f")
LENS_SIZE = _LENS.size  # 96
_EPOCH_AT = 4
_FLAGS_AT = 12
_T_AT = 16
_IMAGE_SIZE_AT = 28
_SLOT_AT = 96
_DN_AT = 112
_JN_AT = 116


@dataclass(frozen=True)
class VideoLens:
    """Where a camera's depth grid lands in its raw video: the raw left
    eye's lens and the rotation from the rectified frame into it."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    dist: tuple[float, ...]
    """OpenCV's rational model: k1 k2 p1 p2 k3 k4 k5 k6."""
    R_lens_rect: tuple[float, ...]
    """3x3, row-major."""
    max_r2: float

    @classmethod
    def from_lens(cls, lens: object, R_lens_rect: np.ndarray) -> VideoLens:
        """From a :class:`~almond_axol.scene.zed_lens.CameraIntrinsics`."""
        from .zed_lens import max_valid_r2  # noqa: PLC0415

        dist = tuple(float(c) for c in lens.dist)  # type: ignore[attr-defined]
        dist = (dist + (0.0,) * 8)[:8]
        return cls(
            int(lens.width),  # type: ignore[attr-defined]
            int(lens.height),  # type: ignore[attr-defined]
            float(lens.fx),  # type: ignore[attr-defined]
            float(lens.fy),  # type: ignore[attr-defined]
            float(lens.cx),  # type: ignore[attr-defined]
            float(lens.cy),  # type: ignore[attr-defined]
            dist,
            tuple(float(v) for v in np.asarray(R_lens_rect, np.float64).reshape(9)),
            max_valid_r2(dist),
        )

    def pack(self) -> bytes:
        return _LENS.pack(
            float(self.width), float(self.height),
            self.fx, self.fy, self.cx, self.cy,
            *self.dist, *self.R_lens_rect, self.max_r2,
        )  # fmt: skip

    @classmethod
    def unpack(cls, buf: bytes, at: int = 0) -> VideoLens:
        f = _LENS.unpack_from(buf, at)
        return cls(
            int(round(f[0])), int(round(f[1])), *f[2:6],
            tuple(f[6:14]), tuple(f[14:23]), f[23],
        )  # fmt: skip


def video_uv(
    lens: VideoLens, K: tuple[float, float, float, float], xy: np.ndarray
) -> np.ndarray:
    """Where grid positions ``xy`` (``[..., 2]``, grid pixels) land in the raw
    video eye, as fractions of its width and height (NaN: outside it). The
    browser's shader does the same (``web/app/src/lib/cloud-points.ts``)."""
    fx, fy, cx, cy = (float(v) for v in K)
    xy = np.asarray(xy, np.float64)
    ray = np.stack(
        [(xy[..., 0] - cx) / fx, (xy[..., 1] - cy) / fy, np.ones(xy.shape[:-1])], -1
    )
    ray = ray @ np.asarray(lens.R_lens_rect, np.float64).reshape(3, 3).T
    z = ray[..., 2]
    with np.errstate(all="ignore"):
        xn, yn = ray[..., 0] / z, ray[..., 1] / z
    r2 = xn * xn + yn * yn
    k1, k2, p1, p2, k3, k4, k5, k6 = lens.dist
    with np.errstate(all="ignore"):
        radial = (1 + r2 * (k1 + r2 * (k2 + r2 * k3))) / (
            1 + r2 * (k4 + r2 * (k5 + r2 * k6))
        )
    xd = xn * radial + 2 * p1 * xn * yn + p2 * (r2 + 2 * xn * xn)
    yd = yn * radial + p1 * (r2 + 2 * yn * yn) + 2 * p2 * xn * yn
    u = (lens.fx * xd + lens.cx + 0.5) / lens.width
    v = (lens.fy * yd + lens.cy + 0.5) / lens.height
    uv = np.stack([u, v], -1)
    ok = (z > 1e-6) & (r2 <= lens.max_r2) & np.all((uv >= 0) & (uv <= 1), -1)
    uv[~ok] = np.nan
    return uv


# -- the depth code -------------------------------------------------------------

NEAR_MM = 1000
"""Depth steps are millimetres out to this depth and grow as the square of
the depth beyond it: ``q = 2 * NEAR - NEAR^2 / z`` (z in mm), so a step is
``(z / NEAR)^2`` mm: 4 mm at 2 m, 16 mm at 4 m. Stereo depth error grows as
the square of the depth too, so far depth costs fewer bits for detail the
camera can't resolve. Every depth fits in ``2 * NEAR`` steps."""
ZLIB_LEVEL = 1
"""zlib level: 2 or more saves 5-15% for twice the time or more."""


def quantize_depth(depth: np.ndarray) -> np.ndarray:
    """Metres to depth steps (u16, 0: none; nearer than 1 mm counts as 1 mm)."""
    z = np.asarray(depth, np.float32) * np.float32(1000.0)
    ok = np.isfinite(z) & (z > 0)
    z = np.where(ok, z, np.float32(1.0))
    near = np.float32(NEAR_MM)
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.where(z <= near, z, 2 * near - near * near / z)
    q = np.clip(np.rint(q), 1, 2 * NEAR_MM - 1)
    return np.where(ok, q, 0).astype(np.uint16)


def dequantize_depth(q: np.ndarray) -> np.ndarray:
    """Depth steps to metres (float32, 0: none)."""
    q = np.asarray(q).astype(np.float32)
    near = np.float32(NEAR_MM)
    with np.errstate(divide="ignore"):
        far = near * near / np.maximum(2 * near - q, np.float32(1.0))
    mm = np.where(q <= near, q, far)
    return np.where(q > 0, mm / np.float32(1000.0), np.float32(0.0)).astype(np.float32)


def encode_depth(depth: np.ndarray) -> bytes:
    """The depth payload of a grid in metres (see the module docstring)."""
    q = quantize_depth(depth)
    # The gradient residual, modulo 2^16 (uint16 arithmetic wraps).
    r = q.copy()
    r[:, 1:] -= q[:, :-1]
    r[1:, :] -= q[:-1, :]
    r[1:, 1:] += q[:-1, :-1]
    s = r.view(np.int16)
    z = (s << 1) ^ (s >> 15)
    planes = np.empty((2, *z.shape), np.uint8)
    b = z.view(np.uint8).reshape(*z.shape, 2)
    planes[0] = b[..., 0]
    planes[1] = b[..., 1]
    return zlib.compress(planes.tobytes(), ZLIB_LEVEL)


def decode_depth(data: bytes, w: int, h: int) -> np.ndarray:
    """Inverse of :func:`encode_depth`: ``[h, w]`` float32 metres, 0: none."""
    raw = zlib.decompress(data)
    if len(raw) != 2 * w * h:
        raise ValueError("live point cloud depth has the wrong size")
    b = np.frombuffer(raw, np.uint8).reshape(2, h, w)
    z = b[0].astype(np.uint16) | (b[1].astype(np.uint16) << 8)
    r = (z >> 1) ^ (np.uint16(0) - (z & 1))
    q = np.cumsum(np.cumsum(r, axis=1, dtype=np.uint16), axis=0, dtype=np.uint16)
    return dequantize_depth(q)


# -- the message ----------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class CloudFrame:
    """A decoded ``LPC2``."""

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
    """Empty: no image (colored from the video)."""
    image_size: tuple[int, int]
    lens: VideoLens | None = None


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
    lens: VideoLens | None = None,
) -> bytes:
    """An ``LPC2`` message from depth in metres (0 or NaN: none), a JPEG
    (empty: none) and the video lens (None: no lens block)."""
    h, w = np.shape(depth)
    payload = encode_depth(depth)
    m = np.asarray(T_scene_cam, np.float64)[:3, :4].reshape(-1)
    flags = int(flags) & ~FLAG_LENS
    if lens is not None:
        flags |= FLAG_LENS
    if not jpeg:
        image_size = (0, 0)
    head = _CLOUD.pack(
        MAGIC, int(epoch) & 0xFFFFFFFF, int(seq) & 0xFFFFFFFF, flags,
        float(t), w, h, int(image_size[0]), int(image_size[1]),
        *(float(v) for v in K), *(float(v) for v in m),
        slot.encode("utf-8")[:16], len(payload), len(jpeg),
    )  # fmt: skip
    block = lens.pack() if lens is not None else b""
    return head + block + payload + bytes(jpeg)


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
    at = HEADER
    lens = None
    if flags & FLAG_LENS:
        if len(buf) < at + LENS_SIZE:
            raise ValueError("live point cloud has the wrong length")
        lens = VideoLens.unpack(buf, at)
        at += LENS_SIZE
    if len(buf) != at + dn + jn:
        raise ValueError("live point cloud has the wrong length")
    depth = decode_depth(buf[at : at + dn], w, h)
    T = np.eye(4)
    T[:3, :4] = np.asarray(m, np.float64).reshape(3, 4)
    return CloudFrame(
        epoch, seq, flags, t, slot, K, T,  # type: ignore[arg-type]
        depth, buf[at + dn :], (iw, ih), lens,
    )  # fmt: skip


def is_cloud(buf: bytes | bytearray | memoryview) -> bool:
    return bytes(buf[:4]) == MAGIC


def cloud_slot(msg: bytes) -> str:
    return msg[_SLOT_AT : _SLOT_AT + 16].rstrip(b"\0").decode("utf-8", "replace")


def cloud_time(msg: bytes) -> float:
    """The capture time of an ``LPC2`` (host ``perf_counter`` seconds)."""
    return float(struct.unpack_from("<d", msg, _T_AT)[0])


def has_image(msg: bytes) -> bool:
    """Whether an ``LPC2`` carries its JPEG."""
    return struct.unpack_from("<I", msg, _JN_AT)[0] > 0


def has_lens(msg: bytes) -> bool:
    """Whether an ``LPC2`` can be colored from the video (it has a lens block)."""
    return bool(struct.unpack_from("<I", msg, _FLAGS_AT)[0] & FLAG_LENS)


def strip_image(msg: bytes) -> bytes:
    """An ``LPC2`` without its JPEG (the same message when it has none)."""
    jn = struct.unpack_from("<I", msg, _JN_AT)[0]
    if jn == 0:
        return msg
    out = bytearray(msg[: len(msg) - jn])
    struct.pack_into("<HH", out, _IMAGE_SIZE_AT, 0, 0)
    struct.pack_into("<I", out, _JN_AT, 0)
    return bytes(out)


def restamp_epoch(msg: bytes, epoch: int) -> bytes:
    """An ``LPC2`` with its epoch replaced (the hub owns the epoch)."""
    out = bytearray(msg)
    struct.pack_into("<I", out, _EPOCH_AT, int(epoch) & 0xFFFFFFFF)
    return bytes(out)


class CloudPublisher:
    """Turns depth-camera frames into ``LPC2`` messages (see the module
    docstring). One per scene engine; :meth:`publish` runs on the worker's
    thread as a frame arrives, :meth:`take` hands out each camera's newest
    message (older ones never taken are dropped).

    :attr:`video_slots` are the cameras every viewer colors from the video
    (the hub sets them). Their frames carry a JPEG only when a camera has no
    lens, or at least every :data:`LOOK_IMAGE_S` for the agent."""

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
        self.video_slots: frozenset[str] = frozenset()
        self._steady: dict[str, LiveSteady] = {}
        self._last: dict[str, float] = {}
        self._last_image: dict[str, float] = {}
        self._frames: dict[str, bytes] = {}
        # A camera's newest frame with an image, when a newer one without
        # an image replaced it before it was taken (the agent needs images).
        self._image_frames: dict[str, bytes] = {}
        self._seq = 0
        self.frames = 0
        self.images = 0
        self.last_ms = 0.0

    def set_video(self, slots: Collection[str]) -> None:
        """The cameras every viewer colors from the video."""
        self.video_slots = frozenset(slots)

    def due(self, slot: str, t: float) -> bool:
        """Whether a frame captured at ``t`` should become a cloud: each
        camera at most :data:`MAX_HZ`, and all cameras that sent a cloud in
        the last second together at most :data:`TOTAL_HZ`."""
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
        lens: VideoLens | None = None,
    ) -> bool:
        """Queue a frame from ``slot``'s camera. False when it isn't due yet
        (:data:`MAX_HZ`). ``rgb`` is the image the depth belongs to, pixel for
        pixel; ``cut`` marks the depth pixels where the robot was cut out;
        ``lens`` maps the depth into the camera's video (None: no video)."""
        if not self.due(slot, t):
            return False
        start = time.perf_counter()
        self._last[slot] = t
        grid, Kg = grid_depth(depth, K, self.grid_width)
        cut_grid = None
        if cut is not None:
            cut_grid = grid_depth(np.asarray(cut, np.float32), K, self.grid_width)[0]
            cut_grid = cut_grid > 0.5
        grid = fill_cracks(grid, cut_grid)
        steady = self._steady.setdefault(slot, LiveSteady())
        T_shown, grid = steady.update(T_scene_cam, grid, cut_grid)
        jpeg, size = b"", (0, 0)
        if (
            lens is None
            or slot not in self.video_slots
            or t - self._last_image.get(slot, -np.inf) >= LOOK_IMAGE_S
        ):
            jpeg, size = encode_jpeg(rgb, self.image_width, JPEG_QUALITY)
            self._last_image[slot] = t
            self.images += 1
        self._seq += 1
        held = self._frames.get(slot)
        if not jpeg and held is not None and has_image(held):
            self._image_frames[slot] = held
        elif jpeg:
            self._image_frames.pop(slot, None)
        self._frames[slot] = encode_cloud(
            epoch, self._seq, t, slot, Kg, T_shown, grid, jpeg, size, lens=lens
        )
        self.frames += 1
        self.last_ms = (time.perf_counter() - start) * 1e3
        return True

    def take(self) -> list[bytes]:
        """Each camera's newest message since the last call, oldest first (a
        camera's newest with an image goes ahead of a newer one without)."""
        out = list(self._image_frames.values()) + list(self._frames.values())
        self._image_frames.clear()
        self._frames.clear()
        return out

    def forget(self, slot: str) -> None:
        """Drop what is held for a camera that went away."""
        self._steady.pop(slot, None)
        self._last.pop(slot, None)
        self._last_image.pop(slot, None)
        self._frames.pop(slot, None)
        self._image_frames.pop(slot, None)
