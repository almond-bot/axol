"""The live view: what the head camera sees right now, as a surface.

The fused voxels (:mod:`almond_axol.scene.voxels`) keep history at 2 cm. The
live view adds the newest depth map on top of them as a mesh, colored in the
browser from the head camera's video at full resolution, so text, labels and
edges look as sharp as the camera image.

For each head-camera frame, as soon as it arrives, the worker hands its depth
(the robot's arms cut out, below-floor pixels dropped) and its pose to a
:class:`LivePublisher`. It doesn't wait for the lidar pose at the frame's
time as fusion does (that comes 0.1-0.2 s late): the base pose is the newest
one carried forward at the base's velocity
(:meth:`~almond_axol.scene.history.RobotHistory.base_predict`), so the
surface keeps up with the video it is colored from. The publisher samples the depth onto a small grid (at most :data:`GRID_WIDTH`
columns), and emits two binary messages, both little-endian:

``LVS1``: live view setup (once per camera and grid)::

    b"LVS1" | setup u32 | w u16 | h u16 | fx f32 | fy f32 | cx f32 | cy f32
            | slot 16s | nbytes u32 | zlib(u16 planes)[nbytes]

``fx fy cx cy`` are the grid's rectified pinhole intrinsics (pixels at
``w`` x ``h``, pixel ``(0, 0)`` the centre of the top-left grid cell). The
compressed payload holds two ``h`` x ``w`` u16 planes, ``u`` then ``v``:
where each grid vertex lands in the **raw (unrectified) left eye** of the
streamed video, as a fraction of the eye's width and height times
:data:`UV_SCALE`, from the top-left corner. :data:`UV_NONE` marks a vertex
outside the eye. The streamed video is the sensor's unrectified image
(``zedsrc stream-type=7``) and may be scaled, so fractions are what both
sides agree on. A client showing a side-by-side stereo track takes the
left half (``u / 2``).

``LVF1``: live view frame (each head-camera frame)::

    b"LVF1" | setup u32 | epoch u32 | seq u32 | w u16 | h u16 | t f64
            | m f32[12] | nbytes u32 | zlib(u16 depth)[nbytes]

``setup`` names the ``LVS1`` it uses (a client ignores a frame for a setup
it doesn't hold). ``epoch`` is the scene epoch (the hub restamps it). ``t``
is the capture time (host ``perf_counter`` seconds). ``m`` is the camera
pose in the scene frame, ``T_scene_cam`` (top three rows of the 4x4,
row-major, optical frame: +X right, +Y down, +Z forward), held steady by
:class:`LiveSteady`. The depth is in millimetres along +Z (0: none).

Both u16 payloads are coded before zlib (RFC 1950, a browser's
``DecompressionStream("deflate")``) with the gradient predictor: each value
minus ``left + up - up_left`` (missing neighbours count as 0), modulo 2^16.
Decoding is a running sum along each row, then down each column. On a depth
map that is about 38 KB per 320 x 200 frame instead of 58 KB for plain zlib.

Where the grid's UVs come from
──────────────────────────────
The depth map lives in the camera's rectified left frame, at whatever size
the SDK writes it (960 x 600 at HD1200, the whole eye at SVGA). The grid is
sampled from it with its intrinsics scaled to match (:func:`grid_depth`),
and the UVs are computed from the grid's own intrinsics, so they follow any
map size. ``R_lens_rect`` doesn't depend on the size. A rectified pixel
is a ray; :data:`R_lens_rect` turns it into the left lens's frame (the
rectification rotation, from ``cv2.stereoRectify`` on the factory
``SN<serial>.conf``); the lens's distortion and intrinsics at the capture
resolution then give the raw pixel (:func:`raw_uv_map`). On a recorded ZED X
Mini frame this reproduces the ZED SDK's own rectified image to about 1
pixel at 960 x 600; the rest is a 0.17 degree rotation the SDK's self
calibration adds at open (``EngineOptions.live_align`` can carry it).

Old clients never see these messages: a viewer opts in (``"live": true``).
"""

from __future__ import annotations

import logging
import secrets
import struct
import threading
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .history import pose_distance
from .types import HEAD_SLOT

_logger = logging.getLogger(__name__)

SETUP_MAGIC = b"LVS1"
FRAME_MAGIC = b"LVF1"
GRID_WIDTH = 320
"""Most columns the live view's grid has (320 x 200 for a 16:10 camera)."""
UV_SCALE = 65534
UV_NONE = 0xFFFF
ZLIB_LEVEL = 1
"""zlib level: 1 is three times faster than 6 for 15 % more bytes."""
# Steadying (see LiveSteady): a camera whose pose is within this (m, rad) of
# where its held depth began stands still, and its depth is steadied.
STILL_M = 0.003
STILL_RAD = 0.0026
# A grid depth within this of the held one (m) is averaged into it, with
# this weight; a larger change (something moved) replaces it.
STEADY_DEPTH_M = 0.03
STEADY_DEPTH_WEIGHT = 0.3
# A grid cell that loses its depth (the depth map's own gaps, the floor
# guard) keeps the held one for this many frames (about half a second), unless
# the camera moved more than STEADY_HOLD_M since the held depth began: beside
# something's edge the held depth is then what is behind it.
STEADY_HOLD_FRAMES = 8
STEADY_HOLD_M = 0.0005
# A cell without depth whose neighbours agree within this share of their
# depth takes their median (hairline cracks on one surface), at least this
# many of its 8 neighbours having depth.
CRACK_REL = 0.03
CRACK_NEIGHBOURS = 5
CRACK_PASSES = 2

_SETUP = struct.Struct("<4sIHH4f16sI")
_FRAME = struct.Struct("<4sIIIHHd12fI")
SETUP_HEADER = _SETUP.size  # 48
FRAME_HEADER = _FRAME.size  # 80
_EPOCH_AT = 8


@dataclass(frozen=True, eq=False)
class LiveSetup:
    """A decoded ``LVS1``: the grid and where each vertex lands in the video."""

    setup: int
    slot: str
    width: int
    height: int
    K: tuple[float, float, float, float]
    uv: np.ndarray
    """``[h, w, 2]`` float32 fractions of the raw left eye; NaN: outside it."""


@dataclass(frozen=True, eq=False)
class LiveFrame:
    """A decoded ``LVF1``."""

    setup: int
    epoch: int
    seq: int
    t: float
    T_scene_cam: np.ndarray
    """4x4 float64."""
    depth: np.ndarray
    """``[h, w]`` float32 metres, 0: none."""


# -- coding ---------------------------------------------------------------------


def gradient_encode(a: np.ndarray) -> np.ndarray:
    """u16 residuals of the gradient predictor (``left + up - up_left``)."""
    x = np.asarray(a, np.int64)
    r = x.copy()
    r[:, 1:] -= x[:, :-1]
    r[1:, :] -= x[:-1, :]
    r[1:, 1:] += x[:-1, :-1]
    return (r & 0xFFFF).astype("<u2")


def gradient_decode(r: np.ndarray) -> np.ndarray:
    """Inverse of :func:`gradient_encode`: a 2-D running sum, modulo 2^16."""
    x = np.cumsum(np.asarray(r, np.int64), axis=1)
    x = np.cumsum(x, axis=0)
    return (x & 0xFFFF).astype(np.uint16)


def _pack_planes(planes: list[np.ndarray]) -> bytes:
    raw = b"".join(gradient_encode(p).tobytes() for p in planes)
    return zlib.compress(raw, ZLIB_LEVEL)


def _unpack_planes(data: bytes, count: int, h: int, w: int) -> list[np.ndarray]:
    raw = zlib.decompress(data)
    if len(raw) != count * h * w * 2:
        raise ValueError("live view payload has the wrong size")
    flat = np.frombuffer(raw, "<u2").reshape(count, h, w)
    return [gradient_decode(p) for p in flat]


def depth_to_mm(depth: np.ndarray) -> np.ndarray:
    """Metres to u16 millimetres (0: none; clipped to 65.535 m)."""
    d = np.asarray(depth, np.float64)
    mm = np.where(np.isfinite(d) & (d > 0), np.round(d * 1000.0), 0.0)
    return np.clip(mm, 0, 0xFFFF).astype(np.uint16)


def encode_setup(
    setup: int,
    slot: str,
    K: tuple[float, float, float, float],
    uv: np.ndarray,
) -> bytes:
    """An ``LVS1`` message. ``uv`` is ``[h, w, 2]`` fractions (NaN: outside)."""
    uv = np.asarray(uv, np.float64)
    h, w = uv.shape[:2]
    ok = np.all(np.isfinite(uv), axis=2) & np.all((uv >= 0) & (uv <= 1), axis=2)
    q = np.where(ok[..., None], np.round(np.nan_to_num(uv) * UV_SCALE), UV_NONE)
    q = q.astype(np.uint16)
    payload = _pack_planes([q[..., 0], q[..., 1]])
    name = slot.encode("utf-8")[:16]
    head = _SETUP.pack(
        SETUP_MAGIC, int(setup) & 0xFFFFFFFF, w, h, *(float(v) for v in K), name,
        len(payload),
    )  # fmt: skip
    return head + payload


def decode_setup(buf: bytes | bytearray | memoryview) -> LiveSetup:
    buf = bytes(buf)
    if len(buf) < SETUP_HEADER or buf[:4] != SETUP_MAGIC:
        raise ValueError("not a live view setup")
    _m, setup, w, h, fx, fy, cx, cy, name, n = _SETUP.unpack_from(buf)
    if len(buf) != SETUP_HEADER + n:
        raise ValueError("live view setup has the wrong length")
    u, v = _unpack_planes(buf[SETUP_HEADER:], 2, h, w)
    uv = np.stack([u, v], axis=2).astype(np.float32) / UV_SCALE
    none = (u == UV_NONE) | (v == UV_NONE)
    uv[none] = np.nan
    return LiveSetup(
        setup, name.rstrip(b"\0").decode("utf-8"), w, h, (fx, fy, cx, cy), uv
    )


def encode_frame(
    setup: int,
    epoch: int,
    seq: int,
    t: float,
    T_scene_cam: np.ndarray,
    depth: np.ndarray,
) -> bytes:
    """An ``LVF1`` message from depth in metres (0 or NaN: none)."""
    mm = depth_to_mm(depth)
    h, w = mm.shape
    payload = _pack_planes([mm])
    m = np.asarray(T_scene_cam, np.float64)[:3, :4].reshape(-1)
    head = _FRAME.pack(
        FRAME_MAGIC, int(setup) & 0xFFFFFFFF, int(epoch) & 0xFFFFFFFF,
        int(seq) & 0xFFFFFFFF, w, h, float(t), *(float(v) for v in m), len(payload),
    )  # fmt: skip
    return head + payload


def decode_frame(buf: bytes | bytearray | memoryview) -> LiveFrame:
    buf = bytes(buf)
    if len(buf) < FRAME_HEADER or buf[:4] != FRAME_MAGIC:
        raise ValueError("not a live view frame")
    _m, setup, epoch, seq, w, h, t, *rest = _FRAME.unpack_from(buf)
    m, n = rest[:12], rest[12]
    if len(buf) != FRAME_HEADER + n:
        raise ValueError("live view frame has the wrong length")
    (mm,) = _unpack_planes(buf[FRAME_HEADER:], 1, h, w)
    T = np.eye(4)
    T[:3, :4] = np.asarray(m, np.float64).reshape(3, 4)
    return LiveFrame(setup, epoch, seq, t, T, mm.astype(np.float32) / 1000.0)


def message_kind(buf: bytes | bytearray | memoryview) -> str | None:
    """``"setup"``, ``"frame"`` or None for anything else."""
    head = bytes(buf[:4])
    if head == SETUP_MAGIC:
        return "setup"
    if head == FRAME_MAGIC:
        return "frame"
    return None


def restamp_epoch(msg: bytes, epoch: int) -> bytes:
    """An ``LVF1`` with its epoch replaced (the hub owns the epoch)."""
    out = bytearray(msg)
    struct.pack_into("<I", out, _EPOCH_AT, int(epoch) & 0xFFFFFFFF)
    return bytes(out)


def frame_time(msg: bytes) -> float:
    """The capture time of an ``LVF1`` (host ``perf_counter`` seconds)."""
    return float(struct.unpack_from("<d", msg, 20)[0])


def frame_setup(msg: bytes) -> int:
    return int(struct.unpack_from("<I", msg, 4)[0])


def setup_id(msg: bytes) -> int:
    return int(struct.unpack_from("<I", msg, 4)[0])


def setup_slot(msg: bytes) -> str:
    raw = msg[28:44]
    return raw.rstrip(b"\0").decode("utf-8", "replace")


# -- geometry -------------------------------------------------------------------


def grid_depth(
    depth: np.ndarray,
    K: tuple[float, float, float, float],
    max_width: int = GRID_WIDTH,
) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """``depth`` sampled onto a grid at most ``max_width`` wide, and its K.

    Nearest sampling (no blending across a depth edge). Grid cell ``(x, y)``
    sits at the same place in the image as before, so K scales like a
    resize: ``c' = (c + 0.5) * s - 0.5``.
    """
    d = np.asarray(depth, np.float32)
    h, w = d.shape
    fx, fy, cx, cy = (float(v) for v in K)
    if w <= max_width:
        return d, (fx, fy, cx, cy)
    gw = int(max_width)
    gh = max(1, int(round(h * gw / w)))
    xs = np.minimum(((np.arange(gw) + 0.5) * w / gw).astype(np.int64), w - 1)
    ys = np.minimum(((np.arange(gh) + 0.5) * h / gh).astype(np.int64), h - 1)
    sx, sy = gw / w, gh / h
    Kg = (fx * sx, fy * sy, (cx + 0.5) * sx - 0.5, (cy + 0.5) * sy - 0.5)
    return np.ascontiguousarray(d[ys][:, xs]), Kg


def fill_cracks(grid: np.ndarray, keep_empty: np.ndarray | None = None) -> np.ndarray:
    """``grid`` with hairline gaps on a surface filled (a new array).

    A cell without depth takes the median of its 8 neighbours when at least
    ``CRACK_NEIGHBOURS`` of them have depth and they agree within
    ``CRACK_REL``: the gap sits inside one surface, not on a depth step.
    ``CRACK_PASSES`` passes close gaps a few cells wide. Cells in
    ``keep_empty`` (the robot, cut out) stay empty.

    Only the gaps are looked at: the neighbour counts are a few byte adds
    over the grid, and the medians are taken for the candidate gaps alone,
    several times faster than a median filter over every cell.
    """
    out = np.asarray(grid, np.float32).copy()
    h, w = out.shape
    if h < 3 or w < 3:
        return out
    pw = w + 2
    # The 8 neighbours' offsets in the padded grid, flattened.
    offs = np.array(
        [dy * pw + dx for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx],
        np.int64,
    )
    for _ in range(CRACK_PASSES):
        pad = np.pad(out, 1)
        has = (pad > 0).view(np.uint8)
        count = np.zeros((h, w), np.uint8)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy or dx:
                    count += has[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
        hole = (out <= 0) & (count >= CRACK_NEIGHBOURS)
        if keep_empty is not None:
            hole &= ~keep_empty
        idx = np.flatnonzero(hole)
        if not idx.size:
            break
        r, c = np.divmod(idx, w)
        vals = pad.ravel()[((r + 1) * pw + (c + 1))[:, None] + offs[None, :]]
        # Sorted with the cells without depth last: the median is the middle
        # of each row's first ``n``.
        vals = np.sort(np.where(vals > 0, vals, np.float32(np.inf)), axis=1)
        n = np.count_nonzero(np.isfinite(vals), axis=1)
        rows = np.arange(len(idx))
        lo = vals[:, 0]
        hi = vals[rows, n - 1]
        a = vals[rows, (n - 1) // 2]
        b = vals[rows, n // 2]
        mid = np.where(a == b, a, (a + b) / np.float32(2.0))
        ok = (hi - lo) <= np.float32(CRACK_REL) * mid
        out.flat[idx[ok]] = mid[ok]
    return out


def raw_uv_map(
    K_rect: tuple[float, float, float, float],
    size: tuple[int, int],
    lens: Any,
    R_lens_rect: np.ndarray,
) -> np.ndarray:
    """Where each rectified pixel of a ``size`` grid lands in the raw left eye.

    ``lens`` is the raw left lens (:class:`~almond_axol.scene.zed_lens.
    CameraIntrinsics` at the capture resolution, with its distortion).
    ``R_lens_rect`` rotates rectified-frame rays into the lens's frame.
    Returns ``[h, w, 2]`` float32 fractions of the lens image's width and
    height, NaN where the ray leaves the image (or the lens model folds back).
    """
    import cv2  # noqa: PLC0415

    from .zed_lens import max_valid_r2  # noqa: PLC0415

    w, h = int(size[0]), int(size[1])
    fx, fy, cx, cy = (float(v) for v in K_rect)
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    rays = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u)], axis=-1)
    with np.errstate(all="ignore"):
        rays = rays.reshape(-1, 3) @ np.asarray(R_lens_rect, np.float64).T
    z = rays[:, 2]
    front = z > 1e-6
    xn = np.where(front, rays[:, 0] / np.where(front, z, 1.0), 0.0)
    yn = np.where(front, rays[:, 1] / np.where(front, z, 1.0), 0.0)
    dist = tuple(float(c) for c in lens.dist)
    inside = front & (xn * xn + yn * yn <= max_valid_r2(dist))
    k = np.array(
        [[lens.fx, 0.0, lens.cx], [0.0, lens.fy, lens.cy], [0.0, 0.0, 1.0]], np.float64
    )
    pts = np.stack([xn, yn, np.ones_like(xn)], axis=1).reshape(-1, 1, 3)
    proj, _ = cv2.projectPoints(
        pts, np.zeros(3), np.zeros(3), k, np.asarray(dist, np.float64)
    )
    proj = proj.reshape(-1, 2)
    uv = np.empty_like(proj)
    uv[:, 0] = (proj[:, 0] + 0.5) / lens.width
    uv[:, 1] = (proj[:, 1] + 0.5) / lens.height
    inside &= np.all((uv >= 0.0) & (uv <= 1.0), axis=1)
    uv[~inside] = np.nan
    return uv.reshape(h, w, 2).astype(np.float32)


def ideal_uv_map(size: tuple[int, int]) -> np.ndarray:
    """UVs for a camera whose video is its rectified image (simulated cameras)."""
    w, h = int(size[0]), int(size[1])
    u, v = np.meshgrid((np.arange(w) + 0.5) / w, (np.arange(h) + 0.5) / h)
    return np.stack([u, v], axis=-1).astype(np.float32)


def _stereo_extrinsics(
    serial: int, resolution: str, directory: Path | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """``(R, T)`` of the right eye from ``SN<serial>.conf``: ``x_r = R x_l + T`` (m).

    Missing rotation or offset keys count as zero (old files lack some).
    """
    import configparser  # noqa: PLC0415

    import cv2  # noqa: PLC0415

    from .zed_lens import (  # noqa: PLC0415
        ZED_SECTIONS,
        ZED_SETTINGS_DIR,
        CalibrationError,
    )

    path = (directory or ZED_SETTINGS_DIR) / f"SN{int(serial)}.conf"
    parser = configparser.ConfigParser()
    try:
        parser.read_string(path.read_text())
    except configparser.Error as exc:
        raise CalibrationError(
            "The head camera's calibration file is damaged."
        ) from exc
    if not parser.has_section("STEREO") or "baseline" not in parser["STEREO"]:
        raise CalibrationError(
            "The head camera's calibration file has no stereo section."
        )
    st = parser["STEREO"]

    def get(key: str, bare: bool = False) -> float:
        names = [f"{key}_{n}" for n in ZED_SECTIONS.get(resolution, (resolution,))]
        if bare:
            names.append(key)
        for k in names:
            if k.lower() in st:
                return float(st[k.lower()])
        return 0.0

    rvec = np.array([get("RX"), get("CV"), get("RZ")], np.float64)
    right_mm = np.array([float(st["baseline"]), get("TY", True), get("TZ", True)])
    R, _ = cv2.Rodrigues(rvec)
    return R, -(R @ right_mm) / 1000.0


def rectification_rotation(
    serial: int,
    resolution: str,
    calib_dir: Path | None = None,
    align: Any = None,
) -> tuple[Any, np.ndarray]:
    """``(left lens, R_lens_rect)`` from ``SN<serial>.conf``.

    ``R_lens_rect`` is OpenCV's left rectification rotation (``R1`` of
    ``cv2.stereoRectify``) transposed. It depends on the lenses and the
    eyes' extrinsics only, not on the size of the rectified image, so it
    holds for any depth map size. ``align`` is an extra rotation vector
    (rad) the rectified frame is turned by (the ZED SDK's self calibration),
    as :func:`fit_alignment` returns. Raises
    :class:`~almond_axol.scene.zed_lens.CalibrationError` or ``OSError``
    when the file can't be read.
    """
    import cv2  # noqa: PLC0415

    from .zed_lens import ZED_DIMS, read_zed_intrinsics  # noqa: PLC0415

    folder = Path(calib_dir) if calib_dir else None
    left = read_zed_intrinsics(serial, resolution, "left", folder)
    right = read_zed_intrinsics(serial, resolution, "right", folder)
    if not left.width:
        w, h = ZED_DIMS[resolution]
        left = type(left)(w, h, left.fx, left.fy, left.cx, left.cy, left.dist)
        right = type(right)(w, h, right.fx, right.fy, right.cx, right.cy, right.dist)
    R_lr, T_lr = _stereo_extrinsics(serial, resolution, folder)

    def cv_lens(lens: Any) -> tuple[np.ndarray, np.ndarray]:
        k = np.array(
            [[lens.fx, 0.0, lens.cx], [0.0, lens.fy, lens.cy], [0.0, 0.0, 1.0]]
        )
        return k, np.array(lens.dist, np.float64)

    k1, d1 = cv_lens(left)
    k2, d2 = cv_lens(right)
    r1, *_ = cv2.stereoRectify(
        k1,
        d1,
        k2,
        d2,
        (left.width, left.height),
        R_lr,
        T_lr,
        flags=cv2.CALIB_ZERO_DISPARITY,
        alpha=0,
    )
    R = np.asarray(r1, np.float64).T
    if align is not None:
        fix, _ = cv2.Rodrigues(np.asarray(align, np.float64).reshape(3, 1))
        R = R @ fix.T
    return left, R


def fit_alignment(
    rect: np.ndarray,
    raw: np.ndarray,
    K_rect: tuple[float, float, float, float],
    lens: Any,
    R_lens_rect: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    """The extra rotation that best maps ``raw`` onto ``rect``.

    ``rect`` is the ZED SDK's rectified left image, ``raw`` the unrectified
    left image of the same exposure (both gray or BGR, any size: ``K_rect`` is
    at ``rect``'s size, ``lens`` at ``raw``'s). Returns ``(rotvec, before,
    after)``: the rotation vector to pass as ``align`` and the mean absolute
    gray difference before and after. A tool for checking a robot, not for
    the live path.
    """
    import cv2  # noqa: PLC0415
    from scipy.optimize import minimize  # noqa: PLC0415

    def gray(im: np.ndarray) -> np.ndarray:
        im = np.asarray(im)
        if im.ndim == 3:
            im = cv2.cvtColor(im[..., :3], cv2.COLOR_BGR2GRAY)
        return im.astype(np.float32)

    ref = gray(rect)
    src = gray(raw)
    h, w = ref.shape
    m = np.zeros((h, w), bool)
    b = max(4, w // 24)
    m[b:-b, b:-b] = True
    sx, sy = src.shape[1] / lens.width, src.shape[0] / lens.height
    k = np.array(
        [
            [lens.fx * sx, 0.0, (lens.cx + 0.5) * sx - 0.5],
            [0.0, lens.fy * sy, (lens.cy + 0.5) * sy - 0.5],
            [0.0, 0.0, 1.0],
        ]
    )
    d = np.asarray(lens.dist, np.float64)
    fx, fy, cx, cy = K_rect
    P = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])
    refb = cv2.GaussianBlur(ref, (0, 0), 1.0)

    def warp(vec: np.ndarray) -> np.ndarray:
        fix, _ = cv2.Rodrigues(np.asarray(vec, np.float64).reshape(3, 1))
        R = (np.asarray(R_lens_rect) @ fix.T).T
        mx, my = cv2.initUndistortRectifyMap(k, d, R, P, (w, h), cv2.CV_32FC1)
        return cv2.remap(src, mx, my, cv2.INTER_LINEAR)

    def cost(vec: np.ndarray) -> float:
        out = cv2.GaussianBlur(warp(vec), (0, 0), 1.0)
        return float(((refb - out)[m] ** 2).mean())

    res = minimize(
        cost,
        np.zeros(3),
        method="Nelder-Mead",
        options={
            "xatol": 1e-6,
            "fatol": 1e-4,
            "initial_simplex": np.vstack([np.zeros(3), np.eye(3) * 2e-3]),
        },
    )
    before = float(np.abs(ref - warp(np.zeros(3)))[m].mean())
    after = float(np.abs(ref - warp(res.x))[m].mean())
    return np.asarray(res.x, np.float64), before, after


# -- the worker side --------------------------------------------------------------


class LiveSteady:
    """Steadies one camera's live depth while the camera stands still.

    The pose is shown as it comes: the base pose is already steadied
    (:mod:`almond_axol.scene.base_filter`). Each frame's depth has its own
    noise, so while the camera stands still (its pose is within ``still_m`` /
    ``still_rad`` of where it was when it last started over), grid depths that
    agree with the held ones within ``STEADY_DEPTH_M`` are averaged, and a
    cell that loses its depth keeps the held one for ``STEADY_HOLD_FRAMES``
    frames, so the surface doesn't blink where the depth map's gaps come and
    go (except where ``cut`` says the robot now is). Once the camera moves,
    each cell looks at another spot, so a moving camera's depth is shown as
    it comes. That is measured from where the held depth began, not from the
    frame before: a wrist camera going down to a part at 2 cm/s moves 2 mm a
    frame, and the held cells round the part put it 1.5 cm off.
    """

    def __init__(self, still_m: float = STILL_M, still_rad: float = STILL_RAD) -> None:
        self.still_m = float(still_m)
        self.still_rad = float(still_rad)
        self.T: np.ndarray | None = None
        self.since: np.ndarray | None = None
        """The pose the held depth began at."""
        self.depth: np.ndarray | None = None
        self.age: np.ndarray | None = None

    def _restart(
        self, T: np.ndarray, grid: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        self.T, self.depth = T.copy(), grid.astype(np.float32, copy=True)
        self.since = self.T
        self.age = np.zeros(grid.shape, np.uint8)
        return self.T, self.depth

    def update(
        self,
        T_scene_cam: np.ndarray,
        grid: np.ndarray,
        cut: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        T = np.asarray(T_scene_cam, float)
        if (
            self.since is None
            or self.depth is None
            or self.age is None
            or self.depth.shape != grid.shape
        ):
            return self._restart(T, grid)
        lin, ang = pose_distance(self.since, T)
        if lin > self.still_m or ang > self.still_rad:
            return self._restart(T, grid)
        self.T = T.copy()
        held = self.depth
        new = np.asarray(grid, np.float32)
        near = (held > 0) & (new > 0) & (np.abs(new - held) < STEADY_DEPTH_M)
        out = new.copy()
        out[near] = held[near] + STEADY_DEPTH_WEIGHT * (new[near] - held[near])
        keep = (new <= 0) & (held > 0) & (self.age < STEADY_HOLD_FRAMES)
        if lin > STEADY_HOLD_M:
            keep[:] = False
        if cut is not None:
            keep &= ~cut
        out[keep] = held[keep]
        self.age = np.where(keep, self.age + 1, 0).astype(np.uint8)
        self.depth = out
        return self.T, self.depth


@dataclass
class _Setup:
    key: tuple[Any, ...]
    setup: int
    msg: bytes


class LivePublisher:
    """Turns fused frames into live view messages (see the module docstring).

    One per scene engine. :meth:`publish` runs on the camera's thread as a
    frame arrives; :meth:`take` hands out what is new: a setup message when a
    camera's grid changes, then that camera's newest frame (older ones that
    were never taken are dropped). :meth:`take` may run on another thread
    than :meth:`publish`; a camera's frames come from one thread at a time.
    """

    def __init__(
        self,
        *,
        calib_dir: str | Path | None = None,
        max_width: int = GRID_WIDTH,
        slots: tuple[str, ...] = (HEAD_SLOT,),
        align: Any = None,
    ) -> None:
        self.calib_dir = Path(calib_dir) if calib_dir else None
        self.max_width = int(max_width)
        self.slots = tuple(slots)
        self.align = None if align is None else tuple(float(v) for v in align)
        self._setups: dict[str, _Setup] = {}
        self._failed: dict[str, tuple[Any, ...]] = {}
        self._new_setups: dict[str, bytes] = {}
        self._frames: dict[str, bytes] = {}
        # Setup ids start at a random point, so a restarted worker's ids
        # don't name a setup a viewer still holds from before.
        self._next_id = secrets.randbits(30) + 1
        self._seq = 0
        self.frames = 0
        self._steady: dict[str, LiveSteady] = {}
        # Held while the messages waiting for take() change.
        self._lock = threading.Lock()

    def publish(
        self,
        spec: Any,
        depth: np.ndarray,
        K: tuple[float, float, float, float],
        T_scene_cam: np.ndarray,
        t: float,
        epoch: int,
        cut: np.ndarray | None = None,
    ) -> bool:
        """Queue a frame from ``spec``'s camera. False when it has no live view.

        ``cut``: the depth map's pixels where the robot was cut out (they stay
        empty; other gaps may be filled from the frames before).
        """
        if spec.slot not in self.slots:
            return False
        grid, Kg = grid_depth(depth, K, self.max_width)
        setup = self._setup_for(spec, Kg, (grid.shape[1], grid.shape[0]))
        if setup is None:
            return False
        cut_grid = None
        if cut is not None:
            cut_grid = grid_depth(np.asarray(cut, np.float32), K, self.max_width)[0]
            cut_grid = cut_grid > 0.5
        grid = fill_cracks(grid, cut_grid)
        steady = self._steady.setdefault(spec.slot, LiveSteady())
        T_shown, grid = steady.update(T_scene_cam, grid, cut_grid)
        with self._lock:
            self._seq += 1
            seq = self._seq
        msg = encode_frame(setup.setup, epoch, seq, t, T_shown, grid)
        with self._lock:
            if self._setups.get(spec.slot) is setup:
                self._frames[spec.slot] = msg
            self.frames += 1
        return True

    def _setup_for(
        self, spec: Any, K: tuple[float, float, float, float], size: tuple[int, int]
    ) -> _Setup | None:
        key = (
            spec.slot,
            spec.kind,
            int(spec.serial),
            spec.calib_resolution,
            tuple(round(float(v), 3) for v in K),
            size,
            self.align,
        )
        held = self._setups.get(spec.slot)
        if held is not None and held.key == key:
            return held
        if self._failed.get(spec.slot) == key:
            return None
        try:
            uv = self._uv_for(spec, K, size)
        except Exception as exc:  # noqa: BLE001 - no live view for this camera
            _logger.warning("scene: no live view for %s: %s", spec.slot, exc)
            self._failed[spec.slot] = key
            return None
        setup = self._next_id
        self._next_id = (self._next_id % 0x7FFFFFFF) + 1
        made = _Setup(key, setup, encode_setup(setup, spec.slot, K, uv))
        with self._lock:
            self._setups[spec.slot] = made
            self._new_setups[spec.slot] = made.msg
            self._frames.pop(spec.slot, None)
        return made

    def _uv_for(
        self, spec: Any, K: tuple[float, float, float, float], size: tuple[int, int]
    ) -> np.ndarray:
        if spec.kind == "sim":
            return ideal_uv_map(size)
        lens, R = rectification_rotation(
            int(spec.serial), spec.calib_resolution, self.calib_dir, self.align
        )
        return raw_uv_map(K, size, lens, R)

    def take(self) -> list[bytes]:
        """New setups first, then each camera's newest frame."""
        with self._lock:
            out = list(self._new_setups.values()) + list(self._frames.values())
            self._new_setups.clear()
            self._frames.clear()
        return out

    def setups(self) -> list[bytes]:
        """Every camera's current setup (for a restarted hub)."""
        with self._lock:
            return [s.msg for s in self._setups.values()]
