"""Captured views: camera-quality keyframes kept alongside the fused scene.

The voxel scene (:mod:`almond_axol.scene.voxels`) keeps everything the cameras
saw, but at 2 cm with averaged color. A captured view keeps one depth camera's
frame as it was: its depth on a grid at most :data:`GRID_WIDTH` columns wide
and its color image at up to :data:`IMAGE_WIDTH` columns, as JPEG. A viewer
draws it as points in the camera's colors, as it draws the live point clouds
(:mod:`almond_axol.scene.clouds`), so what a camera saw stays on screen after
it looks away: what a wrist camera saw during a scan, for one. The voxels stay
underneath as the fallback where no view covers, and remain what picking and
obstacles use.

The worker hands every fused frame (the robot cut out, below-floor pixels
dropped) to a :class:`ViewKeeper`, which decides on the worker's fusion thread:

* **Add.** A steady camera (slower than :data:`STEADY_MPS` and
  :data:`STEADY_RADPS`) whose pose is farther than :data:`NEAR_M` or
  :data:`NEAR_RAD` from every kept view becomes a new view, at most once per
  :data:`MIN_GAP_S` per camera.
* **Refresh.** A camera parked near its own view (or another camera's)
  takes a new one once all the views near it are :data:`REFRESH_S` old. The
  new view replaces the camera's own older ones there, so moved objects show
  where they are now.
* **Overlap.** Where a new view sees an older view's surface, the older
  view's tiles (:data:`TILE` grid cells square) are hidden, unless the older
  view is more than :data:`SHARPER` times sharper there (a wrist camera close
  up). The new view's tiles are hidden where an older, much sharper view
  shows the same surface.
* **Staleness.** Every :data:`CHECK_S`, the sample points of up to
  :data:`CHECK_VIEWS` views (in turn) are looked up in the fused scene. A sample whose cell was shown once and has since been
  carved away (the cameras saw through it) is gone; a tile with
  :data:`CARVE_SHARE` of its samples gone is hidden for good. Each tile's
  ``seen`` follows the newest ``seen`` of its cells, so **Scene age** treats a
  view like the voxels under it.
* **Bounds.** A view with less than :data:`KEEP_SHARE` of its tiles still
  shown is dropped. Past :data:`MAX_VIEWS` views or :data:`MAX_BYTES` of
  messages, the view with the fewest shown tiles goes (the oldest on a tie).

Messages (little-endian), both sent only to a viewer that asks for views
(``"views": true``):

``CVW1``: a view::

    b"CVW1" | id u32 | epoch u32 | t f32 | w u16 | h u16 | tile u16
            | iw u16 | ih u16 | pad u16 | fx fy cx cy f32 | m f32[12]
            | slot 16s | dn u32 | jn u32 | tn u32
            | zlib(u16 depth)[dn] | jpeg[jn] | tiles u16[tn]

``t`` is the capture time in seconds since the scene's session started (the
clock SCN1 ``seen`` counts in). ``w`` x ``h`` is the depth grid and ``K`` its
rectified pinhole intrinsics (grid pixel ``(0, 0)`` is the centre of the
top-left cell, as in :mod:`almond_axol.scene.live`). The depth payload is the
live view's: millimetres along +Z (0: none), gradient-coded and zlib'd. The
JPEG is ``iw`` x ``ih`` and covers the same field of view: grid vertex
``(x, y)`` takes its color at ``((x + 0.5) / w, (y + 0.5) / h)`` of the
image, from the top left. ``m`` is ``T_scene_cam`` (top three rows of the
4x4, row-major, optical frame). The tiles cover the grid in rows of
``ceil(w / tile)``; each is the whole seconds since the session started its
surface was last seen (saturating at ``0xFFFE``), or :data:`SEEN_HIDDEN` for
a tile not to draw.

``CVU1``: an update::

    b"CVU1" | id u32 | epoch u32 | flags u32 | n u32 | tiles u16[n]

New tile states for view ``id``. :data:`FLAG_DROP` drops the view (``n``
is 0). :data:`FLAG_CLEAR` with ``id`` 0 drops every view.

``epoch`` is the scene epoch (the hub restamps it): a client drops views of
any other epoch.

:meth:`ViewKeeper.coverage` answers which points no view has seen, for
scans that fill the gaps.
"""

from __future__ import annotations

import math
import struct
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from .history import pose_distance
from .live import _pack_planes, _unpack_planes, depth_to_mm, grid_depth

VIEW_MAGIC = b"CVW1"
UPDATE_MAGIC = b"CVU1"
GRID_WIDTH = 480
"""Most depth grid columns a view has (480 x 300 for a 16:10 camera), as a
live point cloud's."""
IMAGE_WIDTH = 960
"""Most color image columns a view has."""
JPEG_QUALITY = 85
TILE = 16
"""Grid cells per tile side: the unit a view is hidden in."""
SAMPLE_STRIDE = 4
"""Grid cells between a view's sample points (4 x 4 per tile)."""
MAX_VIEWS = 24
MAX_BYTES = 8_000_000
# Two poses closer than this (m, rad) see the same area the same way.
NEAR_M = 0.12
NEAR_RAD = math.radians(12.0)
REFRESH_S = 4.0
MIN_GAP_S = 0.5
# A camera slower than this (m/s, rad/s) is steady enough to keep a view of.
STEADY_MPS = 0.05
STEADY_RADPS = 0.15
# A frame with depth on less than this share of its grid isn't kept.
MIN_VALID = 0.15
# A point is on a view's surface when within this of its depth (m, share).
COVER_M = 0.03
COVER_FRAC = 0.03
COVER_SHARE = 0.7
CARVE_SHARE = 0.4
CARVE_MIN = 2
SHARPER = 2.0
KEEP_SHARE = 0.1
CHECK_S = 0.5
CHECK_VIEWS = 6
"""Most views one check looks up, so its cost stays bounded."""
RESEND_SEEN_S = 3
SEEN_HIDDEN = 0xFFFF
SEEN_MAX = 0xFFFE
FLAG_DROP = 1
FLAG_CLEAR = 2

_VIEW = struct.Struct("<4sIIfHHHHHH4f12f16sIII")
_UPDATE = struct.Struct("<4sIIII")
VIEW_HEADER = _VIEW.size  # 120
UPDATE_HEADER = _UPDATE.size  # 20
_EPOCH_AT = 8


@dataclass(frozen=True, eq=False)
class ViewMessage:
    """A decoded ``CVW1``."""

    id: int
    epoch: int
    t: float
    slot: str
    K: tuple[float, float, float, float]
    T_scene_cam: np.ndarray
    depth: np.ndarray
    """``[h, w]`` float32 metres, 0: none."""
    jpeg: bytes
    image_size: tuple[int, int]
    tile: int
    tiles: np.ndarray
    """u16 per tile (see the module docstring)."""


@dataclass(frozen=True, eq=False)
class UpdateMessage:
    """A decoded ``CVU1``."""

    id: int
    epoch: int
    flags: int
    tiles: np.ndarray


def tile_grid(w: int, h: int, tile: int = TILE) -> tuple[int, int]:
    """Tiles across and down a ``w`` x ``h`` grid."""
    return -(-int(w) // tile), -(-int(h) // tile)


def encode_view(
    view_id: int,
    epoch: int,
    t: float,
    slot: str,
    K: tuple[float, float, float, float],
    T_scene_cam: np.ndarray,
    depth: np.ndarray,
    jpeg: bytes,
    image_size: tuple[int, int],
    tiles: np.ndarray,
    tile: int = TILE,
) -> bytes:
    """A ``CVW1`` message from depth in metres and an encoded JPEG."""
    mm = depth_to_mm(depth)
    h, w = mm.shape
    payload = _pack_planes([mm])
    m = np.asarray(T_scene_cam, np.float64)[:3, :4].reshape(-1)
    states = np.asarray(tiles, "<u2")
    if states.size != np.prod(tile_grid(w, h, tile)):
        raise ValueError("a view needs one state per tile")
    head = _VIEW.pack(
        VIEW_MAGIC, int(view_id) & 0xFFFFFFFF, int(epoch) & 0xFFFFFFFF, float(t),
        w, h, int(tile), int(image_size[0]), int(image_size[1]), 0,
        *(float(v) for v in K), *(float(v) for v in m),
        slot.encode("utf-8")[:16], len(payload), len(jpeg), int(states.size),
    )  # fmt: skip
    return head + payload + bytes(jpeg) + states.tobytes()


def decode_view(buf: bytes | bytearray | memoryview) -> ViewMessage:
    buf = bytes(buf)
    if len(buf) < VIEW_HEADER or buf[:4] != VIEW_MAGIC:
        raise ValueError("not a captured view")
    f = _VIEW.unpack_from(buf)
    view_id, epoch, t, w, h, tile, iw, ih = f[1:9]
    K = tuple(f[10:14])
    m = f[14:26]
    slot = f[26].rstrip(b"\0").decode("utf-8")
    dn, jn, tn = f[27:30]
    if len(buf) != VIEW_HEADER + dn + jn + 2 * tn:
        raise ValueError("captured view has the wrong length")
    if tn != int(np.prod(tile_grid(w, h, tile))):
        raise ValueError("captured view has the wrong tile count")
    a = VIEW_HEADER
    (mm,) = _unpack_planes(buf[a : a + dn], 1, h, w)
    jpeg = buf[a + dn : a + dn + jn]
    tiles = np.frombuffer(buf[a + dn + jn :], "<u2").copy()
    T = np.eye(4)
    T[:3, :4] = np.asarray(m, np.float64).reshape(3, 4)
    return ViewMessage(
        view_id, epoch, t, slot, K, T, mm.astype(np.float32) / 1000.0,  # type: ignore[arg-type]
        jpeg, (iw, ih), tile, tiles,
    )  # fmt: skip


def encode_update(
    view_id: int, epoch: int, tiles: np.ndarray | None = None, flags: int = 0
) -> bytes:
    """A ``CVU1`` message: new tile states, or a drop or clear (``flags``)."""
    states = np.zeros(0, "<u2") if tiles is None else np.asarray(tiles, "<u2")
    head = _UPDATE.pack(
        UPDATE_MAGIC, int(view_id) & 0xFFFFFFFF, int(epoch) & 0xFFFFFFFF,
        int(flags), int(states.size),
    )  # fmt: skip
    return head + states.tobytes()


def decode_update(buf: bytes | bytearray | memoryview) -> UpdateMessage:
    buf = bytes(buf)
    if len(buf) < UPDATE_HEADER or buf[:4] != UPDATE_MAGIC:
        raise ValueError("not a view update")
    _m, view_id, epoch, flags, n = _UPDATE.unpack_from(buf)
    if len(buf) != UPDATE_HEADER + 2 * n:
        raise ValueError("view update has the wrong length")
    tiles = np.frombuffer(buf[UPDATE_HEADER:], "<u2").copy()
    return UpdateMessage(view_id, epoch, flags, tiles)


def message_kind(buf: bytes | bytearray | memoryview) -> str | None:
    """``"view"``, ``"update"`` or None for anything else."""
    head = bytes(buf[:4])
    if head == VIEW_MAGIC:
        return "view"
    if head == UPDATE_MAGIC:
        return "update"
    return None


def message_id(msg: bytes) -> int:
    return int(struct.unpack_from("<I", msg, 4)[0])


def update_flags(msg: bytes) -> int:
    return int(struct.unpack_from("<I", msg, 12)[0])


def view_time(msg: bytes) -> float:
    return float(struct.unpack_from("<f", msg, 12)[0])


def restamp_epoch(msg: bytes, epoch: int) -> bytes:
    """A ``CVW1`` or ``CVU1`` with its epoch replaced (the hub owns the epoch)."""
    out = bytearray(msg)
    struct.pack_into("<I", out, _EPOCH_AT, int(epoch) & 0xFFFFFFFF)
    return bytes(out)


def encode_jpeg(
    rgb: np.ndarray, width: int = IMAGE_WIDTH, quality: int = JPEG_QUALITY
) -> tuple[bytes, tuple[int, int]]:
    """``rgb`` scaled to at most ``width`` columns, as JPEG, and its size."""
    import cv2  # noqa: PLC0415

    img = np.asarray(rgb, np.uint8)[..., :3]
    h, w = img.shape[:2]
    if w > width:
        nh = max(1, int(round(h * width / w)))
        img = cv2.resize(img, (int(width), nh), interpolation=cv2.INTER_AREA)
    ok, data = cv2.imencode(
        ".jpg",
        np.ascontiguousarray(img[..., ::-1]),
        [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)],
    )
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return data.tobytes(), (int(img.shape[1]), int(img.shape[0]))


def _cam_points(
    depth: np.ndarray,
    K: tuple[float, float, float, float],
    xs: np.ndarray,
    ys: np.ndarray,
) -> np.ndarray:
    fx, fy, cx, cy = K
    z = depth[ys, xs].astype(np.float64)
    return np.stack([(xs - cx) / fx * z, (ys - cy) / fy * z, z], axis=1)


def _transform(T: np.ndarray, p: np.ndarray) -> np.ndarray:
    """``T`` applied to points ``(n, 3)``, per axis (no matrix product, so
    nothing wakes the BLAS thread pool)."""
    T = np.asarray(T, np.float64)
    out = np.empty((len(p), 3))
    for i in range(3):
        out[:, i] = T[i, 0] * p[:, 0] + T[i, 1] * p[:, 1] + T[i, 2] * p[:, 2] + T[i, 3]
    return out


def _inverse(T: np.ndarray) -> np.ndarray:
    T = np.asarray(T, np.float64)
    out = np.eye(4)
    out[:3, :3] = T[:3, :3].T
    out[:3, 3] = -(T[:3, :3].T @ T[:3, 3])
    return out


def _margin(z: np.ndarray) -> np.ndarray:
    return np.maximum(COVER_M, COVER_FRAC * z)


@dataclass(eq=False)
class _View:
    id: int
    slot: str
    t: float
    T: np.ndarray
    K: tuple[float, float, float, float]
    depth: np.ndarray
    tiles_wh: tuple[int, int]
    msg: bytes
    pts: np.ndarray
    """Sample points in the scene frame, ``(n, 3)``."""
    foot: np.ndarray
    """Metres per grid cell at each sample."""
    tile_of: np.ndarray
    confirmed: np.ndarray
    valid: np.ndarray
    """Tiles with enough depth to draw."""
    covered: np.ndarray
    carved: np.ndarray
    seen: np.ndarray
    sent: np.ndarray | None = None
    sent_seen: int = -1

    def __post_init__(self) -> None:
        self.T_inv = _inverse(self.T)

    @property
    def shown(self) -> np.ndarray:
        return self.valid & ~self.covered & ~self.carved

    def states(self) -> np.ndarray:
        out = np.clip(self.seen, 0, SEEN_MAX).astype("<u2")
        out[~self.shown] = SEEN_HIDDEN
        return out

    def project(self, p: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Scene points into this view: ``(z, grid depth there, tile there)``;
        the depth is 0 off the grid or without depth, the tile -1."""
        c = _transform(self.T_inv, np.asarray(p, np.float64))
        fx, fy, cx, cy = self.K
        h, w = self.depth.shape
        z = c[:, 2]
        ok = z > 0.05
        zs = np.where(ok, z, 1.0)
        u = np.rint(fx * c[:, 0] / zs + cx).astype(np.int64)
        v = np.rint(fy * c[:, 1] / zs + cy).astype(np.int64)
        ok &= (u >= 0) & (u < w) & (v >= 0) & (v < h)
        d = np.zeros(len(z), np.float32)
        tile = np.full(len(z), -1, np.int64)
        d[ok] = self.depth[v[ok], u[ok]]
        tw = self.tiles_wh[0]
        tile[ok] = (v[ok] // TILE) * tw + u[ok] // TILE
        return z, d, tile


class ViewKeeper:
    """Keeps the captured views and the messages about them (see the module
    docstring). Not thread-safe: the worker calls it under its scene lock."""

    def __init__(
        self,
        *,
        max_views: int = MAX_VIEWS,
        max_bytes: int = MAX_BYTES,
        grid_width: int = GRID_WIDTH,
        image_width: int = IMAGE_WIDTH,
        start_id: int = 1,
    ) -> None:
        self.max_views = int(max_views)
        self.max_bytes = int(max_bytes)
        self.grid_width = int(grid_width)
        self.image_width = int(image_width)
        self.epoch = 0
        self._views: dict[int, _View] = {}
        self._next = int(start_id)
        self._out: list[bytes] = []
        self._last: dict[str, float] = {}
        self._checked = -math.inf
        self._check_from = 0
        self.captures = 0
        self.last_ms = 0.0

    # -- reading -----------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._views)

    @property
    def bytes(self) -> int:
        return sum(len(v.msg) for v in self._views.values())

    def ids(self) -> list[int]:
        return list(self._views)

    def status(self) -> dict[str, Any]:
        return {
            "count": len(self._views),
            "bytes": self.bytes,
            "captures": self.captures,
            "captureMs": round(self.last_ms, 1),
        }

    def coverage(self, points: Any, margin: float | None = None) -> np.ndarray:
        """Which scene points some view shows: each lies on a shown tile's
        surface (within ``margin`` m of its depth; None: the overlap margin).
        The rest is what no view has seen."""
        p = np.asarray(points, np.float64).reshape(-1, 3)
        out = np.zeros(len(p), bool)
        for view in self._views.values():
            z, d, tile = view.project(p)
            m = _margin(z) if margin is None else float(margin)
            on = (d > 0) & (np.abs(z - d) <= m)
            on[on] &= view.shown[tile[on]]
            out |= on
        return out

    # -- writing -----------------------------------------------------------------

    def take(self) -> list[bytes]:
        out, self._out = self._out, []
        return out

    def snapshot(self) -> list[bytes]:
        """Every view and its tiles now (for a hub that starts over)."""
        out = []
        for v in self._views.values():
            out.append(restamp_epoch(v.msg, self.epoch))
            out.append(encode_update(v.id, self.epoch, v.states()))
        return out

    def clear(self, epoch: int | None = None) -> None:
        """Drop every view (a new scene epoch)."""
        if epoch is not None:
            self.epoch = int(epoch)
        self._views.clear()
        self._last.clear()
        self._out = [encode_update(0, self.epoch, flags=FLAG_CLEAR)]

    def offer(
        self,
        slot: str,
        depth: np.ndarray,
        rgb: np.ndarray,
        K: tuple[float, float, float, float],
        T_scene_cam: np.ndarray,
        t: float,
        *,
        speed: tuple[float, float] = (0.0, 0.0),
    ) -> bool:
        """A fused frame (robot cut out) at session time ``t``, from a camera
        moving at ``speed`` (m/s, rad/s). Returns True when it became a view."""
        if speed[0] > STEADY_MPS or speed[1] > STEADY_RADPS:
            return False
        if t - self._last.get(slot, -math.inf) < MIN_GAP_S:
            return False
        T = np.asarray(T_scene_cam, np.float64)
        near = [v for v in self._views.values() if _near(v.T, T)]
        if any(t - v.t < REFRESH_S for v in near):
            return False
        self._last[slot] = t
        start = time.perf_counter()
        view = self._capture(slot, depth, rgb, K, T, t)
        if view is None:
            return False
        # A refresh replaces the camera's own views of this spot.
        for old in near:
            if old.slot == slot:
                self._drop(old.id)
        for old in list(self._views.values()):
            old.covered |= _covers(view, old, SHARPER)
            view.covered |= _covers(old, view, 1.0 / SHARPER)
        states = view.states()
        if view.covered.any():
            # The tile states close the message.
            view.msg = view.msg[: -2 * states.size] + states.astype("<u2").tobytes()
        self._views[view.id] = view
        self.captures += 1
        self._out.append(view.msg)
        view.sent = states
        view.sent_seen = int(view.seen.max(initial=-1))
        self._emit_changes(skip=view.id)
        self._prune()
        self.last_ms = (time.perf_counter() - start) * 1e3
        return view.id in self._views

    def check(self, scene: Any, t: float, *, force: bool = False) -> None:
        """Look views' samples up in the fused scene (every ``CHECK_S``, up
        to ``CHECK_VIEWS`` of them in turn; all of them with ``force``): hide
        tiles whose surface was carved away, follow their ``seen``."""
        if not self._views or (not force and t - self._checked < CHECK_S):
            return
        self._checked = t
        voxel = float(scene.voxel)
        order = sorted(self._views)
        if force or len(order) <= CHECK_VIEWS:
            batch = order
        else:
            start = self._check_from % len(order)
            batch = (order[start:] + order[:start])[:CHECK_VIEWS]
            self._check_from = start + CHECK_VIEWS
        for vid in batch:
            v = self._views[vid]
            if not len(v.pts):
                continue
            cells = np.floor(v.pts / voxel).astype(np.int64)
            state, seen = scene.lookup(cells)
            v.confirmed |= state == 1
            n_tiles = len(v.valid)
            conf = np.bincount(v.tile_of[v.confirmed], minlength=n_tiles)
            gone = np.bincount(v.tile_of[v.confirmed & (state < 0)], minlength=n_tiles)
            v.carved |= (gone >= CARVE_MIN) & (gone >= CARVE_SHARE * conf)
            here = state >= 0
            np.maximum.at(v.seen, v.tile_of[here], seen[here])
        self._emit_changes()
        self._prune()

    # -- internals ---------------------------------------------------------------

    def _capture(
        self,
        slot: str,
        depth: np.ndarray,
        rgb: np.ndarray,
        K: tuple[float, float, float, float],
        T: np.ndarray,
        t: float,
    ) -> _View | None:
        grid, Kg = grid_depth(depth, K, self.grid_width)
        grid = np.where(np.isfinite(grid) & (grid > 0), grid, 0.0).astype(np.float32)
        h, w = grid.shape
        if w < 2 or h < 2 or np.count_nonzero(grid) < MIN_VALID * grid.size:
            return None
        tw, th = tile_grid(w, h)
        pad = np.zeros((th * TILE, tw * TILE), bool)
        pad[:h, :w] = grid > 0
        per_tile = pad.reshape(th, TILE, tw, TILE).sum(axis=(1, 3)).ravel()
        area = np.full((th, tw), TILE * TILE, np.int64)
        area[-1, :] = (h - (th - 1) * TILE) * TILE
        area[:, -1] = (w - (tw - 1) * TILE) * TILE
        area[-1, -1] = (h - (th - 1) * TILE) * (w - (tw - 1) * TILE)
        valid = per_tile >= 0.1 * area.ravel()
        half = SAMPLE_STRIDE // 2
        ys, xs = np.mgrid[half:h:SAMPLE_STRIDE, half:w:SAMPLE_STRIDE]
        ys, xs = ys.ravel(), xs.ravel()
        keep = grid[ys, xs] > 0
        ys, xs = ys[keep], xs[keep]
        cam = _cam_points(grid, Kg, xs, ys)
        pts = _transform(T, cam)
        foot = (cam[:, 2] / Kg[0]).astype(np.float32)
        tile_of = (ys // TILE) * tw + xs // TILE
        seen = np.full(tw * th, int(max(t, 0.0)), np.int64)
        jpeg, size = encode_jpeg(rgb, self.image_width)
        view_id = self._next
        self._next = (self._next % 0x7FFFFFFF) + 1
        view = _View(
            id=view_id,
            slot=slot,
            t=float(t),
            T=T.copy(),
            K=Kg,
            depth=grid,
            tiles_wh=(tw, th),
            msg=b"",
            pts=pts,
            foot=foot,
            tile_of=tile_of.astype(np.int64),
            confirmed=np.zeros(len(pts), bool),
            valid=valid,
            covered=np.zeros(tw * th, bool),
            carved=np.zeros(tw * th, bool),
            seen=seen,
        )
        view.msg = encode_view(
            view_id, self.epoch, t, slot, Kg, T, grid, jpeg, size, view.states()
        )
        return view

    def _emit_changes(self, skip: int | None = None) -> None:
        for v in self._views.values():
            if v.id == skip:
                continue
            states = v.states()
            newest = int(v.seen[v.shown].max(initial=-1))
            hidden_now = states == SEEN_HIDDEN
            changed = v.sent is None or not np.array_equal(
                hidden_now, v.sent == SEEN_HIDDEN
            )
            if changed or newest - v.sent_seen >= RESEND_SEEN_S:
                self._out.append(encode_update(v.id, self.epoch, states))
                v.sent = states
                v.sent_seen = newest

    def _drop(self, view_id: int) -> None:
        if self._views.pop(view_id, None) is not None:
            self._out.append(encode_update(view_id, self.epoch, flags=FLAG_DROP))

    def _prune(self) -> None:
        for v in list(self._views.values()):
            n = int(v.valid.sum())
            if not n or v.shown.sum() < KEEP_SHARE * n:
                self._drop(v.id)
        while self._views and (
            len(self._views) > self.max_views or self.bytes > self.max_bytes
        ):
            worst = min(self._views.values(), key=lambda v: (int(v.shown.sum()), v.t))
            self._drop(worst.id)


def _near(a: np.ndarray, b: np.ndarray) -> bool:
    lin, ang = pose_distance(a, b)
    return lin <= NEAR_M and ang <= NEAR_RAD


def _covers(a: _View, b: _View, ratio: float) -> np.ndarray:
    """Tiles of ``b`` that ``a`` shows the same surface of: at least
    ``COVER_SHARE`` of their samples lie on a shown tile of ``a``, where ``a``
    is at most ``ratio`` times coarser than ``b``."""
    n_tiles = len(b.valid)
    if not len(b.pts):
        return np.zeros(n_tiles, bool)
    z, d, tile = a.project(b.pts)
    on = (d > 0) & (np.abs(z - d) <= _margin(z))
    on[on] &= a.shown[tile[on]]
    on &= (d / a.K[0]) <= ratio * b.foot
    total = np.bincount(b.tile_of, minlength=n_tiles)
    hit = np.bincount(b.tile_of[on], minlength=n_tiles)
    return (total > 0) & (hit >= COVER_SHARE * total)
