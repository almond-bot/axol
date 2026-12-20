"""The fine level: 1 cm cells near the grippers (SCN1 LOD -1).

The scene worker fuses every depth frame twice: into the 2 cm scene, and into
a second :class:`~almond_axol.scene.voxels.ChunkedScene` with 1 cm cells
(``VOXEL / 2``) whose chunks are the octants of the 2 cm chunks: fine chunk
``F`` (a 0.32 m cube) is octant ``F & 1`` of 2 cm chunk ``F >> 1``, sent as
an LOD -1 message (:mod:`almond_axol.scene.protocol`).

Zone
────
A fine chunk is *active* while both hold:

* its nearest point is within ``reach_m`` of a gripper (the URDF's
  ``left_gripper`` / ``right_gripper`` links), and
* its farthest corner is within ``range_m`` of the head camera.

Leaving takes ``ZONE_HYSTERESIS_M`` more on each test, so the zone doesn't
flicker at its edge. The range limit is where 1 cm stops carrying more than
2 cm: past about 1.2 m the head camera's depth noise along the ray is as
large as a 1 cm cell. The default ``range_m`` is 1.2 m.

Only samples inside active chunks are inserted, and only the part of the
frame the zone can cover is read (its projected box, out to its far corner).
Every fine chunk is inside the zone, so carving on that part still clears
all the space seen through. A chunk that leaves the zone is dropped.

Publishing
──────────
A client that takes the fine level sees fine octants *instead of* the 2 cm
cells there, so an octant must not go out half filled (just activated, or
partly hidden behind the arm): that would hide 2 cm cells the fine level
hasn't seen yet. An octant is published once ``COVER_ON`` of the 2 cm cells
in it have a 1 cm cell inside them, and withdrawn (a delete) when that falls
below ``COVER_OFF``, when it empties, or when it leaves the zone. Clients then
show the 2 cm cells there again.

A published octant that changes goes out again at most every
``RESEND_S``. Its 1 cm cells are about four times the 2 cm cells they
replace, so sending them on every fused frame (10 Hz on Thor) would crowd the
rest of the scene out of a viewer's byte allowance. Publishing and withdrawing
go out at once.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from .protocol import CHUNK, FINE_LOD, encode_chunk, encode_delete
from .voxels import ChunkedScene

# The zone (m): see the module docstring.
REACH_M = 0.25
RANGE_M = 1.2
ZONE_HYSTERESIS_M = 0.1
# Share of an octant's 2 cm cells with a 1 cm cell inside before it is
# published, and below which it is withdrawn.
COVER_ON = 0.9
COVER_OFF = 0.75
MAX_VOXELS = 600_000
# Carving margin at 1 cm (the 2 cm scene uses 3 cm).
CARVE_MARGIN_M = 0.015
# Shortest time between two sends of one changed octant (s).
RESEND_S = 0.2
GRIPPER_LINKS = ("left_gripper", "right_gripper")

_H = CHUNK // 2  # 2 cm cells per octant side

Key = tuple[int, int, int]


def split_key(fine_key: Key) -> tuple[Key, int]:
    """Fine chunk key to ``(2 cm chunk key, octant)``."""
    fx, fy, fz = fine_key
    return (fx >> 1, fy >> 1, fz >> 1), (fx & 1) | ((fy & 1) << 1) | ((fz & 1) << 2)


def _pack(keys: np.ndarray) -> np.ndarray:
    """``(n, 3)`` int64 chunk keys to one int64 each (21 bits per axis)."""
    k = keys + (1 << 20)
    return (k[:, 0] << 42) | (k[:, 1] << 21) | k[:, 2]


class FineLevel:
    """The 1 cm scene near the grippers and which of its octants clients see."""

    def __init__(
        self,
        voxel: float,
        *,
        reach_m: float = REACH_M,
        range_m: float = RANGE_M,
        max_voxels: int = MAX_VOXELS,
        resend_s: float = RESEND_S,
    ) -> None:
        self.voxel = float(voxel) / 2
        self.resend_s = float(resend_s)
        self.reach_m = float(reach_m)
        self.range_m = float(range_m)
        self.scene = ChunkedScene(
            voxel=self.voxel, max_voxels=max_voxels, carve_margin=CARVE_MARGIN_M
        )
        self.active: set[Key] = set()
        self._active_packed = np.zeros(0, np.int64)
        self.published: set[Key] = set()
        self._withdraw: set[Key] = set()
        self._publish: set[Key] = set()
        # Changed published octants waiting out RESEND_S, and when each last went.
        self._held: set[Key] = set()
        self._sent_at: dict[Key, float] = {}

    @property
    def size(self) -> float:
        """Edge of one fine chunk (m)."""
        return CHUNK * self.voxel

    @property
    def voxel_count(self) -> int:
        return self.scene.voxel_count

    @property
    def memory_bytes(self) -> int:
        return self.scene.memory_bytes

    def clear(self) -> None:
        self.scene.clear(new_epoch=False)
        self.active.clear()
        self._active_packed = np.zeros(0, np.int64)
        self.published.clear()
        self._withdraw.clear()
        self._publish.clear()
        self._held.clear()
        self._sent_at.clear()

    # -- zone ------------------------------------------------------------------

    def update_zone(
        self, grippers: Iterable[np.ndarray], camera: np.ndarray | None
    ) -> None:
        """Recompute the active chunks from the grippers' and the head
        camera's positions (scene frame). No camera or no gripper: no zone."""
        grippers = [np.asarray(g, float).reshape(3) for g in grippers]
        if camera is None or not grippers:
            self._set_active(set())
            return
        cam = np.asarray(camera, float).reshape(3)
        size = self.size
        pad = self.reach_m + ZONE_HYSTERESIS_M
        cand: set[Key] = set()
        for g in grippers:
            lo = np.floor((g - pad) / size).astype(int)
            hi = np.floor((g + pad) / size).astype(int)
            for x in range(lo[0], hi[0] + 1):
                for y in range(lo[1], hi[1] + 1):
                    for z in range(lo[2], hi[2] + 1):
                        cand.add((x, y, z))
        if not cand:
            self._set_active(set())
            return
        keys = np.array(sorted(cand), np.int64)
        lo = keys * size
        hi = lo + size
        g = np.stack(grippers)  # (m, 3)
        # Nearest point of each box to each gripper.
        near = np.clip(g[None, :, :], lo[:, None, :], hi[:, None, :])
        reach = np.linalg.norm(near - g[None, :, :], axis=2).min(axis=1)
        far = np.maximum(np.abs(lo - cam), np.abs(hi - cam))
        farthest = np.linalg.norm(far, axis=1)
        was = np.array([tuple(k) in self.active for k in keys.tolist()], bool)
        slack = np.where(was, ZONE_HYSTERESIS_M, 0.0)
        ok = (reach <= self.reach_m + slack) & (farthest <= self.range_m + slack)
        self._set_active({tuple(int(v) for v in k) for k in keys[ok]})

    def _set_active(self, active: set[Key]) -> None:
        gone = [k for k in self.scene.keys() if k not in active]
        if gone:
            self.scene.drop_chunks(gone)
        self.active = active
        self._active_packed = (
            np.sort(_pack(np.array(sorted(active), np.int64)))
            if active
            else np.zeros(0, np.int64)
        )

    def shows(self, point: np.ndarray) -> bool:
        """Whether clients see 1 cm cells at ``point`` (scene frame)."""
        key = np.floor(np.asarray(point, float) / self.size).astype(int)
        return (int(key[0]), int(key[1]), int(key[2])) in self.published

    def in_zone(self, vx: np.ndarray, vy: np.ndarray, vz: np.ndarray) -> np.ndarray:
        """Which 1 cm cells (int64 coordinate arrays) lie in an active chunk."""
        if not len(self._active_packed):
            return np.zeros(len(vx), bool)
        keys = ((vx >> 5) + (1 << 20)) << 42
        keys |= ((vy >> 5) + (1 << 20)) << 21
        keys |= (vz >> 5) + (1 << 20)
        pos = np.searchsorted(self._active_packed, keys)
        pos = np.minimum(pos, len(self._active_packed) - 1)
        return self._active_packed[pos] == keys

    def window(
        self,
        K: tuple[float, float, float, float],
        T_world_cam: np.ndarray,
        w: int,
        h: int,
    ) -> tuple[int, int, int, int, float] | None:
        """``(u0, u1, v0, v1, far)``: the pixels the zone can cover in a
        ``w`` x ``h`` frame, and the depth of its farthest corner. None when
        the zone is out of view (or empty)."""
        if not self.active:
            return None
        keys = np.array(sorted(self.active), np.float64)
        lo = keys.min(axis=0) * self.size
        hi = (keys.max(axis=0) + 1) * self.size
        corners = np.array(
            [
                [x, y, z]
                for x in (lo[0], hi[0])
                for y in (lo[1], hi[1])
                for z in (lo[2], hi[2])
            ]
        )
        T = np.asarray(T_world_cam, float)
        p = (corners - T[:3, 3]) @ T[:3, :3]  # 8 points: R^T (p - t)
        z = p[:, 2]
        far = float(z.max())
        if far <= 1e-3:
            return None
        if z.min() <= 1e-3:
            return 0, w, 0, h, far
        fx, fy, cx, cy = K
        u = fx * p[:, 0] / z + cx
        v = fy * p[:, 1] / z + cy
        u0 = max(0, int(np.floor(u.min())) - 1)
        u1 = min(w, int(np.ceil(u.max())) + 2)
        v0 = max(0, int(np.floor(v.min())) - 1)
        v1 = min(h, int(np.ceil(v.max())) + 2)
        if u0 >= u1 or v0 >= v1:
            return None
        return u0, u1, v0, v1, far

    # -- fusion ------------------------------------------------------------------

    def integrate(
        self,
        depth: np.ndarray,
        rgb: np.ndarray,
        K: tuple[float, float, float, float],
        T_world_cam: np.ndarray,
        seen_s: float,
        *,
        min_range: float,
        max_range: float,
        blocked: np.ndarray | None = None,
    ) -> None:
        """Fuse one frame into the active chunks (carving everything in view,
        except through ``blocked`` pixels: those on the robot itself)."""
        if not self.active and not self.scene.chunk_count:
            return
        h, w = depth.shape
        box = self.window(K, T_world_cam, w, h)
        if box is None:
            return
        u0, u1, v0, v1, far = box
        fx, fy, cx, cy = (float(v) for v in K)
        self.scene.integrate(
            np.ascontiguousarray(depth[v0:v1, u0:u1]),
            np.ascontiguousarray(rgb[v0:v1, u0:u1]),
            (fx, fy, cx - u0, cy - v0),
            T_world_cam,
            seen_s,
            min_range=min_range,
            max_range=min(max_range, far + self.voxel),
            insert_filter=self.in_zone,
            blocked=None if blocked is None else blocked[v0:v1, u0:u1],
        )

    def review(self, coarse: ChunkedScene) -> None:
        """Decide which octants clients see, from how well each covers the
        2 cm cells in it (call after both scenes took a frame)."""
        for key in list(self.active):
            arrays = self.scene.chunk_arrays(key, 0)
            if arrays is None:
                if key in self.published:
                    self._withdraw.add(key)
                continue
            cover = self.coverage(coarse, key, arrays[0])
            if key in self.published:
                if cover < COVER_OFF:
                    self._withdraw.add(key)
            elif cover >= COVER_ON:
                self._publish.add(key)

    def coverage(self, coarse: ChunkedScene, key: Key, fine_idx: np.ndarray) -> float:
        """Share of the 2 cm cells in octant ``key`` that hold a 1 cm cell."""
        ckey, sub = split_key(key)
        arrays = coarse.chunk_arrays(ckey, 0)
        if arrays is None:
            return 1.0
        o = np.array([sub & 1, (sub >> 1) & 1, (sub >> 2) & 1])
        ci = arrays[0].astype(np.int64)
        cxyz = np.stack([ci % CHUNK, (ci // CHUNK) % CHUNK, ci // (CHUNK * CHUNK)], 1)
        inside = np.all((cxyz >> 4) == o, axis=1)
        if not inside.any():
            return 1.0
        local = cxyz[inside] - o * _H
        cells = local[:, 0] + _H * local[:, 1] + _H * _H * local[:, 2]
        fi = np.asarray(fine_idx, np.int64)
        fxyz = np.stack([fi % CHUNK, (fi // CHUNK) % CHUNK, fi // (CHUNK * CHUNK)], 1)
        parents = np.unique(
            (fxyz[:, 0] >> 1) + _H * (fxyz[:, 1] >> 1) + _H * _H * (fxyz[:, 2] >> 1)
        )
        if not len(parents):
            return 0.0
        pos = np.minimum(np.searchsorted(parents, cells), len(parents) - 1)
        return float(np.mean(parents[pos] == cells))

    # -- output ------------------------------------------------------------------

    def encode(self, key: Key, epoch: int) -> bytes:
        """The LOD -1 message for one fine chunk (a delete if it is empty)."""
        ckey, sub = split_key(key)
        arrays = self.scene.chunk_arrays(key, 0)
        version = self.scene.version_of(key)
        if arrays is None:
            return encode_delete(epoch, ckey, FINE_LOD, version, sub)
        idx, rgb, seen = arrays
        return encode_chunk(epoch, ckey, FINE_LOD, version, idx, rgb, seen, sub=sub)

    def take_messages(self, epoch: int, now: float | None = None) -> list[bytes]:
        """LOD -1 messages since the last call: newly published octants,
        deletes for withdrawn ones, and published octants that changed (each
        at most every ``resend_s`` of ``now``; None sends them all)."""
        changed, deleted = self.scene.take_dirty()
        out: list[bytes] = []
        withdraw = self._withdraw | {k for k in deleted if k in self.published}
        withdraw |= {k for k in self.published if k not in self.active}
        for key in withdraw:
            self._held.discard(key)
            self._sent_at.pop(key, None)
            if key in self.published:
                self.published.discard(key)
                ckey, sub = split_key(key)
                out.append(encode_delete(epoch, ckey, FINE_LOD, 0, sub))
        due = self._held | {k for k in changed if k in self.published}
        send: set[Key] = set()
        self._held = set()
        for key in due:
            last = self._sent_at.get(key)
            if now is None or last is None or now - last >= self.resend_s:
                send.add(key)
            else:
                self._held.add(key)
        for key in self._publish - withdraw:
            if self.scene.chunk_arrays(key, 0) is not None:
                self.published.add(key)
                send.add(key)
                self._held.discard(key)
        self._withdraw.clear()
        self._publish.clear()
        for key in send:
            if now is not None:
                self._sent_at[key] = now
            out.append(self.encode(key, epoch))
        return out

    def snapshot(self, epoch: int) -> list[bytes]:
        """Every published octant."""
        return [self.encode(k, epoch) for k in self.published]

    def status(self) -> dict[str, float | int]:
        return {
            "voxels": self.voxel_count,
            "chunks": len(self.active),
            "shown": len(self.published),
            "memoryMB": round(self.memory_bytes / 1e6, 2),
        }
