"""Which space the depth cameras have looked at: a coarse record for scans.

The fused scene (:mod:`almond_axol.scene.voxels`) keeps occupied cells only,
so it can't tell space a camera saw through (empty) from space no camera has
seen. :class:`Coverage` keeps both at ``cell`` (4 cm) in the scene frame:

* ``free``: cells some camera ray passed through before it hit a surface.
* ``hit``: cells a ray ended in (a surface).

Everything else is unknown. Unknown cells next to free ones are the edges of
what the cameras have seen: behind objects, under overhangs, the far sides of
things. The arm-camera scan (:mod:`almond_axol.jog.scan`) moves the wrist
cameras to look there.

:meth:`Coverage.observe` takes the depth map as fused (robot pixels and
pixels without depth at 0) and walks a grid of rays (``RAYS``), each from the
camera out to its depth, so a frame costs a few milliseconds whatever its
resolution. A pixel at 0 tells nothing and marks nothing. The worker calls it
at most every ``OBSERVE_EVERY_S`` per camera. Cells are kept until the scene
is reset (or past ``MAX_CELLS``, when the record starts over): a scan asks
where cameras have never looked, so old views still count.

:meth:`Coverage.states` answers for a box of cells in any frame: the box's
cell centres are mapped into the scene frame and looked up.
"""

from __future__ import annotations

import numpy as np

# Cell size of the record (m).
COVERAGE_CELL = 0.04
# Rays per frame: columns x rows over the depth map.
RAYS = (64, 40)
# Seconds between frames a camera adds to the record.
OBSERVE_EVERY_S = 0.3
# Past this many cells the record starts over (about 100 MB of Python ints).
MAX_CELLS = 2_000_000
# States in a :meth:`Coverage.states` answer.
UNKNOWN, FREE, HIT = 0, 1, 2

_BIAS = 1 << 20
_MASK = (1 << 21) - 1


def _keys(ijk: np.ndarray) -> np.ndarray:
    """One int64 key per ``(n, 3)`` integer cell index."""
    b = ijk.astype(np.int64) + _BIAS
    return (b[:, 0] & _MASK) | ((b[:, 1] & _MASK) << 21) | ((b[:, 2] & _MASK) << 42)


class Coverage:
    """Free and hit cells seen by any camera, in the scene frame."""

    def __init__(self, cell: float = COVERAGE_CELL) -> None:
        self.cell = float(cell)
        self.free: set[int] = set()
        self.hit: set[int] = set()

    def __len__(self) -> int:
        return len(self.free) + len(self.hit)

    def clear(self) -> None:
        self.free.clear()
        self.hit.clear()

    def observe(
        self,
        depth: np.ndarray,
        K: np.ndarray | tuple[float, float, float, float],
        T_world_cam: np.ndarray,
        *,
        min_range: float = 0.1,
        max_range: float = 2.0,
        rays: tuple[int, int] = RAYS,
    ) -> int:
        """Add one depth frame (metres, 0 where unknown); returns the rays used.

        ``K`` is ``(fx, fy, cx, cy)`` or a 3x3 matrix.
        """
        h, w = depth.shape[:2]
        cols = np.linspace(0, w - 1, min(rays[0], w)).round().astype(np.intp)
        rows = np.linspace(0, h - 1, min(rays[1], h)).round().astype(np.intp)
        u, v = np.meshgrid(cols, rows)
        z = depth[v, u].astype(np.float64).ravel()
        u = u.ravel().astype(np.float64)
        v = v.ravel().astype(np.float64)
        ok = np.isfinite(z) & (z >= min_range) & (z <= max_range)
        if not np.any(ok):
            return 0
        z, u, v = z[ok], u[ok], v[ok]
        Km = np.asarray(K, np.float64)
        if Km.shape == (3, 3):
            fx, fy, cx, cy = Km[0, 0], Km[1, 1], Km[0, 2], Km[1, 2]
        else:
            fx, fy, cx, cy = (float(v) for v in Km.ravel()[:4])
        # Camera-frame direction per ray, scaled so its z is 1: a point at
        # depth z is z * d.
        d = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u)], axis=1)
        R = np.asarray(T_world_cam[:3, :3], np.float64)
        o = np.asarray(T_world_cam[:3, 3], np.float64)
        dw = d @ R.T
        step = self.cell / 2
        # Samples along each ray, from the camera up to half a cell short of
        # the surface, every half cell (in metres along the ray).
        lengths = z * np.linalg.norm(d, axis=1)
        last = np.maximum(lengths - step, 0.0)
        n = int(np.ceil(float(last.max()) / step)) + 1
        t = np.arange(n, dtype=np.float64) * step
        along = t[None, :] <= last[:, None]
        frac = t[None, :] / np.maximum(lengths[:, None], 1e-9)
        pts = o + (frac[..., None] * (z[:, None, None] * dw[:, None, :]))
        free = _keys(np.floor(pts[along] / self.cell))
        hits = _keys(np.floor((o + z[:, None] * dw) / self.cell))
        self.free.update(np.unique(free).tolist())
        self.hit.update(np.unique(hits).tolist())
        if len(self) > MAX_CELLS:
            self.clear()
        return int(z.size)

    def states(
        self, T_scene_box: np.ndarray, shape: tuple[int, int, int], cell: float
    ) -> np.ndarray:
        """The state (UNKNOWN, FREE or HIT) of each cell of a box.

        The box's cell ``(i, j, k)`` has its centre at ``((i, j, k) + 0.5) *
        cell`` in the box frame; ``T_scene_box`` maps the box frame into the
        scene frame. Returns a ``shape`` uint8 array. A cell seen as both
        free and hit (a surface that moved, or noise) counts as hit.
        """
        nx, ny, nz = shape
        grid = np.stack(
            np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij"),
            axis=-1,
        ).reshape(-1, 3)
        centres = (grid + 0.5) * float(cell)
        T = np.asarray(T_scene_box, np.float64)
        pts = centres @ T[:3, :3].T + T[:3, 3]
        keys = _keys(np.floor(pts / self.cell)).tolist()
        free, hit = self.free, self.hit
        out = np.fromiter(
            (HIT if k in hit else FREE if k in free else UNKNOWN for k in keys),
            dtype=np.uint8,
            count=len(keys),
        )
        return out.reshape(shape)
