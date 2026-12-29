"""What the head camera sees of an open box on a shelf, for the tests of the
tools that measure one: depth cast onto boxes, with a depth camera's errors."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

# The live cloud's grid of a ZED X Mini (scene/clouds.py), its focal length in it.
GRID = (400, 640)
K = (245.0, 245.0, 319.5, 199.5)
Solid = tuple[Sequence[float], Sequence[float]]
"""A box standing square to the torso: its lowest and highest corner (m)."""


def open_box(
    front: float, y: float, rim: float, *, across: float = 0.18, deep: float = 0.15,
    tall: float = 0.05, wall: float = 0.004,
) -> list[Solid]:  # fmt: skip
    """An open carton, its front face at ``front``."""
    left, right, low = y + across / 2, y - across / 2, rim - tall
    back = front + deep
    return [
        ((front, right, low), (front + wall, left, rim)),
        ((back - wall, right, low), (back, left, rim)),
        ((front, right, low), (back, right + wall, rim)),
        ((front, left - wall, low), (back, left, rim)),
        ((front, right, low), (back, left, low + wall)),
    ]


def shelf(edge: float, z: float, over: float | None) -> list[Solid]:
    """A board whose top is at ``z``, and one whose underside is at ``over``."""
    out: list[Solid] = [((edge, -0.6, z - 0.02), (edge + 0.4, 0.5, z))]
    if over is not None:
        out.append(((edge, -0.6, over), (edge + 0.4, 0.5, over + 0.02)))
    out.append(((edge + 0.4, -0.6, z - 0.3), (edge + 0.42, 0.5, z + 0.5)))
    return out


def turned(solids: list[Solid], about: Sequence[float], rad: float) -> list[Any]:
    """``solids`` turned about the upright through ``about``."""
    return [(lo, hi, np.asarray(about, np.float64), rad) for lo, hi in solids]


def depth(T: np.ndarray, solids: Sequence[Any]) -> np.ndarray:
    """The depth image (m, 0: nothing) from the camera pose ``T``."""
    h, w = GRID
    v, u = np.mgrid[0:h, 0:w].astype(np.float64)
    rays = np.stack([(u - K[2]) / K[0], (v - K[3]) / K[1], np.ones_like(u)], -1)
    d = rays.reshape(-1, 3) @ T[:3, :3].T
    best = np.full(len(d), np.inf)
    for lo, hi, *turn in solids:
        o, e = T[:3, 3], d
        if turn:
            about, rad = turn
            c, s = np.cos(rad), np.sin(rad)
            R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
            o, e = about + (o - about) @ R, d @ R
        with np.errstate(all="ignore"):
            a, b = (np.asarray(lo) - o) / e, (np.asarray(hi) - o) / e
        near = np.minimum(a, b).max(1)
        hit = (near < np.maximum(a, b).min(1)) & (near > 0.02) & (near < best)
        best[hit] = near[hit]
    return np.where(np.isfinite(best), best, 0.0).reshape(h, w)


def seen(clean: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """``clean`` as a depth camera gives it: smeared at edges, a smooth error
    over patches, noise, and the pixels on an edge dropped."""
    import cv2

    from almond_axol.scene.sdk_depth import clean_depth

    z = cv2.blur(clean.astype(np.float32), (3, 3))
    small = rng.normal(0.0, 1.0, (GRID[0] // 20 + 2, GRID[1] // 20 + 2))
    rough = cv2.resize(small, GRID[::-1], interpolation=cv2.INTER_CUBIC)
    grow = (z / 0.6) ** 2
    z = z + (0.0007 * rough + rng.normal(0.0, 0.0012, GRID)) * grow
    return np.asarray(clean_depth(np.where(clean > 0, z, 0.0).astype(np.float32)))
