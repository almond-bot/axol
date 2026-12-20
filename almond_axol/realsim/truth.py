"""The simulator's proof: a twin against where a simlab scene put things.

:func:`scene_surfaces` samples the true surface of each free body of a simlab
scene (its shapes' faces, a few millimetres apart); :func:`compare` matches
each true body with the twin's item nearest it and gives the Chamfer
distances both ways: *accuracy* (the twin's surface to the true one: is what
was measured in the right place) and *completeness* (the true surface to the
twin's: how much of the thing the twin has, measured or inferred).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

STEP_M = 0.004
MATCH_M = 0.06


def _quat(e: Any) -> np.ndarray:
    w, x, y, z = (float(v) for v in (e.get("quat") or "1 0 0 0").split())
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])  # fmt: skip


def _box_surface(half: np.ndarray, step: float) -> np.ndarray:
    pts = []
    for axis in range(3):
        u, v = [k for k in range(3) if k != axis]
        nu = max(2, math.ceil(2 * half[u] / step))
        nv = max(2, math.ceil(2 * half[v] / step))
        a, b = np.meshgrid(
            np.linspace(-half[u], half[u], nu), np.linspace(-half[v], half[v], nv)
        )
        for sgn in (-1, 1):
            p = np.zeros((a.size, 3))
            p[:, u], p[:, v], p[:, axis] = a.ravel(), b.ravel(), sgn * half[axis]
            pts.append(p)
    return np.vstack(pts)


def _cylinder_surface(r: float, h: float, step: float) -> np.ndarray:
    n = max(12, math.ceil(2 * math.pi * r / step))
    m = max(2, math.ceil(2 * h / step))
    t, z = np.meshgrid(
        np.linspace(0, 2 * math.pi, n, endpoint=False), np.linspace(-h, h, m)
    )
    side = np.stack([r * np.cos(t.ravel()), r * np.sin(t.ravel()), z.ravel()], axis=1)
    rr, tt = np.meshgrid(
        np.linspace(0, r, max(2, math.ceil(r / step))), np.linspace(0, 2 * math.pi, n)
    )
    cap = np.stack([(rr * np.cos(tt)).ravel(), (rr * np.sin(tt)).ravel()], axis=1)
    caps = [np.c_[cap, np.full(len(cap), s * h)] for s in (-1, 1)]
    return np.vstack([side, *caps])


def scene_surfaces(scene: str, seed: int = 0, **options: Any) -> dict[str, np.ndarray]:
    """Each free body's surface points (world frame), from its shapes."""
    from ..simlab.builder import Builder  # noqa: PLC0415
    from ..simlab.scenes import make_scene  # noqa: PLC0415

    sc = make_scene(scene, seed, **options)
    b = Builder.new(sc.rng, timestep=0.002, sizes=(64, 64))
    sc.build(b)
    out: dict[str, np.ndarray] = {}
    for body in b.world.findall("body"):
        if body.find("freejoint") is None:
            continue
        Rb = _quat(body)
        pb = np.array([float(v) for v in body.get("pos", "0 0 0").split()])
        pts = []
        for g in body.iter("geom"):
            kind = g.get("type") or "sphere"
            if g.get("contype") == "0" and g.get("conaffinity") == "0":
                continue
            raw = [float(v) for v in (g.get("size") or "0").split()]
            if kind == "box":
                local = _box_surface(np.array(raw[:3]), STEP_M)
            elif kind in ("cylinder", "capsule"):
                local = _cylinder_surface(raw[0], raw[1], STEP_M)
            else:
                continue
            pg = np.array([float(v) for v in g.get("pos", "0 0 0").split()])
            R = Rb @ _quat(g)
            pts.append(local @ R.T + pb + Rb @ pg)
        if pts:
            out[body.get("name") or ""] = np.vstack(pts)
    return out


def compare(
    work: Any, surfaces: dict[str, np.ndarray], T_world_base: np.ndarray
) -> list[dict[str, Any]]:
    """Each true body against the twin's item nearest it (module docs)."""
    from scipy.spatial import cKDTree  # noqa: PLC0415

    R, t = T_world_base[:3, :3], T_world_base[:3, 3]
    items = []
    for s in work.segments.values():
        p = work.fused.vertices[work.vertices_of(s)]
        measured = p @ R.T + t
        inferred = [np.asarray(q.vertices) @ R.T + t for q in s.inferred if q.vertices]
        items.append(
            (s, measured, np.vstack([measured, *inferred]) if inferred else measured)
        )
    rows = []
    used: set[int] = set()
    for name, true in surfaces.items():
        best = None
        for s, measured, _full in items:
            if s.id in used or len(measured) == 0:
                continue
            d = float(np.median(cKDTree(true).query(measured)[0]))
            if d < MATCH_M and (best is None or d < best[0]):
                best = (d, s, measured, _full)
        if best is None:
            rows.append({"truth": name, "found": None})
            continue
        _d, s, measured, full = best
        used.add(s.id)
        acc = cKDTree(true).query(measured)[0]
        comp = cKDTree(full).query(true)[0]
        comp_measured = cKDTree(measured).query(true)[0]
        rows.append({
            "truth": name, "found": s.name,
            "accuracy_mm": round(float(np.mean(acc)) * 1000, 1),
            "accuracy_p90_mm": round(float(np.percentile(acc, 90)) * 1000, 1),
            "completeness_mm": round(float(np.mean(comp)) * 1000, 1),
            "measured_completeness_mm": round(float(np.mean(comp_measured)) * 1000, 1),
            "surface_seen": round(float((comp_measured < 0.01).mean()), 2),
        })  # fmt: skip
    return rows
