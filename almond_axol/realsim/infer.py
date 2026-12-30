"""What no view saw: geometry the agent infers, each piece flagged.

Every function adds a :class:`~.twin.Part` with its ``kind``, the agent's
``reason`` and ``confidence``, and only where the scan has no surface: a
face cell is added when no seen vertex lies within :data:`NEAR_M` of it, so
what was measured is never covered over.

- :func:`complete_box`: a box from its visible faces (the back against the
  shelf, its underside): the box that fits the visible surface, its missing
  cells added; ``open_top`` leaves the top open.
- :func:`extend_plane`: a board continuing behind things, to a boundary.
- :func:`mirror`: the unseen half of a symmetric thing, from the seen half.
- :func:`fill`: contents of a material in an open container, with mass.
- :func:`articulate`: how a part moves against the map (a door's hinge, a
  drawer's slide).
- :func:`estimate_physics`: mass, friction and centre of mass from size,
  kind, material and contents.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .model import MATERIALS
from .twin import Part, Segment, Work

NEAR_M = 0.015
CELL_M = 0.01


def _grid_face(
    origin: np.ndarray,
    du: np.ndarray,
    dv: np.ndarray,
    seen: np.ndarray,
    cell: float = CELL_M,
) -> tuple[list[list[float]], list[list[int]]]:
    """The cells of the rectangle ``origin + a du + b dv`` (a, b in 0..1)
    with no seen point near them, as triangles."""
    from scipy.spatial import cKDTree  # noqa: PLC0415

    nu = max(1, math.ceil(np.linalg.norm(du) / cell))
    nv = max(1, math.ceil(np.linalg.norm(dv) / cell))
    tree = cKDTree(seen) if len(seen) else None
    verts: list[list[float]] = []
    faces: list[list[int]] = []
    index: dict[tuple[int, int], int] = {}

    def vid(i: int, j: int) -> int:
        if (i, j) not in index:
            p = origin + du * (i / nu) + dv * (j / nv)
            index[(i, j)] = len(verts)
            verts.append([float(x) for x in p])
        return index[(i, j)]

    for i in range(nu):
        for j in range(nv):
            c = origin + du * ((i + 0.5) / nu) + dv * ((j + 0.5) / nv)
            if tree is not None and tree.query(c)[0] < NEAR_M:
                continue
            a, b, cc, d = vid(i, j), vid(i + 1, j), vid(i + 1, j + 1), vid(i, j + 1)
            faces += [[a, b, cc], [a, cc, d]]
    return verts, faces


def _fit_box(
    work: Work, seg: Segment
) -> tuple[np.ndarray, list[float], float, float, float]:
    """Centre (x, y), footprint size, yaw, bottom and top of the box that
    fits a segment's surface (bottom on its support when it has one)."""
    from .reconstruct import (  # noqa: PLC0415
        Cloud,
        _robust_rect,
        _support,
        bounds,
        find_planes,
    )

    p = work.fused.vertices[work.vertices_of(seg)]
    if len(p) < 20:
        raise ValueError(f"{seg.name} has too little surface to fit a box to.")
    centre, size, yaw = _robust_rect(p[:, :2])
    top = float(np.percentile(p[:, 2], 99))
    low = float(np.percentile(p[:, 2], 1))
    lo, hi = bounds(work.capture)
    f = work.fused
    cloud = Cloud(f.vertices, f.colours, np.ones(len(f.vertices), int), lo, hi)
    from .mesh import normals  # noqa: PLC0415

    support = _support(find_planes(cloud, normals(f.vertices)), np.asarray(centre), low)
    bottom = support.z if support is not None else low
    return np.asarray(centre), size, yaw, bottom, top


def complete_box(work: Work, ref: Any, *, open_top: bool = False,
                 confidence: float = 0.7, reason: str = "") -> Part:  # fmt: skip
    seg = work.segment(ref)
    centre, size, yaw, bottom, top = _fit_box(work, seg)
    seen = work.fused.vertices[work.vertices_of(seg)]
    c, s = math.cos(yaw), math.sin(yaw)
    ex = np.array([c, s, 0.0]) * size[0]
    ey = np.array([-s, c, 0.0]) * size[1]
    ez = np.array([0.0, 0.0, top - bottom])
    o = np.array([centre[0], centre[1], bottom]) - ex / 2 - ey / 2
    faces_def = [
        (o, ex, ey),  # bottom
        (o, ex, ez),
        (o + ey, ex, ez),  # the two long sides
        (o, ey, ez),
        (o + ex, ey, ez),  # the two short sides
    ]
    if not open_top:
        faces_def.append((o + ez, ex, ey))
    verts: list[list[float]] = []
    faces: list[list[int]] = []
    for origin, du, dv in faces_def:
        v, f = _grid_face(origin, du, dv, seen)
        base = len(verts)
        verts += v
        faces += [[a + base, b + base, cc + base] for a, b, cc in f]
    part = Part("complete_box", reason or "the box that fits its visible faces",
                float(confidence), verts, faces)  # fmt: skip
    seg.inferred.append(part)
    return part


def extend_plane(work: Work, z: float, lo: list[float], hi: list[float], *,
                 thick: float = 0.02, confidence: float = 0.8, reason: str = "") -> Part:  # fmt: skip
    """A board's top at height ``z`` over the rectangle ``lo``-``hi`` (x, y),
    where the scan has no surface at that height; part of the map."""
    p = work.fused.vertices
    near = p[np.abs(p[:, 2] - z) < 0.02]
    o = np.array([lo[0], lo[1], z])
    du = np.array([hi[0] - lo[0], 0.0, 0.0])
    dv = np.array([0.0, hi[1] - lo[1], 0.0])
    verts, faces = _grid_face(o, du, dv, near)
    # Its underside too, so it is a board and not a sheet.
    n = len(verts)
    verts += [[x, y, zz - thick] for x, y, zz in verts]
    faces += [[a + n, c + n, b + n] for a, b, c in faces]
    part = Part("extend_plane", reason or "the board continues behind what stands on it",
                float(confidence), verts, faces)  # fmt: skip
    work.notes.append(f"inferred board at {z:.3f} m")
    work.map_parts.append(part)
    return part


def mirror(work: Work, ref: Any, point: list[float], normal: list[float], *,
           confidence: float = 0.6, reason: str = "") -> Part:  # fmt: skip
    """The segment's surface mirrored through the plane, where the scan has
    nothing: the unseen half of a symmetric thing."""
    from scipy.spatial import cKDTree  # noqa: PLC0415

    seg = work.segment(ref)
    idx = work.vertices_of(seg)
    n = np.asarray(normal, np.float64)
    n /= np.linalg.norm(n)
    p = work.fused.vertices[idx]
    m = p - 2 * ((p - np.asarray(point)) @ n)[:, None] * n
    far = cKDTree(p).query(m)[0] > NEAR_M
    keep = np.zeros(len(work.fused.vertices), bool)
    keep[idx[far]] = True
    f = work.fused.faces[keep[work.fused.faces].all(axis=1)]
    remap = -np.ones(len(work.fused.vertices), int)
    remap[idx] = np.arange(len(idx))
    tri = remap[f][:, ::-1]  # mirrored: wound the other way
    part = Part("mirror", reason or "the thing is symmetric about this plane",
                float(confidence), m.tolist(), tri.tolist())  # fmt: skip
    seg.inferred.append(part)
    return part


def fill(work: Work, ref: Any, *, material: str, fraction: float = 0.5,
         kg: float | None = None, confidence: float = 0.5, reason: str = "") -> Part:  # fmt: skip
    """Contents of ``material`` filling ``fraction`` of an open container's
    inside, as a block with mass."""
    if material not in MATERIALS:
        raise ValueError(f"material is one of {', '.join(MATERIALS)}.")
    if not 0.0 < fraction <= 1.0:
        raise ValueError("fraction is above 0 and at most 1.")
    seg = work.segment(ref)
    centre, size, yaw, bottom, top = _fit_box(work, seg)
    wall = 0.006
    sx, sy = size[0] - 2 * wall, size[1] - 2 * wall
    h = (top - bottom - wall) * fraction
    c, s = math.cos(yaw), math.sin(yaw)
    ax = np.array([c, s, 0.0]) * sx / 2
    ay = np.array([-s, c, 0.0]) * sy / 2
    base = np.array([centre[0], centre[1], bottom + wall])
    corners = [base + sa * ax + sb * ay + np.array([0, 0, sh * h])
               for sh in (0, 1) for sb in (-1, 1) for sa in (-1, 1)]  # fmt: skip
    faces = [[0, 2, 3], [0, 3, 1], [4, 5, 7], [4, 7, 6], [0, 1, 5], [0, 5, 4],
             [2, 6, 7], [2, 7, 3], [0, 4, 6], [0, 6, 2], [1, 3, 7], [1, 7, 5]]  # fmt: skip
    m = MATERIALS[material]
    volume = sx * sy * h
    mass = (
        kg
        if kg is not None
        else (m["density"] * volume if "density" in m else 300.0 * volume)
    )
    part = Part("fill", reason or f"it holds {material}", float(confidence),
                [list(map(float, p)) for p in corners], faces, material, float(mass))  # fmt: skip
    seg.inferred.append(part)
    return part


def articulate(work: Work, ref: Any, *, kind: str, axis: list[float], anchor: list[float],
               range_: list[float], reason: str = "") -> dict[str, Any]:  # fmt: skip
    if kind not in ("hinge", "slide"):
        raise ValueError("kind is hinge or slide.")
    seg = work.segment(ref)
    seg.articulation = {"type": kind, "axis": [float(v) for v in axis],
                        "anchor": [float(v) for v in anchor],
                        "range": [float(v) for v in range_], "reason": reason}  # fmt: skip
    return seg.articulation


def estimate_physics(work: Work, seg: Segment) -> dict[str, Any]:
    """Mass, friction and centre of mass from size, material and contents,
    where the agent hasn't set them."""
    p = work.fused.vertices[work.vertices_of(seg)]
    for q in seg.inferred:
        if q.vertices:
            p = np.vstack([p, np.asarray(q.vertices)])
    lo, hi = p.min(0), p.max(0)
    x, y, z = np.maximum(hi - lo, 0.005)
    mat = MATERIALS.get(seg.material, MATERIALS["unknown"])
    if mat.get("hollow"):
        mass = mat["areal"] * 2 * (x * y + x * z + y * z)
    else:
        mass = mat["density"] * x * y * z * 0.6
    held = sum(q.mass or 0.0 for q in seg.inferred if q.kind == "fill")
    com = (lo + hi) / 2
    if held:
        # The contents lie low: the centre of mass moves down toward them.
        fills = [
            np.asarray(q.vertices).mean(0) for q in seg.inferred if q.kind == "fill"
        ]
        com = (com * mass + np.mean(fills, axis=0) * held) / (mass + held)
    out = {
        "mass": round(float(seg.mass if seg.mass is not None else mass + held), 3),
        "friction": float(
            seg.friction if seg.friction is not None else np.mean(mat["friction"])
        ),
        "com": [float(v) for v in (seg.com if seg.com is not None else com)],
    }
    return out
