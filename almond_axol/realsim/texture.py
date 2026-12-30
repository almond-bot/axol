"""Colouring a mesh from the captured images: an atlas texture per mesh.

1. :func:`unwrap` lays the mesh's triangles out flat (Open3D's UVAtlas): each
   triangle corner gets a texture coordinate.
2. :func:`bake` fills each texel from the views that see its point: it is
   projected into every view, kept where the view's own depth agrees (the
   point is the surface that view saw, not something behind it, and not the
   robot's fingers, whose depth the 3D scene cuts out) and the surface faces
   the camera. Views are weighted by how squarely and how closely they see
   it, and each view's exposure is balanced against the others first (a
   gain per view, from the texels they share).
3. Texels no view saw are filled from their neighbours and returned as a
   mask, so an inferred or unseen part is textured plausibly but flagged.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .model import Capture, View

SIZE = 1024
DEPTH_AGREE_M = 0.015
MIN_COS = 0.15
CHUNK = 400_000


@dataclass
class Atlas:
    uv: np.ndarray
    """``[F, 3, 2]`` texture coordinates of each face's corners, 0-1."""
    size: int


@dataclass
class Baked:
    image: np.ndarray
    """``[S, S, 3]`` uint8, row 0 at the top (v = 1)."""
    seen: np.ndarray
    """``[S, S]`` bool: texels a view saw."""
    covered: float
    """The share of the mesh's texels a view saw."""


def clean(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The mesh without what an atlas can't lay out: duplicated or
    degenerate triangles and edges shared by more than two."""
    import open3d as o3d  # noqa: PLC0415

    m = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(vertices), o3d.utility.Vector3iVector(faces)
    )
    m.remove_duplicated_vertices()
    m.remove_duplicated_triangles()
    m.remove_degenerate_triangles()
    m.remove_non_manifold_edges()
    m.remove_unreferenced_vertices()
    return np.asarray(m.vertices).copy(), np.asarray(m.triangles).copy()


def unwrap(vertices: np.ndarray, faces: np.ndarray, size: int = SIZE) -> Atlas:
    """Each face's corners laid out in a texture: Open3D's UVAtlas where the
    mesh allows it, else :func:`box_atlas` (a scan's mesh often has a
    vertex shared by two separate sheets, which UVAtlas refuses)."""
    try:
        return _uvatlas(vertices, faces, size)
    except RuntimeError:
        return box_atlas(vertices, faces, size)


def box_atlas(vertices: np.ndarray, faces: np.ndarray, size: int = SIZE) -> Atlas:
    """An atlas for any mesh: faces grouped by the axis they face most,
    split into connected charts, each projected flat along its axis and
    packed in rows at one texel density."""
    from scipy.sparse import coo_matrix  # noqa: PLC0415
    from scipy.sparse.csgraph import connected_components  # noqa: PLC0415

    fn = face_normals(vertices, faces)
    axis = np.argmax(np.abs(fn), axis=1)
    side = np.sign(fn[np.arange(len(fn)), axis]).astype(int)
    group = axis * 2 + (side > 0)
    charts: list[np.ndarray] = []
    for g in np.unique(group):
        idx = np.nonzero(group == g)[0]
        # Faces of the group joined by a shared vertex.
        f = faces[idx]
        n = len(idx)
        rows = np.repeat(np.arange(n), 3)
        m = coo_matrix(
            (np.ones(3 * n), (rows, f.ravel())), shape=(n, len(vertices))
        ).tocsr()
        adj = m @ m.T
        _k, lab = connected_components(adj, directed=False)
        for c in np.unique(lab):
            charts.append(idx[lab == c])
    # Each chart's corners in its own plane (m).
    flat: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for ch in charts:
        a = int(axis[ch[0]])
        keep = [k for k in range(3) if k != a]
        p = vertices[faces[ch]][:, :, keep]  # [n, 3, 2]
        lo = p.reshape(-1, 2).min(0)
        flat.append((ch, p - lo, p.reshape(-1, 2).max(0) - lo))
    total = sum(float((ext[0] + 0.002) * (ext[1] + 0.002)) for _c, _p, ext in flat)
    scale = 0.9 * size / np.sqrt(max(total, 1e-9))  # texels per metre
    uv = np.zeros((len(faces), 3, 2))
    for _attempt in range(12):
        x = y = row_h = 0.0
        ok = True
        order = sorted(range(len(flat)), key=lambda k: -flat[k][2][1])
        place: dict[int, tuple[float, float]] = {}
        for k in order:
            w, h = (flat[k][2] * scale) + 2.0
            if x + w > size:
                x, y, row_h = 0.0, y + row_h, 0.0
            if y + h > size or w > size:
                ok = False
                break
            place[k] = (x, y)
            x += w
            row_h = max(row_h, h)
        if ok:
            break
        scale *= 0.85
    for k, (ch, p, _ext) in enumerate(flat):
        x0, y0 = place[k]
        uv[ch] = (p * scale + np.array([x0 + 1.0, y0 + 1.0])) / size
    uv[..., 1] = 1.0 - uv[..., 1]
    return Atlas(uv=uv, size=size)


def _uvatlas(vertices: np.ndarray, faces: np.ndarray, size: int) -> Atlas:
    import open3d as o3d  # noqa: PLC0415

    m = o3d.t.geometry.TriangleMesh()
    m.vertex.positions = o3d.core.Tensor(vertices.astype(np.float32))
    m.triangle.indices = o3d.core.Tensor(faces.astype(np.int64))
    m.compute_uvatlas(size=size, gutter=2.0, parallel_partitions=4)
    uv = m.triangle.texture_uvs.numpy().astype(np.float64)
    return Atlas(uv=uv, size=size)


def _texels(atlas: Atlas) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each covered texel's row, column, face and barycentric weights."""
    import cv2  # noqa: PLC0415

    S = atlas.size
    ids = np.full((S, S), -1, np.int32)
    px = atlas.uv * S
    px[..., 1] = S - px[..., 1]  # image rows go down
    pts = np.round(px * 4).astype(np.int32)  # 2 fractional bits
    for f in range(len(pts)):
        cv2.fillConvexPoly(ids, pts[f], int(f), lineType=cv2.LINE_8, shift=2)
    rows, cols = np.nonzero(ids >= 0)
    face = ids[rows, cols]
    # Barycentric weights of each texel centre in its face's corners.
    p = np.stack([cols + 0.5, rows + 0.5], axis=1)
    a, b, c = px[face, 0], px[face, 1], px[face, 2]
    v0, v1, v2 = b - a, c - a, p - a
    d00 = (v0 * v0).sum(1)
    d01 = (v0 * v1).sum(1)
    d11 = (v1 * v1).sum(1)
    d20 = (v2 * v0).sum(1)
    d21 = (v2 * v1).sum(1)
    den = d00 * d11 - d01 * d01
    den[np.abs(den) < 1e-12] = 1e-12
    w1 = (d11 * d20 - d01 * d21) / den
    w2 = (d00 * d21 - d01 * d20) / den
    bary = np.clip(np.stack([1 - w1 - w2, w1, w2], axis=1), 0.0, 1.0)
    bary /= bary.sum(1, keepdims=True)
    return np.stack([rows, cols], axis=1), face, bary


def _sample(
    view: View, pts: np.ndarray, nrm: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Each point's colour in ``view`` (0-255) and its weight (0: unseen)."""
    T = np.linalg.inv(view.T_base_cam)
    q = pts @ T[:3, :3].T + T[:3, 3]
    z = q[:, 2]
    ok = z > 0.05
    fx, fy, cx, cy = view.K
    h, w = view.depth.shape
    u = np.full(len(pts), -1.0)
    v = np.full(len(pts), -1.0)
    u[ok] = q[ok, 0] / z[ok] * fx + cx
    v[ok] = q[ok, 1] / z[ok] * fy + cy
    ui, vi = np.round(u).astype(int), np.round(v).astype(int)
    inb = ok & (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
    d = np.zeros(len(pts))
    d[inb] = view.depth[vi[inb], ui[inb]]
    agree = inb & (d > 0) & (np.abs(d - z) < DEPTH_AGREE_M)
    to_cam = view.T_base_cam[:3, 3] - pts
    dist = np.linalg.norm(to_cam, axis=1)
    cos = (nrm * to_cam).sum(1) / np.maximum(dist, 1e-9)
    agree &= cos > MIN_COS
    weight = np.where(agree, cos**2 / np.maximum(dist, 0.15) ** 2, 0.0)
    # The image is finer than the depth grid: sample it there, bilinear.
    ih, iw = view.rgb.shape[:2]
    us = np.clip((u + 0.5) * iw / w - 0.5, 0, iw - 1.001)
    vs = np.clip((v + 0.5) * ih / h - 0.5, 0, ih - 1.001)
    x0, y0 = np.floor(us).astype(int), np.floor(vs).astype(int)
    fx_, fy_ = us - x0, vs - y0
    img = view.rgb.astype(np.float64)
    col = (
        img[y0, x0] * ((1 - fx_) * (1 - fy_))[:, None]
        + img[y0, x0 + 1] * (fx_ * (1 - fy_))[:, None]
        + img[y0 + 1, x0] * ((1 - fx_) * fy_)[:, None]
        + img[y0 + 1, x0 + 1] * (fx_ * fy_)[:, None]
    )
    return col, weight


def face_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    n = np.cross(vertices[faces[:, 1]] - vertices[faces[:, 0]],
                 vertices[faces[:, 2]] - vertices[faces[:, 0]])  # fmt: skip
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def bake(
    vertices: np.ndarray, faces: np.ndarray, atlas: Atlas, capture: Capture,
    *, gains: dict[int, float] | None = None,
) -> Baked:  # fmt: skip
    """The texture of the mesh from the capture's views (module docs)."""
    import cv2  # noqa: PLC0415

    S = atlas.size
    rc, face, bary = _texels(atlas)
    pts = (vertices[faces[face]] * bary[:, :, None]).sum(1)
    nrm = face_normals(vertices, faces)[face]

    def views_of(idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cols, weights = [], []
        for v in capture.views:
            c, w = _sample(v, pts[idx], nrm[idx])
            # A face wound the other way is seen from its back: either side.
            c2, w2 = _sample(v, pts[idx], -nrm[idx])
            flip = w2 > w
            c[flip], w[flip] = c2[flip], w2[flip]
            cols.append(c.astype(np.float32))
            weights.append(w.astype(np.float32))
        return np.stack(cols), np.stack(weights)

    g = np.ones(len(capture.views))
    if gains:
        for k, val in gains.items():
            g[k] = val
    elif len(pts):
        some = np.random.default_rng(0).choice(
            len(pts), min(len(pts), 200_000), replace=False
        )
        g = exposure_gains(*views_of(some))
    image = np.zeros((S, S, 3), np.uint8)
    seen = np.zeros((S, S), bool)
    seen_count = 0
    for start in range(0, len(pts), CHUNK):
        idx = np.arange(start, min(len(pts), start + CHUNK))
        C, W = views_of(idx)
        Wsum = W.sum(0)
        blended = (W[..., None] * C * g[:, None, None].astype(np.float32)).sum(0)
        blended /= np.maximum(Wsum, 1e-12)[:, None]
        have = Wsum > 0
        r, c = rc[idx[have], 0], rc[idx[have], 1]
        image[r, c] = np.clip(blended[have], 0, 255).astype(np.uint8)
        seen[r, c] = True
        seen_count += int(have.sum())
    # Unseen texels of the mesh, and the gutters, from their neighbours.
    hole = np.ones((S, S), np.uint8)
    hole[seen] = 0
    image = cv2.inpaint(image, hole, 3, cv2.INPAINT_TELEA)
    covered = seen_count / len(pts) if len(pts) else 0.0
    return Baked(image=image, seen=seen, covered=covered)


def exposure_gains(C: np.ndarray, W: np.ndarray, rounds: int = 3) -> np.ndarray:
    """A brightness gain per view that brings the views' colours of the
    same texels together (the median ratio to the blend, a few rounds)."""
    V = C.shape[0]
    g = np.ones(V)
    lum = C.mean(axis=2)  # [V, N]
    for _ in range(rounds):
        Wsum = W.sum(0)
        blend = (W * lum * g[:, None]).sum(0) / np.maximum(Wsum, 1e-12)
        for k in range(V):
            m = (W[k] > 0) & (Wsum > W[k]) & (lum[k] > 8)
            if m.sum() > 200:
                g[k] = float(np.median(blend[m] / lum[k, m]))
        g /= np.median(g[g > 0]) if np.any(g > 0) else 1.0
    return np.clip(g, 0.5, 2.0)


def write_obj(path: Any, vertices: np.ndarray, faces: np.ndarray, atlas: Atlas | None,
              texture_file: str | None = None) -> None:  # fmt: skip
    """``vertices`` and ``faces`` as an OBJ, with ``atlas``'s coordinates and
    a material using ``texture_file`` when given."""
    lines = []
    if texture_file:
        mtl = str(path)[:-4] + ".mtl"
        with open(mtl, "w") as f:
            f.write(f"newmtl m\nKd 1 1 1\nmap_Kd {texture_file}\n")
        lines.append(f"mtllib {mtl.rsplit('/', 1)[-1]}\nusemtl m")
    lines += [f"v {x:.5f} {y:.5f} {z:.5f}" for x, y, z in vertices]
    if atlas is not None:
        lines += [f"vt {u:.5f} {v:.5f}" for u, v in atlas.uv.reshape(-1, 2)]
        for k, (a, b, c) in enumerate(faces + 1):
            t = 3 * k + 1
            lines.append(f"f {a}/{t} {b}/{t + 1} {c}/{t + 2}")
    else:
        lines += [f"f {a} {b} {c}" for a, b, c in faces + 1]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
