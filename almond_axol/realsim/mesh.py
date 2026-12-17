"""The scene's real surface: every view's depth fused into one mesh.

:func:`fuse` integrates the (registered, :mod:`.register`) views into a
truncated signed distance volume (Open3D's TSDF) and extracts its surface
with the colours the views saw, cropped to the region. Only what a camera
saw has a surface: an unseen back stays open, never guessed here (the
agent's inference tools add it, flagged, :mod:`.infer`).

:func:`auto_segments` gives each vertex a first label, for the agent to
check and change: the support planes and everything joined to the region's
edge or standing tall and thin (posts, walls) are the *map*, and each other
piece standing on a support is an *item*. It reuses the plane and piece
finding of :mod:`.reconstruct` on the mesh's vertices.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .model import Capture
from .reconstruct import (
    Cloud,
    bounds,
    find_planes,
    fit_object,
    normals,
    off_planes,
)

VOXEL_M = 0.004
TRUNC_M = 0.016
# The volume's most voxels a side: a 1.3 m region at 4 mm.
MAX_RES = 320
HEAD_FAR_M = 2.5
WRIST_FAR_M = 1.2
WRIST_NEAR_M = 0.18
MIN_PIECE_FACES = 60
MAP = -1
"""The label of the map: the fixed part of the scene."""


@dataclass
class Fused:
    vertices: np.ndarray
    faces: np.ndarray
    colours: np.ndarray
    """Per vertex, 0-1."""
    seen: np.ndarray
    """Per vertex: how many views saw it (within the TSDF band)."""


def _o3d() -> Any:
    try:
        import open3d as o3d  # noqa: PLC0415
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "Building a mesh twin needs Open3D: install the realsim extra "
            "(uv sync --extra realsim)."
        ) from exc
    return o3d


def fuse(capture: Capture, *, voxel: float = VOXEL_M, trunc: float = TRUNC_M) -> Fused:
    """The views' depth as one coloured mesh in the region (module docs)."""
    o3d = _o3d()
    import cv2  # noqa: PLC0415

    lo, hi = bounds(capture)
    # A uniform volume over the region's cube (Open3D 0.20's scalable one
    # integrates nothing from these images).
    length = float(np.max(hi - lo))
    res = int(min(MAX_RES, max(64, np.ceil(length / voxel))))
    vol = o3d.pipelines.integration.UniformTSDFVolume(
        length=length, resolution=res, sdf_trunc=trunc,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
        origin=np.asarray(lo, np.float64).reshape(3, 1),
    )  # fmt: skip
    for v in capture.views:
        h, w = v.depth.shape
        depth = v.depth.astype(np.float32).copy()
        depth[v.edges()] = 0.0
        if v.camera == "overhead":
            depth[depth > HEAD_FAR_M] = 0.0
        else:
            depth[(depth > WRIST_FAR_M) | (depth < WRIST_NEAR_M)] = 0.0
        rgb = cv2.resize(v.rgb, (w, h), interpolation=cv2.INTER_AREA)
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(np.ascontiguousarray(rgb)),
            o3d.geometry.Image(depth), depth_scale=1.0, depth_trunc=5.0,
            convert_rgb_to_intensity=False,
        )  # fmt: skip
        fx, fy, cx, cy = v.K
        intr = o3d.camera.PinholeCameraIntrinsic(w, h, fx, fy, cx, cy)
        vol.integrate(rgbd, intr, np.linalg.inv(v.T_base_cam))
    mesh = vol.extract_triangle_mesh()
    box = o3d.geometry.AxisAlignedBoundingBox(lo, hi)
    mesh = mesh.crop(box)
    mesh.remove_degenerate_triangles()
    mesh.remove_unreferenced_vertices()
    # Specks: pieces of a few triangles floating in the air.
    labels, counts, _area = mesh.cluster_connected_triangles()
    labels = np.asarray(labels)
    counts = np.asarray(counts)
    mesh.remove_triangles_by_mask(counts[labels] < 30)
    mesh.remove_unreferenced_vertices()
    verts = np.asarray(mesh.vertices)
    out = Fused(
        vertices=verts.copy(),
        faces=np.asarray(mesh.triangles).copy(),
        colours=np.asarray(mesh.vertex_colors).copy(),
        seen=_seen(capture, verts),
    )
    return out


def _seen(capture: Capture, verts: np.ndarray, band: float = 0.02) -> np.ndarray:
    """How many views have each vertex on their depth (within ``band``)."""
    n = np.zeros(len(verts), np.int32)
    for v in capture.views:
        T = np.linalg.inv(v.T_base_cam)
        q = verts @ T[:3, :3].T + T[:3, 3]
        z = q[:, 2]
        ok = z > 0.05
        fx, fy, cx, cy = v.K
        u = np.full(len(verts), -1)
        w = np.full(len(verts), -1)
        u[ok] = np.round(q[ok, 0] / z[ok] * fx + cx).astype(int)
        w[ok] = np.round(q[ok, 1] / z[ok] * fy + cy).astype(int)
        h, wd = v.depth.shape
        inb = ok & (u >= 0) & (u < wd) & (w >= 0) & (w < h)
        d = np.zeros(len(verts))
        d[inb] = v.depth[w[inb], u[inb]]
        n += (inb & (d > 0) & (np.abs(d - z) < band)).astype(np.int32)
    return n


def auto_segments(
    fused: Fused, capture: Capture
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """A first label per vertex (``MAP`` or an item's number) and each
    item's first guess (name, a point on it). Module docs."""
    lo, hi = bounds(capture)
    cloud = Cloud(
        fused.vertices, fused.colours, np.ones(len(fused.vertices), int), lo, hi
    )
    planes = find_planes(cloud, normals(fused.vertices))
    labels = np.full(len(fused.vertices), MAP, np.int64)
    free = off_planes(cloud, planes)
    idx = np.nonzero(free)[0]
    if len(idx) == 0:
        return labels, []
    # Pieces: connected over the mesh's own edges, among the vertices off
    # the planes.
    from scipy.sparse import coo_matrix  # noqa: PLC0415
    from scipy.sparse.csgraph import connected_components  # noqa: PLC0415

    f = fused.faces
    keep = free[f].all(axis=1)
    e = np.vstack([f[keep][:, [0, 1]], f[keep][:, [1, 2]], f[keep][:, [2, 0]]])
    n = len(fused.vertices)
    g = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    _k, comp = connected_components(g, directed=False)
    items: list[dict[str, Any]] = []
    for c in np.unique(comp[idx]):
        members = idx[comp[idx] == c]
        if len(members) < MIN_PIECE_FACES:
            continue
        obj = fit_object(
            fused.vertices[members], fused.colours[members], planes, "", lo=lo, hi=hi
        )
        if not obj.free:
            continue
        k = len(items)
        labels[members] = k
        items.append({
            "label": k, "centre": [round(float(v), 4) for v in obj.centre],
            "size": [round(float(v), 4) for v in obj.size], "on": obj.on,
            "colour": obj.colour,
        })  # fmt: skip
    # Names from the capture: the item a named point falls in or nearest.
    for word, point in capture.names.items():
        p = np.asarray(point)
        best, dist = None, 0.08
        for it in items:
            d = float(
                np.min(
                    np.linalg.norm(fused.vertices[labels == it["label"]] - p, axis=1)
                )
            )
            if d < dist:
                best, dist = it, d
        if best is not None and "name" not in best:
            best["name"] = word
    for it in items:
        it.setdefault("name", f"item {it['label'] + 1}")
    return labels, items


def face_labels(faces: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Each face's label: the most common of its three vertices' (an item's
    when two of three are)."""
    lf = labels[faces]
    out = lf[:, 0].copy()
    same12 = lf[:, 1] == lf[:, 2]
    out[same12] = lf[same12, 1]
    return out
