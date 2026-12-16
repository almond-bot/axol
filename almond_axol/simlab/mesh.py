"""Lighter copies of the robot's visual meshes.

The renderer has no GPU here, so its time goes by triangle: the robot's CAD
meshes have 270,000 of them. Corners closer together than a couple of
millimetres are merged, which the cameras can't tell.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path

import numpy as np

# Meshes with at most this many triangles are used as they are.
SMALL = 1200


def cache_dir() -> Path:
    base = os.environ.get("AXOL_SIMLAB_CACHE")
    path = Path(base) if base else Path(tempfile.gettempdir()) / "axol-simlab-meshes"
    path.mkdir(parents=True, exist_ok=True)
    return path


def light_mesh(path: Path, cell: float) -> Path:
    """``path``'s mesh with its corners merged on a grid of ``cell`` metres,
    kept in :func:`cache_dir`; ``path`` itself when it is small already."""
    import trimesh  # noqa: PLC0415

    path = Path(path).resolve()
    stat = path.stat()
    key = f"{path}:{stat.st_size}:{stat.st_mtime_ns}:{cell}:2"
    out = cache_dir() / f"{hashlib.sha1(key.encode()).hexdigest()[:16]}.stl"
    if out.exists():
        return out
    mesh = trimesh.load(str(path), force="mesh")
    if len(mesh.faces) <= SMALL:
        return path
    vertices = np.asarray(mesh.vertices, np.float64)
    keys = np.round(vertices / cell).astype(np.int64)
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    count = int(inverse.max()) + 1
    merged = np.zeros((count, 3))
    np.add.at(merged, inverse, vertices)
    merged /= np.bincount(inverse, minlength=count)[:, None]
    faces = inverse[np.asarray(mesh.faces)]
    distinct = (
        (faces[:, 0] != faces[:, 1])
        & (faces[:, 1] != faces[:, 2])
        & (faces[:, 0] != faces[:, 2])
    )
    faces = faces[distinct]
    _, first = np.unique(np.sort(faces, axis=1), axis=0, return_index=True)
    light = trimesh.Trimesh(merged, faces[np.sort(first)], process=False)
    tmp = out.with_suffix(f".{os.getpid()}.stl")
    light.export(str(tmp))
    tmp.replace(out)
    return out
