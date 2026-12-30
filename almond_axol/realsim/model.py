"""What real to sim keeps: a capture's views, and the twin built from them.

A **capture** is a folder::

    manifest.json        name, region, base pose, names found, the views
    view_000.npz         depth (m, float32), rgb (uint8), K, T_scene_cam
    ...
    map.npz              the lidar map's points then, when there is one

A **twin** (:class:`Twin`) is one JSON file: the support planes and the
objects, each a primitive (box, cylinder) or a convex hull, with what it is
made of and the ranges its mass and friction are varied over.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

VERSION = 1
# A depth jump bigger than this between neighbouring cells (m, plus a share
# of the depth) is an edge.
EDGE_JUMP_M = 0.01
EDGE_JUMP_SHARE = 0.02


def yaw_of(R: np.ndarray) -> float:
    """The heading (rad) of a rotation's x axis, in the xy plane."""
    return math.atan2(float(R[1, 0]), float(R[0, 0]))


def base_from_torso(T_scene_torso: np.ndarray) -> np.ndarray:
    """``T_scene_base``: the torso's place and heading, on the scene's z = 0."""
    T = np.eye(4)
    yaw = yaw_of(T_scene_torso[:3, :3])
    c, s = math.cos(yaw), math.sin(yaw)
    T[:3, :3] = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
    T[:2, 3] = T_scene_torso[:2, 3]
    return T


@dataclass
class View:
    """One camera image with its depth, as the 3D scene had it."""

    camera: str
    depth: np.ndarray
    """``[h, w]`` metres along the optical axis, 0: none."""
    rgb: np.ndarray
    """``[ih, iw, 3]`` uint8, the same field of view as ``depth``."""
    K: tuple[float, float, float, float]
    """``fx, fy, cx, cy`` of the depth grid."""
    T_base_cam: np.ndarray
    """4x4, the optical frame (+z ahead, +y down) in the base frame."""
    t: float = 0.0
    arm_pose: dict[str, Any] | None = None

    def edges(self) -> np.ndarray:
        """Depth cells at a jump in depth: a stereo camera puts points in the
        air between the near and the far side there."""
        d = self.depth.astype(np.float64)
        jump = np.zeros_like(d, bool)
        limit = EDGE_JUMP_M + EDGE_JUMP_SHARE * d
        for axis in (0, 1):
            diff = np.abs(np.diff(d, axis=axis))
            big = diff > (limit[1:, :] if axis == 0 else limit[:, 1:])
            if axis == 0:
                jump[1:, :] |= big
                jump[:-1, :] |= big
            else:
                jump[:, 1:] |= big
                jump[:, :-1] |= big
        return jump

    def points(
        self, near: float = 0.12, far: float = 3.0, *, edges: bool = True
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Its depth as base-frame points, their colours (0-1) and the
        ``(row, col)`` of each in the depth grid. ``edges``: leave out the
        cells at a jump in depth (:meth:`edges`)."""
        h, w = self.depth.shape
        good = (self.depth > near) & (self.depth < far)
        if edges:
            good &= ~self.edges()
        rows, cols = np.nonzero(good)
        z = self.depth[rows, cols].astype(np.float64)
        fx, fy, cx, cy = self.K
        cam = np.stack([(cols - cx) / fx * z, (rows - cy) / fy * z, z], axis=1)
        pts = cam @ self.T_base_cam[:3, :3].T + self.T_base_cam[:3, 3]
        ih, iw = self.rgb.shape[:2]
        u = np.clip(((cols + 0.5) * iw / w).astype(int), 0, iw - 1)
        v = np.clip(((rows + 0.5) * ih / h).astype(int), 0, ih - 1)
        colours = self.rgb[v, u].astype(np.float64) / 255.0
        return pts, colours, np.stack([rows, cols], axis=1)


@dataclass
class Capture:
    """A capture: its views and what it was of (module docs)."""

    name: str
    views: list[View]
    region: dict[str, Any]
    """``centre`` and ``half`` (m, base frame) of what was looked at."""
    T_scene_base: np.ndarray
    lift: float | None = None
    names: dict[str, list[float]] = field(default_factory=dict)
    """A name for something seen, and a point on it (m, base frame)."""
    map_points: np.ndarray | None = None
    notes: list[str] = field(default_factory=list)

    def save(self, folder: Path) -> Path:
        folder.mkdir(parents=True, exist_ok=True)
        rows = []
        for i, v in enumerate(self.views):
            file = f"view_{i:03d}.npz"
            np.savez_compressed(
                folder / file, depth=v.depth.astype(np.float32), rgb=v.rgb,
                K=np.asarray(v.K, np.float64), T_base_cam=v.T_base_cam,
            )  # fmt: skip
            rows.append(
                {"file": file, "camera": v.camera, "t": v.t, "arm_pose": v.arm_pose}
            )
        if self.map_points is not None:
            np.savez_compressed(folder / "map.npz", points=self.map_points)
        manifest = {
            "version": VERSION,
            "name": self.name,
            "region": self.region,
            "T_scene_base": np.asarray(self.T_scene_base).tolist(),
            "lift": self.lift,
            "names": self.names,
            "views": rows,
            "notes": self.notes,
            "map": self.map_points is not None,
        }
        (folder / "manifest.json").write_text(json.dumps(manifest, indent=1))
        return folder

    @classmethod
    def load(cls, folder: Path) -> Capture:
        m = json.loads((folder / "manifest.json").read_text())
        views = []
        for row in m["views"]:
            with np.load(folder / row["file"]) as z:
                views.append(
                    View(
                        camera=row["camera"], depth=z["depth"], rgb=z["rgb"],
                        K=tuple(float(v) for v in z["K"]),  # type: ignore[arg-type]
                        T_base_cam=z["T_base_cam"], t=float(row.get("t", 0.0)),
                        arm_pose=row.get("arm_pose"),
                    )
                )  # fmt: skip
        points = None
        if m.get("map") and (folder / "map.npz").exists():
            with np.load(folder / "map.npz") as z:
                points = z["points"]
        return cls(
            name=m["name"], views=views, region=m["region"],
            T_scene_base=np.asarray(m["T_scene_base"], np.float64),
            lift=m.get("lift"), names=m.get("names") or {}, map_points=points,
            notes=m.get("notes") or [],
        )  # fmt: skip


# What a thing is made of: density for a solid one (kg/m^3) or the mass of
# its walls per area (kg/m^2) for a hollow one, and a friction range.
MATERIALS: dict[str, dict[str, Any]] = {
    "cardboard": {"areal": 0.6, "friction": (0.4, 0.7), "hollow": True},
    "plastic": {"areal": 2.0, "friction": (0.3, 0.6), "hollow": True},
    "wood": {"density": 600.0, "friction": (0.4, 0.7), "hollow": False},
    "metal": {"density": 2700.0, "friction": (0.3, 0.6), "hollow": False},
    "foam": {"density": 30.0, "friction": (0.6, 0.9), "hollow": False},
    "unknown": {"areal": 1.0, "friction": (0.3, 0.8), "hollow": True},
}
KINDS = ("box", "cylinder", "cup", "open_box", "hull")


@dataclass
class Plane:
    """A horizontal support: the floor, a shelf board, a table top."""

    name: str
    z: float
    """Its top (m)."""
    centre: list[float]
    """``x, y`` of its middle."""
    size: list[float]
    """Its length along its own x and y (m)."""
    yaw: float = 0.0
    thick: float = 0.02
    floor: bool = False
    points: int = 0

    def contains(self, xy: np.ndarray, margin: float = 0.0) -> np.ndarray:
        c, s = math.cos(-self.yaw), math.sin(-self.yaw)
        d = np.atleast_2d(xy) - np.asarray(self.centre)
        lx = d[:, 0] * c - d[:, 1] * s
        ly = d[:, 0] * s + d[:, 1] * c
        return (np.abs(lx) <= self.size[0] / 2 + margin) & (
            np.abs(ly) <= self.size[1] / 2 + margin
        )


@dataclass
class Obj:
    """Something standing on a support (or fixed, like a post)."""

    name: str
    kind: str
    """``box``, ``cylinder`` or ``hull``."""
    centre: list[float]
    """The middle of its shape (m)."""
    size: list[float]
    """Box: full lengths along its own x, y, z. Cylinder and cup (a
    cylinder open at the top): diameter, diameter, height. Hull: its
    bounding box."""
    yaw: float = 0.0
    colour: list[float] = field(default_factory=lambda: [0.5, 0.5, 0.5])
    material: str = "unknown"
    mass: float = 0.2
    mass_range: list[float] = field(default_factory=lambda: [0.1, 0.4])
    held_mass: float = 0.0
    """What it holds, counted in ``mass`` (an open box's contents)."""
    friction_range: list[float] = field(default_factory=lambda: [0.3, 0.8])
    free: bool = True
    """Moves when pushed (a free body); False: part of the furniture."""
    on: str | None = None
    """The plane it stands on."""
    hull: list[list[float]] | None = None
    """A hull's points (m, base frame)."""
    points: int = 0
    words: list[str] = field(default_factory=list)

    @property
    def bottom(self) -> float:
        return self.centre[2] - self.size[2] / 2

    @property
    def top(self) -> float:
        return self.centre[2] + self.size[2] / 2


@dataclass
class Twin:
    """A work area as MuJoCo shapes (module docs)."""

    name: str
    planes: list[Plane] = field(default_factory=list)
    objects: list[Obj] = field(default_factory=list)
    lift: float | None = None
    capture: str | None = None
    notes: list[str] = field(default_factory=list)

    def plane(self, name: str) -> Plane:
        for p in self.planes:
            if p.name == name:
                return p
        raise KeyError(f"There is no plane {name!r}.")

    def obj(self, name: str) -> Obj:
        for o in self.objects:
            if o.name == name:
                return o
        have = ", ".join(o.name for o in self.objects) or "none"
        raise KeyError(f"There is no object {name!r}. Objects: {have}.")

    def to_dict(self) -> dict[str, Any]:
        return {"version": VERSION, **asdict(self)}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Twin:
        return cls(
            name=d["name"],
            planes=[Plane(**p) for p in d.get("planes", [])],
            objects=[Obj(**o) for o in d.get("objects", [])],
            lift=d.get("lift"), capture=d.get("capture"), notes=d.get("notes", []),
        )  # fmt: skip

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=1))
        return path

    @classmethod
    def load(cls, path: Path) -> Twin:
        return cls.from_dict(json.loads(Path(path).read_text()))

    def summary(self) -> dict[str, Any]:
        """What the agent reads: each plane and object in cm."""

        def cm(v: float) -> float:
            return round(float(v) * 100.0, 1)

        return {
            "planes": [
                {"name": p.name, "top_cm": cm(p.z), "centre_cm": [cm(v) for v in p.centre],
                 "size_cm": [cm(v) for v in p.size], "floor": p.floor}
                for p in self.planes
            ],
            "objects": [
                {"name": o.name, "kind": o.kind, "centre_cm": [cm(v) for v in o.centre],
                 "size_cm": [cm(v) for v in o.size],
                 "yaw_deg": round(math.degrees(o.yaw), 1), "on": o.on,
                 "free": o.free, "material": o.material, "mass_kg": round(o.mass, 3)}
                for o in self.objects
            ],
        }  # fmt: skip
