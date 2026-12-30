"""Pictures for the robot agent, drawn offscreen with NumPy and OpenCV.

Two pictures, both made without a GPU or a display (a headless Jetson):

- :func:`robot_views`: the robot in its current pose, as the 3D view shows
  its URDF, from the front, the right side and above, in one labelled
  image. Each link's visual meshes are thinned once (vertex clustering, see
  :class:`RobotModel`), posed by forward kinematics
  (:class:`~almond_axol.scene.urdf_chain.UrdfChain`), projected
  orthographically and filled far to near with ``cv2.fillConvexPoly``
  (painter's order), shaded by how squarely each triangle faces the viewer.
- :func:`map_view`: the lidar map from above, with the robot's pose and
  heading, the waypoints and their names, the live scan, the drive's path,
  a metre grid and a scale bar.

Both return an RGB ``uint8`` image.
"""

from __future__ import annotations

import functools
import logging
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..lidar.config import pose_matrix
from ..scene.urdf_chain import BASE_LINKS, LIFT_JOINT, UrdfChain, lift_travel

_logger = logging.getLogger(__name__)

TORSO_LINK = "root"
# Vertex clustering cell (m): meshes are thinned to about this detail.
CLUSTER_M = 0.006
# Pixels per metre of the robot views, and the size of each view (px).
VIEW_PX = 360
BACKGROUND = (246, 246, 244)
GRID = (222, 222, 218)
INK = (40, 40, 40)
LEFT_COLOR = (214, 39, 40)
RIGHT_COLOR = (31, 119, 180)
SCENE_COLOR = (150, 150, 150)


@dataclass(frozen=True)
class _Part:
    link: str
    vertices: np.ndarray
    """``(n, 3)`` in the link's frame (the visual's origin applied)."""
    faces: np.ndarray
    """``(m, 3)`` vertex indices."""
    color: tuple[int, int, int]


@dataclass(frozen=True)
class View:
    """One view: the direction the viewer looks, and the image's axes."""

    name: str
    look: tuple[float, float, float]
    right: tuple[float, float, float]
    up: tuple[float, float, float]


VIEWS = (
    View("Front (facing the robot)", (-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    View("Right side (front to the right)", (0.0, 1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    View("Top (front up)", (0.0, 0.0, -1.0), (0.0, -1.0, 0.0), (1.0, 0.0, 0.0)),
)  # fmt: skip


def _cluster(
    vertices: np.ndarray, faces: np.ndarray, cell: float
) -> tuple[np.ndarray, np.ndarray]:
    """Merge vertices in the same ``cell`` and drop the faces that collapse
    or repeat. The faces keep their winding."""
    keys = np.floor(vertices / cell).astype(np.int64)
    _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    merged = vertices[first].astype(np.float32)
    f = inverse.reshape(-1)[faces]
    keep = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])
    f = f[keep]
    if not len(f):
        return merged, np.zeros((0, 3), np.int32)
    _, idx = np.unique(np.sort(f, axis=1), axis=0, return_index=True)
    return merged, f[np.sort(idx)].astype(np.int32)


def _mesh_file(urdf: Path, filename: str) -> Path | None:
    if filename.startswith("package://"):
        rest = filename[len("package://") :].split("/", 1)
        filename = rest[1] if len(rest) > 1 else rest[0]
    path = (urdf.parent / filename).resolve()
    if path.exists():
        return path
    found = urdf.parent / "meshes" / Path(filename).name
    return found if found.exists() else None


def _floats(text: str | None) -> list[float]:
    return [float(v) for v in (text or "0 0 0").split()]


def _rgba(text: str | None) -> tuple[int, int, int] | None:
    if not text:
        return None
    try:
        r, g, b = (float(v) for v in text.split()[:3])
    except ValueError:
        return None
    return (round(r * 255), round(g * 255), round(b * 255))


class RobotModel:
    """A URDF's visual meshes, thinned, and its forward kinematics."""

    def __init__(self, path: Path, cell: float = CLUSTER_M) -> None:
        import trimesh  # noqa: PLC0415

        path = Path(path)
        xml = path.read_text()
        self.path = path
        self.chain = UrdfChain(xml)
        self.lift_travel = lift_travel(path)
        # Drawn in the floor's frame when the URDF has one (z = 0 on the floor).
        self.base = next((b for b in BASE_LINKS if b in self.chain.links), None)
        root = ET.fromstring(xml)
        named = {
            m.get("name"): _rgba(m.find("color").get("rgba"))  # type: ignore[union-attr]
            for m in root.findall("material")
            if m.find("color") is not None
        }
        parts: list[_Part] = []
        for link in root.findall("link"):
            for visual in link.findall("visual"):
                mesh = visual.find("geometry/mesh")
                if mesh is None or not mesh.get("filename"):
                    continue
                file = _mesh_file(path, str(mesh.get("filename")))
                if file is None:
                    continue
                try:
                    loaded = trimesh.load(file, force="mesh")
                except Exception:  # noqa: BLE001 - draw the rest
                    _logger.warning("render: can't read %s", file)
                    continue
                scale = np.array(
                    [float(v) for v in (mesh.get("scale") or "1 1 1").split()]
                )
                origin = visual.find("origin")
                xyz = _floats(None if origin is None else origin.get("xyz"))
                rpy = _floats(None if origin is None else origin.get("rpy"))
                T = pose_matrix(*xyz, *rpy)
                v = np.asarray(loaded.vertices, np.float64) * scale
                v = v @ T[:3, :3].T + T[:3, 3]
                verts, faces = _cluster(v, np.asarray(loaded.faces, np.int64), cell)
                if not len(faces):
                    continue
                material = visual.find("material")
                color = None
                if material is not None:
                    c = material.find("color")
                    color = _rgba(c.get("rgba")) if c is not None else None
                    color = color or named.get(material.get("name"))
                parts.append(
                    _Part(str(link.get("name")), verts, faces, color or (170, 170, 170))
                )
        self.parts = parts

    @property
    def triangles(self) -> int:
        return sum(len(p.faces) for p in self.parts)

    def _world(self, link: str, q: dict[str, float]) -> np.ndarray:
        if self.base is None:
            return self.chain.world(link, q)
        return self.chain.relative(link, self.base, q)

    def link_poses(self, q: dict[str, float]) -> dict[str, np.ndarray]:
        """Each drawn link's pose in the drawing frame (the floor's)."""
        links = {p.link for p in self.parts}
        return {
            link: self._world(link, q) for link in links if link in self.chain.links
        }

    def posed(self, q: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
        """Every triangle in the root frame ``(n, 3, 3)`` and its colour ``(n, 3)``."""
        poses = self.link_poses(q)
        tris, colors = [], []
        for part in self.parts:
            T = poses.get(part.link)
            if T is None:
                continue
            v = part.vertices @ T[:3, :3].T.astype(np.float32) + T[:3, 3].astype(
                np.float32
            )
            tris.append(v[part.faces])
            colors.append(
                np.tile(np.array(part.color, np.float32), (len(part.faces), 1))
            )
        if not tris:
            return np.zeros((0, 3, 3), np.float32), np.zeros((0, 3), np.float32)
        return np.concatenate(tris), np.concatenate(colors)

    def torso(self, q: dict[str, float]) -> np.ndarray:
        """``T_floor_torso`` at ``q`` (the torso frame is the arms' and
        the gripper positions'; identity without a torso link)."""
        if TORSO_LINK not in self.chain.links:
            return np.eye(4)
        return self._world(TORSO_LINK, q)

    def lift_q(self, raised: float | None) -> dict[str, float]:
        """The lift joint for a height (0 lowered, 1 raised; None: raised)."""
        if not self.lift_travel:
            return {}
        r = 1.0 if raised is None else min(max(float(raised), 0.0), 1.0)
        return {LIFT_JOINT: (1.0 - r) * self.lift_travel}


@functools.lru_cache(maxsize=4)
def robot_model(path: Path) -> RobotModel:
    """The thinned model of the URDF at ``path`` (cached)."""
    return RobotModel(Path(path))


# -- drawing --------------------------------------------------------------------


def _text(img: np.ndarray, text: str, org: tuple[int, int], scale: float = 0.5,
          color: tuple[int, int, int] = INK, thick: int = 1) -> None:  # fmt: skip
    import cv2  # noqa: PLC0415

    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255),
                thick + 3, cv2.LINE_AA)  # fmt: skip
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick,
                cv2.LINE_AA)  # fmt: skip


def _nice_step(span_m: float, target_lines: int) -> float:
    raw = span_m / max(1, target_lines)
    for step in (0.05, 0.1, 0.2, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0):
        if step >= raw:
            return step
    return 100.0


@dataclass
class Marker:
    """A point to mark in the robot views (root frame), with a label."""

    point: np.ndarray
    label: str
    color: tuple[int, int, int]


def draw_view(
    tris: np.ndarray,
    colors: np.ndarray,
    view: View,
    center: np.ndarray,
    scale: float,
    size: tuple[int, int],
    *,
    markers: list[Marker] | None = None,
    points: np.ndarray | None = None,
    floor_z: float | None = 0.0,
) -> np.ndarray:
    """One orthographic view of posed triangles (see the module docs)."""
    import cv2  # noqa: PLC0415

    w, h = size
    img = np.full((h, w, 3), BACKGROUND, np.uint8)
    look, right, up = (
        np.array(a, np.float32) for a in (view.look, view.right, view.up)
    )

    def project(p: np.ndarray) -> np.ndarray:
        d = p - center.astype(np.float32)
        return np.stack([w / 2 + (d @ right) * scale, h / 2 - (d @ up) * scale], -1)

    # A grid in the view's plane, through the centre.
    step = _nice_step(max(w, h) / scale, 8)
    for axis, length, horizontal in ((right, w, False), (up, h, True)):
        c = float(center @ axis)
        lo = c - (length / 2) / scale
        hi = c + (length / 2) / scale
        k = math.ceil(lo / step)
        while k * step <= hi:
            off = (k * step - c) * scale
            if horizontal:
                y = round(h / 2 - off)
                cv2.line(img, (0, y), (w, y), GRID, 1)
            else:
                x = round(w / 2 + off)
                cv2.line(img, (x, 0), (x, h), GRID, 1)
            k += 1
    if floor_z is not None and abs(float(up[2])) > 0.9:
        y = round(h / 2 - (floor_z - float(center @ up)) * scale)
        cv2.line(img, (0, y), (w, y), (170, 160, 140), 2)

    if points is not None and len(points):
        px = project(points.astype(np.float32))
        ok = (px[:, 0] >= 0) & (px[:, 0] < w) & (px[:, 1] >= 0) & (px[:, 1] < h)
        px = px[ok].astype(np.int32)
        img[px[:, 1], px[:, 0]] = SCENE_COLOR

    if len(tris):
        e1 = tris[:, 1] - tris[:, 0]
        e2 = tris[:, 2] - tris[:, 0]
        n = np.cross(e1, e2)
        norm = np.linalg.norm(n, axis=1)
        good = norm > 1e-12
        tris, colors, n, norm = tris[good], colors[good], n[good], norm[good]
        facing = np.abs((n @ look) / norm)
        shade = 0.45 + 0.55 * facing
        depth = tris.mean(axis=1) @ look
        order = np.argsort(-depth)  # far first
        px = project(tris.reshape(-1, 3)).reshape(-1, 3, 2)
        px = np.round(px * 4).astype(np.int32)  # 2 fractional bits
        fill = np.clip(colors * shade[:, None], 0, 255).astype(np.uint8)
        lo = px.min(axis=1)
        hi = px.max(axis=1)
        on = (hi[:, 0] >= 0) & (hi[:, 1] >= 0) & (lo[:, 0] < w * 4) & (lo[:, 1] < h * 4)
        for i in order[on[order]]:
            c = fill[i]
            cv2.fillConvexPoly(img, px[i], (int(c[0]), int(c[1]), int(c[2])),
                               cv2.LINE_AA, 2)  # fmt: skip

    for m in markers or []:
        x, y = (round(float(v)) for v in project(m.point.astype(np.float32)))
        cv2.circle(img, (x, y), 7, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.circle(img, (x, y), 7, m.color, 2, cv2.LINE_AA)
        _text(img, m.label, (x + 10, y - 8), 0.45, m.color, 1)

    # Scale bar.
    bar = step
    x0, y0 = 12, h - 14
    cv2.line(img, (x0, y0), (x0 + round(bar * scale), y0), INK, 2)
    _text(img, _length(bar), (x0, y0 - 6), 0.42)
    _text(img, view.name, (10, 20), 0.5)
    cv2.rectangle(img, (0, 0), (w - 1, h - 1), (200, 200, 196), 1)
    return img


def _length(m: float) -> str:
    return f"{m:g} m" if m >= 1 else f"{round(m * 100):g} cm"


def robot_views(
    model: RobotModel,
    q: dict[str, float],
    *,
    markers: list[Marker] | None = None,
    points: np.ndarray | None = None,
    view_px: int = VIEW_PX,
) -> np.ndarray:
    """The robot at joint values ``q`` from the front, the side and above,
    side by side, at one scale. ``markers`` and ``points`` are in the
    URDF's root frame."""
    tris, colors = model.posed(q)
    if len(tris):
        flat = tris.reshape(-1, 3)
        lo, hi = flat.min(axis=0), flat.max(axis=0)
    else:
        lo, hi = np.array([-0.5, -0.5, 0.0]), np.array([0.5, 0.5, 1.5])
    for m in markers or []:
        lo, hi = np.minimum(lo, m.point), np.maximum(hi, m.point)
    center = (lo + hi) / 2
    span = float(np.max(hi - lo)) * 1.12 + 0.05
    scale = view_px / span
    images = [
        draw_view(
            tris,
            colors,
            v,
            center,
            scale,
            (view_px, view_px),
            markers=markers,
            points=points,
        )  # fmt: skip
        for v in VIEWS
    ]
    return np.concatenate(images, axis=1)


# -- the map ----------------------------------------------------------------------


def map_view(
    points: np.ndarray,
    *,
    pose: np.ndarray | None = None,
    scan: np.ndarray | None = None,
    waypoints: list[dict[str, Any]] | None = None,
    path: list[list[float]] | None = None,
    obstacles: np.ndarray | None = None,
    around_m: float | None = None,
    size_px: int = 1000,
    title: str = "",
) -> tuple[np.ndarray, dict[str, Any]]:
    """The map from above: +x to the right, +y up (see the module docs).

    ``points`` are map-frame voxels ``(n, 3)``; ``pose`` is ``T_map_base``;
    ``scan`` is the live scan in the base frame. ``around_m`` shows only that
    far around the robot. Returns the image and how it is laid out
    (``{"metres_per_pixel", "x_range", "y_range", "grid_m"}``).
    """
    import cv2  # noqa: PLC0415

    pts = np.asarray(points, np.float32).reshape(-1, 3)
    # Leave out the floor and the ceiling: walls and furniture remain.
    if len(pts):
        pts = pts[(pts[:, 2] > 0.15) & (pts[:, 2] < 2.0)]
    here = None if pose is None else np.asarray(pose, np.float64)
    if around_m is not None and here is not None:
        cx, cy = float(here[0, 3]), float(here[1, 3])
        lo = np.array([cx - around_m, cy - around_m])
        hi = np.array([cx + around_m, cy + around_m])
    else:
        xy = [pts[:, :2]] if len(pts) else []
        if here is not None:
            xy.append(here[None, :2, 3].astype(np.float32))
        for wp in waypoints or []:
            xy.append(np.array([[wp["x"], wp["y"]]], np.float32))
        if xy:
            allxy = np.concatenate(xy)
            lo, hi = allxy.min(axis=0) - 1.0, allxy.max(axis=0) + 1.0
        else:
            lo, hi = np.array([-5.0, -5.0]), np.array([5.0, 5.0])
    span = hi - lo
    scale = (size_px - 40) / float(max(span.max(), 1.0))
    w = int(round(span[0] * scale)) + 40
    h = int(round(span[1] * scale)) + 70
    img = np.full((h, w, 3), BACKGROUND, np.uint8)
    top = 30

    def to_px(xy: np.ndarray) -> np.ndarray:
        xy = np.asarray(xy, np.float64).reshape(-1, 2)
        return np.stack(
            [20 + (xy[:, 0] - lo[0]) * scale, top + (hi[1] - xy[:, 1]) * scale], -1
        )

    grid = _nice_step(float(span.max()), 12)
    grid = max(grid, 1.0)
    k = math.ceil(lo[0] / grid)
    while k * grid <= hi[0]:
        x = int(round(to_px(np.array([k * grid, 0.0]))[0, 0]))
        cv2.line(img, (x, top), (x, top + int(span[1] * scale)), GRID, 1)
        k += 1
    k = math.ceil(lo[1] / grid)
    while k * grid <= hi[1]:
        y = int(round(to_px(np.array([0.0, k * grid]))[0, 1]))
        cv2.line(img, (20, y), (20 + int(span[0] * scale), y), GRID, 1)
        k += 1
    origin = to_px(np.zeros(2))[0]
    if 0 <= origin[0] < w and 0 <= origin[1] < h:
        o = (int(origin[0]), int(origin[1]))
        cv2.drawMarker(img, o, (150, 150, 150), cv2.MARKER_CROSS, 12, 1)

    def dots(xy: np.ndarray, color: tuple[int, int, int], r: int) -> None:
        px = np.round(to_px(xy)).astype(np.int32)
        ok = (
            (px[:, 0] >= 20)
            & (px[:, 0] <= 20 + span[0] * scale)
            & (px[:, 1] >= top)
            & (px[:, 1] <= top + span[1] * scale)
        )
        px = px[ok]
        if r <= 1:
            # One pixel, or a 2 x 2 square for r = 1.
            for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1))[: 1 if r <= 0 else 4]:
                img[
                    np.minimum(px[:, 1] + dy, h - 1), np.minimum(px[:, 0] + dx, w - 1)
                ] = color
        else:
            for x, y in px:
                cv2.circle(img, (int(x), int(y)), r, color, -1)

    if len(pts):
        dots(pts[:, :2], (60, 60, 60), 0 if scale < 30 else 1)
    if obstacles is not None and len(obstacles):
        dots(np.asarray(obstacles).reshape(-1, 2), (230, 140, 30), 2)
    if path:
        line = np.round(to_px(np.asarray(path, np.float64))).astype(np.int32)
        cv2.polylines(img, [line], False, (46, 160, 67), 2, cv2.LINE_AA)
    if scan is not None and here is not None and len(scan):
        s = np.asarray(scan, np.float64).reshape(-1, 3)
        s = s[(s[:, 2] > 0.1) & (s[:, 2] < 2.0)]
        world = s @ here[:3, :3].T + here[:3, 3]
        dots(world[:, :2], (220, 40, 40), 1)
    for wp in waypoints or []:
        p = to_px(np.array([wp["x"], wp["y"]]))[0]
        c = (int(round(p[0])), int(round(p[1])))
        cv2.circle(img, c, 6, (120, 60, 200), -1, cv2.LINE_AA)
        yaw = float(wp.get("yaw") or 0.0)
        tip = (
            int(round(c[0] + 14 * math.cos(yaw))),
            int(round(c[1] - 14 * math.sin(yaw))),
        )
        cv2.line(img, c, tip, (120, 60, 200), 2, cv2.LINE_AA)
        _text(img, str(wp.get("name", "")), (c[0] + 9, c[1] - 8), 0.5, (90, 40, 160))
    if here is not None:
        x, y = float(here[0, 3]), float(here[1, 3])
        yaw = math.atan2(here[1, 0], here[0, 0])
        c = to_px(np.array([x, y]))[0]
        r = max(12.0, 0.45 * scale)
        pts_tri = np.array(
            [
                [c[0] + r * math.cos(yaw), c[1] - r * math.sin(yaw)],
                [c[0] + 0.7 * r * math.cos(yaw + 2.5), c[1] - 0.7 * r * math.sin(yaw + 2.5)],
                [c[0] + 0.7 * r * math.cos(yaw - 2.5), c[1] - 0.7 * r * math.sin(yaw - 2.5)],
            ]
        )  # fmt: skip
        cv2.fillConvexPoly(
            img, np.round(pts_tri).astype(np.int32), (31, 119, 180), cv2.LINE_AA
        )
        cv2.polylines(
            img,
            [np.round(pts_tri).astype(np.int32)],
            True,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        _text(img, "robot", (int(c[0] + r + 4), int(c[1] + 4)), 0.5, (31, 119, 180))
    # The grid's coordinates, along the bottom and the left.
    bottom = top + int(span[1] * scale)
    k = math.ceil(lo[0] / grid)
    while k * grid <= hi[0]:
        x = int(round(to_px(np.array([k * grid, 0.0]))[0, 0]))
        if x > 50:
            _text(img, f"{k * grid:g}", (x + 2, bottom - 4), 0.4, (120, 120, 120))
        k += 1
    k = math.ceil(lo[1] / grid)
    while k * grid <= hi[1]:
        y = int(round(to_px(np.array([0.0, k * grid]))[0, 1]))
        if y > top + 16:
            _text(img, f"{k * grid:g}", (22, y - 3), 0.4, (120, 120, 120))
        k += 1
    # Scale bar and the title.
    bar = grid
    y0 = h - 14
    cv2.line(img, (20, y0), (20 + int(round(bar * scale)), y0), INK, 3)
    _text(img, f"{_length(bar)} (grid)", (20, y0 - 8), 0.5)
    _text(img, title or "Map from above: +x right, +y up", (12, 20), 0.55)
    layout = {
        "metres_per_pixel": round(1.0 / scale, 4),
        "x_range": [round(float(lo[0]), 2), round(float(hi[0]), 2)],
        "y_range": [round(float(lo[1]), 2), round(float(hi[1]), 2)],
        "grid_m": grid,
    }
    return img, layout


def pixel_xy(layout: dict[str, Any], px: float, py: float) -> tuple[float, float]:
    """The map point under pixel ``(px, py)`` of a :func:`map_view` image."""
    m = layout["metres_per_pixel"]
    x0 = layout["x_range"][0]
    y1 = layout["y_range"][1]
    return x0 + (px - 20) * m, y1 - (py - 30) * m
