"""Simulated depth cameras: render the nav simulator's world into depth and color.

:class:`WorldRenderer` raycasts a :class:`~almond_axol.nav.sim.World` (floor,
ceiling, walls, solid colored boxes) from a camera pose, one ray per pixel,
vectorized. Ray directions have optical ``z = 1``, so the hit parameter is the
depth itself. Surfaces get a fine 2 cm noise texture and face shading.

:class:`SimDepthSource` turns that into :class:`~almond_axol.scene.types.DepthFrame`
objects for one camera slot, with optional depth noise. With the ``robot``
option it also draws the robot's own arms and body into the depth (as the
spheres of :meth:`~almond_axol.scene.posing.RobotPoser.spheres`), so an arm
between the camera and the table hides the table, as on the robot.

The scene worker owns the sources: for a ``kind="sim"`` depth source it builds
a :class:`SimDepthSource` from the spec's ``shm_meta`` options
(:func:`sim_options`) and poses it from the robot history it is fed, so the
whole loop (Teleop publishes joints and base, the worker renders, fuses and
streams chunks) runs in ``--sim``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..nav.geometry import planar_matrix
from ..nav.sim import World, office_world, ray_boxes, tabletop_world, teleop_world
from .types import DepthFrame, DepthSourceSpec

SIM_DIMS = (320, 200)
SIM_HFOV_DEG = 100.0
SIM_FPS = 3.0
WORLDS = {"tabletop": tabletop_world, "office": office_world, "teleop": teleop_world}


class WorldRenderer:
    """Depth and color of a :class:`World` seen by a pinhole camera."""

    def __init__(self, world: World) -> None:
        self.world = world
        walls = [w for w in world.walls if not w.box_side]
        self._seg = np.array(
            [[w.x1, w.y1, w.x2, w.y2, w.height] for w in walls], float
        ).reshape(-1, 5)
        self._wall_rgb = np.array([w.color for w in walls], float).reshape(-1, 3)
        self._boxes = list(world.boxes)
        self._box_rgb = np.array([b.color for b in self._boxes], float).reshape(-1, 3)

    def render(
        self,
        T_world_cam: np.ndarray,
        K: tuple[float, float, float, float],
        width: int,
        height: int,
        max_range: float = 10.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """``(depth f32[h, w] m, rgb u8[h, w, 3])``; 0 depth where nothing is hit."""
        depth, rgb, _boxes = self.render_boxes(T_world_cam, K, width, height, max_range)
        return depth, rgb

    def render_boxes(
        self,
        T_world_cam: np.ndarray,
        K: tuple[float, float, float, float],
        width: int,
        height: int,
        max_range: float = 10.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """:meth:`render`'s depth and rgb, and which box (its index in the
        world's boxes at construction) each pixel shows, ``-1`` where none:
        the true mask for the sim servo (:class:`~almond_axol.servo.sim`)."""
        fx, fy, cx, cy = K
        u, v = np.meshgrid(
            np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64)
        )
        dc = np.stack(
            [(u.ravel() - cx) / fx, (v.ravel() - cy) / fy, np.ones(u.size)], axis=1
        )
        R = np.asarray(T_world_cam[:3, :3], float)
        o = np.asarray(T_world_cam[:3, 3], float)
        with np.errstate(all="ignore"):  # Accelerate's matmul raises spurious flags
            d = dc @ R.T
        n = len(d)
        best = np.full(n, np.inf)
        kind = np.zeros(n, np.int8)  # 0 none, 1 floor, 2 ceiling, 3 wall, 4 box
        sub = np.full(n, -1, np.int64)
        with np.errstate(divide="ignore", invalid="ignore"):
            r_floor = np.where(d[:, 2] < -1e-9, -o[2] / d[:, 2], np.inf)
            r_ceil = np.where(
                d[:, 2] > 1e-9, (self.world.ceiling - o[2]) / d[:, 2], np.inf
            )
        for r, k in ((r_floor, 1), (r_ceil, 2)):
            hit = (r > 1e-3) & (r < best)
            best = np.where(hit, r, best)
            kind[hit] = k
        if len(self._seg):
            p = self._seg[:, 0:2]
            e = self._seg[:, 2:4] - p
            dx, dy = d[:, 0:1], d[:, 1:2]
            denom = dx * e[None, :, 1] - dy * e[None, :, 0]
            wx = p[None, :, 0] - o[0]
            wy = p[None, :, 1] - o[1]
            with np.errstate(divide="ignore", invalid="ignore"):
                r = (wx * e[None, :, 1] - wy * e[None, :, 0]) / denom
                s = (wx * dy - wy * dx) / denom
            z = o[2] + r * d[:, 2:3]
            ok = (
                (np.abs(denom) > 1e-12)
                & (r > 1e-3)
                & (s >= 0)
                & (s <= 1)
                & (z >= 0)
                & (z <= self._seg[None, :, 4])
            )
            r = np.where(ok, r, np.inf)
            j = np.argmin(r, axis=1)
            rw = r[np.arange(n), j]
            hit = rw < best
            best = np.where(hit, rw, best)
            kind[hit] = 3
            sub[hit] = j[hit]
        if self._boxes:
            rb, jb = ray_boxes(o, d, self._boxes)
            hit = rb < best
            best = np.where(hit, rb, best)
            kind[hit] = 4
            sub[hit] = jb[hit]
        hit = np.isfinite(best) & (best <= max_range)
        depth = np.where(hit, best, 0.0).astype(np.float32).reshape(height, width)
        pts = o + d * np.where(hit, best, 0.0)[:, None]
        rgb = self._shade(pts, d, kind, sub, hit)
        boxes = np.where(hit & (kind == 4), sub, -1).reshape(height, width)
        return depth, rgb.reshape(height, width, 3), boxes

    def _shade(
        self,
        pts: np.ndarray,
        d: np.ndarray,
        kind: np.ndarray,
        sub: np.ndarray,
        hit: np.ndarray,
    ) -> np.ndarray:
        n = len(pts)
        base = np.zeros((n, 3))
        base[kind == 1] = self.world.floor_color
        base[kind == 2] = self.world.ceiling_color
        walls = kind == 3
        if walls.any():
            base[walls] = self._wall_rgb[sub[walls]]
        boxes = kind == 4
        shade = np.ones(n)
        if boxes.any():
            base[boxes] = self._box_rgb[sub[boxes]]
            # Face shading: tops brightest, sides by which way they face.
            shade[boxes] = self._box_face_shade(pts[boxes], sub[boxes])
        floor = kind == 1
        if floor.any():
            tile = (np.floor(pts[floor, 0] / 0.3) + np.floor(pts[floor, 1] / 0.3)) % 2
            shade[floor] *= 0.9 + 0.12 * tile
        cell = np.floor(pts / 0.02).astype(np.int64)
        h = (cell[:, 0] * 73856093) ^ (cell[:, 1] * 19349663) ^ (cell[:, 2] * 83492791)
        noise = ((h & 0xFF).astype(np.float64) / 255.0 - 0.5) * 0.35
        out = base * (shade + noise)[:, None]
        out[~hit] = 0.0
        return np.clip(out, 0, 255).astype(np.uint8)

    def _box_face_shade(self, pts: np.ndarray, which: np.ndarray) -> np.ndarray:
        lo = np.array([b.bounds()[0] for b in self._boxes])[which]
        hi = np.array([b.bounds()[1] for b in self._boxes])[which]
        dist = np.concatenate([np.abs(pts - lo), np.abs(pts - hi)], axis=1)
        face = np.argmin(dist, axis=1)  # 0-2 low faces, 3-5 high faces
        table = np.array([0.8, 0.7, 0.6, 0.9, 0.75, 1.1])
        return table[face]


ROBOT_COLOR = (205, 205, 210)


def draw_spheres(
    depth: np.ndarray,
    rgb: np.ndarray,
    K: tuple[float, float, float, float],
    T_world_cam: np.ndarray,
    centres: np.ndarray,
    radii: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """``depth`` and ``rgb`` with spheres (``centres`` in the world frame)
    drawn where they are nearer than what is there."""
    h, w = depth.shape
    fx, fy, cx, cy = K
    T = np.linalg.inv(np.asarray(T_world_cam, float))
    c = np.asarray(centres, float) @ T[:3, :3].T + T[:3, 3]
    out = depth.astype(np.float32).copy()
    color = rgb.copy()
    for (x, y, z), r in zip(c, np.asarray(radii, float), strict=True):
        if z - r <= 0.02:
            continue
        u0 = max(0, int(np.floor(cx + fx * (x - r) / (z - r))) - 1)
        u1 = min(w, int(np.ceil(cx + fx * (x + r) / (z - r))) + 2)
        v0 = max(0, int(np.floor(cy + fy * (y - r) / (z - r))) - 1)
        v1 = min(h, int(np.ceil(cy + fy * (y + r) / (z - r))) + 2)
        if u0 >= u1 or v0 >= v1:
            continue
        dx = (np.arange(u0, u1) - cx) / fx
        dy = (np.arange(v0, v1) - cy) / fy
        # A ray (dx, dy, 1) * s meets the sphere at the smaller root.
        a = dx[None, :] ** 2 + dy[:, None] ** 2 + 1.0
        b = dx[None, :] * x + dy[:, None] * y + z
        disc = b * b - a * (x * x + y * y + z * z - r * r)
        with np.errstate(invalid="ignore"):
            s = (b - np.sqrt(disc)) / a
        patch = out[v0:v1, u0:u1]
        hit = (disc >= 0) & (s > 0.02) & ((patch <= 0) | (s < patch))
        patch[hit] = s[hit].astype(np.float32)
        color[v0:v1, u0:u1][hit] = ROBOT_COLOR
    return out, color


def pinhole(
    width: int, height: int, hfov_deg: float = SIM_HFOV_DEG
) -> tuple[float, float, float, float]:
    """``(fx, fy, cx, cy)`` with square pixels and the given horizontal FOV."""
    fx = (width / 2) / math.tan(math.radians(hfov_deg) / 2)
    return fx, fx, (width - 1) / 2, (height - 1) / 2


@dataclass(frozen=True)
class SimOptions:
    world: str = "tabletop"
    dims: tuple[int, int] = SIM_DIMS
    hfov_deg: float = SIM_HFOV_DEG
    fps: float = SIM_FPS
    link: str | None = None
    noise: float = 0.0
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Where the scene frame's origin is in the world, ``(x, y, yaw)``: the
    sim robot's start pose (the scene frame is its odometry or map frame)."""
    robot: bool = False
    """Draw the robot's own arms and body into the depth."""


def sim_options(spec: DepthSourceSpec) -> SimOptions:
    """Options for a ``kind="sim"`` source from its ``shm_meta`` (None = defaults).

    Keys: ``world`` (``"tabletop"`` or ``"office"``), ``dims`` ``[w, h]``,
    ``hfov_deg``, ``fps``, ``link`` (the URDF camera frame, for a sim wrist
    camera), ``noise`` (depth noise std, m), ``origin`` (``[x, y, yaw]`` of the
    scene frame in the world), ``robot`` (draw the robot's arms and body
    into the depth).
    """
    meta: dict[str, Any] = dict(spec.shm_meta or {})
    dims = tuple(int(v) for v in meta.get("dims", SIM_DIMS))
    return SimOptions(
        world=str(meta.get("world", "tabletop")),
        dims=(dims[0], dims[1]),
        hfov_deg=float(meta.get("hfov_deg", SIM_HFOV_DEG)),
        fps=float(meta.get("fps", SIM_FPS)),
        link=meta.get("link"),
        noise=float(meta.get("noise", 0.0)),
        origin=tuple(float(v) for v in meta.get("origin", (0.0, 0.0, 0.0)))[:3],  # type: ignore[arg-type]
        robot=bool(meta.get("robot", False)),
    )


def sim_spec(
    slot: str = "overhead",
    *,
    world: str = "tabletop",
    model_name: str = "ZED X Mini",
    **options: Any,
) -> DepthSourceSpec:
    """A ``kind="sim"`` depth source for ``slot`` (options as :func:`sim_options`)."""
    meta = {"world": world, **options}
    return DepthSourceSpec(
        slot=slot,
        serial=0,
        model_name=model_name,
        kind="sim",
        shm_meta=meta,
        calib_resolution="SIM",
    )


class SimDepthSource:
    """Renders :class:`DepthFrame` objects for one simulated camera."""

    def __init__(
        self,
        slot: str,
        world: World,
        options: SimOptions | None = None,
        *,
        seed: int = 0,
    ) -> None:
        self.slot = slot
        self.options = options or SimOptions()
        self.renderer = WorldRenderer(world)
        w, h = self.options.dims
        self.K = pinhole(w, h, self.options.hfov_deg)
        self._rng = np.random.default_rng(seed)
        self._world_from_scene = planar_matrix(*self.options.origin)

    @classmethod
    def from_spec(cls, spec: DepthSourceSpec) -> SimDepthSource:
        opts = sim_options(spec)
        factory = WORLDS.get(opts.world, tabletop_world)
        return cls(spec.slot, factory(), opts)

    backend_name = "sim"

    def frame(
        self,
        t: float,
        T_world_cam: np.ndarray,
        robot: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> DepthFrame:
        """Render the camera at ``T_world_cam`` (scene frame). ``robot``:
        spheres ``(centres (n, 3) in the scene frame, radii)`` drawn in
        front of the world where they are nearer."""
        w, h = self.options.dims
        T_scene_cam = np.asarray(T_world_cam, float)
        T_world_cam = self._world_from_scene @ T_scene_cam
        depth, rgb = self.renderer.render(T_world_cam, self.K, w, h)
        if robot is not None and len(robot[0]):
            depth, rgb = draw_spheres(depth, rgb, self.K, T_scene_cam, *robot)
        if self.options.noise > 0:
            noisy = depth + self._rng.normal(
                0.0, self.options.noise, depth.shape
            ).astype(np.float32)
            depth = np.where(depth > 0, noisy, 0.0).astype(np.float32)
        return DepthFrame(
            slot=self.slot, t=float(t), depth=depth, rgb=rgb, K=self.K, w=w, h=h
        )
