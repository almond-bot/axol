"""A simulated room, Mid-360 and Jelly base for testing navigation without hardware.

The world is a floor, a ceiling, vertical wall segments (each with its own
height) and colored boxes. A box standing on the floor is also a short
"wall" loop, which is what :class:`SimLidar` sees of it; a box raised off the
floor (an item on a table) is cast as a solid box. :class:`SimLidar` casts a
Mid-360-like ray pattern (360° around, -7° to +52° up) into it.
:class:`SimBase` integrates normalised Jelly commands with the same slew
limit and speed scale the real base uses, so the controller sees realistic lag.

The depth-camera simulator (:mod:`almond_axol.scene.sim`) renders the same
world, with every box solid (tops included) and colored.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..lidar.stream import LidarFrame
from .geometry import Pose2D, inverse, planar_matrix, transform_points

Color = tuple[int, int, int]

WALL_COLOR: Color = (214, 210, 200)
FLOOR_COLOR: Color = (150, 140, 128)
CEILING_COLOR: Color = (235, 235, 235)
BOX_COLOR: Color = (170, 120, 70)


@dataclass
class Wall:
    x1: float
    y1: float
    x2: float
    y2: float
    height: float = 2.5
    color: Color = WALL_COLOR
    box_side: bool = False
    """One side of a :class:`Box` (the camera renders the box instead)."""


@dataclass
class Box:
    """An axis-aligned solid box: ``sx`` x ``sy`` footprint centred on
    ``(cx, cy)``, from ``z0`` up to ``z0 + h``."""

    cx: float
    cy: float
    sx: float
    sy: float
    h: float
    z0: float = 0.0
    color: Color = BOX_COLOR

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """``(lo, hi)`` corners."""
        lo = np.array([self.cx - self.sx / 2, self.cy - self.sy / 2, self.z0])
        hi = np.array([self.cx + self.sx / 2, self.cy + self.sy / 2, self.z0 + self.h])
        return lo, hi


@dataclass
class World:
    walls: list[Wall] = field(default_factory=list)
    ceiling: float = 3.0
    boxes: list[Box] = field(default_factory=list)
    floor_color: Color = FLOOR_COLOR
    ceiling_color: Color = CEILING_COLOR

    def add_box(
        self,
        cx: float,
        cy: float,
        sx: float,
        sy: float,
        h: float,
        *,
        z0: float = 0.0,
        color: Color = BOX_COLOR,
    ) -> Box:
        """Add a solid box. On the floor (``z0 == 0``) it is also four walls."""
        box = Box(cx, cy, sx, sy, h, z0, color)
        self.boxes.append(box)
        if z0 == 0.0:
            x0, x1, y0, y1 = cx - sx / 2, cx + sx / 2, cy - sy / 2, cy + sy / 2
            for a, b in (
                ((x0, y0), (x1, y0)),
                ((x1, y0), (x1, y1)),
                ((x1, y1), (x0, y1)),
                ((x0, y1), (x0, y0)),
            ):
                self.walls.append(Wall(a[0], a[1], b[0], b[1], h, color, True))
        return box

    def segments(self) -> np.ndarray:
        return np.array([[w.x1, w.y1, w.x2, w.y2, w.height] for w in self.walls], float)

    def raised_boxes(self) -> list[Box]:
        """Boxes off the floor (the lidar casts these as solids, not walls)."""
        return [b for b in self.boxes if b.z0 != 0.0]


def ray_boxes(
    o: np.ndarray, d: np.ndarray, boxes: list[Box]
) -> tuple[np.ndarray, np.ndarray]:
    """Nearest entry range along rays into solid boxes (slab test).

    ``o`` is ``(3,)`` or ``(n, 3)``, ``d`` is ``(n, 3)``. Returns ``(range,
    box index)``: ``inf`` and ``-1`` where a ray misses every box. A ray that
    starts inside a box doesn't hit it.
    """
    n = len(d)
    best = np.full(n, np.inf)
    which = np.full(n, -1, np.int64)
    if not boxes:
        return best, which
    o = np.broadcast_to(np.asarray(o, float), (n, 3))
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = 1.0 / d
    for k, box in enumerate(boxes):
        lo, hi = box.bounds()
        with np.errstate(invalid="ignore"):
            t0 = (lo - o) * inv
            t1 = (hi - o) * inv
        near = np.nanmax(np.minimum(t0, t1), axis=1)
        far = np.nanmin(np.maximum(t0, t1), axis=1)
        hit = (near <= far) & (near > 1e-3) & (near < best)
        best = np.where(hit, near, best)
        which = np.where(hit, k, which)
    return best, which


def office_world() -> World:
    """An 10 x 7 m room with an inner wall, a doorway and a few boxes."""
    w = World()
    for a, b in (
        ((0, 0), (10, 0)),
        ((10, 0), (10, 7)),
        ((10, 7), (0, 7)),
        ((0, 7), (0, 0)),
    ):
        w.walls.append(Wall(a[0], a[1], b[0], b[1], 3.0))
    # Inner wall at x=5 with a 1.4 m doorway between y=2.8 and y=4.2.
    w.walls.append(Wall(5, 0, 5, 2.8, 3.0))
    w.walls.append(Wall(5, 4.2, 5, 7, 3.0))
    w.add_box(2.0, 5.5, 1.2, 0.8, 0.75, color=(150, 105, 60))  # table
    w.add_box(7.5, 1.5, 0.6, 0.6, 1.2, color=(90, 110, 140))  # cabinet
    w.add_box(8.0, 5.0, 1.6, 0.5, 0.9, color=(120, 130, 90))  # bench
    w.add_box(3.0, 1.2, 0.4, 0.4, 1.8, color=(200, 190, 160))  # pillar-ish shelf
    return w


TABLE_HEIGHT = 0.73

# Where a simulated Teleop's robot starts in :func:`teleop_world`, facing +x:
# clear floor in the office's first room.
TELEOP_START = (1.5, 3.5, 0.0)


def teleop_world() -> World:
    """The office of :func:`office_world` with a table to work at.

    A simulated Teleop starts the robot at :data:`TELEOP_START`, facing a
    0.7 x 1.2 m table whose near edge is 0.35 m ahead of the base centre,
    with a few colored items on it to pick.
    """
    w = office_world()
    x0, y0, _yaw = TELEOP_START
    tx, top = x0 + 0.7, TABLE_HEIGHT
    w.add_box(tx, y0, 0.7, 1.2, top, color=(160, 115, 70))
    w.add_box(tx - 0.15, y0 + 0.25, 0.08, 0.08, 0.08, z0=top, color=(200, 40, 40))
    w.add_box(tx, y0 - 0.2, 0.16, 0.12, 0.12, z0=top, color=(40, 170, 70))
    w.add_box(tx + 0.1, y0 + 0.05, 0.06, 0.06, 0.12, z0=top, color=(40, 80, 200))
    w.add_box(tx - 0.2, y0 - 0.35, 0.24, 0.18, 0.02, z0=top, color=(230, 200, 40))
    return w


def tabletop_world(
    table_x: float = 0.65, table_y: float = 0.0, table_height: float = TABLE_HEIGHT
) -> World:
    """A 4 x 4 m room with a table in front of a robot at the origin facing +x.

    The table (0.7 x 1.2 m, top at ``table_height``) has its near edge
    ``table_x - 0.35`` m ahead of the origin, with a few colored items on it:
    a red block, a green box, a blue can-sized block and a yellow tray.
    """
    w = World(ceiling=2.8)
    x0, x1, y0, y1 = -1.5, 2.5, -2.0, 2.0
    for a, b in (
        ((x0, y0), (x1, y0)),
        ((x1, y0), (x1, y1)),
        ((x1, y1), (x0, y1)),
        ((x0, y1), (x0, y0)),
    ):
        w.walls.append(Wall(a[0], a[1], b[0], b[1], 2.8))
    top = table_height
    w.add_box(table_x, table_y, 0.7, 1.2, top, color=(160, 115, 70))
    w.add_box(
        table_x - 0.1, table_y + 0.25, 0.08, 0.08, 0.08, z0=top, color=(200, 40, 40)
    )
    w.add_box(
        table_x + 0.05, table_y - 0.2, 0.16, 0.12, 0.12, z0=top, color=(40, 170, 70)
    )
    w.add_box(
        table_x + 0.15, table_y + 0.05, 0.06, 0.06, 0.12, z0=top, color=(40, 80, 200)
    )
    w.add_box(
        table_x - 0.15, table_y - 0.35, 0.24, 0.18, 0.02, z0=top, color=(230, 200, 40)
    )
    w.add_box(2.2, 1.4, 0.5, 0.5, 1.0, color=(110, 110, 120))  # cabinet in the corner
    return w


class SimLidar:
    """Cast a Mid-360-like scan from a pose in a :class:`World`.

    ``blind`` hides a sector of the view, as the robot's own lift, arms and
    body hide part of a real lidar's: ``(centre, half_width)`` in radians of
    the ray's heading in the base frame (0 ahead, pi behind). Those rays
    return nothing, as they do once the odometry drops points on the robot.
    """

    def __init__(
        self,
        world: World,
        t_base_lidar: np.ndarray,
        *,
        points_per_frame: int = 8000,
        noise: float = 0.01,
        seed: int = 0,
        blind: tuple[float, float] | None = None,
    ) -> None:
        self.world = world
        self.t_base_lidar = t_base_lidar
        self.n = points_per_frame
        self.noise = noise
        self.rng = np.random.default_rng(seed)
        self.blind = blind
        self._seq = 0

    def rays(self) -> np.ndarray:
        az = self.rng.uniform(0, 2 * math.pi, self.n)
        # Mid-360: -7° to 52°, denser near the horizon.
        el = np.radians(self.rng.uniform(-7.0, 52.0, self.n))
        return np.stack(
            [np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], 1
        )

    def cast(self, t_world_lidar: np.ndarray, dirs_lidar: np.ndarray) -> np.ndarray:
        """Ranges (inf for no hit) along lidar-frame directions."""
        o = t_world_lidar[:3, 3]
        d = dirs_lidar @ t_world_lidar[:3, :3].T
        best = np.full(len(d), np.inf)
        # Floor and ceiling.
        with np.errstate(divide="ignore", invalid="ignore"):
            r_floor = np.where(d[:, 2] < -1e-6, -o[2] / d[:, 2], np.inf)
            r_ceil = np.where(
                d[:, 2] > 1e-6, (self.world.ceiling - o[2]) / d[:, 2], np.inf
            )
        best = np.minimum(best, np.minimum(r_floor, r_ceil))
        seg = self.world.segments()
        if len(seg):
            p = seg[:, 0:2]
            e = seg[:, 2:4] - p  # (m,2)
            dx, dy = d[:, 0:1], d[:, 1:2]  # (n,1)
            denom = dx * e[None, :, 1] - dy * e[None, :, 0]  # (n,m)
            wx = p[None, :, 0] - o[0]
            wy = p[None, :, 1] - o[1]
            with np.errstate(divide="ignore", invalid="ignore"):
                r = (wx * e[None, :, 1] - wy * e[None, :, 0]) / denom
                u = (wx * dy - wy * dx) / denom
            z = o[2] + r * d[:, 2:3]
            ok = (
                (np.abs(denom) > 1e-9)
                & (r > 1e-3)
                & (u >= 0)
                & (u <= 1)
                & (z >= 0)
                & (z <= seg[None, :, 4])
            )
            r = np.where(ok, r, np.inf)
            best = np.minimum(best, r.min(axis=1))
        raised = self.world.raised_boxes()
        if raised:
            best = np.minimum(best, ray_boxes(o, d, raised)[0])
        return best

    def scan(self, base: Pose2D, stamp: float, max_range: float = 40.0) -> LidarFrame:
        t_world_lidar = base.matrix() @ self.t_base_lidar
        dirs = self.rays()
        rng = self.cast(t_world_lidar, dirs)
        hit = np.isfinite(rng) & (rng < max_range) & (rng > 0.1)
        if self.blind is not None:
            centre, half = self.blind
            d = dirs @ self.t_base_lidar[:3, :3].T
            off = np.arctan2(d[:, 1], d[:, 0]) - centre
            hit &= np.abs(np.remainder(off + math.pi, 2 * math.pi) - math.pi) > half
        rng = rng[hit] + self.rng.normal(0.0, self.noise, hit.sum())
        xyz = (dirs[hit] * rng[:, None]).astype(np.float32)
        n = len(xyz)
        frame = LidarFrame(
            stamp=stamp,
            sensor_ns=int(stamp * 1e9),
            xyz=xyz,
            reflectivity=np.full(n, 100, np.uint8),
            tag=np.zeros(n, np.uint8),
            times=np.zeros(n, np.float32),
            duration=0.0,
            seq=self._seq,
        )
        self._seq += 1
        return frame


class SimBase:
    """Kinematic omni base driven by normalised Jelly commands.

    Mirrors the real base's behaviour that matters to a controller: the body
    command is slew limited (``slew`` per second, one vector limit, like the
    Rust core) and scaled to ``max_linear`` m/s and ``max_angular`` rad/s.
    """

    def __init__(
        self,
        pose: Pose2D,
        *,
        max_linear: float = 0.7,
        max_angular: float = 1.5,
        slew: float = 0.25,
        scale_error: float = 0.0,
    ) -> None:
        self.pose = pose
        self.max_linear = max_linear
        self.max_angular = max_angular
        self.slew = slew
        self.scale = 1.0 + scale_error
        self.cmd = np.zeros(3)  # slew-limited normalised (vx, vy, wz)
        self.target = np.zeros(3)

    def set_command(self, vx: float, vy: float, wz: float, lift: int = 0) -> None:
        self.target = np.clip(np.array([vx, vy, wz], float), -1.0, 1.0)

    def step(self, dt: float) -> None:
        diff = self.target - self.cmd
        step = np.linalg.norm(diff)
        limit = self.slew * dt
        self.cmd = (
            self.target.copy() if step <= limit else self.cmd + diff * (limit / step)
        )
        vx, vy = (
            self.cmd[0] * self.max_linear * self.scale,
            self.cmd[1] * self.max_linear * self.scale,
        )
        wz = self.cmd[2] * self.max_angular * self.scale
        p = self.pose
        c, s = math.cos(p.yaw), math.sin(p.yaw)
        self.pose = Pose2D(
            p.x + (c * vx - s * vy) * dt,
            p.y + (s * vx + c * vy) * dt,
            p.yaw + wz * dt,
        )


class SimRobot:
    """A real-time simulated robot: a lidar on a :class:`SimBase` in a world.

    Quacks like both a :class:`~almond_axol.lidar.LidarStream` (``frames()``,
    ``imu_between()``) and a Jelly (``set_command()``), so the mapping and
    navigation commands run unchanged with ``--sim``. With a ``route`` it
    follows those poses instead of taking drive commands (for mapping).
    Like Jelly, it stops when commands go stale.
    """

    def __init__(
        self,
        world: World,
        t_base_lidar: np.ndarray,
        start: Pose2D,
        *,
        route: list[Pose2D] | None = None,
        period: float = 0.1,
        realtime: bool = True,
        points_per_frame: int = 12000,
        command_timeout: float = 0.2,
    ) -> None:
        self.lidar = SimLidar(world, t_base_lidar, points_per_frame=points_per_frame)
        self.base = SimBase(start)
        self.route = list(route or [])
        self.period = period
        self.realtime = realtime
        self.command_timeout = command_timeout
        self._cmd_time = -1e9
        self._stopped = False

    def set_command(self, vx: float, vy: float, wz: float, lift: int = 0) -> None:
        import time

        self.base.set_command(vx, vy, wz)
        self._cmd_time = time.monotonic()

    def stop(self) -> None:
        self._stopped = True

    def frames(self, timeout: float = 2.0):  # noqa: ANN201
        import time

        t_next = time.monotonic()
        k = 0
        while not self._stopped:
            if self.realtime:
                t_next += self.period
                time.sleep(max(0.0, t_next - time.monotonic()))
            now = time.monotonic()
            if self.route:
                if k >= len(self.route):
                    return
                self.base.pose = self.route[k]
            else:
                if now - self._cmd_time > self.command_timeout:
                    self.base.set_command(0.0, 0.0, 0.0)
                for _ in range(4):
                    self.base.step(self.period / 4)
            k += 1
            yield self.lidar.scan(self.base.pose, now)

    def imu_between(self, t0: float, t1: float) -> list:
        return []


def office_route(
    start: Pose2D = Pose2D(1.5, 3.5, 0.0), step: float = 0.04
) -> list[Pose2D]:
    """A mapping drive through :func:`office_world`'s two rooms and back."""
    legs = [
        (Pose2D(1.5, 3.5, 0.0), Pose2D(8.5, 3.5, 0.0)),
        (Pose2D(8.5, 3.5, 0.0), Pose2D(8.5, 2.5, -math.pi / 2)),
        (Pose2D(8.5, 2.5, -math.pi / 2), Pose2D(6.5, 3.5, math.pi)),
        (Pose2D(6.5, 3.5, math.pi), Pose2D(1.5, 3.5, math.pi)),
        (Pose2D(1.5, 3.5, math.pi), Pose2D(1.0, 2.0, 1.5 * math.pi)),
        (Pose2D(1.0, 2.0, 1.5 * math.pi), Pose2D(1.5, 3.5, 2 * math.pi)),
    ]
    route = []
    for a, b in legs:
        n = max(
            2,
            int(
                max(math.hypot(b.x - a.x, b.y - a.y) / step, abs(b.yaw - a.yaw) / 0.05)
            ),
        )
        for i in range(n):
            f = i / n
            route.append(
                Pose2D(
                    a.x + f * (b.x - a.x),
                    a.y + f * (b.y - a.y),
                    a.yaw + f * (b.yaw - a.yaw),
                )
            )
    return route


def sim_frames_along(
    world: World,
    t_base_lidar: np.ndarray,
    poses: list[Pose2D],
    period: float = 0.1,
    **lidar_kwargs,
) -> list[LidarFrame]:
    """Scans from a list of base poses (for offline tests)."""
    lidar = SimLidar(world, t_base_lidar, **lidar_kwargs)
    return [lidar.scan(p, i * period) for i, p in enumerate(poses)]


__all__ = [
    "Box",
    "SimBase",
    "SimLidar",
    "SimRobot",
    "office_route",
    "Wall",
    "World",
    "inverse",
    "office_world",
    "planar_matrix",
    "ray_boxes",
    "sim_frames_along",
    "tabletop_world",
    "transform_points",
]
