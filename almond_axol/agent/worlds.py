"""Sim worlds for the agent: walls and boxes, saved as JSON.

A world is a room the agent's simulator renders for its cameras and lidar
(:class:`~almond_axol.scene.sim.WorldRenderer`,
:class:`~almond_axol.nav.sim.SimLidar`). It holds:

- ``walls``: vertical segments ``[x1, y1, x2, y2]`` with a height.
- ``objects``: named axis-aligned boxes. ``position`` is the centre of the
  box's footprint and the height of its bottom face, ``size`` its extent.
  A ``movable`` object can be picked up by a gripper.
- ``robot_start``: where the robot starts, ``[x, y, yaw]`` in the world.

All in metres and radians, in the world frame (+z up). Colors are RGB 0-255.

Worlds come from three places: built-ins (:data:`BUILTIN`), the agent's
saved worlds (``~/.almond/agent/worlds/NAME.json``), and saved lidar maps of
real rooms (:func:`world_from_map`), so a room the robot mapped becomes a
sim environment to try a task in first.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field, field_validator

from ..nav import sim as navsim
from . import store

KIND = "worlds"
Color = tuple[int, int, int]


class WallSpec(BaseModel):
    start: tuple[float, float] = Field(description="Wall start [x, y] (m).")
    end: tuple[float, float] = Field(description="Wall end [x, y] (m).")
    height: float = Field(2.5, gt=0, le=10, description="Height (m).")
    color: Color = navsim.WALL_COLOR


class ObjectSpec(BaseModel):
    name: str = Field(description="Unique name, e.g. 'red_block'.")
    shape: Literal["box"] = "box"
    position: tuple[float, float, float] = Field(
        description="Footprint centre x, y and bottom-face height z (m, world)."
    )
    size: tuple[float, float, float] = Field(
        description="Extent along x, y and z (m).", examples=[[0.05, 0.05, 0.05]]
    )
    color: Color = (170, 120, 70)
    movable: bool = Field(
        False, description="Whether a gripper can pick it up (small items)."
    )

    @field_validator("size")
    @classmethod
    def _positive(cls, v: tuple[float, float, float]) -> tuple[float, float, float]:
        if any(s <= 0 or s > 20 for s in v):
            raise ValueError("each size must be between 0 and 20 m")
        return v

    @field_validator("name")
    @classmethod
    def _name(cls, v: str) -> str:
        v = v.strip()
        if not v or len(v) > 64:
            raise ValueError("an object needs a name of 1 to 64 characters")
        return v

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        x, y, z = self.position
        sx, sy, sz = self.size
        lo = np.array([x - sx / 2, y - sy / 2, z])
        hi = np.array([x + sx / 2, y + sy / 2, z + sz])
        return lo, hi

    @property
    def top(self) -> float:
        return float(self.position[2] + self.size[2])

    @property
    def center(self) -> np.ndarray:
        x, y, z = self.position
        return np.array([x, y, z + self.size[2] / 2])


class WorldSpec(BaseModel):
    name: str = "untitled"
    description: str = ""
    walls: list[WallSpec] = Field(default_factory=list)
    objects: list[ObjectSpec] = Field(default_factory=list)
    ceiling: float = Field(3.0, gt=0.5, le=20)
    floor_color: Color = navsim.FLOOR_COLOR
    robot_start: tuple[float, float, float] = Field(
        (0.0, 0.0, 0.0), description="Robot start [x, y, yaw] in the world."
    )
    source: str = "custom"
    """``builtin``, ``custom``, or ``map:NAME`` for a world built from a map."""

    # -- objects ------------------------------------------------------------

    def object(self, name: str) -> ObjectSpec:
        for obj in self.objects:
            if obj.name == name:
                return obj
        names = ", ".join(o.name for o in self.objects) or "none"
        raise KeyError(f"No object named {name!r} in the world (objects: {names}).")

    def add_object(self, obj: ObjectSpec) -> None:
        if any(o.name == obj.name for o in self.objects):
            raise ValueError(f"An object named {obj.name!r} is already in the world.")
        self.objects.append(obj)

    def remove_object(self, name: str) -> ObjectSpec:
        obj = self.object(name)
        self.objects.remove(obj)
        return obj

    def support_height(
        self, x: float, y: float, below: float, exclude: str = ""
    ) -> float:
        """Top of the highest surface under ``(x, y)`` at or below ``below``."""
        best = 0.0
        for obj in self.objects:
            if obj.name == exclude:
                continue
            lo, hi = obj.bounds()
            if lo[0] <= x <= hi[0] and lo[1] <= y <= hi[1] and hi[2] <= below + 1e-3:
                best = max(best, float(hi[2]))
        return best

    # -- conversion -----------------------------------------------------------

    def to_nav_world(self) -> navsim.World:
        """The :class:`~almond_axol.nav.sim.World` the renderers draw."""
        world = navsim.World(ceiling=self.ceiling, floor_color=self.floor_color)
        for wall in self.walls:
            world.walls.append(
                navsim.Wall(
                    *wall.start, *wall.end, height=wall.height, color=wall.color
                )
            )
        for obj in self.objects:
            x, y, z = obj.position
            sx, sy, sz = obj.size
            # Floor boxes are also walls for the lidar; z0 must be exactly 0.
            world.add_box(
                x, y, sx, sy, sz, z0=0.0 if abs(z) < 1e-6 else z, color=obj.color
            )
        return world

    def summary(self) -> dict[str, Any]:
        """A compact description for the model."""
        return {
            "name": self.name,
            "description": self.description,
            "source": self.source,
            "robotStart": list(self.robot_start),
            "walls": len(self.walls),
            "objects": [
                {
                    "name": o.name,
                    "center": [round(float(v), 3) for v in o.center],
                    "size": list(o.size),
                    "top": round(o.top, 3),
                    "color": list(o.color),
                    "movable": o.movable,
                }
                for o in self.objects
            ],
        }


# -- built-in worlds -------------------------------------------------------------

_COLOR_NAMES: dict[Color, str] = {
    (200, 40, 40): "red_block",
    (40, 170, 70): "green_box",
    (40, 80, 200): "blue_can",
    (230, 200, 40): "yellow_tray",
}


def _from_nav(
    world: navsim.World,
    name: str,
    description: str,
    start: tuple[float, float, float],
    labels: dict[int, str] | None = None,
) -> WorldSpec:
    spec = WorldSpec(
        name=name,
        description=description,
        ceiling=world.ceiling,
        floor_color=world.floor_color,
        robot_start=start,
        source="builtin",
    )
    for w in world.walls:
        if not w.box_side:
            spec.walls.append(
                WallSpec(
                    start=(w.x1, w.y1), end=(w.x2, w.y2), height=w.height, color=w.color
                )
            )
    used: set[str] = set()
    for i, b in enumerate(world.boxes):
        label = (labels or {}).get(i) or _COLOR_NAMES.get(b.color)
        small = max(b.sx, b.sy) <= 0.25 and b.h <= 0.25
        base = label or ("item" if small else "box")
        nm, k = base, 2
        while nm in used:
            nm, k = f"{base}_{k}", k + 1
        used.add(nm)
        spec.objects.append(
            ObjectSpec(
                name=nm,
                position=(b.cx, b.cy, b.z0),
                size=(b.sx, b.sy, b.h),
                color=b.color,
                movable=small,
            )
        )
    return spec


def _tabletop() -> WorldSpec:
    w = navsim.tabletop_world()
    return _from_nav(
        w,
        "tabletop",
        "A 4 x 4 m room. The robot faces a 0.7 x 1.2 m table (top at 0.73 m) with "
        "a red block, a green box, a blue can and a yellow tray on it.",
        (0.0, 0.0, 0.0),
        {0: "table", 5: "cabinet"},
    )


def _office() -> WorldSpec:
    w = navsim.office_world()
    return _from_nav(
        w,
        "office",
        "A 10 x 7 m office with an inner wall and a doorway at x = 5 m, a table, "
        "a cabinet, a bench and a shelf. Good for driving and navigation.",
        navsim.TELEOP_START,
        {0: "table", 1: "cabinet", 2: "bench", 3: "shelf"},
    )


def _teleop() -> WorldSpec:
    w = navsim.teleop_world()
    return _from_nav(
        w,
        "teleop",
        "The office, with the robot at a work table holding a red block, a green "
        "box, a blue can and a yellow tray.",
        navsim.TELEOP_START,
        {0: "office_table", 1: "cabinet", 2: "bench", 3: "shelf", 4: "table"},
    )


def _empty() -> WorldSpec:
    spec = WorldSpec(
        name="empty",
        description="An empty 6 x 6 m room to build in.",
        robot_start=(0.0, 0.0, 0.0),
        source="builtin",
    )
    for a, b in (
        ((-3, -3), (3, -3)),
        ((3, -3), (3, 3)),
        ((3, 3), (-3, 3)),
        ((-3, 3), (-3, -3)),
    ):
        spec.walls.append(WallSpec(start=a, end=b, height=2.8))
    spec.ceiling = 2.8
    return spec


BUILTIN = {
    "tabletop": _tabletop,
    "teleop": _teleop,
    "office": _office,
    "empty": _empty,
}


# -- saved worlds -------------------------------------------------------------------


def list_worlds() -> list[dict[str, Any]]:
    out = []
    for name, factory in BUILTIN.items():
        spec = factory()
        out.append({"name": name, "source": "builtin", "description": spec.description})
    for name in store.list_names(KIND, ".json"):
        if name in BUILTIN:
            continue
        try:
            spec = load_world(name)
            out.append(
                {"name": name, "source": spec.source, "description": spec.description}
            )
        except (store.StoreError, ValueError):
            out.append(
                {"name": name, "source": "custom", "description": "(unreadable)"}
            )
    return out


def load_world(name: str) -> WorldSpec:
    """A built-in or saved world by name (a saved one never shadows a built-in)."""
    if name in BUILTIN:
        return BUILTIN[name]()
    raw = store.read_json(KIND, name)
    spec = WorldSpec.model_validate(raw)
    spec.name = name
    return spec


def save_world(spec: WorldSpec, name: str | None = None) -> str:
    name = store.check_name(name or spec.name, "world name")
    if name in BUILTIN:
        raise store.StoreError(
            f"{name!r} is a built-in world. Save it under another name."
        )
    spec = copy.deepcopy(spec)
    spec.name = name
    if spec.source == "builtin":
        spec.source = "custom"
    store.write_json(KIND, name, spec.model_dump(mode="json"))
    return name


def delete_world(name: str) -> bool:
    if name in BUILTIN:
        raise store.StoreError(f"{name!r} is a built-in world and can't be deleted.")
    return store.delete(KIND, name, ".json")


# -- real rooms: a lidar map to a sim world ------------------------------------------

MAP_BOX_COLOR: Color = (150, 150, 158)


def world_from_map(
    map_name: str,
    *,
    cell: float = 0.1,
    max_boxes: int = 160,
    min_height: float = 0.3,
    max_height: float = 2.5,
) -> WorldSpec:
    """Turn a saved lidar map (``axol nav.map`` or the control panel's Save
    map) into a sim world.

    Occupied cells of the map's grid are pooled into ``cell``-sized squares
    and merged into rectangles, each a box as tall as the tallest map point
    over it (between ``min_height`` and ``max_height``). The cell size grows
    until the room fits in ``max_boxes`` boxes. The robot starts where the
    map was started.
    """
    from ..nav.mapping import OCCUPIED, Map

    m = Map.load(map_name)
    grid = m.grid
    occ = np.asarray(grid.data) == OCCUPIED
    if not occ.any():
        raise ValueError(f"The map {map_name!r} has no obstacles to build walls from.")
    cloud = np.asarray(m.cloud, float).reshape(-1, 3)
    boxes: list[tuple[float, float, float, float]] = []
    size = max(cell, grid.resolution)
    for _attempt in range(8):
        boxes = _merge_cells(occ, grid.resolution, size, grid.origin_x, grid.origin_y)
        if len(boxes) <= max_boxes:
            break
        size *= 1.5
    spec = WorldSpec(
        name=_world_name_for_map(map_name),
        description=f"Built from the lidar map {map_name!r}.",
        source=f"map:{map_name}",
        robot_start=(0.0, 0.0, 0.0),
    )
    top = float(np.percentile(cloud[:, 2], 99)) if len(cloud) else 2.5
    spec.ceiling = float(min(max(top + 0.2, 2.2), 6.0))
    for k, (x0, y0, x1, y1) in enumerate(boxes):
        if len(cloud):
            sel = (
                (cloud[:, 0] >= x0)
                & (cloud[:, 0] <= x1)
                & (cloud[:, 1] >= y0)
                & (cloud[:, 1] <= y1)
            )
            h = float(np.percentile(cloud[sel, 2], 95)) if sel.sum() >= 3 else 1.0
        else:
            h = 1.0
        h = float(min(max(h, min_height), max_height))
        spec.objects.append(
            ObjectSpec(
                name=f"map_{k}",
                position=((x0 + x1) / 2, (y0 + y1) / 2, 0.0),
                size=(x1 - x0, y1 - y0, h),
                color=MAP_BOX_COLOR,
            )
        )
    return spec


def _world_name_for_map(map_name: str) -> str:
    cleaned = "".join(c if c.isalnum() or c in "_-" else "_" for c in map_name)
    name = f"map_{cleaned}"[:64]
    return name if store.NAME_RE.match(name) else "map_world"


def _merge_cells(
    occ: np.ndarray, resolution: float, cell: float, ox: float, oy: float
) -> list[tuple[float, float, float, float]]:
    """Occupied cells pooled to ``cell`` squares, merged into rectangles."""
    k = max(1, int(round(cell / resolution)))
    h, w = occ.shape
    H, W = math.ceil(h / k), math.ceil(w / k)
    pad = np.zeros((H * k, W * k), bool)
    pad[:h, :w] = occ
    coarse = pad.reshape(H, k, W, k).any(axis=(1, 3))
    step = k * resolution
    # Row runs, then stack identical runs on following rows.
    open_runs: dict[tuple[int, int], list[int]] = {}  # (c0, c1) -> [r0, r1]
    rects: list[tuple[int, int, int, int]] = []
    for r in range(H):
        runs = []
        c = 0
        row = coarse[r]
        while c < W:
            if row[c]:
                c0 = c
                while c < W and row[c]:
                    c += 1
                runs.append((c0, c))
            else:
                c += 1
        current = set(runs)
        for key in list(open_runs):
            if key not in current:
                r0, r1 = open_runs.pop(key)
                rects.append((r0, r1, *key))
        for key in runs:
            if key in open_runs:
                open_runs[key][1] = r + 1
            else:
                open_runs[key] = [r, r + 1]
    for key, (r0, r1) in open_runs.items():
        rects.append((r0, r1, *key))
    return [
        (ox + c0 * step, oy + r0 * step, ox + c1 * step, oy + r1 * step)
        for r0, r1, c0, c1 in rects
    ]
