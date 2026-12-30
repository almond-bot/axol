"""Moving a carton from a table, the floor or a shelf to another shelf.

It is too wide for one gripper: both arms press on its sides, or each pinches a
wall of an open one. The other shelf stands to the robot's left, so it is carried
there with the base and the lift. ``waypoints`` has a place before each.

Options: ``start`` (``"table"``, ``"floor"`` or ``"shelf"``), ``size_cm``
(length, width, height; by the seed, 25 to 45, when None), ``mass_kg`` (0.5 to 4),
``open`` (no lid: each gripper can take a wall) and ``goal_m`` (the height of
the shelf it goes on).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..builder import Builder, yaw_quat
from .base import Scene, held, still

CARD = (0.72, 0.55, 0.36)


class Carton(Scene):
    name = "carton"
    options = {
        "start": None, "size_cm": None, "mass_kg": None, "open": False, "goal_m": None,
    }  # fmt: skip
    lift = 0.6

    def build(self, b: Builder) -> None:
        rng, o = self.rng, self.chosen
        start = o["start"] or self.choose(("table", "shelf"))
        if start not in ("table", "floor", "shelf"):
            raise ValueError('start is "table", "floor" or "shelf".')
        size = o["size_cm"] or [float(rng.uniform(*r)) for r in
                                ((25, 34), (25, 45), (18, 30))]  # fmt: skip
        long, wide, tall = (float(v) / 100.0 for v in size)
        self.size = (long, wide, tall)
        mass = float(o["mass_kg"] or round(rng.uniform(0.5, 4.0), 1))
        if start == "table":
            top = float(round(rng.uniform(0.62, 0.74), 3))
            b.table("table", (0.80, 0.0), (0.60, 1.0), top)
        elif start == "shelf":
            top = float(self.choose((0.60, 0.80, 0.95)))
            b.shelf("near shelf", (0.80, 0.0), (0.40, 0.90), (0.20, top, top + 0.60),
                    words=("near shelf", "shelf"))  # fmt: skip
        else:
            top = 0.0
        near = 0.60 + long / 2 + (0.02 if start != "floor" else -0.02)
        at = (near, float(rng.uniform(-0.05, 0.05)), top + tall / 2 + 0.001)
        box = b.body("carton", at, yaw_quat(float(rng.uniform(-6, 6))), free=True)
        if o["open"]:
            b.open_box(box, (long - 0.008, wide - 0.008), tall, wall=0.004, base=0.004,
                       colour=CARD, mass=mass, at=(0, 0, -tall / 2))  # fmt: skip
        else:
            b.geom(box, "box", (long / 2, wide / 2, tall / 2), colour=CARD, mass=mass,
                   friction=(0.55, 0.01, 0.0002))  # fmt: skip
            b.geom(box, "box", (long / 2 + 0.0004, 0.025, tall / 2 + 0.0004),
                   colour=(0.82, 0.74, 0.58), ghost=True)  # fmt: skip
        b.thing("carton", ("carton", "cardboard box", "box", "package"), "carton",
                colour="brown", solid=False)  # fmt: skip
        self.goal = float(o["goal_m"] or self.choose((0.55, 0.75, 0.95)))
        self.there = (0.0, 1.55)
        b.shelf("far shelf", self.there, (0.42, 0.95), (0.20, self.goal, self.goal + 0.62),
                yaw=90.0, colour="blue", words=("far shelf", "blue shelf", "shelf"))  # fmt: skip
        self.waypoints = {
            "pick up": (0.0, 0.0, 0.0),
            "far shelf": (0.0, 0.62, math.pi / 2),
        }
        self.dropped, self.most = False, 0.0
        self.task = (
            f"Take the carton ({long * 100:.0f} x {wide * 100:.0f} x {tall * 100:.0f} cm, "
            f"about {mass:.1f} kg) from the {start} with both arms, drive to the blue "
            f"shelf on your left and put it on its board at {self.goal * 100:.0f} cm, "
            "without hitting the shelf."
        )

    def attach(self, world: Any) -> None:
        self.mine = world.geoms_under("carton")
        self.shelf = world.geoms_under("far shelf")
        self.floor = np.array([n == "floor" for n in world.geom_names])
        self.board = world.geom("far shelf/level1")
        self.start_floor = self.chosen["start"] == "floor"

    def tick(self, world: Any, dt: float) -> None:
        if world.touching(self.mine, self.floor) and not self.start_floor:
            self.dropped = True
        side = self.shelf.copy()
        side[self.board] = False
        self.most = max(self.most, float(np.linalg.norm(world.push(self.mine, side))))

    def checks(self, world: Any) -> dict[str, bool]:
        p, half = world.at("carton"), self.size[2] / 2
        there = abs(p[0] - self.there[0]) < 0.40 and abs(p[1] - self.there[1]) < 0.20
        bumped = [b for (link, other), b in world.bumps.items() if other == "far shelf"]
        return {
            "the carton is on the shelf's board": there
            and abs(p[2] - self.goal - half) < 0.015,
            "it stands there by itself": there and not held(world, "carton")
            and still(world, "carton"),
            "it never fell": not self.dropped,
            "nothing hit the shelf": self.most < 15.0
            and all(b.force < 15.0 for b in bumped),
        }  # fmt: skip

    def truth(self, world: Any) -> dict[str, Any]:
        return {"carton_hit_shelf_n": round(self.most, 1), "dropped": self.dropped}
