"""Taking a small open box out of a shelf, between two other boxes.

The box stands on a shelf board at about the height of the robot's chest, with
other boxes close on both sides, so neither gripper fits beside it. Its front
is about at the board's edge. It comes out by its front: slid forward, taken by
its front wall and held from under it.

Options: ``mass_kg`` (the box with what is in it; 0.3 when None), ``size_cm``
(across, front to back, height; 15 x 17 x 6 when None) and ``overhang_cm``
(how far its front stands past the board's edge; -1 to 3 by the seed when
None).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..builder import Builder
from .base import Scene, held

CARD = (0.62, 0.45, 0.30)
# The board's top (m above the floor) and its front edge (m ahead of the
# base's middle) at this scene's lift.
BOARD_Z = 0.67
EDGE_X = 0.55
SHELF_DEPTH = 0.40


class ShelfBox(Scene):
    name = "shelf_box"
    options = {"mass_kg": None, "size_cm": None, "overhang_cm": None}
    lift = 0.6

    def build(self, b: Builder) -> None:
        rng, o = self.rng, self.chosen
        across, deep, tall = (
            float(v) / 100.0 for v in (o["size_cm"] or (15.0, 17.0, 6.0))
        )
        self.size = (deep, across, tall)
        self.mass = float(o["mass_kg"] or 0.3)
        over = (
            float(o["overhang_cm"]) / 100.0
            if o["overhang_cm"] is not None
            else float(rng.uniform(-0.01, 0.03))
        )
        b.shelf(
            "shelf", (EDGE_X + SHELF_DEPTH / 2, 0.0), (SHELF_DEPTH, 1.0),
            (0.20, BOARD_Z, BOARD_Z + 0.45), words=("shelf", "rack"),
        )  # fmt: skip
        y = float(rng.uniform(-0.04, 0.02))
        at = (EDGE_X - over + deep / 2, y, BOARD_Z + 0.001)
        box = b.body("box", at, free=True)
        # Its walls and floor carry a fifth of the box's own 0.15 kg each; what
        # is in it lies on its floor.
        b.open_box(box, (deep - 0.008, across - 0.008), tall, wall=0.004, base=0.004,
                   colour=CARD, mass=0.15)  # fmt: skip
        load = max(0.0, self.mass - 0.15)
        if load > 0.0:
            b.geom(
                box, "box", (deep / 2 - 0.03, across / 2 - 0.03, 0.012),
                (0.0, 0.0, 0.004 + 0.012), colour=(0.9, 0.9, 0.9), mass=load,
            )  # fmt: skip
        b.thing("box", ("box", "brown box", "cardboard box", "open box"), "box",
                colour="brown", solid=False)  # fmt: skip
        # Boxes close on both sides: 2 to 3 cm away.
        for name, sign in (("left box", 1.0), ("right box", -1.0)):
            gap = float(rng.uniform(0.02, 0.03))
            side = b.body(
                name,
                (EDGE_X + 0.10, y + sign * (across / 2 + gap + 0.08), BOARD_Z + 0.06),
                free=True,
            )
            b.geom(side, "box", (0.10, 0.08, 0.06), colour=(0.85, 0.75, 0.20),
                   mass=0.8)  # fmt: skip
            b.thing(name, ("box", "bin", "yellow bin"), name, colour="yellow")
        self.waypoints = {"shelf": (0.0, 0.0, 0.0)}
        self.dropped = False
        self.task = (
            f"Take the brown open box ({across * 100:.0f} x {deep * 100:.0f} x "
            f"{tall * 100:.0f} cm, about {self.mass:.1f} kg) out of the shelf and "
            "hold it clear of the shelf, without dropping it or knocking the boxes "
            "beside it."
        )

    def attach(self, world: Any) -> None:
        self.mine = world.geoms_under("box")
        self.floor = np.array([n == "floor" for n in world.geom_names])
        self.start = {n: np.array(world.at(n)) for n in ("left box", "right box")}

    def tick(self, world: Any, dt: float) -> None:
        if world.touching(self.mine, self.floor):
            self.dropped = True

    def _back_edge(self, world: Any) -> float:
        """How far ahead of the base's middle its back is now (m)."""
        return float(world.at("box")[0]) + self.size[0] / 2

    def checks(self, world: Any) -> dict[str, bool]:
        p = np.array(world.at("box"))
        moved = max(
            float(np.linalg.norm(np.array(world.at(n))[:2] - s[:2]))
            for n, s in self.start.items()
        )
        clear = self._back_edge(world) < EDGE_X - 0.01
        return {
            "the box is out of the shelf": clear,
            "the robot holds it up": clear and held(world, "box")
            and p[2] > BOARD_Z - 0.10,
            "it never fell": not self.dropped,
            "the boxes beside it stayed put": moved < 0.02,
        }  # fmt: skip

    def truth(self, world: Any) -> dict[str, Any]:
        return {
            "box_at_m": [round(float(v), 3) for v in world.at("box")],
            "back_edge_m": round(self._back_edge(world), 3),
            "dropped": self.dropped,
        }
