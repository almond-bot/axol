"""Taking an object out by its front edge: a box on a shelf, a tray on a desk.

``shelf_box``: an open box on a shelf board at about the height of the robot's
chest, with other boxes close on both sides (neither gripper fits beside it)
and maybe a board not far over it. Its front is about at the board's edge.

``tray``: a shallow tray far back on a desk, nothing beside or over it. It
comes toward the robot until it stands out past the desk's edge.

Both come out by their front: dragged by a hooked wall or lip, taken by it and
held from under it.

Options (both): ``mass_kg`` (with what is in it; 0.3 when None), ``size_cm``
(across, front to back, height). ``shelf_box`` also: ``overhang_cm`` (how far
its front stands past the board's edge; -1 to 3 by the seed when None),
``headroom_cm`` (from its top to the board over it; 45 cm less its height when
None) and ``gap_cm`` (to the boxes beside it; 2 to 3 by the seed when None).
``tray`` also: ``back_cm`` (how far its front is behind the desk's edge; 8 to 14
by the seed when None).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..builder import Builder
from .base import Scene, held

CARD = (0.62, 0.45, 0.30)
# The board's or desk's top (m above the floor) and its front edge (m ahead
# of the base's middle) at these scenes' lift.
BOARD_Z = 0.67
EDGE_X = 0.55
SHELF_DEPTH = 0.40


class _ByItsEdge(Scene):
    """An open box or tray that must come out past an edge and be held up."""

    lift = 0.6
    body = "box"
    size_default = (15.0, 17.0, 6.0)

    def _box(self, b: Builder, at: tuple[float, float, float], wall: float) -> None:
        across, deep, tall = self.size_across
        box = b.body(self.body, at, free=True)
        # Its walls and floor carry 0.15 kg between them; what is in it lies on
        # its floor.
        b.open_box(box, (deep - 2 * wall, across - 2 * wall), tall, wall=wall,
                   base=0.004, colour=CARD, mass=0.15)  # fmt: skip
        load = max(0.0, self.mass - 0.15)
        if load > 0.0:
            b.geom(
                box, "box",
                (max(0.01, deep / 2 - 0.03), max(0.01, across / 2 - 0.03),
                 min(0.012, tall / 4)),
                (0.0, 0.0, 0.004 + min(0.012, tall / 4)), colour=(0.9, 0.9, 0.9),
                mass=load,
            )  # fmt: skip

    def _sizes(self) -> None:
        o = self.chosen
        across, deep, tall = (
            float(v) / 100.0 for v in (o["size_cm"] or self.size_default)
        )
        self.size_across = (across, deep, tall)
        self.size = (deep, across, tall)
        self.mass = float(o["mass_kg"] or 0.3)

    def attach(self, world: Any) -> None:
        self.mine = world.geoms_under(self.body)
        self.floor = np.array([n == "floor" for n in world.geom_names])
        self.start = {n: np.array(world.at(n)) for n in self.neighbours}

    def tick(self, world: Any, dt: float) -> None:
        if world.touching(self.mine, self.floor):
            self.dropped = True

    def _back_edge(self, world: Any) -> float:
        """How far ahead of the base's middle its back is now (m)."""
        return float(world.at(self.body)[0]) + self.size[0] / 2

    def checks(self, world: Any) -> dict[str, bool]:
        p = np.array(world.at(self.body))
        moved = max(
            (float(np.linalg.norm(np.array(world.at(n))[:2] - s[:2]))
             for n, s in self.start.items()),
            default=0.0,
        )  # fmt: skip
        clear = self._back_edge(world) < EDGE_X - 0.01
        return {
            f"the {self.body} is off what it stood on": clear,
            "the robot holds it up": clear and held(world, self.body)
            and p[2] > BOARD_Z - 0.10,
            "it never fell": not self.dropped,
            "nothing beside it moved": moved < 0.02,
        }  # fmt: skip

    def truth(self, world: Any) -> dict[str, Any]:
        return {
            f"{self.body}_at_m": [round(float(v), 3) for v in world.at(self.body)],
            "back_edge_m": round(self._back_edge(world), 3),
            "dropped": self.dropped,
        }


class ShelfBox(_ByItsEdge):
    name = "shelf_box"
    options = {
        "mass_kg": None, "size_cm": None, "overhang_cm": None, "headroom_cm": None,
        "gap_cm": None,
    }  # fmt: skip

    def build(self, b: Builder) -> None:
        rng, o = self.rng, self.chosen
        self._sizes()
        across, deep, tall = self.size_across
        over = (
            float(o["overhang_cm"]) / 100.0
            if o["overhang_cm"] is not None
            else float(rng.uniform(-0.01, 0.03))
        )
        headroom = (
            float(o["headroom_cm"]) / 100.0
            if o["headroom_cm"] is not None
            else 0.45 - tall
        )
        b.shelf(
            "shelf", (EDGE_X + SHELF_DEPTH / 2, 0.0), (SHELF_DEPTH, 1.0),
            (0.20, BOARD_Z, BOARD_Z + tall + headroom + 0.02), words=("shelf", "rack"),
        )  # fmt: skip
        y = float(rng.uniform(-0.04, 0.02))
        self._box(b, (EDGE_X - over + deep / 2, y, BOARD_Z + 0.001), 0.004)
        b.thing("box", ("box", "brown box", "cardboard box", "open box"), "box",
                colour="brown", solid=False)  # fmt: skip
        # Boxes close on both sides, a little taller than it.
        self.neighbours = ("left box", "right box")
        side_tall = min(tall + 0.04, headroom + tall - 0.01)
        for name, sign in (("left box", 1.0), ("right box", -1.0)):
            gap = (
                float(o["gap_cm"]) / 100.0
                if o["gap_cm"] is not None
                else float(rng.uniform(0.02, 0.03))
            )
            side = b.body(
                name,
                (EDGE_X + 0.10, y + sign * (across / 2 + gap + 0.08),
                 BOARD_Z + side_tall / 2),
                free=True,
            )  # fmt: skip
            b.geom(side, "box", (0.10, 0.08, side_tall / 2),
                   colour=(0.85, 0.75, 0.20), mass=0.8)  # fmt: skip
            b.thing(name, ("box", "bin", "yellow bin"), name, colour="yellow")
        self.waypoints = {"shelf": (0.0, 0.0, 0.0)}
        self.dropped = False
        self.task = (
            f"Take the brown open box ({across * 100:.0f} x {deep * 100:.0f} x "
            f"{tall * 100:.0f} cm, about {self.mass:.1f} kg) out of the shelf and "
            "hold it clear of the shelf, without dropping it or knocking the boxes "
            "beside it."
        )


class Tray(_ByItsEdge):
    name = "tray"
    body = "tray"
    size_default = (24.0, 18.0, 3.5)
    options = {"mass_kg": None, "size_cm": None, "back_cm": None}

    def build(self, b: Builder) -> None:
        rng, o = self.rng, self.chosen
        self._sizes()
        across, deep, tall = self.size_across
        back = (
            float(o["back_cm"]) / 100.0
            if o["back_cm"] is not None
            else float(rng.uniform(0.08, 0.14))
        )
        b.table("desk", (EDGE_X + 0.35, 0.0), (0.70, 1.2), BOARD_Z)
        y = float(rng.uniform(-0.04, 0.04))
        self._box(b, (EDGE_X + back + deep / 2, y, BOARD_Z + 0.001), 0.005)
        b.thing("tray", ("tray", "plate", "brown tray"), "tray", colour="brown",
                solid=False)  # fmt: skip
        self.neighbours = ()
        self.waypoints = {"desk": (0.0, 0.0, 0.0)}
        self.dropped = False
        self.task = (
            f"Take the tray ({across * 100:.0f} x {deep * 100:.0f} x "
            f"{tall * 100:.0f} cm, about {self.mass:.1f} kg) off the desk and hold "
            "it up, without dropping it."
        )
