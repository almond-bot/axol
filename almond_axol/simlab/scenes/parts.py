"""Pieces several scenes share: a table in reach, a push button, a sheet."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..builder import Builder, yaw_quat

TABLE_X = 0.72


def bench(b: Builder, rng: np.random.Generator, height: float | None = None) -> float:
    """A table in front of the robot; its height."""
    height = float(height or round(rng.uniform(0.71, 0.77), 3))
    b.table("table", (TABLE_X, 0.0), (0.68, 1.3), height, colour=(0.70, 0.68, 0.64))
    return height


class Button:
    """A push button that springs back. ``press`` counts its presses."""

    def __init__(
        self, name: str, *, travel: float = 0.003, force: float = 3.0,
    ) -> None:  # fmt: skip
        self.name, self.travel, self.force = name, travel, force
        self.presses = 0
        self.most = 0.0
        self._down = False

    def build(
        self, b: Builder, parent: Any, at: tuple[float, float, float],
        quat: tuple[float, ...] = (1, 0, 0, 0), *, radius: float = 0.009,
        colour: str = "green", words: tuple[str, ...] = ("button", "start button"),
        within: str | None = None,
    ) -> None:  # fmt: skip
        """On ``parent`` at ``at``, pressed along its own -z."""
        import xml.etree.ElementTree as ET  # noqa: PLC0415

        body = b.body(self.name, at, quat, parent=parent)
        ET.SubElement(
            body, "joint", name=f"{self.name}/joint", type="slide", axis="0 0 1",
            range=f"{-self.travel - 0.001} 0", damping="4",
            stiffness=str(self.force / self.travel * 0.7),
            springref=str(self.travel * 0.4), armature="0.02",
        )  # fmt: skip
        b.geom(body, "cylinder", (radius, 0.004), colour=colour, mass=0.005)
        b.thing(self.name, words, self.name, within=within, colour=colour,
                fixed=True, solid=False)  # fmt: skip

    def tick(self, world: Any) -> bool:
        """Whether it was pressed just now."""
        q = world.joint_value(f"{self.name}/joint")
        mask = world.geoms_under(self.name)
        self.most = max(self.most, float(np.linalg.norm(world.push(mask))))
        down = q < -0.6 * self.travel
        pressed = down and not self._down
        if pressed:
            self.presses += 1
        if down or q > -0.3 * self.travel:
            self._down = down
        return pressed


def hole_block(
    b: Builder, body: Any, hole: float, across: float, height: float, *,
    colour: str | tuple[float, ...] = "grey", sides: int = 20, mass: float = 1.0,
    at: tuple[float, float, float] = (0, 0, 0), funnel: float = 0.0,
) -> None:  # fmt: skip
    """A block ``across`` wide and ``height`` tall with a round hole of radius
    ``hole`` down its middle: boxes round it, close to it. ``funnel``: how much
    wider its mouth is (m), over the top fifth."""
    x, y, z = at
    low = height * (0.8 if funnel else 1.0)
    for base, tall, radius in ((0.0, low, hole), (low, height - low, hole + funnel)):
        if tall <= 0:
            continue
        for k in range(sides):
            a = 360.0 * k / sides
            c, s = np.cos(np.radians(a)), np.sin(np.radians(a))
            deep = across / 2.0 - radius
            mid = radius + deep / 2.0
            wide = (across / 2.0) * np.tan(np.pi / sides) * 1.01
            near = radius * np.tan(np.pi / sides) * 1.05
            # Wedges: a narrow box at the hole, a wide one behind it.
            b.geom(
                body,
                "box",
                (deep / 4.0, near * 1.6, tall / 2.0),
                (
                    x + (radius + deep / 4.0) * c,
                    y + (radius + deep / 4.0) * s,
                    z + base + tall / 2.0,
                ),
                yaw_quat(a),
                colour=colour,
                mass=mass / sides / 4,
                friction=(0.25, 0.002, 0.0001),
            )
            b.geom(
                body, "box", (deep / 3.2, wide * 0.85, tall / 2.0),
                (x + (mid + deep / 5.6) * c, y + (mid + deep / 5.6) * s,
                 z + base + tall / 2.0),
                yaw_quat(a), colour=colour, mass=mass / sides / 4,
            )  # fmt: skip
