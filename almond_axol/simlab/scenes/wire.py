"""Feeding a wire to a cut-and-strip machine and boxing what it cuts.

The machine, its guide hole, its button and the wire's clips never move: they
are found once. The wire is a real elastic rod (a MuJoCo 1D flex), so it bends,
buckles and catches at the hole. Pushed in as far as it goes, with the light
green, the button makes the machine cut ``pieces``, which drop into its tray.

Options: ``hole_mm`` (6, 3 or 1.5), ``pieces``, ``stiff`` (1: a soft 1 to 2 mm
wire; more is stiffer), ``lay_mm`` (how differently each wire lies in its
clips) and ``repeats``.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from typing import Any

import numpy as np

from ..builder import Builder, rot
from ..robot_model import fmt
from .base import Station, held
from .desk import add_container
from .parts import Button, bench, hole_block

DEEP = 0.045  # how far in the wire goes
WIRE = {6.0: 0.0012, 3.0: 0.0010, 1.5: 0.0005}  # radius (m) by hole (mm)


class Wire(Station):
    name = "wire"
    options = {
        "hole_mm": 6.0, "pieces": 3, "stiff": 1.0, "lay_mm": 2.0, "repeats": 5,
        "height": None,
    }  # fmt: skip
    COUNT, GAP = 17, 0.018

    def build(self, b: Builder) -> None:
        rng, o = self.rng, self.chosen
        hole = float(o["hole_mm"])
        if hole not in WIRE:
            raise ValueError("hole_mm is 6, 3 or 1.5.")
        self.repeats = int(o["repeats"])
        z = self.z = bench(b, rng, o["height"])
        self.radius = WIRE[hole]
        y = self.y = float(rng.uniform(-0.06, 0.06))
        self.up = 0.085
        # The machine's face is across the wire, to the robot's left of it.
        face = self.face = y + 0.17
        x = self.x = 0.56
        body = b.body("machine", (x, face, z))
        wide, deep, tall = 0.10, 0.09, 0.16
        for size, pos in (
            ((wide, deep, (self.up - 0.03) / 2), (0, deep, (self.up - 0.03) / 2)),
            (
                (wide, deep, (tall - self.up - 0.03) / 2),
                (0, deep, (tall + self.up + 0.03) / 2),
            ),
            (((wide - 0.03) / 2, deep, 0.03), (-(wide + 0.03) / 2, deep, self.up)),
            (((wide - 0.03) / 2, deep, 0.03), ((wide + 0.03) / 2, deep, self.up)),
            ((0.03, 0.004, 0.03), (0, DEEP + 0.004, self.up)),
        ):
            b.geom(body, "box", size, pos, colour="blue")
        guide = b.body("guide", (0, 0, self.up), rot((1, 0, 0), -90), parent=body)
        # Its mouth, toward the wire, is a little wider.
        hole_block(b, guide, hole / 2000.0, 0.060, 0.012, colour="silver", sides=12,
                   at=(0, 0, 0))  # fmt: skip
        b.thing("machine", ("machine", "wire cutter", "cutting machine"), "machine",
                colour="blue", fixed=True, solid=False)  # fmt: skip
        b.thing("guide", ("guide hole", "hole", "guide", "wire inlet"), "guide",
                within="machine", colour="silver", fixed=True, solid=False)  # fmt: skip
        self.button = Button("start button")
        self.button.build(b, body, (-0.06, 0.05, tall + 0.004), within="machine")
        b.geom(body, "cylinder", (0.005, 0.002), (0.0, 0.05, tall + 0.002), colour="red",
               name="ready light", ghost=True)  # fmt: skip
        b.thing("ready light", ("light", "lamp"), "ready light", within="machine",
                fixed=True, solid=False)  # fmt: skip
        tray = b.body("tray", (x - 0.16, face + 0.06, z))
        b.open_box(tray, (0.10, 0.12), 0.025, colour="grey")
        b.thing(
            "tray", ("tray", "chute"), "tray", colour="grey", fixed=True, solid=False
        )
        self.box = add_container(b, "box", "box", "brown", (0.50, y - 0.24, z), 10.0)
        # Two clips the wire lies in, its end free between them and the hole.
        self.clips = (face - 0.115, face - 0.275)
        for i, at in enumerate(self.clips):
            clip = b.body(f"clip {i + 1}", (x, at, z))
            h = self.up - self.radius - 0.001
            b.geom(clip, "box", (0.012, 0.004, h / 2), (0, 0, h / 2), colour="black")
            for s in (-1, 1):
                b.geom(clip, "box", (0.003, 0.004, 0.006), (s * 0.0062, 0, h + 0.006),
                       rot((0, 1, 0), s * 35), colour="black")  # fmt: skip
            b.thing(f"clip {i + 1}", ("clip", "holder"), f"clip {i + 1}", colour="black",
                    fixed=True, solid=False)  # fmt: skip
        self._wire(b, float(o["stiff"]))
        self.pieces = []
        for k in range(max(1, int(o["pieces"])) * 2):
            name = f"piece {k + 1}"
            piece = b.body(name, (-3.0 + 0.1 * k, -3.0, 0.01), free=True)
            b.geom(piece, "cylinder", (max(self.radius, 0.0012), 0.020),
                   quat=rot((0, 1, 0), 90), colour="red", mass=0.002)  # fmt: skip
            b.thing(name, ("wire piece", "piece", "cut wire"), name, colour="red")
            self.pieces.append(name)
        self.task = (
            "Take the red wire near its end, push it into the machine's guide hole until "
            f"it stops, press the green start button, and put the {o['pieces']} pieces "
            "the machine cuts in the brown box. The machine and the clips never move: "
            "after each batch the operator lays in the next wire (`operator next`)."
        )
        self._fresh()

    def _wire(self, b: Builder, stiff: float) -> None:
        """The wire: an elastic rod along y, its end toward the hole."""
        n = self.COUNT
        start = self.face - 0.045 - (n - 1) * self.GAP
        self.lay = np.array([[self.x, start + i * self.GAP, self.z + self.up]
                             for i in range(n)])  # fmt: skip
        flex = ET.SubElement(
            b.world, "flexcomp", name="wire", type="direct", dim="1",
            radius=fmt([self.radius]), mass="0.006", rgba="0.80 0.12 0.10 1",
            point=" ".join(fmt(p) for p in self.lay),
            element=" ".join(f"{i} {i + 1}" for i in range(n - 1)),
        )  # fmt: skip
        # A stranded wire bends far easier than its copper would: the modulus
        # for a bending stiffness of about 2e-4 N m^2 at 1 mm radius.
        bend = 2.0e-4 * stiff * (self.radius / 0.001) ** 2
        young = bend / (math.pi * self.radius**4 / 4.0)
        ET.SubElement(flex, "elasticity", young=fmt([young]), damping="0.004",
                      poisson="0.3")  # fmt: skip
        ET.SubElement(flex, "edge", equality="true", solref="0.004 1")
        ET.SubElement(flex, "contact", selfcollide="none", condim="4",
                      friction="0.5 0.003 0.0001", solref="0.005 1",
                      contype="1", conaffinity="15")  # fmt: skip
        b.flex("wire", ("wire", "red wire", "cable"), colour="red")

    def _fresh(self) -> None:
        self.cut = 0
        self.ready = False
        self.todo: list[float] = []
        self.home = False
        self.out: list[str] = []
        self.no_wire = 0
        self.was_held = False

    def attach(self, world: Any) -> None:
        self.verts = [world.body(f"wire_{i}") for i in range(self.COUNT)]

    def end(self, world: Any) -> np.ndarray:
        return world.data.xpos[self.verts[-1]].copy()

    def inside(self, world: Any) -> float:
        """How far past the machine's face the wire's end is (m)."""
        p = self.end(world)
        if np.hypot(p[0] - self.x, p[2] - self.z - self.up) > 0.02:
            return 0.0
        return max(0.0, float(p[1] - self.face))

    def seat(self, world: Any) -> None:
        self._fresh()
        rng, m, d = self.rng, world.model, world.data
        off = rng.normal(0, float(self.chosen["lay_mm"]) / 1000.0)
        for i, body in enumerate(self.verts):
            for k in range(3):
                j = m.body_jntadr[body] + k
                d.qpos[m.jnt_qposadr[j]] = off if k == 1 else 0.0
                d.qvel[m.jnt_dofadr[j]] = 0.0
            _ = i
        for k, name in enumerate(self.pieces):
            world.set_free(name, (-3.0 + 0.1 * k, -3.0, 0.01))

    def tick(self, world: Any, dt: float) -> None:
        self.ready = self.inside(world) > DEEP - 0.006
        world.model.geom_rgba[world.geom("ready light")] = (
            (0.1, 0.9, 0.2, 1) if self.ready else (0.8, 0.1, 0.1, 1)
        )
        if self.button.tick(world) and not self.todo:
            if self.ready:
                self.home = True
                self.todo = [world.time + 0.6 * (k + 1)
                             for k in range(int(self.chosen["pieces"]))]  # fmt: skip
            else:
                self.no_wire += 1
        while self.todo and world.time >= self.todo[0]:
            self.todo.pop(0)
            name = self.pieces[len(self.out) % len(self.pieces)]
            turn = float(self.rng.uniform(0, 180))
            at = (self.x - 0.16 + self.rng.uniform(-0.02, 0.02),
                  self.face + 0.06 + self.rng.uniform(-0.03, 0.03), self.z + 0.05)  # fmt: skip
            world.set_free(name, at, rot((0, 0, 1), turn))
            self.out.append(name)

    def cycle_result(self, world: Any) -> dict[str, Any]:
        from .base import within  # noqa: PLC0415

        boxed = [
            p for p in self.out
            if within(world, p, "box", self.box["half"], self.box["height"] + 0.02)
            and not held(world, p)
        ]  # fmt: skip
        want = int(self.chosen["pieces"])
        return {
            "good": len(boxed) >= want,
            "started": self.home or self.no_wire > 0 or self.inside(world) > 0,
            "wire_in_mm": round(1000 * self.inside(world), 1),
            "cut": len(self.out), "in_the_box": len(boxed),
            "started_without_wire": self.no_wire,
        }  # fmt: skip

    def checks(self, world: Any) -> dict[str, bool]:
        r = self.repeated(world)
        first = self.cycles[0] if self.cycles else self.cycle_result(world)
        return {
            "the wire was fed and the machine started": first["cut"] > 0,
            "the first pieces are in the box": r["found_once"],
            f"{self.repeats} more batches were tried": r["repeats"] >= self.repeats,
            "9 of 10 batches after it are good": r["repeats"] >= self.repeats
            and r["repeats_good"] >= 0.9 * r["repeats"],
        }

    def truth(self, world: Any) -> dict[str, Any]:
        T = np.linalg.inv(world.pose("robot/root"))
        end = T[:3, :3] @ self.end(world) + T[:3, 3]
        return {
            "wire_end_torso_cm": [round(100 * float(v), 2) for v in end],
            "machine_ready": self.ready,
            "this_batch": self.cycle_result(world),
        }
