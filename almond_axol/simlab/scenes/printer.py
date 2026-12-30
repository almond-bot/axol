"""Tending a 3D printer: door, plate, part, plate, door, start.

The printer stands still, so its handle, its bed and its button are found once
and used again for the next print (the operator's ``next`` puts one on the
plate). The door hangs on a hinge with a magnet that holds it shut. The plate
lies on a magnetic bed and has a tab at the front. The print is stuck to it and
breaks off at ``stick_n``; on a flexible plate, bending the plate frees it too.

Options: ``plate`` (``"stiff"`` or ``"flexible"``), ``stick_n``, ``magnet_n``
(what it takes to lift the plate), ``seat_mm`` (how differently each print
sits) and ``repeats``.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from typing import Any

import numpy as np

from ..builder import Builder, rot, yaw_quat
from ..robot_model import quat_of
from .base import Station, held, still, within
from .desk import add_container
from .parts import Button, bench

WIDE, DEEP, TALL = 0.36, 0.34, 0.36
WALL = 0.012
PLATE = (0.085, 0.085, 0.0012)  # half sizes
BED_Z = 0.095


class Printer(Station):
    name = "printer"
    options = {
        "plate": "stiff", "stick_n": 8.0, "magnet_n": 9.0, "seat_mm": 1.0, "repeats": 3,
        "height": None,
    }  # fmt: skip
    lift = 0.8

    def build(self, b: Builder) -> None:
        rng, o = self.rng, self.chosen
        if o["plate"] not in ("stiff", "flexible"):
            raise ValueError('plate is "stiff" or "flexible".')
        self.repeats = int(o["repeats"])
        z = self.z = bench(b, rng, o["height"])
        y = float(rng.uniform(-0.08, 0.08))
        front = 0.62
        self.frame = np.array([front, y, z])
        box = b.body("printer", self.frame)
        w, d, t = WIDE / 2, DEEP / 2, WALL / 2
        for size, pos in (
            ((d, w, t), (d, 0, t)),
            ((d, w, t), (d, 0, TALL - t)),
            ((d, t, TALL / 2), (d, w - t, TALL / 2)),
            ((d, t, TALL / 2), (d, -w + t, TALL / 2)),
            ((t, w, TALL / 2), (DEEP - t, 0, TALL / 2)),
        ):
            b.geom(box, "box", size, pos, colour="black")
        b.geom(box, "box", (0.08, 0.08, 0.006), (0.16, 0, BED_Z - 0.0062), colour="grey",
               name="bed")  # fmt: skip
        b.geom(box, "box", (0.03, 0.03, (BED_Z - 0.0124) / 2),
               (0.18, 0, (BED_Z - 0.0124) / 2), colour="black")  # fmt: skip
        b.thing("printer", ("3D printer", "printer", "machine"), "printer",
                colour="black", fixed=True, solid=False)  # fmt: skip
        b.thing("bed", ("bed", "print bed"), "bed", within="printer", colour="grey",
                fixed=True, solid=False)  # fmt: skip
        self.button = Button("start button")
        self.button.build(
            b, box, (0.0 + 0.04, -w + 0.04, TALL + 0.004), within="printer"
        )
        door = b.body("door", (-0.008, w, 0), parent=box)
        ET.SubElement(door, "joint", name="door/hinge", type="hinge", axis="0 0 -1",
                      range="0 1.9", damping="0.10", frictionloss="0.05",
                      armature="0.01")  # fmt: skip
        b.geom(door, "box", (0.004, w - 0.002, TALL / 2 - 0.012), (0, -w, TALL / 2),
               colour=(0.35, 0.42, 0.46), mass=0.6)  # fmt: skip
        b.thing("door", ("door", "front door", "printer door"), "door", within="printer",
                fixed=True, solid=False)  # fmt: skip
        grip = b.body("door handle", (-0.004, -WIDE + 0.030, 0.20), parent=door)
        for s in (-1, 1):
            b.geom(grip, "capsule", (0.004, 0.012), (-0.014, 0, s * 0.045),
                   rot((0, 1, 0), 90), colour="silver", mass=0.01)  # fmt: skip
        b.geom(grip, "capsule", (0.0055, 0.048), (-0.030, 0, 0), colour="silver",
               mass=0.02)  # fmt: skip
        b.thing("door handle", ("door handle", "handle"), "door handle", within="door",
                colour="silver", fixed=True, solid=False)  # fmt: skip
        # Where the plate lies, and the plate with its tab toward the door.
        self.bed_at = self.frame + (0.16, 0, BED_Z + PLATE[2])
        plate = b.body("plate", self.bed_at, free=True)
        self.bends = o["plate"] == "flexible"
        if self.bends:
            third = PLATE[0] / 3
            for k, parent in ((0, plate), (1, None), (-1, None)):
                part = plate
                if parent is None:
                    part = b.body(f"plate/{'front' if k < 0 else 'back'}",
                                  (k * third, 0, 0), parent=plate)  # fmt: skip
                    ET.SubElement(
                        part, "joint", name=f"plate/bend{k}", type="hinge", axis="0 1 0",
                        stiffness="1.2", damping="0.01", range="-0.5 0.5",
                        armature="0.00005",
                    )  # fmt: skip
                at = 0.0 if parent is not None else k * third
                b.geom(part, "box", (third, PLATE[1], PLATE[2]), (at, 0, 0),
                       colour="orange", mass=0.05)  # fmt: skip
                if k == -1:
                    self._tab(b, part, -PLATE[0] + third)
        else:
            b.geom(plate, "box", PLATE, colour="orange", mass=0.15)
            self._tab(b, plate, -PLATE[0])
        b.thing("plate", ("build plate", "plate", "print plate"), "plate",
                colour="orange")  # fmt: skip
        b.thing("plate tab", ("tab", "plate tab", "grip tab"), "plate/tab", within="plate",
                colour="orange", solid=False)  # fmt: skip
        s = self.size = float(rng.uniform(0.014, 0.020))
        for k in range(2):
            name = "print" if k == 0 else "print 2"
            here = self.bed_at + (0, 0, PLATE[2] + s) if k == 0 else (-3, -3, s)
            body = b.body(name, here, free=True)
            b.geom(body, "box", (s, s, s), colour="green", mass=0.02)
            b.geom(body, "cylinder", (0.008, 0.006), (0, 0, s + 0.006), colour="green",
                   mass=0.003)  # fmt: skip
            b.thing(name, ("printed part", "print", "green part", "part"), name,
                    colour="green")  # fmt: skip
            ET.SubElement(b.equality, "weld", name=f"{name}/stuck", body1="plate",
                          body2=name, active="true" if k == 0 else "false",
                          solref="0.004 1")  # fmt: skip
        ET.SubElement(b.equality, "weld", name="plate/magnet", body1="printer",
                      body2="plate", solref="0.006 1")  # fmt: skip
        side = -1.0 if y > 0 else 1.0
        self.tray = add_container(b, "box", "output box", "white",
                                  (0.50, y + side * 0.36, z), 0.0)  # fmt: skip
        self.task = (
            "The print is done. Open the printer's door, take the orange plate out by its "
            "tab, get the green part off it into the white output box, put the plate back "
            "on the bed, close the door and press the green start button on top. The "
            "printer doesn't move: the operator puts on the next print with "
            f"`operator next`. Do {self.repeats} more."
        )
        self.which = "print"
        self._fresh()

    @staticmethod
    def _tab(b: Builder, plate: Any, at: float) -> None:
        tab = b.body(
            "plate/tab", (at - 0.018, 0, 0.002), rot((0, 1, 0), 12), parent=plate
        )
        b.geom(tab, "box", (0.020, 0.020, 0.0012), colour="orange", mass=0.01,
               friction=(0.8, 0.005, 0.0002))  # fmt: skip

    def _fresh(self) -> None:
        self.seen: dict[str, float] = {}
        self.pulled = 0.0

    def _note(self, what: str, world: Any) -> None:
        self.seen.setdefault(what, round(world.time, 1))

    def seat(self, world: Any) -> None:
        """The next print, on a plate put back as it was."""
        old, self.which = self.which, "print 2" if self.which == "print" else "print"
        world.set_free(old, (-3, -3, self.size))
        world.set_free("plate", self.bed_at)
        world.set_weld(f"{old}/stuck", False)
        self._weld(world, "plate/magnet", "printer", "plate",
                   self.bed_at - self.frame, np.eye(3))  # fmt: skip
        off = self.rng.normal(0, float(self.chosen["seat_mm"]) / 1000.0, 2)
        turn = float(self.rng.uniform(-30, 30))
        place = np.array([*off, PLATE[2] + self.size])
        world.set_free(self.which, self.bed_at + place, yaw_quat(turn))
        a = math.radians(turn)
        R = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0],
                      [0, 0, 1.0]])  # fmt: skip
        self._weld(world, f"{self.which}/stuck", "plate", self.which, place, R)
        world.set_joint("door/hinge", 0.0)
        self._fresh()

    @staticmethod
    def _weld(world: Any, name: str, one: str, other: str, at: Any, R: Any) -> None:
        """Hold ``other`` to ``one`` with this pose between them."""
        _ = one, other
        i = world._id("EQUALITY", name)  # noqa: SLF001
        world.model.eq_data[i][3:6] = at
        world.model.eq_data[i][6:10] = quat_of(np.asarray(R, np.float64))
        world.set_weld(name, True)

    def attach(self, world: Any) -> None:
        self.masks = {n: world.geoms_under(n) for n in ("plate", "print", "print 2")}

    def tick(self, world: Any, dt: float) -> None:
        d = world.data
        angle = world.joint_value("door/hinge")
        # A magnet on the door's free edge: strong when shut, gone at 5 degrees.
        pull = 0.9 * max(0.0, 1.0 - angle / 0.09) if angle > 0.001 else 0.9
        d.qfrc_applied[world._vadr("door/hinge")] = -pull  # noqa: SLF001
        if angle > 0.8:
            self._note("door opened", world)
        stuck = d.eq_active[world._id("EQUALITY", f"{self.which}/stuck")]  # noqa: SLF001
        on_bed = d.eq_active[world._id("EQUALITY", "plate/magnet")]  # noqa: SLF001
        mine = self.masks[self.which]
        if on_bed:
            # What pulls on the plate and what is stuck to it.
            load = world.push(self.masks["plate"] | mine, world.robot_geoms)
            if load[2] > float(self.chosen["magnet_n"]) or np.hypot(*load[:2]) > 25.0:
                world.set_weld("plate/magnet", False)
                on_bed = False
        else:
            off = world.at("plate") - self.bed_at
            level = world.pose("plate")
            if (
                np.hypot(*off[:2]) < 0.006 and abs(off[2]) < 0.003
                and level[2, 2] > 0.999 and level[0, 0] > 0.996
                and not held(world, "plate")
            ):  # fmt: skip
                self._weld(world, "plate/magnet", "printer", "plate",
                           self.bed_at - self.frame, np.eye(3))  # fmt: skip
                on_bed = True
            elif np.linalg.norm(off) > 0.10:
                self._note("plate out", world)
        if stuck:
            grip = float(np.linalg.norm(world.push(mine, world.robot_geoms)))
            self.pulled = max(self.pulled, grip)
            bent = self.bends and max(
                abs(world.joint_value("plate/bend1")),
                abs(world.joint_value("plate/bend-1")),
            ) > math.radians(12)
            if grip > float(self.chosen["stick_n"]) or bent:
                world.set_weld(f"{self.which}/stuck", False)
                self._note("part off", world)
        if on_bed and "plate out" in self.seen:
            self._note("plate back", world)
        if "door opened" in self.seen and angle < 0.02:
            self._note("door closed", world)
        if self.button.tick(world):
            self._note("start pressed", world)

    def cycle_result(self, world: Any) -> dict[str, Any]:
        boxed = (
            within(world, self.which, "output box", self.tray["half"],
                   self.tray["height"] + 0.03)
            and not held(world, self.which) and still(world, self.which)
        )  # fmt: skip
        order = ["door opened", "plate out", "part off", "plate back", "door closed",
                 "start pressed"]  # fmt: skip
        s = self.seen
        ready = all(k in s for k in order) and s["start pressed"] >= max(
            s["plate back"], s["door closed"]
        )
        return {"good": bool(boxed and ready), "started": bool(s), "done": dict(s),
                "part_in_box": boxed}  # fmt: skip

    def checks(self, world: Any) -> dict[str, bool]:
        first = self.cycles[0] if self.cycles else self.cycle_result(world)
        r = self.repeated(world)
        steps = first["done"]
        return {
            **{k: k in steps for k in ("door opened", "plate out", "part off")},
            "part in the output box": first["part_in_box"],
            **{k: k in steps for k in ("plate back", "door closed", "start pressed")},
            f"{self.repeats} more prints done": r["repeats_good"] >= self.repeats,
        }

    def truth(self, world: Any) -> dict[str, Any]:
        return {
            "door_deg": round(math.degrees(world.joint_value("door/hinge")), 1),
            "most_push_on_part_n": round(self.pulled, 1),
            "this_print": self.cycle_result(world),
        }
