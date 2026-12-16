"""Small tasks that each need one kind of contact: pull, insert, twist, flip,
stack, plug in, wipe, hand over."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from typing import Any

import numpy as np

from ..builder import Builder, rot, yaw_quat
from .base import Scene, held, spread, still
from .desk import add_part
from .parts import bench, hole_block


class Drawer(Scene):
    """Open a drawer by its handle, put a block in it and close it."""

    name = "drawer"
    options = {"friction_n": 2.0, "height": None}
    TRAVEL = 0.16

    def build(self, b: Builder) -> None:
        rng = self.rng
        z = bench(b, rng, self.chosen["height"])
        y = float(rng.uniform(-0.20, 0.20))
        turn = float(rng.uniform(-8, 8))
        w, d, h, t = 0.22, 0.20, 0.10, 0.008
        cabinet = b.body("cabinet", (0.80, y, z), yaw_quat(turn))
        for size, pos in (
            ((d / 2, w / 2, t / 2), (0, 0, t / 2)),
            ((d / 2, w / 2, t / 2), (0, 0, h + 1.5 * t)),
            ((d / 2, t / 2, h / 2 + t), (0, w / 2 + t / 2, h / 2 + t)),
            ((d / 2, t / 2, h / 2 + t), (0, -w / 2 - t / 2, h / 2 + t)),
            ((t / 2, w / 2, h / 2 + t), (d / 2 + t / 2, 0, h / 2 + t)),
        ):
            b.geom(cabinet, "box", size, pos, colour="white")
        b.thing("cabinet", ("cabinet", "chest"), "cabinet", colour="white",
                fixed=True, solid=False)  # fmt: skip
        box = b.body("drawer", (-0.002, 0, t + 0.002), parent=cabinet)
        ET.SubElement(
            box, "joint", name="drawer/slide", type="slide", axis="-1 0 0",
            range=f"0 {self.TRAVEL}", damping="8", armature="0.2",
            frictionloss=str(float(self.chosen["friction_n"])),
        )  # fmt: skip
        b.open_box(box, (d - 0.03, w - 0.016), h - 0.030, wall=0.005, base=0.005,
                   colour="brown", mass=0.5)  # fmt: skip
        b.geom(box, "box", (0.005, w / 2 - 0.002, h / 2 - 0.003),
               (-d / 2 + 0.002, 0, h / 2 - 0.003), colour="brown", mass=0.15)  # fmt: skip
        b.thing("drawer", ("drawer",), "drawer", within="cabinet", colour="brown",
                fixed=True, solid=False)  # fmt: skip
        grip = b.body("drawer handle", (-d / 2 - 0.003, 0, h / 2), parent=box)
        for s in (-1, 1):
            b.geom(grip, "capsule", (0.004, 0.012), (-0.014, s * 0.04, 0),
                   rot((0, 1, 0), 90), colour="silver", mass=0.01)  # fmt: skip
        b.geom(grip, "capsule", (0.005, 0.042), (-0.028, 0, 0), rot((1, 0, 0), 90),
               colour="silver", mass=0.02)  # fmt: skip
        b.thing("drawer handle", ("drawer handle", "handle", "bar"), "drawer handle",
                within="drawer", colour="silver", fixed=True, solid=False)  # fmt: skip
        side = -1.0 if y > 0 else 1.0
        at = (float(rng.uniform(0.48, 0.56)), y + side * float(rng.uniform(0.24, 0.30)))
        add_part(b, "block", "red block", "red", (*at, z), float(rng.uniform(0, 90)),
                 rng)  # fmt: skip
        self.opened = 0.0
        self.task = "Open the drawer, put the red block in it and close the drawer."

    def tick(self, world: Any, dt: float) -> None:
        self.opened = max(self.opened, world.joint_value("drawer/slide"))

    def checks(self, world: Any) -> dict[str, bool]:
        T = world.pose("drawer")
        p = T[:3, :3].T @ (world.at("red block") - T[:3, 3])
        inside = abs(p[0]) < 0.085 and abs(p[1]) < 0.10 and 0.0 < p[2] < 0.07
        return {
            "the drawer was opened": self.opened > 0.08,
            "the red block is in the drawer": inside and not held(world, "red block"),
            "the drawer is closed": self.opened > 0.08
            and world.joint_value("drawer/slide") < 0.01,
        }

    def truth(self, world: Any) -> dict[str, Any]:
        return {"drawer_open_cm": round(100 * world.joint_value("drawer/slide"), 1)}


class Peg(Scene):
    """Put a 12 mm peg in a hole. ``clearance_mm``: how much wider the hole
    is (2, 1 or 0.5)."""

    name = "peg"
    options = {"clearance_mm": 1.0, "height": None, "standing": True}
    RADIUS, LONG = 0.006, 0.070

    def build(self, b: Builder) -> None:
        rng = self.rng
        z = bench(b, rng, self.chosen["height"])
        a, c = spread(rng, 2, (0.48, 0.62), (-0.20, 0.20), [0.07, 0.07])
        block = b.body("hole block", (*a, z), yaw_quat(float(rng.uniform(0, 90))))
        hole = self.RADIUS + float(self.chosen["clearance_mm"]) / 2000.0
        hole_block(b, block, hole, 0.070, 0.040, colour="blue", funnel=0.0015)
        b.geom(block, "box", (0.040, 0.040, 0.001), (0, 0, 0.001), colour="blue")
        b.thing("hole block", ("hole", "blue block", "block"), "hole block",
                colour="blue", fixed=True)  # fmt: skip
        if self.chosen["standing"]:
            # It stands in a loose cup, as from a rack.
            rack = b.body("rack", (*c, z))
            hole_block(b, rack, self.RADIUS + 0.002, 0.050, 0.022, colour="grey")
            b.thing("rack", ("rack", "stand"), "rack", colour="grey", fixed=True)
            at, quat = (*c, z + self.LONG / 2 + 0.001), (1, 0, 0, 0)
        else:
            at = (*c, z + self.RADIUS + 0.001)
            quat = rot((math.cos(1.0), math.sin(1.0), 0), 90)
        peg = b.body("peg", at, quat, free=True)
        b.geom(peg, "cylinder", (self.RADIUS, self.LONG / 2), colour="yellow",
               mass=0.030, friction=(0.4, 0.004, 0.0001))  # fmt: skip
        b.thing("peg", ("peg", "pin", "rod", "stick"), "peg", colour="yellow")
        self.task = "Put the yellow peg in the hole of the blue block."

    def depth(self, world: Any) -> float:
        """How far the peg's lower end is in the hole (m)."""
        T, P = world.pose("hole block"), world.pose("peg")
        axis = P[:3, 2] if P[2, 2] < 0 else -P[:3, 2]
        end = P[:3, 3] + axis * self.LONG / 2
        p = T[:3, :3].T @ (end - T[:3, 3])
        return 0.040 - p[2] if np.hypot(p[0], p[1]) < self.RADIUS else 0.0

    def checks(self, world: Any) -> dict[str, bool]:
        return {
            "the peg is 2 cm or more in the hole": self.depth(world) > 0.020,
            "the gripper let go of it": not held(world, "peg"),
        }

    def truth(self, world: Any) -> dict[str, Any]:
        return {"peg_in_hole_mm": round(1000 * self.depth(world), 1)}


class Lid(Scene):
    """Unscrew a jar's lid and put it on the table."""

    name = "lid"
    options = {"turns": 0.75, "torque_nm": 0.25, "height": None}
    PITCH = 0.006  # metres a turn

    def build(self, b: Builder) -> None:
        rng = self.rng
        z = bench(b, rng, self.chosen["height"])
        at = (float(rng.uniform(0.48, 0.60)), float(rng.uniform(-0.22, 0.22)))
        r, h = float(rng.uniform(0.026, 0.034)), float(rng.uniform(0.07, 0.10))
        jar = b.body("jar", (*at, z))
        b.geom(jar, "cylinder", (r * 0.93, h / 2), (0, 0, h / 2), colour="white")
        b.thing(
            "jar", ("jar", "bottle"), "jar", colour="white", fixed=True, solid=False
        )
        # What turns on the thread; the lid is welded to it until it is off.
        thread = b.body("thread", (0, 0, h + 0.001), parent=jar)
        ET.SubElement(thread, "joint", name="thread/rise", type="slide", axis="0 0 1",
                      armature="0.01", damping="2")  # fmt: skip
        ET.SubElement(
            thread, "joint", name="thread/turn", type="hinge", axis="0 0 1",
            armature="0.0002", damping="0.002", range="0 12",
            frictionloss=str(float(self.chosen["torque_nm"])),
        )  # fmt: skip
        b.geom(thread, "cylinder", (0.004, 0.002), colour="white", mass=0.01, ghost=False,
               contype="0", conaffinity="0")  # fmt: skip
        ET.SubElement(
            b.equality, "joint", name="thread/pitch", joint1="thread/rise",
            joint2="thread/turn", polycoef=f"0 {self.PITCH / (2 * math.pi)} 0 0 0",
        )  # fmt: skip
        lid = b.body("lid", (*at, z + h + 0.001), free=True)
        b.geom(lid, "cylinder", (r, 0.008), (0, 0, 0.0095), colour="red", mass=0.025)
        ET.SubElement(b.equality, "weld", name="lid/on", body1="thread", body2="lid",
                      solref="0.004 1")  # fmt: skip
        b.thing("lid", ("lid", "cap", "red lid"), "lid", colour="red")
        self.on, self.start = True, None
        self.task = "Unscrew the red lid of the jar and put it on the table beside it."

    def tick(self, world: Any, dt: float) -> None:
        turned = world.joint_value("thread/turn") / (2 * math.pi)
        if self.on and turned >= float(self.chosen["turns"]):
            world.set_weld("lid/on", False)
            self.on = False

    def checks(self, world: Any) -> dict[str, bool]:
        away = np.linalg.norm((world.at("lid") - world.at("jar"))[:2])
        return {
            "the lid is unscrewed": not self.on,
            "the lid is on the table": not self.on and away > 0.06
            and not held(world, "lid") and still(world, "lid")
            and world.at("lid")[2] > 0.5,
        }  # fmt: skip

    def truth(self, world: Any) -> dict[str, Any]:
        turned = world.joint_value("thread/turn") / (2 * math.pi)
        return {"turned": round(turned, 2), "screwed_on": self.on}


class Switch(Scene):
    """Flip a toggle switch on a panel up."""

    name = "switch"
    options = {"force_n": 4.0, "height": None}

    def build(self, b: Builder) -> None:
        rng = self.rng
        z = bench(b, rng, self.chosen["height"])
        at = (float(rng.uniform(0.60, 0.68)), float(rng.uniform(-0.2, 0.2)))
        panel = b.body("panel", (*at, z), yaw_quat(float(rng.uniform(-12, 12))))
        b.geom(panel, "box", (0.03, 0.06, 0.06), (0.03, 0, 0.06), colour="grey")
        b.thing("panel", ("panel", "switch box", "box"), "panel", colour="grey",
                fixed=True, solid=False)  # fmt: skip
        lever = b.body("switch", (-0.001, 0, 0.065), parent=panel)
        ET.SubElement(lever, "joint", name="switch/tilt", type="hinge", axis="0 1 0",
                      range="-0.45 0.45", damping="0.004", armature="0.0001")  # fmt: skip
        b.geom(lever, "capsule", (0.0035, 0.012), (-0.013, 0, 0), rot((0, 1, 0), 90),
               colour="black", mass=0.006)  # fmt: skip
        b.thing("switch", ("switch", "toggle", "lever", "toggle switch"), "switch",
                within="panel", colour="black", fixed=True, solid=False)  # fmt: skip
        self.task = "Flip the toggle switch on the grey panel up."
        self.started = False

    def attach(self, world: Any) -> None:
        world.set_joint("switch/tilt", -0.42)  # positive turns the tip up

    def tick(self, world: Any, dt: float) -> None:
        # Over its middle it snaps to the other side.
        q = world.joint_value("switch/tilt")
        most = float(self.chosen["force_n"]) * 0.025
        world.data.qfrc_applied[world._vadr("switch/tilt")] = most * float(  # noqa: SLF001
            np.clip(q / 0.1, -1, 1)
        )

    def checks(self, world: Any) -> dict[str, bool]:
        return {"the switch is up": world.joint_value("switch/tilt") > 0.3}


class Stack(Scene):
    """Stack one block on another."""

    name = "stack"
    options = {"size_mm": None, "height": None}

    def build(self, b: Builder) -> None:
        rng = self.rng
        z = bench(b, rng, self.chosen["height"])
        s = float(self.chosen["size_mm"] or rng.uniform(34, 50)) / 2000.0
        self.half = s
        places = spread(rng, 2, (0.48, 0.64), (-0.28, 0.28), [0.06, 0.06])
        for colour, at in zip(("red", "blue"), places, strict=True):
            name = f"{colour} block"
            body = b.body(name, (*at, z + s + 0.001),
                          yaw_quat(float(rng.uniform(-45, 45))), free=True)  # fmt: skip
            b.geom(body, "box", (s, s, s), colour=colour, mass=0.6 * (2 * s) ** 3 * 1e3)
            b.thing(name, ("block", "cube"), name, colour=colour)
        self.task = "Stack the red block on the blue block."

    def checks(self, world: Any) -> dict[str, bool]:
        off = world.at("red block") - world.at("blue block")
        on = abs(off[2] - 2 * self.half) < 0.006 and np.hypot(*off[:2]) < self.half
        return {
            "the red block is on the blue one": on
            and still(world, "red block")
            and not held(world, "red block")
        }


class Plug(Scene):
    """Push a rectangular plug into its socket. ``clearance_mm`` round it."""

    name = "plug"
    options = {"clearance_mm": 0.6, "hold_n": 4.0, "height": None}
    HALF = (0.011, 0.006)  # across, thick
    LONG = 0.034

    def build(self, b: Builder) -> None:
        rng = self.rng
        z = bench(b, rng, self.chosen["height"])
        at = (float(rng.uniform(0.56, 0.64)), float(rng.uniform(-0.2, 0.2)))
        gap = float(self.chosen["clearance_mm"]) / 2000.0
        a, c = self.HALF[0] + gap, self.HALF[1] + gap
        socket = b.body("socket", (*at, z), yaw_quat(float(rng.uniform(-30, 30))))
        tall, wall = 0.014, 0.010
        b.geom(
            socket, "box", (a + wall, c + wall, 0.005), (0, 0, 0.005), colour="black"
        )
        for s in (-1, 1):
            b.geom(socket, "box", (wall / 2, c + wall, tall / 2),
                   (s * (a + wall / 2), 0, 0.010 + tall / 2), colour="black",
                   friction=(0.3, 0.003, 0.0001))  # fmt: skip
            b.geom(socket, "box", (a, wall / 2, tall / 2),
                   (0, s * (c + wall / 2), 0.010 + tall / 2), colour="black",
                   friction=(0.3, 0.003, 0.0001))  # fmt: skip
        b.thing("socket", ("socket", "connector", "port"), "socket", colour="black",
                fixed=True)  # fmt: skip
        side = -1.0 if at[1] > 0 else 1.0
        here = (float(rng.uniform(0.46, 0.56)), at[1] + side * 0.17)
        plug = b.body("plug", (*here, z + self.LONG / 2 + 0.001),
                      yaw_quat(float(rng.uniform(-40, 40))), free=True)  # fmt: skip
        b.geom(plug, "box", (*self.HALF, self.LONG / 2), colour="white", mass=0.012,
               friction=(0.4, 0.004, 0.0001))  # fmt: skip
        b.thing("plug", ("plug", "connector", "white plug"), "plug", colour="white")
        self.task = "Push the white plug down into the black socket until it is home."
        self.most = 0.0

    def depth(self, world: Any) -> float:
        T, P = world.pose("socket"), world.pose("plug")
        axis = P[:3, 2] if P[2, 2] < 0 else -P[:3, 2]
        p = T[:3, :3].T @ (P[:3, 3] + axis * self.LONG / 2 - T[:3, 3])
        inside = abs(p[0]) < self.HALF[0] and abs(p[1]) < self.HALF[1]
        return 0.024 - p[2] if inside else 0.0

    def tick(self, world: Any, dt: float) -> None:
        self.most = max(self.most, float(np.linalg.norm(
            world.push(world.geoms_under("socket")))))  # fmt: skip

    def checks(self, world: Any) -> dict[str, bool]:
        return {
            "the plug is home": self.depth(world) > 0.0125,
            "the gripper let go of it": not held(world, "plug"),
            "the socket was pushed with less than 60 N": self.most < 60.0,
        }

    def truth(self, world: Any) -> dict[str, Any]:
        return {"plug_in_mm": round(1000 * self.depth(world), 1),
                "most_push_on_socket_n": round(self.most, 1)}  # fmt: skip


class Wipe(Scene):
    """Wipe a dirty patch of the table with a sponge, pressing on it."""

    name = "wipe"
    options = {"least_n": 1.5, "height": None}
    CELL = 0.02

    def build(self, b: Builder) -> None:
        rng = self.rng
        z = self.z = bench(b, rng, self.chosen["height"])
        side = float(rng.choice([-1, 1]))
        w, d = float(rng.uniform(0.14, 0.22)), float(rng.uniform(0.10, 0.16))
        centre = (0.58, side * 0.10)
        self.spots: list[tuple[str, float, float]] = []
        patch = b.body("stain", (*centre, z))
        for i in range(int(d / self.CELL)):
            for k in range(int(w / self.CELL)):
                x = (i + 0.5) * self.CELL - d / 2
                y = (k + 0.5) * self.CELL - w / 2
                name = f"stain/{i}_{k}"
                b.geom(patch, "box", (self.CELL * 0.46, self.CELL * 0.46, 0.0003),
                       (x, y, 0.0004), colour=(0.35, 0.16, 0.08), name=name,
                       ghost=True)  # fmt: skip
                self.spots.append((name, centre[0] + x, centre[1] + y))
        b.thing("stain", ("stain", "dirt", "dirty patch", "brown patch"), "stain",
                colour="brown", fixed=True, solid=False)  # fmt: skip
        at = (float(rng.uniform(0.48, 0.60)), -side * float(rng.uniform(0.10, 0.22)))
        sponge = b.body("sponge", (*at, z + 0.0175), yaw_quat(float(rng.uniform(0, 90))),
                        free=True)  # fmt: skip
        b.geom(sponge, "box", (0.045, 0.030, 0.0165), colour="yellow", mass=0.03,
               solref="0.02 1", friction=(0.5, 0.005, 0.0001))  # fmt: skip
        b.thing("sponge", ("sponge", "cloth", "wiper"), "sponge", colour="yellow")
        self.clean: set[str] = set()
        self.task = "Wipe the brown stain off the table with the yellow sponge."

    def tick(self, world: Any, dt: float) -> None:
        if len(self.clean) == len(self.spots):
            return
        sponge = world.geoms_under("sponge")
        push = abs(world.push(sponge, world.geoms_under("table"))[2])
        if push < float(self.chosen["least_n"]):
            return
        T = world.pose("sponge")
        for name, x, y in self.spots:
            if name in self.clean:
                continue
            p = T[:3, :3].T @ (np.array([x, y, self.z]) - T[:3, 3])
            size = np.array([0.045, 0.030, 0.0165]) + (0.0, 0.0, 0.004)
            if np.all(np.abs(p) <= size):
                self.clean.add(name)
                world.model.geom_rgba[world.geom(name), 3] = 0.0

    def checks(self, world: Any) -> dict[str, bool]:
        return {
            "9 tenths of the stain is gone": len(self.clean) >= 0.9 * len(self.spots)
        }

    def truth(self, world: Any) -> dict[str, Any]:
        return {"wiped": f"{len(self.clean)} of {len(self.spots)}"}


class Hand(Scene):
    """Give a tool to a person's open hand, and let go once they hold it."""

    name = "hand"
    options = {"sway_mm": 8.0, "height": None}

    def build(self, b: Builder) -> None:
        rng = self.rng
        z = bench(b, rng, self.chosen["height"])
        side = float(rng.choice([-1, 1]))
        self.rest = np.array([0.66, side * float(rng.uniform(0.10, 0.24)), z + 0.22])
        skin = (0.86, 0.66, 0.54)
        hand = b.body(
            "hand", self.rest, yaw_quat(float(rng.uniform(-20, 20))), mocap=True
        )
        b.geom(hand, "box", (0.045, 0.042, 0.011), colour=skin)
        for k in range(4):
            b.geom(hand, "capsule", (0.008, 0.028), (-0.074, -0.030 + 0.020 * k, 0.004),
                   rot((0, 1, 0), 80), colour=skin)  # fmt: skip
        b.geom(hand, "capsule", (0.010, 0.024), (-0.02, side * 0.056, 0.012),
               rot((0, 1, 0), 70), colour=skin)  # fmt: skip
        b.geom(hand, "capsule", (0.032, 0.12), (0.17, 0, -0.02), rot((0, 1, 0), 90),
               colour=(0.25, 0.35, 0.55))  # fmt: skip
        b.thing("hand", ("hand", "palm", "person's hand"), "hand", fixed=True,
                solid=False)  # fmt: skip
        at = (float(rng.uniform(0.48, 0.58)), -side * float(rng.uniform(0.02, 0.2)))
        tool = b.body("screwdriver", (*at, z + 0.012), yaw_quat(float(rng.uniform(0, 180))),
                      free=True)  # fmt: skip
        q = rot((0, 1, 0), 90)
        b.geom(tool, "capsule", (0.011, 0.035), (-0.03, 0, 0), q, colour="orange",
               mass=0.05)  # fmt: skip
        b.geom(tool, "cylinder", (0.003, 0.04), (0.055, 0, 0), q, colour="silver",
               mass=0.02)  # fmt: skip
        b.thing("screwdriver", ("screwdriver", "tool", "driver"), "screwdriver",
                colour="orange")  # fmt: skip
        ET.SubElement(b.equality, "weld", name="hand/holds", body1="hand",
                      body2="screwdriver", active="false", solref="0.02 1")  # fmt: skip
        self.most, self.there, self.taken = 0.0, 0.0, False
        self.task = "Give the orange screwdriver to the person holding out a hand."

    def tick(self, world: Any, dt: float) -> None:
        sway = float(self.chosen["sway_mm"]) / 1000.0
        t = world.time
        at = self.rest + sway * np.array(
            [math.sin(0.9 * t), math.sin(0.7 * t + 1.0), math.sin(1.1 * t + 2.0)]
        )
        world.data.mocap_pos[0] = at
        palm, tool = world.geoms_under("hand"), world.geoms_under("screwdriver")
        self.most = max(self.most, float(np.linalg.norm(world.push(palm))))
        if self.taken:
            return
        self.there = self.there + dt if world.touching(palm, tool) else 0.0
        if self.there > 0.4:
            # The fingers close on it, where it is.
            m, i = world.model, world._id("EQUALITY", "hand/holds")  # noqa: SLF001
            T = np.linalg.inv(world.pose("hand")) @ world.pose("screwdriver")
            from ..robot_model import quat_of  # noqa: PLC0415

            m.eq_data[i][3:6] = T[:3, 3]
            m.eq_data[i][6:10] = quat_of(T[:3, :3])
            world.set_weld("hand/holds", True)
            self.taken = True

    def checks(self, world: Any) -> dict[str, bool]:
        return {
            "the person has the screwdriver": self.taken,
            "the gripper let go of it": self.taken and not held(world, "screwdriver"),
            "the hand was pushed with less than 15 N": self.most < 15.0,
        }

    def truth(self, world: Any) -> dict[str, Any]:
        return {"most_push_on_hand_n": round(self.most, 1), "taken": self.taken}
