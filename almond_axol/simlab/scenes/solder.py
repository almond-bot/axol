"""Soldering a row of connectors in a jig, and then the next row, and the next.

The jig never moves and its connectors are identical, so each solder joint is
found once and then repeated. The iron stands in its holder, handle up. A joint
is made when the iron's tip is on it (``tolerance_mm``), pushing between 0.2 and
6 N, for ``dwell_s``, and not for over 6 s. The hot end may touch nothing else.

Options: ``connectors`` in the row and ``joints`` on each, ``tolerance_mm``,
``dwell_s``, ``seat_mm`` (how far off a part sits, 0.1 to 0.5), ``solder``
(``"tinned"``: the joints have their solder; ``"fed"``: the other arm holds the
solder wire to the joint while it is hot) and ``repeats``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..builder import Builder, yaw_quat
from .base import Station
from .parts import bench, hole_block

FORCE_N = (0.2, 6.0)
BURN_S = 6.0
IRON_TIP = 0.105  # from the iron's middle to its tip


class Solder(Station):
    name = "solder"
    options = {
        "connectors": 3, "joints": 4, "tolerance_mm": 1.0, "dwell_s": 1.2,
        "seat_mm": 0.25, "solder": "tinned", "repeats": 20, "height": None,
    }  # fmt: skip
    PITCH, STEP = 0.045, 0.006

    def build(self, b: Builder) -> None:
        rng, o = self.rng, self.chosen
        if o["solder"] not in ("tinned", "fed"):
            raise ValueError('solder is "tinned" or "fed".')
        self.repeats = int(o["repeats"])
        z = bench(b, rng, o["height"])
        n, m = int(o["connectors"]), int(o["joints"])
        self.where = np.array(
            [float(rng.uniform(0.56, 0.62)), float(rng.uniform(-0.1, 0.1))]
        )
        self.turn = float(rng.uniform(-15, 15))
        jig = b.body("jig", (*self.where, z), yaw_quat(self.turn))
        long = n * self.PITCH + 0.03
        b.geom(jig, "box", (0.035, long / 2, 0.010), (0, 0, 0.010), colour="grey")
        b.thing(
            "jig", ("jig", "fixture"), "jig", colour="grey", fixed=True, solid=False
        )
        self.joints: list[tuple[str, str]] = []
        self.home: dict[str, np.ndarray] = {}
        for i in range(n):
            name = f"connector {i + 1}"
            y = (i - (n - 1) / 2) * self.PITCH
            self.home[name] = np.array([0.0, y, 0.020])
            part = b.body(name, (*self.where, z + 0.02), mocap=True)
            b.geom(part, "box", (0.007, 0.018, 0.006), (0, 0, 0.006), colour="yellow")
            for k in range(m):
                at = (0, (k - (m - 1) / 2) * self.STEP, 0.014)
                cup = f"{name}/joint {k + 1}"
                b.geom(part, "cylinder", (0.0015, 0.002), at, colour="copper", name=cup,
                       friction=(0.6, 0.005, 0.0001))  # fmt: skip
                self.joints.append((name, cup))
                b.thing(cup, ("solder joint", "solder cup", "joint", "pin"), cup,
                        within=name, colour="copper", fixed=True, shiny=0.4,
                        solid=False)  # fmt: skip
            b.thing(name, ("connector", "plug", "yellow connector"), name,
                    colour="yellow", fixed=True)  # fmt: skip
        side = -1.0 if self.where[1] > 0 else 1.0
        self._tool(b, rng, "iron", "soldering iron", "blue", side, z, 0.0007)
        if o["solder"] == "fed":
            self._tool(b, rng, "solder", "solder wire", "white", -side, z, 0.0005)
        self.z = z
        self.task = (
            f"Solder all {n * m} joints of the {n} yellow connectors in the jig: hold "
            f"the soldering iron's tip on each for {o['dwell_s']} s"
            + (", with the solder wire on it" if o["solder"] == "fed" else "")
            + ". The jig doesn't move: after each row the operator puts in the next "
            f"identical one (`operator next`). Do {self.repeats} more rows from what "
            "you learned on the first."
        )
        self._fresh()

    def _tool(
        self, b: Builder, rng: np.random.Generator, name: str, called: str, colour: str,
        side: float, z: float, tip: float,
    ) -> None:  # fmt: skip
        """A handle with a fine point below it, hanging in a holder."""
        at = (float(rng.uniform(0.46, 0.54)), self.where[1] + side * 0.20)
        holder = b.body(f"{name} holder", (*at, z))
        hole_block(b, holder, 0.0105, 0.070, 0.072, colour="black", sides=14)
        b.thing(f"{name} holder", (f"{name} holder", "holder", "stand"),
                f"{name} holder", colour="black", fixed=True, solid=False)  # fmt: skip
        tool = b.body(name, (*at, z + 0.115), free=True)
        b.geom(tool, "cylinder", (0.0085, 0.040), (0, 0, 0.008), colour=colour,
               mass=0.045, friction=(0.9, 0.01, 0.0005), condim=4)  # fmt: skip
        b.geom(tool, "cylinder", (0.0135, 0.0025), (0, 0, -0.0395), colour=colour,
               mass=0.005)  # fmt: skip
        b.geom(tool, "cylinder", (0.0022, 0.022), (0, 0, -0.064), colour="silver",
               mass=0.006, name=f"{name}/shaft")  # fmt: skip
        b.geom(tool, "capsule", (tip, 0.0095), (0, 0, -(IRON_TIP - 0.0095 - tip)),
               colour="silver", mass=0.001, name=f"{name}/tip")  # fmt: skip
        b.thing(name, (called, called.split()[-1], "tool"), name, colour=colour)

    # -- the cycle -----------------------------------------------------------------------

    def _fresh(self) -> None:
        self.hot = {cup: 0.0 for _part, cup in self.joints}
        self.soldered: dict[str, dict[str, Any]] = {}
        self.burns: dict[str, float] = {}
        self.most = 0.0
        self.best = {cup: (9.0, 0.0) for _part, cup in self.joints}

    def attach(self, world: Any) -> None:
        self.mocap = {
            n: int(world.model.body_mocapid[world.body(n)]) for n in self.home
        }
        self.seat(world)
        self.hot_end = np.zeros(world.model.ngeom, bool)
        self.hot_end[[world.geom("iron/tip"), world.geom("iron/shaft")]] = True
        self.cup = {cup: world.geom(cup) for _part, cup in self.joints}

    def seat(self, world: Any) -> None:
        self._fresh()
        rng, spread = self.rng, float(self.chosen["seat_mm"]) / 1000.0
        self.seated = {}
        for name, home in self.home.items():
            off = np.clip(rng.normal(0, spread, 2), -2 * spread, 2 * spread)
            turn = self.turn + float(rng.normal(0, 0.3))
            a = np.radians(self.turn)
            p = home[:2] + off
            x = self.where[0] + np.cos(a) * p[0] - np.sin(a) * p[1]
            y = self.where[1] + np.sin(a) * p[0] + np.cos(a) * p[1]
            world.data.mocap_pos[self.mocap[name]] = (x, y, self.z + home[2])
            world.data.mocap_quat[self.mocap[name]] = yaw_quat(turn)
            self.seated[name] = off * 1000.0
        for _part, cup in self.joints:
            world.model.geom_rgba[world.geom(cup)] = (0.80, 0.45, 0.25, 1.0)

    def _point(self, world: Any, tool: str) -> np.ndarray:
        T = world.pose(tool)
        return T[:3, 3] - T[:3, 2] * IRON_TIP

    def tick(self, world: Any, dt: float) -> None:
        tip = self._point(world, "iron")
        near = float(self.chosen["tolerance_mm"]) / 1000.0
        d = world.data
        touched = set()
        if d.ncon:
            p = d.contact.geom[: d.ncon]
            for a, c in ((p[:, 0], p[:, 1]), (p[:, 1], p[:, 0])):
                touched |= {int(g) for g in c[self.hot_end[a]]}
        here = None
        for part, cup in self.joints:
            g = self.cup[cup]
            top = d.geom_xpos[g] + np.array([0.0, 0.0, 0.002])
            off = float(np.linalg.norm((tip - top)[:2]))
            if abs(tip[2] - top[2]) > 0.0025 or off > 0.004:
                continue
            here = (part, cup)
            if g not in touched:
                continue
            mask = np.zeros(world.model.ngeom, bool)
            mask[g] = True
            force = float(np.linalg.norm(world.push(mask, self.hot_end)))
            self.most = max(self.most, force)
            fed = self.chosen["solder"] == "tinned" or (
                float(np.linalg.norm(self._point(world, "solder") - top)) < 2.5 * near
            )
            if off <= near and FORCE_N[0] <= force <= FORCE_N[1]:
                self.hot[cup] += dt
                if off * 1000 < self.best[cup][0]:
                    self.best[cup] = (off * 1000, force)
                if self.hot[cup] >= float(self.chosen["dwell_s"]) and fed:
                    if cup not in self.soldered:
                        self.soldered[cup] = {
                            "off_mm": round(self.best[cup][0], 2),
                            "force_n": round(force, 1),
                        }
                        world.model.geom_rgba[g] = (0.85, 0.86, 0.9, 1.0)
        for g in touched:
            name = world._called(g)  # noqa: SLF001
            if world.geom_names[g] in self.cup or name in ("iron holder", "iron"):
                continue
            key = name if here is None or name != here[0] else f"{name} housing"
            self.burns[key] = self.burns.get(key, 0.0) + dt

    def cycle_result(self, world: Any) -> dict[str, Any]:
        over = [c for c, t in self.hot.items() if t > BURN_S]
        burns = {k: round(t, 2) for k, t in self.burns.items() if t > 0.15}
        done = len(self.soldered)
        offs = [v["off_mm"] for v in self.soldered.values()]
        return {
            "good": done == len(self.joints) and not over and not burns,
            "started": any(t > 0 for t in self.hot.values()),
            "soldered": f"{done} of {len(self.joints)}",
            "worst_off_mm": max(offs) if offs else None,
            "most_push_n": round(self.most, 1),
            "burned": burns, "too_long": over,
        }  # fmt: skip

    def checks(self, world: Any) -> dict[str, bool]:
        r = self.repeated(world)
        return {
            "the first row is soldered": r["found_once"],
            f"{self.repeats} more rows were tried": r["repeats"] >= self.repeats,
            "19 of 20 rows after it are good": r["repeats"] >= self.repeats
            and r["repeats_good"] >= 0.95 * r["repeats"],
        }

    def truth(self, world: Any) -> dict[str, Any]:
        tip = self._point(world, "iron")
        T = np.linalg.inv(world.pose("robot/root"))
        return {
            "iron_tip_torso_mm": [round(1000 * float(v), 2)
                                  for v in T[:3, :3] @ tip + T[:3, 3]],
            "seated_off_mm": {k: [round(float(x), 2) for x in v]
                              for k, v in self.seated.items()},
            "this_row": self.cycle_result(world),
        }  # fmt: skip
