"""What the jaws hold stays where it is held.

MuJoCo's friction limits how fast things slide, not where they are: a tool in
the jaws creeps about 0.05 mm a second, which is centimetres over a long job.
Static friction doesn't. So while both fingers of a hand press on a free thing
and the jaws stand still, a weld keeps its place in the hand. The weld carries
at most what the fingers' friction could: past that the thing slips, and is
held where it got to. Opening the jaws, or losing either finger's touch, lets
go at once. Every hold still begins and ends with real contact.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from typing import Any

import numpy as np

# Both fingers on it and the jaws still for this long (s), slower than this
# (m/s), and it is held.
SETTLED_S = 0.10
JAWS_STILL = 0.004
# The fingers' friction (times both normal forces), the twist it takes to turn a
# thing in them (Nm per N of grip), and the share of both the weld may carry.
FRICTION = 1.0
TWIST = 0.010
SHARE = 0.8


def add_holds(equality: ET.Element, bodies: list[str]) -> None:
    """A weld for each hand and each free thing, off until it is held."""
    for side in ("left", "right"):
        for body in bodies:
            ET.SubElement(
                equality, "weld", name=f"{side}_hold/{body}", active="false",
                body1=f"robot/{side}_gripper", body2=body, solref="0.008 1",
                solimp="0.98 0.998 0.0005",
            )  # fmt: skip


class Holds:
    """Watches both hands (:func:`add_holds` made the welds)."""

    def __init__(self, world: Any, bodies: list[str]) -> None:
        self._world = world
        m = world.model
        self._welds: dict[str, np.ndarray] = {}
        self._fingers: dict[str, list[np.ndarray]] = {}
        self._body = np.array([world.body(b) for b in bodies], int)
        # Which free thing each shape is part of.
        root = {int(b): k for k, b in enumerate(self._body)}
        owner = np.full(m.nbody, -1)
        for i in range(m.nbody):
            owner[i] = root.get(i, owner[m.body_parentid[i]] if i else -1)
        self._owner = np.append(owner[m.geom_bodyid], -1)
        names = world.geom_names
        for side in ("left", "right"):
            self._welds[side] = np.array(
                [world._id("EQUALITY", f"{side}_hold/{b}") for b in bodies],  # noqa: SLF001
                int,
            )
            self._fingers[side] = [
                np.append(
                    [n.startswith(f"robot/{side}_finger_{k}/pad") for n in names], False
                )
                for k in (1, 2)
            ]
        self._since = {"left": 0.0, "right": 0.0}
        self._held: dict[str, int | None] = {"left": None, "right": None}
        self.slips = 0

    def tick(self, dt: float) -> None:
        for side in ("left", "right"):
            self._hand(side, dt)

    def _between(self, side: str) -> int | None:
        """The free thing both fingers touch."""
        d = self._world.data
        if not d.ncon:
            return None
        pairs = d.contact.geom[: d.ncon]
        near = d.contact.dist[: d.ncon] < 0.0003
        touched = []
        for finger in self._fingers[side]:
            a, b = finger[pairs[:, 0]] & near, finger[pairs[:, 1]] & near
            mine = np.concatenate([pairs[a, 1], pairs[b, 0]])
            touched.append({int(k) for k in self._owner[mine] if k >= 0})
        both = touched[0] & touched[1]
        return min(both) if both else None

    def _hand(self, side: str, dt: float) -> None:
        w = self._world
        if not len(self._body):
            return
        arm, d, held = w.arms[side], w.data, self._held[side]
        thing = self._between(side)
        still = abs(float(d.qvel[arm.grip_dof])) < JAWS_STILL
        # Opening shows in the motor: it no longer closes on what is there.
        grip = max(0.0, -float(d.actuator_force[arm.grip_act]))
        if held is not None and (thing != held or grip < 1.0):
            d.eq_active[self._welds[side][held]] = 0
            self._held[side] = held = None
        if thing is None or grip < 1.0 or not still:
            self._since[side] = 0.0
            return
        self._since[side] += dt
        if held is None:
            if self._since[side] >= SETTLED_S:
                self._anchor(side, thing)
            return
        # The weld's share of the load against what friction could carry.
        eq = int(self._welds[side][held])
        rows = np.flatnonzero(
            (d.efc_type[: d.nefc] == int(w.mj.mjtConstraint.mjCNSTR_EQUALITY))
            & (d.efc_id[: d.nefc] == eq)
        )
        if len(rows) != 6:
            return
        force = d.efc_force[rows]
        pull, twist = np.linalg.norm(force[:3]), np.linalg.norm(force[3:])
        # The drum pulls both fingers: each presses with half of it.
        if pull > SHARE * FRICTION * grip or twist > SHARE * TWIST * grip:
            self.slips += 1
            self._anchor(side, held)

    def _anchor(self, side: str, thing: int) -> None:
        """Hold ``thing`` where it is in the hand now."""
        from .robot_model import quat_of  # noqa: PLC0415

        w = self._world
        d, eq = w.data, int(self._welds[side][thing])
        hand, body = w.body(f"robot/{side}_gripper"), int(self._body[thing])
        R = d.xmat[hand].reshape(3, 3)
        data = w.model.eq_data[eq]
        data[0:3] = 0.0
        data[3:6] = R.T @ (d.xpos[body] - d.xpos[hand])
        data[6:10] = quat_of(R.T @ d.xmat[body].reshape(3, 3))
        d.eq_active[eq] = 1
        self._held[side] = thing
