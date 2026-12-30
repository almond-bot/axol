"""How well taught points repeat: the soldering jig, found once and replayed.

::

    python -m almond_axol.simlab.repeat --tolerance 1.0 0.5 0.3

A bound on what any tool can do here, and a check of the station's scoring. The
left arm holds the iron. Each joint is *found* with the truth (as by a perfect
camera and a perfect touch), and the joint angles sent there are kept. Every
later row *repeats* those angles without looking: what is off then is the
arm's own (play, friction, drift), how the parts are seated, and the base when it
was parked again. ``--from-both-sides`` comes to each point from a different side
each time. ``--park`` moves the base that many millimetres between rows, with
nothing measured again.

It drives the physics directly, so it needs no cameras and runs several times
faster than real time.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from typing import Any

import numpy as np

DT = 0.008
# The left arm over the table with its fingers down, to start solving from.
OVER = np.array([1.36, -0.12, -2.14, 1.27, -2.04, 0.54, 0.82])
HOVER_M = 0.012
PUSH_N = 1.5


class Hand:
    """The left arm with the iron in its jaws."""

    def __init__(self, world: Any) -> None:
        self.world = world
        self.arm = world.arms["left"]
        self.right = world.measured("right").astype(np.float32)
        self.grip = 0.5
        self.q = self.arm.command.copy()
        self._scratch = world.mj.MjData(world.model)

    def send(self, q: np.ndarray) -> None:
        w = self.world
        w.step(
            np.append(q, self.grip).astype(np.float32), self.right, w.base, w.raised, DT
        )
        self.q = np.asarray(q, np.float64)

    def go(self, goal: np.ndarray, seconds: float) -> None:
        start, n = self.q.copy(), max(1, round(seconds / DT))
        for k in range(n):
            f = (1.0 - math.cos(math.pi * (k + 1) / n)) / 2.0
            self.send(start + (goal - start) * f)

    def stay(self, seconds: float) -> None:
        for _ in range(round(seconds / DT)):
            self.send(self.q)

    def solve(self, q: np.ndarray, at: np.ndarray, point: np.ndarray) -> np.ndarray:
        """The joints near ``q`` that bring ``at`` (a place in the gripper's
        frame) to the world's ``point``, the fingers straight down."""
        w, d, arm = self.world, self._scratch, self.arm
        d.qpos[:] = w.data.qpos
        q = np.asarray(q, np.float64).copy()
        body = w.body("robot/left_gripper")
        jp, jr = np.zeros((3, w.model.nv)), np.zeros((3, w.model.nv))
        for _ in range(40):
            d.qpos[arm.qpos] = q + arm.off
            w.mj.mj_kinematics(w.model, d)
            w.mj.mj_comPos(w.model, d)
            R = d.xmat[body].reshape(3, 3)
            here = d.xpos[body] + R @ at
            e = np.concatenate([point - here, np.cross(R[:, 2], [0.0, 0.0, 1.0])])
            if np.linalg.norm(e) < 1e-6:
                break
            w.mj.mj_jac(w.model, d, jp, jr, here, body)
            J = np.vstack([jp[:, arm.dof], jr[:, arm.dof]])
            q += np.clip(
                J.T @ np.linalg.solve(J @ J.T + 1e-7 * np.eye(6), e), -0.2, 0.2
            )
        return q


def take_iron(hand: Hand, over: np.ndarray) -> None:
    """Close the jaws on the iron, held in them by hand, above ``over``."""
    from .robot_model import quat_of  # noqa: PLC0415

    w = hand.world
    hand.go(hand.solve(hand.q, np.array([0.0, 0.0, -0.150]), over), 2.0)
    hand.stay(0.3)
    for k in range(110):
        hand.grip = max(0.0, 0.5 - 0.006 * k)
        T = w.pose("robot/left_gripper")
        w.set_free("iron", w.tip("left") + T[:3, 2] * 0.004, quat_of(T[:3, :3]))
        hand.send(hand.q)
    hand.stay(0.4)


def come(hand: Hand, hover: np.ndarray, side: np.ndarray) -> None:
    """To ``hover`` by way of ``side``, above it and off to one side: every
    joint turns the same way last, so friction and play leave the same error
    each time."""
    hand.go(side, 0.5)
    hand.go(hover, 0.5)


def find(hand: Hand, scene: Any, cup: str) -> tuple[np.ndarray, ...]:
    """The joints just above ``cup``, the ones that put the iron on it with a
    light push, and two places to come from, one on either side. Found with the truth, as a person teaches a point: come
    down, see how far off it is, lift, correct, and come down again."""
    w = hand.world
    top = w.data.geom_xpos[w.geom(cup)] + np.array([0.0, 0.0, 0.002])
    mask = np.zeros(w.model.ngeom, bool)
    mask[w.geom(cup)] = True
    iron = w.geoms_under("iron")

    def tip() -> np.ndarray:
        return scene._point(w, "iron")  # noqa: SLF001

    T = w.pose("robot/left_gripper")
    end = T[:3, :3].T @ (tip() - T[:3, 3])
    aim, best = top[:2].copy(), (9.0, hand.q.copy(), hand.q.copy(), [])
    for _ in range(8):
        hover = hand.solve(hand.q, end, np.array([*aim, top[2] + HOVER_M]))
        under = hand.solve(hover, end, np.array([*aim, top[2] - 0.006]))
        sides = [
            hand.solve(hover, end, np.array([aim[0], aim[1] + y, top[2] + 0.045]))
            for y in (0.04, -0.04)
        ]
        come(hand, hover, sides[0])
        hand.stay(0.1)
        force = 0.0
        for k in range(500):
            hand.send(hover + (under - hover) * (k + 1) / 500)
            force = float(np.linalg.norm(w.push(mask, iron)))
            if force > PUSH_N / 2 or tip()[2] < top[2] - 0.0005:
                break
        # As it lands: pushed on, it would skate off a joint it half missed.
        on, off = hand.q.copy(), (tip() - top)[:2]
        if force > 0 and np.linalg.norm(off) < best[0]:
            best = (float(np.linalg.norm(off)), hover, on, sides)
        if best[0] < 0.00015:
            break
        hand.go(hover, 0.3)
        aim -= 0.8 * off
    return best[1], best[2], *best[3]


def run(
    tolerance: float, *, rows: int = 20, seed: int = 1, seat_mm: float = 0.25,
    park_mm: float = 0.0, both_sides: bool = False, drift: float = 0.0,
    connectors: int = 2, joints: int = 3,
) -> dict[str, Any]:  # fmt: skip
    """Find every joint of the first row, replay it on ``rows`` more."""
    from ..jog.backends import _rest_pose  # noqa: PLC0415
    from .scenes.solder import Solder  # noqa: PLC0415
    from .world import World, WorldConfig  # noqa: PLC0415

    scene = Solder(seed, connectors=connectors, joints=joints, tolerance_mm=tolerance,
                   seat_mm=seat_mm, repeats=rows)  # fmt: skip
    world = World(scene, WorldConfig(seed=seed, drift_deg_per_min=drift))
    _, right = _rest_pose()
    # Begin a step back from the table, clear of it.
    world.place_robot(np.append(OVER, 0.5), right, np.zeros(3), 1.0)
    hand = Hand(world)
    middle = np.array([*scene.where, scene.z + 0.034 + 0.105 + 0.05])
    take_iron(hand, middle)
    rest = hand.q.copy()
    dwell = float(scene.chosen["dwell_s"]) + 0.35
    scene._fresh()  # noqa: SLF001 - what the taking touched doesn't count
    taught = []
    for _part, cup in scene.joints:
        taught.append(find(hand, scene, cup))
        hand.go(taught[-1][0], 0.3)
    # The first row counts from here: every point is known, and used once.
    scene._fresh()  # noqa: SLF001

    def solder(hover: np.ndarray, on: np.ndarray, side: np.ndarray) -> None:
        come(hand, hover, side)
        hand.go(on, 0.8)
        hand.stay(dwell)

    for hover, on, side, _other in taught:
        solder(hover, on, side)
        hand.go(hover, 0.25)
    rng = np.random.default_rng(seed)
    offs: list[float] = []
    for row in range(rows):
        hand.go(rest, 0.6)
        world.scene.next_part(world)
        if park_mm:
            off = rng.normal(0.0, park_mm / 1000.0, 2)
            turn = math.radians(float(rng.normal(0.0, 0.1)))
            # The iron comes along in the jaws.
            before = world.pose("robot/root")
            iron = np.linalg.inv(before) @ world.pose("iron")
            world.move_base(np.array([*off, turn]))
            from .robot_model import quat_of  # noqa: PLC0415

            T = world.pose("robot/root") @ iron
            world.set_free("iron", T[:3, 3], quat_of(T[:3, :3]))
            hand.stay(0.3)
        for (hover, on, *sides), (_part, cup) in zip(taught, scene.joints, strict=True):
            solder(hover, on, sides[row % 2 if both_sides else 0])
            top = world.data.geom_xpos[world.geom(cup)]
            offs.append(1000.0 * float(
                np.linalg.norm((scene._point(world, "iron") - top)[:2])))  # noqa: SLF001  # fmt: skip
            hand.go(hover, 0.25)
    score = scene.score(world)["station"]
    made = [int(c["soldered"].split()[0]) for c in score["cycles"][1:]]
    total = len(scene.joints)
    return {
        "tolerance_mm": tolerance, "found_once": score["found_once"],
        "rows": score["repeats"], "rows_good": score["repeats_good"],
        "joints_good": f"{sum(made)} of {total * len(made)}",
        "off_mm_median": round(float(np.median(offs)), 2),
        "off_mm_worst": round(max(offs), 2),
        "most_push_n": max(c["most_push_n"] for c in score["cycles"]),
        "simulated_s": round(world.time),
    }  # fmt: skip


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tolerance", type=float, nargs="+", default=[1.0, 0.5, 0.3])
    p.add_argument("--rows", type=int, default=20)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--seat", type=float, default=0.25, help="seating error (mm)")
    p.add_argument("--park", type=float, default=0.0, help="base parked again (mm)")
    p.add_argument("--drift", type=float, default=0.0, help="degrees a minute")
    p.add_argument("--from-both-sides", action="store_true")
    o = p.parse_args()
    for t in o.tolerance:
        print(json.dumps(run(t, rows=o.rows, seed=o.seed, seat_mm=o.seat,
                             park_mm=o.park, drift=o.drift,
                             both_sides=o.from_both_sides)), flush=True)  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
