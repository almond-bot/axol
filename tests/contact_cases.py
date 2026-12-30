"""Things for the arm in ``tests/contact_lab.py`` to work on by feel.

Each case builds a world from a seed (where the thing is, how stiff, how
much it sticks), does one task with :class:`~almond_axol.agent.contact.Feeler`
and returns whether it worked by what the world says, not by what the arm
believes, and how far the place it found is from the true one. The tests run a
few seeds of each, ``tests/tools/contact_bench.py`` as many as asked.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import mujoco
import numpy as np

from almond_axol.agent.comply import Limits, Until
from almond_axol.agent.contact import Feeler
from tests.contact_lab import DOWN, Lab, pointing

BOX = mujoco.mjtGeom.mjGEOM_BOX
CYL = mujoco.mjtGeom.mjGEOM_CYLINDER
SLIDE = mujoco.mjtJoint.mjJNT_SLIDE
HINGE = mujoco.mjtJoint.mjJNT_HINGE
X, Y, Z = np.eye(3)
FORWARD = pointing((1, 0, 0), (0, 1, 0))
DESK = (0.45, 0.10, 0.35)
WALL = (0.50, 0.15, 0.40)

Case = Callable[[int], tuple[bool, dict[str, Any]]]


def feeler(lab: Lab, **kwargs: Any) -> Feeler:
    kwargs.setdefault("most", Limits(force_n=15.0))
    return Feeler(lab.arm(), clock=lab.clock, sleep=lab.sleep, **kwargs)


def _info(lab: Lab, out: Any, **more: Any) -> dict[str, Any]:
    r = out.result
    return {
        "ended": r.ended, "say": r.message or out.say, "moved": r.moved,
        "peak": max(s.peak for s in out.steps), "seconds": lab.time, **more,
    }  # fmt: skip


def button(seed: int, *, click: bool = True) -> tuple[bool, dict[str, Any]]:
    """A push button on a panel in front: 1 mm to the click, 2.5 in all."""
    rng = np.random.default_rng(1000 + seed)
    gap = rng.uniform(0.02, 0.05)
    peak = rng.uniform(2.5, 4.5)

    def world(spec: Any, lab: Lab) -> None:
        cap = spec.worldbody.add_body(name="cap", pos=lab.p0 + X * (gap + 0.006))
        cap.add_joint(
            type=SLIDE, axis=X, name="cap", limited=True, range=(0, 0.0025), damping=3.0,
            solref_limit=(-2e5, -200.0),
        )  # fmt: skip
        cap.add_geom(type=BOX, size=(0.006, 0.01, 0.01), mass=0.02)

    lab = Lab(WALL, FORWARD, world=world, seed=seed)

    def spring(lab: Lab) -> None:
        x = lab.joint("cap")
        f = 0.3 + (peak - 0.3) * x / 0.001
        if click and x > 0.001:
            f = peak * (0.5 + 0.1 * (x - 0.001) / 0.0015)
        elif not click:
            f = 0.3 + 800.0 * x
        lab.data.qfrc_applied[lab.model.joint("cap").dofadr[0]] = -f
        lab.pressed = max(getattr(lab, "pressed", 0.0), x)  # type: ignore[attr-defined]

    lab.forces.append(spring)
    out = feeler(lab).push(X, 0.08, force=6.0, speed=0.01)
    pressed = getattr(lab, "pressed", 0.0)
    error = None
    if out.found is not None:
        error = float((out.found.position - lab.p0) @ X) - gap
    return out.ok and pressed > 0.0012, _info(
        lab, out, pressed=pressed, error=error, peak_true=peak
    )


def press_flat(seed: int) -> tuple[bool, dict[str, Any]]:
    """Touch a desk lightly and say where it is (a soldering point)."""
    rng = np.random.default_rng(2000 + seed)
    gap = rng.uniform(0.02, 0.06)

    def world(spec: Any, lab: Lab) -> None:
        spec.worldbody.add_geom(
            type=BOX, size=(0.2, 0.2, 0.02), pos=lab.p0 - Z * (gap + 0.02)
        )

    lab = Lab(DESK, world=world, seed=seed)
    hardest = [0.0]
    lab.forces.append(
        lambda lab: hardest.append(max(hardest.pop(), lab.touching("tool")))
    )
    out = feeler(lab).push(-Z, 0.1, force=5.0, speed=0.01, until=[Until("contact")])
    error = None
    if out.found is not None:
        error = float((out.found.position - lab.p0) @ -Z) - gap
    ok = out.ok and error is not None and abs(error) < 0.0015
    return ok, _info(lab, out, error=error, hardest=hardest[0])


def _handle(spec: Any, lab: Lab, body: str, kind: Any) -> None:
    """The gripper holds ``body`` where the tip is."""
    eq = spec.add_equality(
        type=kind, name1="tool", name2=body, objtype=mujoco.mjtObj.mjOBJ_BODY
    )
    eq.solref = (0.01, 1.0)
    data = np.zeros(mujoco.mjNEQDATA)
    data[10] = 1.0
    eq.data = data


def drawer(seed: int) -> tuple[bool, dict[str, Any]]:
    """A drawer that sticks a little, its rails up to 10 degrees off."""
    rng = np.random.default_rng(3000 + seed)
    stick = rng.uniform(1.5, 5.0)
    yaw = math.radians(rng.uniform(-10, 10))
    way = np.array([-math.cos(yaw), math.sin(yaw), 0.0])

    def world(spec: Any, lab: Lab) -> None:
        box = spec.worldbody.add_body(name="drawer", pos=lab.p0)
        box.add_joint(
            type=SLIDE, axis=way, name="drawer", limited=True, range=(0, 0.25),
            frictionloss=stick, damping=4.0,
        )  # fmt: skip
        box.add_geom(
            type=BOX, size=(0.005, 0.03, 0.005), mass=1.0, contype=0, conaffinity=0
        )
        _handle(spec, lab, "drawer", mujoco.mjtEq.mjEQ_CONNECT)

    lab = Lab(WALL, FORWARD, world=world, seed=seed)
    out = feeler(lab, holding=True).pull(-X, 0.12, force=10.0)
    opened = lab.joint("drawer")
    return out.ok and opened > 0.10, _info(lab, out, opened=opened, stick=stick)


def door(seed: int) -> tuple[bool, dict[str, Any]]:
    """A door whose hinge nobody told the arm about, on a catch."""
    rng = np.random.default_rng(4000 + seed)
    radius = rng.uniform(0.18, 0.40)
    side = 1.0 if rng.random() < 0.5 else -1.0
    catch = rng.uniform(2.0, 6.0)
    drag = rng.uniform(0.2, 0.8)

    def world(spec: Any, lab: Lab) -> None:
        panel = spec.worldbody.add_body(name="door", pos=lab.p0)
        panel.add_joint(
            type=HINGE, axis=(0, 0, 1), pos=(0.0, side * radius, 0.0), name="door",
            limited=True, range=(-1.6, 1.6), frictionloss=drag, damping=0.5,
        )  # fmt: skip
        panel.add_geom(
            type=BOX, size=(0.005, 0.02, 0.05), mass=1.0, contype=0, conaffinity=0
        )
        _handle(spec, lab, "door", mujoco.mjtEq.mjEQ_WELD)

    lab = Lab(WALL, FORWARD, world=world, seed=seed)

    def hold(lab: Lab) -> None:
        a = lab.joint("door")
        if abs(a) * radius < 0.004:  # the catch
            k = catch * radius / 0.002
            i = lab.model.joint("door").dofadr[0]
            lab.data.qfrc_applied[i] = -float(
                np.clip(k * a * radius, -catch * radius, catch * radius)
            )

    lab.forces.append(hold)
    out = feeler(lab, holding=True).pull(
        -X, 0.40, force=10.0, hinge="find", angle=math.radians(40), speed=0.03
    )
    opened = abs(math.degrees(lab.joint("door")))
    error = None
    if out.result.hinge is not None:
        true = lab.p0 + Y * side * radius
        off = out.result.hinge["centre"] - true
        error = float(np.linalg.norm(off[:2]))
    return out.ok and opened > 34.0, _info(
        lab, out, opened=opened, radius=radius, error=error, catch=catch
    )


def _hole(spec: Any, at: np.ndarray, radius: float, deep: float, tilt: Any) -> None:
    """A plate with a round hole (16 sides) and a floor under it."""
    R = np.zeros(9)
    q = np.zeros(4)
    mujoco.mju_euler2Quat(q, np.array([tilt[0], tilt[1], 0.0]), "xyz")
    plate = spec.worldbody.add_body(name="plate", pos=at, quat=q)
    n, wide = 16, 0.03
    for k in range(n):
        a = 2 * math.pi * k / n
        half = (radius + 2 * wide) * math.tan(math.pi / n)
        turn = np.zeros(4)
        mujoco.mju_axisAngle2Quat(turn, Z, a)
        plate.add_geom(
            type=BOX, size=(wide, half, deep / 2),
            pos=((radius + wide) * math.cos(a), (radius + wide) * math.sin(a), -deep / 2),
            quat=turn,
        )  # fmt: skip
    plate.add_geom(type=BOX, size=(0.05, 0.05, 0.005), pos=(0, 0, -deep - 0.005))
    del R


def peg(clearance_mm: float) -> Case:
    def run(seed: int) -> tuple[bool, dict[str, Any]]:
        """A round peg in a hole the arm is told of up to 4 mm off."""
        rng = np.random.default_rng(5000 + seed)
        r = rng.uniform(0.004, 0.008)
        hole = r + clearance_mm / 2000.0
        deep = 0.015
        a = rng.uniform(0, 2 * math.pi)
        off = rng.uniform(0.001, 0.004) * np.array([math.cos(a), math.sin(a), 0.0])
        gap = rng.uniform(0.008, 0.02)
        tilt = np.radians(rng.uniform(-1.0, 1.0, 2))
        long = 0.03

        def tool(hand: Any) -> None:
            hand.add_geom(
                type=CYL, size=(r, long / 2 + 0.005, 0), pos=(0, 0, -long / 2 + 0.005),
                name="peg",
            )  # fmt: skip

        def world(spec: Any, lab: Lab) -> None:
            _hole(spec, lab.p0 - Z * (long + gap) + off, hole, deep, tilt)

        lab = Lab(DESK, tool=tool, world=world, seed=seed)
        out = feeler(lab, holding=True, offset=np.array([0, 0, -long])).insert(
            -Z, deep, gap=gap + 0.02, clearance=clearance_mm / 1000.0
        )
        tip = lab.data.geom("peg").xpos - lab.data.geom("peg").xmat.reshape(3, 3) @ (
            Z * (long / 2 + 0.005)
        )
        went = float((lab.p0 - Z * (long + gap) - tip) @ Z)
        error = None
        if out.found is not None:
            # Where the fingertips are with the peg's middle on the hole's, at
            # the depth it stands: the hole leans.
            up = out.found.position[2] - lab.p0[2] + gap
            lean = np.array([tilt[1], -tilt[0], 0.0]) * (deep / 2.0)
            want = lab.p0 + off - lean
            error = float(np.linalg.norm((out.found.position - want)[:2]))
            del up
        return out.ok and went > 0.7 * deep, _info(
            lab, out, went=went, off=[round(1000 * v, 2) for v in off[:2]],
            error=error,
            sd=None if out.found is None else out.found.sd_m,
        )  # fmt: skip

    return run


def plate(seed: int) -> tuple[bool, dict[str, Any]]:
    """A plate stuck down that comes off all at once."""
    rng = np.random.default_rng(6000 + seed)
    stuck = rng.uniform(4.0, 10.0)

    def world(spec: Any, lab: Lab) -> None:
        body = spec.worldbody.add_body(name="plate", pos=lab.p0)
        body.add_freejoint()
        body.add_geom(
            type=BOX, size=(0.04, 0.04, 0.002), mass=0.15, contype=0, conaffinity=0
        )
        _handle(spec, lab, "plate", mujoco.mjtEq.mjEQ_WELD)

    lab = Lab(DESK, world=world, seed=seed)
    home = lab.p0.copy()
    state = {"held": True, "jump": 0.0}

    def glue(lab: Lab) -> None:
        if not state["held"]:
            return
        x = lab.body("plate") - home
        f = -8000.0 * x - 20.0 * lab.data.body("plate").cvel[3:]
        if f[2] < -stuck:
            state["held"] = False
            state["at"] = float(lab.tip[2])
            return
        lab.push("plate", f + np.array([0, 0, 0.15 * 9.81]))

    lab.forces.append(glue)
    out = feeler(lab, holding=True, most=Limits(force_n=15.0)).pull(
        Z, 0.10, force=14.0, speed=0.02, until=[Until("gives_way")]
    )
    went = float(lab.tip[2]) - state.get("at", float(lab.tip[2]))
    return out.ok and not state["held"] and went < 0.04, _info(
        lab, out, stuck=stuck, overshoot=went
    )


def wipe(seed: int) -> tuple[bool, dict[str, Any]]:
    """Wipe 15 cm of a desk that is up to 6 degrees off level."""
    rng = np.random.default_rng(7000 + seed)
    gap = rng.uniform(0.005, 0.02)
    tilt = np.radians(rng.uniform(-6, 6, 2))
    q = np.zeros(4)
    mujoco.mju_euler2Quat(q, np.array([*tilt, 0.0]), "xyz")

    def world(spec: Any, lab: Lab) -> None:
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, q)
        up = R.reshape(3, 3) @ Z
        spec.worldbody.add_geom(
            type=BOX, size=(0.3, 0.3, 0.02), pos=lab.p0 - Z * gap - up * 0.02, quat=q,
        )  # fmt: skip

    lab = Lab((0.42, 0.05, 0.35), world=world, seed=seed)
    f: list[float] = []
    lab.forces.append(lambda lab: f.append(lab.touching("tool")))
    start = lab.tip
    out = feeler(lab).slide(Y, 0.15, -Z, press_n=4.0, back_after=False)
    went = float((lab.tip - start) @ Y)
    on = np.asarray(f)
    first = int(np.argmax(on > 1.0))
    on = on[first + 480 :] if len(on) > first + 960 else on
    touched = float((on > 0.3).mean())
    return out.ok and went > 0.14 and touched > 0.95, _info(
        lab, out, went=went, touched=touched, mean=float(on.mean()),
        low=float(np.percentile(on, 5)), high=float(np.percentile(on, 95)),
    )  # fmt: skip


def lid(seed: int) -> tuple[bool, dict[str, Any]]:
    """Screw a cap on until it is tight, taking it again as needed."""
    rng = np.random.default_rng(8000 + seed)
    drag = rng.uniform(0.1, 0.3)
    stop = math.radians(rng.uniform(120, 260))

    def world(spec: Any, lab: Lab) -> None:
        cap = spec.worldbody.add_body(name="cap", pos=lab.p0)
        cap.add_joint(
            type=HINGE, axis=(0, 0, -1), name="cap", limited=True, range=(0, stop),
            frictionloss=drag, damping=0.02, armature=0.005,
            solref_limit=(-300.0, -3.0),
        )  # fmt: skip
        cap.add_geom(
            type=CYL, size=(0.015, 0.008, 0), mass=0.05, contype=0, conaffinity=0
        )
        _handle(spec, lab, "cap", mujoco.mjtEq.mjEQ_WELD)

    lab = Lab(DESK, world=world, seed=seed)
    lab.data.eq_active[0] = 1

    def regrasp(close: bool) -> None:
        if close:
            lab.grasp()
        lab.data.eq_active[0] = int(close)
        lab.run(0.5)

    out = feeler(lab, holding=False).twist(
        -Z, math.radians(400), torque=1.0, until=[Until("force")], regrasp=regrasp,
    )  # fmt: skip
    at = lab.joint("cap")
    return out.ok and at > stop - math.radians(6), _info(
        lab, out, at=math.degrees(at), stop=math.degrees(stop), grips=len(out.steps),
    )  # fmt: skip


def stand(seed: int) -> tuple[bool, dict[str, Any]]:
    """Set down a held block until it stands."""
    rng = np.random.default_rng(9000 + seed)
    kg = rng.uniform(0.1, 1.2)
    gap = rng.uniform(0.02, 0.06)

    def tool(hand: Any) -> None:
        hand.add_geom(type=BOX, size=(0.02, 0.02, 0.03), pos=(0, 0, -0.03))

    def world(spec: Any, lab: Lab) -> None:
        spec.worldbody.add_geom(
            type=BOX, size=(0.2, 0.2, 0.02), pos=lab.p0 - Z * (0.06 + gap + 0.02)
        )

    lab = Lab(
        DESK, tool=tool, world=world, seed=seed, load_kg=kg, load_at=(0, 0, -0.03)
    )
    f = feeler(lab, holding=True, offset=np.array([0, 0, -0.06]))
    weight, _, _ = f.weigh()
    assert weight is not None
    f.load = weight.load
    hardest = [0.0]
    lab.forces.append(
        lambda lab: hardest.append(max(hardest.pop(), lab.touching("tool")))
    )
    out = f.set_down(0.12)
    stands = lab.touching("tool")
    return out.ok and stands > 1.0, _info(
        lab, out, kg=kg, weighed=weight.kg, sd_kg=weight.sd_kg, stands=stands,
        hardest=hardest[0], error=weight.kg - kg,
    )  # fmt: skip


CASES: dict[str, Case] = {
    "button": button,
    "soft button": lambda seed: button(seed, click=False),
    "touch": press_flat,
    "drawer": drawer,
    "door": door,
    "peg 2 mm": peg(2.0),
    "peg 1 mm": peg(1.0),
    "peg 0.5 mm": peg(0.5),
    "stuck plate": plate,
    "wipe": wipe,
    "lid": lid,
    "set down": stand,
}
_ = DOWN
