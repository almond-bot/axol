"""One simulated Axol arm that pushes on things, for tests and
``tests/tools/contact_bench.py``.

:class:`Lab` is a small physics world in MuJoCo: an arm with the robot's
masses, whose joints are driven the way the realtime core drives them (a
spring and a damper to where each is sent, gravity taken out, part of the
friction made up for), with friction, a gravity model that is a little off
and torque readings as noisy as the robot's. The agent's code moves it through
the real :class:`~almond_axol.jog.controller.JogController`. Time is the
world's own: the code under test sleeps, and the world goes on that long.
"""

from __future__ import annotations

import math
import re
import time
from collections.abc import Callable
from functools import lru_cache
from types import SimpleNamespace
from typing import Any

import mujoco
import numpy as np

from almond_axol.agent.comply import JOINT_KP
from almond_axol.agent.force import FRICTION_NM, WHITE_NM

KD = np.array([3.5, 3.5, 5.0, 5.0, 1.7, 2.25, 2.0])
HOST_KD = np.array([28.0, 28.0, 0.0, 0.0, 0.0, 0.0, 0.0])
ARMATURE = np.array([0.6, 0.6, 0.2, 0.3, 0.06, 0.06, 0.05])
STEP = 1.0 / 960.0
CONTROL_STEPS = 4
JOG_STEPS = 8
SIDE = "left"
# Poses the robot's left arm picked from: where the arm solves from.
SEEDS = (
    (0.816, 0.081, -0.903, 0.772, 1.591, 1.399, -0.431),
    (1.248, -0.053, -2.192, 1.062, -2.241, 0.651, 0.628),
    (1.357, -0.506, -2.199, 1.443, -2.224, 0.512, 0.685),
    (0.4, -0.2, -0.2, 1.6, 0.0, 0.3, 0.0),
    (0.4, -0.2, -0.2, 1.6, 0.0, 0.3, 1.5),
    (0.4, -0.2, -0.2, 1.6, 1.5, 0.3, 0.0),
)
DOWN = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
"""A gripper pointing down, its fingers closing along the torso's y."""


def pointing(way: Any, close: Any) -> np.ndarray:
    """The tip's rotation with the fingers pointing ``way`` and closing
    along ``close``."""
    z = -np.asarray(way, float) / np.linalg.norm(way)
    x = np.asarray(close, float)
    x = x - z * float(x @ z)
    x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z])


@lru_cache(maxsize=1)
def planner() -> Any:
    from almond_axol.jog.planner import JogPlanner
    from almond_axol.kinematics.arm_ik import ArmKinematics

    return JogPlanner(
        ArmKinematics(
            "mobile",
            gripper="parallel",
            jelly="v2",
            wrist_camera="zed_x_nano",
            collision=False,
        )
    )


@lru_cache(maxsize=1)
def _urdf() -> str:
    from almond_axol.robot.gravity import _load_urdf_text

    return _load_urdf_text()


def _quat(R: np.ndarray) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).reshape(9))
    return q


@lru_cache(maxsize=64)
def _solve(key: tuple[float, ...]) -> np.ndarray:
    from almond_axol.jog.backends import rest_q

    p, R = np.array(key[:3]), np.array(key[3:12]).reshape(3, 3)
    kin = planner().kinematics
    best = None
    for arm in SEEDS:
        seed = rest_q().astype(float)
        seed[:7] = arm
        out = kin.solve(seed, SIDE, (p, R), max_iterations=300)
        err = out.position_error + out.orientation_error
        if best is None or err < best[0]:
            best = (err, np.asarray(out.q, float))
        if err < 2e-3:
            break
    assert best is not None and best[0] < 5e-3, f"out of reach: {p} ({best[0]:.3f})"
    return best[1]


class Lab:
    """The world.

    Args:
        tip, rotation: Where the gripper's tip starts (torso frame).
        tool:          Adds geoms to the tool's body, in the tip frame.
        world:         Adds what the arm pushes on to the world body.
        seed:          Friction, masses and noise differ by it.
        grip:          The jaws' opening.
    """

    def __init__(
        self,
        tip: Any,
        rotation: np.ndarray = DOWN,
        *,
        tool: Callable[[Any], None] | None = None,
        world: Callable[[Any, Any], None] | None = None,
        seed: int = 0,
        friction: float = 1.0,
        noise: float = 1.0,
        give: tuple[float, float, float] = (6000.0, 8000.0, 20000.0),
        load_kg: float = 0.0,
        load_at: Any = (0.0, 0.0, 0.0),
        grip: float = 0.3,
    ) -> None:
        from almond_axol.jog.controller import JogController
        from almond_axol.robot.config import AxolConfig
        from almond_axol.robot.gravity import (
            GravityCompensator,
            _body_inertials_from_config,
            _gripper_mount_offsets,
        )

        self.rng = rng = np.random.default_rng(seed)
        self.kin = planner().kinematics
        self.q0 = _solve(
            tuple(np.round(np.asarray(tip, float), 6))
            + tuple(np.round(np.asarray(rotation, float).reshape(9), 9))
        )
        p0, R0 = self.kin.tip(self.q0, SIDE)
        self.p0, self.R0 = np.asarray(p0, float), np.asarray(R0, float)
        spec = mujoco.MjSpec.from_string(re.sub(r"<mimic[^>]*/>", "", _urdf()))
        spec.option.timestep = STEP
        spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        spec.option.impratio = 5.0
        # Hard contacts, whatever the parts weigh.
        spec.option.enableflags |= mujoco.mjtEnableBit.mjENBL_OVERRIDE
        spec.option.o_solref = (0.004, 1.0)
        spec.option.o_friction = (0.35, 0.35, 0.003, 0.0001, 0.0001)
        config = AxolConfig()
        self._gravity = GravityCompensator(config)
        for name, (mass, com) in _body_inertials_from_config(config).items():
            body = spec.body(name)
            # The gravity model is a little off.
            body.mass = mass * (1.0 + 0.03 * rng.normal())
            body.ipos = np.asarray(com) + 0.003 * rng.normal(size=3)
            body.iquat = (1.0, 0.0, 0.0, 0.0)
            body.fullinertia = [np.nan] * 6
            body.inertia = (2e-3, 2e-3, 2e-3)
            body.explicitinertial = True
        names = [j.name for j in spec.joints]
        self._joints = names[:7]
        loss = FRICTION_NM * rng.uniform(0.7, 1.3, 7) * friction
        for i, name in enumerate(names):
            joint = spec.joint(name)
            joint.armature = float(ARMATURE[i % 7])
            joint.frictionloss = float(loss[i % 7])
            joint.limited = False
        self._made_up = loss * rng.uniform(0.5, 0.9, 7)
        self._noise = noise
        xyz, rot = _gripper_mount_offsets(_urdf())[True]
        wrist = spec.body("left_w2")
        at = xyz + rot @ np.array([0.0, 0.0, -0.145])
        hand = wrist.add_body(name="tool", pos=at, quat=_quat(rot))
        # The flexible fingers: they give a little.
        for axis, k in zip(np.eye(3), give):
            hand.add_joint(
                type=mujoco.mjtJoint.mjJNT_SLIDE, axis=axis, stiffness=k, damping=60.0
            )
        for axis, k in zip(np.eye(3), (25.0, 25.0, 40.0)):
            hand.add_joint(
                type=mujoco.mjtJoint.mjJNT_HINGE, axis=axis, stiffness=k, damping=0.3,
                armature=0.001,
                pos=(0.0, 0.0, 0.03),
            )  # fmt: skip
        hand.mass = 0.03 + load_kg
        hand.ipos = np.asarray(load_at, float) * load_kg / (0.03 + load_kg)
        hand.inertia = (5e-5, 5e-5, 5e-5)
        hand.explicitinertial = True
        if tool is None:
            hand.add_geom(
                type=mujoco.mjtGeom.mjGEOM_SPHERE, size=(0.006, 0, 0),
                pos=(0.0, 0.0, 0.006), name="finger", friction=(0.6, 0.005, 0.0001),
            )  # fmt: skip
        else:
            tool(hand)
        if world is not None:
            world(spec, self)
        self.spec = spec
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self._qi = np.array([self.model.joint(n).qposadr[0] for n in self._joints])
        self._vi = np.array([self.model.joint(n).dofadr[0] for n in self._joints])
        others = names[7:]
        self._qo = np.array([self.model.joint(n).qposadr[0] for n in others])
        self._vo = np.array([self.model.joint(n).dofadr[0] for n in others])
        self.data.qpos[self._qi] = self.q0[:7]
        self.data.qpos[self._qo] = self.q0[7:]
        mujoco.mj_forward(self.model, self.data)
        for k in range(self.model.neq):
            self.grasp(k)
        self.time = 0.0
        self.forces: list[Callable[[Lab], None]] = []
        """Called before every step, for springs and pushes of their own."""
        self.at: list[tuple[float, Callable[[], None]]] = []
        """Things that happen at a time."""
        self.readings = True
        self.limp_reason: str | None = None
        self.allowed: list[float | None] = []
        self._held = (0.0, time.monotonic())
        self._n = 0
        self._q_des = self.q0[:7].copy()
        self._v_des = np.zeros(7)
        self._tau = np.zeros(7)
        self._grip = [grip, grip]
        self.jaws: Callable[[float], float] = lambda sent: sent
        """What the jaws measure when sent to an opening."""
        self.controller = JogController(
            SimpleNamespace(
                mode="sim", has_arms=True, has_lift=False, has_base=False,
                lift_state=lambda: None, base_state=lambda: None,
                base_speed=lambda: None, lift_raised=lambda: None,
            ),
            planner,
            rate=120.0,
        )  # fmt: skip
        self.controller._build_planner()  # noqa: SLF001
        arms = np.append(self.q0[:7], grip), np.append(self.q0[7:], grip)
        self.controller.seed_arms(*arms)
        self.run(0.6)
        # Where it came to rest, hanging a little under its command.

    # -- the session the agent's code talks to -------------------------------------

    def current_q(self) -> np.ndarray:
        return self.controller.current_q()

    def hold(self, *args: Any, **kwargs: Any) -> None:
        if self.limp_reason is not None:
            from almond_axol.jog.controller import JogError

            raise JogError("The arms are limp.")
        self.controller.hold(*args, **kwargs)
        self._held = (self.time, time.monotonic())

    def release(self, source: str = "page") -> None:
        self.controller.release(source)

    def disconnect(self, source: str = "page") -> None:
        self.controller.disconnect(source)

    def cancel(self) -> bool:
        return self.controller.cancel()

    def measured_arms(self) -> np.ndarray | None:
        if not self.readings:
            return None
        return np.concatenate([self.data.qpos[self._qi], self.q0[7:]])

    def contact_torques(self) -> tuple[np.ndarray, np.ndarray] | None:
        if not self.readings:
            return None
        q = self.data.qpos[self._qi]
        r = self._tau - self._gravity.gravity_arm(q.astype(np.float32), is_left=True)
        r = r + WHITE_NM * self._noise * self.rng.normal(size=7)
        return r, np.zeros(7)

    def measured_grip(self) -> tuple[float, float]:
        return self.jaws(self._grip[0]), self._grip[1]

    def set_grip(self, arm: str, opening: float) -> None:
        self._grip[0 if arm == "left" else 1] = float(opening)

    def state(self) -> dict[str, Any]:
        tips = self.controller._tips  # noqa: SLF001
        return {"grip": list(self._grip), "ready": True, "tips": tips}

    # -- time ------------------------------------------------------------------------

    def clock(self) -> float:
        return self.time

    def sleep(self, seconds: float) -> None:
        self.run(max(float(seconds), STEP))

    def run(self, seconds: float) -> None:
        end = self.time + seconds - STEP / 2.0
        while self.time < end:
            self._step()

    def _step(self) -> None:
        for item in [a for a in self.at if a[0] <= self.time]:
            self.at.remove(item)
            item[1]()
        if self._n % JOG_STEPS == 0:
            # A hold lapses by the world's clock, however slow the computer.
            at, wall = self._held
            hold = self.controller.effective_hold(wall + self.time - at)
            out = self.controller.step_arms(hold, JOG_STEPS * STEP)
            assert out is not None
            new = np.asarray(out[0][:7], float)
            self._v_des = (new - self._q_des) / (JOG_STEPS * STEP)
            self._q_des = new
            self.allowed.append(self.controller.contact_allowed("left"))
        q, v = self.data.qpos[self._qi], self.data.qvel[self._vi]
        if self._n % CONTROL_STEPS == 0:
            gravity = self._gravity.gravity_arm(q.astype(np.float32), is_left=True)
            made_up = self._made_up * np.tanh(self._v_des / 0.02)
            self._tau = gravity + made_up + (KD + HOST_KD) * (self._v_des - v)
            if self.limp_reason is None:
                self._tau = self._tau + JOINT_KP * (self._q_des - q)
        self.data.qfrc_applied[:] = 0.0
        self.data.xfrc_applied[:] = 0.0
        self.data.qfrc_applied[self._vi] = self._tau
        for force in self.forces:
            force(self)
        self.data.qpos[self._qo] = self.q0[7:]
        self.data.qvel[self._vo] = 0.0
        mujoco.mj_step(self.model, self.data)
        self._n += 1
        self.time += STEP

    def grasp(self, k: int = 0) -> None:
        """What equality ``k`` joins holds together as it is now."""
        m, d = self.model, self.data
        b1, b2 = m.eq_obj1id[k], m.eq_obj2id[k]
        R1, R2 = d.xmat[b1].reshape(3, 3), d.xmat[b2].reshape(3, 3)
        m.eq_data[k][:3] = 0.0
        if m.eq_type[k] == mujoco.mjtEq.mjEQ_CONNECT:
            m.eq_data[k][3:6] = R2.T @ (d.xpos[b1] - d.xpos[b2])
            return
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, (R1.T @ R2).reshape(9))
        m.eq_data[k][3:6] = R1.T @ (d.xpos[b2] - d.xpos[b1])
        m.eq_data[k][6:10] = q

    # -- looking at it ----------------------------------------------------------------

    @property
    def tip(self) -> np.ndarray:
        """Where the gripper's tip is, by its joints."""
        return np.asarray(self.kin.frames(self.data.qpos[self._qi], SIDE).tip[0])

    def body(self, name: str) -> np.ndarray:
        return self.data.body(name).xpos.copy()

    def joint(self, name: str) -> float:
        return float(self.data.joint(name).qpos[0])

    def push(self, body: str, force: Any, at: Any = None) -> None:
        """Push on a body this step (N, torso frame), at its middle."""
        i = self.model.body(body).id
        self.data.xfrc_applied[i, :3] += np.asarray(force, float)

    def touching(self, a: str) -> float:
        """The force (N) all contacts put on body ``a``."""
        i = self.model.body(a).id
        total = np.zeros(3)
        wrench = np.zeros(6)
        for k in range(self.data.ncon):
            c = self.data.contact[k]
            b1, b2 = self.model.geom_bodyid[c.geom1], self.model.geom_bodyid[c.geom2]
            if i not in (b1, b2):
                continue
            mujoco.mj_contactForce(self.model, self.data, k, wrench)
            f = c.frame.reshape(3, 3).T @ wrench[:3]
            total += f if b2 == i else -f
        return float(np.linalg.norm(total))

    def arm(self) -> Any:
        from almond_axol.agent.comply import JogArm

        arm = JogArm(self, SIDE)
        arm.kp = JOINT_KP.copy()
        return arm

    def comply(self, motion: Any, **kwargs: Any) -> Any:
        from almond_axol.agent.comply import Comply, Limits

        kwargs.setdefault("most", Limits())
        return Comply(
            self.arm(), motion, clock=self.clock, sleep=self.sleep, **kwargs
        ).run()


def radians(d: float) -> float:
    return math.radians(d)
