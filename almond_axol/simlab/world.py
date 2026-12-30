"""The physics: one robot and one scene in MuJoCo, stepped by the session.

**The arms** are driven as the realtime core drives the motors: each joint is a
spring and damper toward the command (``JointConfig.kp`` and ``kd``, with the
host damper ``kd_host`` as plain damping) plus the gravity and friction
feedforward of the robot's own model. The links weigh a little more or less
than that model says, every joint has the friction the robots were calibrated
with, and its zero is off by a fraction of a degree, so an arm sags, lags and
ends a few millimetres off as on the robot.

**What the joints feel.** The measured torque is what the motors really put
out here, with the sensors' noise. Less the gravity model it is the robot's
torque residual (:meth:`World.residuals`): friction, model error and every
contact on the arm, none of it made up.

**The grippers** close at their rated speed until their force reaches the
motor's limit and hold with it. Things stay in the jaws by friction alone.

**The base and the lift** go where Jelly's own simulator
(:mod:`almond_axol.jog.sim`) says, with their real speed, so what the robot
carries comes along. The base stops when its body meets something fixed.
"""

from __future__ import annotations

import math
import threading
import xml.etree.ElementTree as ET
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from .builder import Builder
from .robot_model import BASE_JOINTS, LIFT_JOINTS, add_robot, fmt
from .stiction import Holds, add_holds

if TYPE_CHECKING:
    from .scenes.base import Scene

TIMESTEP = 0.002
# Sensor noise on each arm joint's torque (Nm), from descents recorded on a
# robot (the change from one reading to the next in free air).
TORQUE_NOISE = np.array([0.25, 0.25, 0.08, 0.08, 0.055, 0.035, 0.045])
# The motors' most torque (Nm), the shoulder first.
TORQUE_MAX = np.array([87.0, 87.0, 50.0, 50.0, 36.0, 27.0, 27.0])
# The gripper: its drum's radius turns 290 degrees into each finger's stroke.
STROKE_M = 0.0475
DRUM_M = STROKE_M / math.radians(290.0)
GRIP_KP = 6000.0
GRIP_KD = 90.0
# The share of the friction the robot's feedforward gets right.
FRICTION_KNOWN = 0.75


@dataclass
class WorldConfig:
    """How far this robot is from its own model. Standard deviations."""

    seed: int = 0
    mass_error: float = 0.03
    """Each link's mass (share)."""
    joint_zero_deg: float = 0.12
    """Each joint's zero."""
    play_deg: float = 0.04
    """The play in each joint's gears, end to end: the encoder is on the
    motor's side, so the arm itself is up to half of it either way. At the
    fingertips all joints together come to about half a millimetre."""
    repeat_deg: float = 0.006
    """How differently each joint ends up each time it has moved and stopped."""
    drift_deg_per_min: float = 0.0
    """How fast each joint's zero wanders, as gears and links warm up."""
    camera_turn_deg: float = 0.15
    """How each camera is turned from its calibration."""
    camera_shift_m: float = 0.0015
    torque_noise: float = 1.0
    """A factor on :data:`TORQUE_NOISE`."""
    grip_torque_nm: float = 0.5
    """The grippers' torque limit (the robot's setting)."""
    grip_zero_m: float = 0.002
    """What a gripper reads (m) when the fingers meet."""
    grip_noise_m: float = 0.0001


@dataclass
class Bump:
    """Something of the robot but its fingertips met a thing."""

    link: str
    other: str
    force: float
    """The most it pushed (N)."""
    first: float
    last: float


@dataclass
class _Arm:
    qpos: np.ndarray
    dof: np.ndarray
    act: np.ndarray
    grip_act: int
    grip_qpos: int
    grip_dof: int
    kp: np.ndarray
    kd: np.ndarray
    friction: np.ndarray
    slope: np.ndarray
    offset: np.ndarray
    zero: np.ndarray
    command: np.ndarray | None = None
    grip_target: float = 0.0
    tau: np.ndarray = field(default_factory=lambda: np.zeros(7))
    held: np.ndarray = field(default_factory=lambda: np.zeros(7))
    """What the robot's own model says gravity asks of each joint here."""
    limp: bool = False
    play: np.ndarray = field(default_factory=lambda: np.zeros(7))
    """Where in its play each joint is (rad)."""
    repeat: np.ndarray = field(default_factory=lambda: np.zeros(7))
    seen: np.ndarray = field(default_factory=lambda: np.zeros(7))
    """The command up to which the play was worked out."""
    moved: np.ndarray = field(default_factory=lambda: np.zeros(7))

    @property
    def off(self) -> np.ndarray:
        """The true joint angle less the one the encoder gives."""
        return self.zero + self.play + self.repeat


class World:
    """One robot in one scene (see the module docs). Not thread-safe but for
    :meth:`snapshot`: the session's loop steps it and everything else asks the
    session to run on that loop, or takes :attr:`lock`."""

    def __init__(self, scene: Scene, config: WorldConfig | None = None) -> None:
        import mujoco  # noqa: PLC0415

        from ..constants import urdf_path  # noqa: PLC0415
        from ..robot.config import AxolConfig  # noqa: PLC0415
        from ..robot.gravity import GravityCompensator  # noqa: PLC0415
        from .runtime import check  # noqa: PLC0415

        check()
        self.mj = mujoco
        self.config = config or WorldConfig()
        self.scene = scene
        self.lock = threading.RLock()
        rng = self.rng = np.random.default_rng([self.config.seed, 7])
        self.urdf = urdf_path(
            "mobile",
            gripper="parallel",
            jelly="v2",
            wrist_camera="zed_x_nano",
            head=False,
        )
        robot = AxolConfig()
        arms = {"left": robot.left, "right": robot.right}
        from ..constants import ARM_JOINTS, urdf_arm_joint_names  # noqa: PLC0415

        friction: dict[str, float] = {}
        for side, arm in arms.items():
            for name, joint in zip(
                urdf_arm_joint_names(is_left=side == "left"), ARM_JOINTS, strict=True
            ):
                friction[name] = float(getattr(arm, joint.value).friction.fc)

        from .cameras import CAMERAS  # noqa: PLC0415

        sizes = (
            max(c.width for c in CAMERAS.values()),
            max(c.height for c in CAMERAS.values()),
        )
        self.builder = Builder.new(scene.rng, timestep=TIMESTEP, sizes=sizes)
        add_robot(self.builder.root, self.urdf, friction=friction)
        self._add_actuators(arms)
        self._add_cameras(rng)
        scene.build(self.builder)
        free = [
            str(b.get("name"))
            for b in self.builder.world.findall("body")
            if b.find("freejoint") is not None
        ]
        add_holds(self.builder.equality, free)
        self.things = self.builder.things
        self.xml = ET.tostring(self.builder.root, encoding="unicode")
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(self.model)
        self.gravity = GravityCompensator(robot)
        self._robot_bodies()
        self._perturb(rng)
        self.arms: dict[str, _Arm] = {}
        for side, arm in arms.items():
            self.arms[side] = self._arm(side, arm, rng)
        self._base_q = np.array([self._qadr(j) for j in BASE_JOINTS])
        self._base_v = np.array([self._vadr(j) for j in BASE_JOINTS])
        self._lift_q = np.array([self._qadr(j) for j in LIFT_JOINTS])
        self._lift_v = np.array([self._vadr(j) for j in LIFT_JOINTS])
        self._lift_travel = (
            float(self.model.jnt_range[self.joint(LIFT_JOINTS[0])][1] or 0.0)
            or self._urdf_travel()
        )
        self.base = np.zeros(3)
        self.raised = 1.0
        self.time = 0.0
        self.base_blocked: str | None = None
        self.bumps: dict[tuple[str, str], Bump] = {}
        self.grip_torque = float(self.config.grip_torque_nm)
        self._thing_of_geom()
        self.holds = Holds(self, free)
        scene.attach(self)

    # -- building ----------------------------------------------------------------------

    def _add_actuators(self, arms: dict[str, Any]) -> None:
        from ..constants import ARM_JOINTS, urdf_arm_joint_names  # noqa: PLC0415

        for side, arm in arms.items():
            names = urdf_arm_joint_names(is_left=side == "left")
            for name, joint, most in zip(names, ARM_JOINTS, TORQUE_MAX, strict=True):
                jc = getattr(arm, joint.value)
                kd = jc.kd + 0.5 * jc.kd_host
                ET.SubElement(
                    self.builder.actuator, "general", name=f"{name}/motor", joint=name,
                    gaintype="fixed", biastype="affine", gainprm=fmt([jc.kp]),
                    biasprm=fmt([0.0, -jc.kp, -kd]), forcelimited="true",
                    forcerange=fmt([-most, most]),
                )  # fmt: skip
            force = self.config.grip_torque_nm / DRUM_M
            ET.SubElement(
                self.builder.actuator, "general", name=f"{side}_gripper/motor",
                joint=f"{side}_finger_1_joint", gaintype="fixed", biastype="affine",
                gainprm=fmt([GRIP_KP]), biasprm=fmt([0.0, -GRIP_KP, -GRIP_KD]),
                forcelimited="true", forcerange=fmt([-force, force]),
            )  # fmt: skip

    def _add_cameras(self, rng: np.random.Generator) -> None:
        from .cameras import CAMERAS  # noqa: PLC0415

        bodies = {b.get("name"): b for b in self.builder.world.iter("body")}
        self.camera_error: dict[str, np.ndarray] = {}
        for slot, cam in CAMERAS.items():
            turn = np.radians(rng.normal(0, self.config.camera_turn_deg, 3))
            shift = rng.normal(0, self.config.camera_shift_m, 3)
            angle = float(np.linalg.norm(turn))
            q = np.array([1.0, 0, 0, 0])
            if angle > 1e-9:
                q = np.r_[math.cos(angle / 2), turn / angle * math.sin(angle / 2)]
            # An optical frame looks along +z with +y down, MuJoCo's along -z.
            out = np.empty(4)
            self.mj.mju_mulQuat(out, q, np.array([0.0, 1.0, 0.0, 0.0]))
            ET.SubElement(
                bodies[f"robot/{cam.link}"], "camera", name=f"cam/{slot}",
                pos=fmt(shift), quat=fmt(out),
                fovy=fmt([math.degrees(2.0 * math.atan(0.5 * cam.height / cam.focal))]),
            )  # fmt: skip
            self.camera_error[slot] = np.r_[shift, turn]

    def _urdf_travel(self) -> float:
        from ..scene.urdf_chain import lift_travel  # noqa: PLC0415

        return float(lift_travel(self.urdf))

    def _robot_bodies(self) -> None:
        mj, m = self.mj, self.model
        names = [
            mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, i) or "" for i in range(m.nbody)
        ]
        self.body_names = names
        self._is_robot = np.array([n.startswith("robot/") for n in names])
        geom_names = [
            mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, i) or "" for i in range(m.ngeom)
        ]
        self.geom_names = geom_names
        self._geom_robot = self._is_robot[m.geom_bodyid]
        self._geom_pad = np.array(["/pad" in n for n in geom_names])
        arm = ("robot/left_", "robot/right_")
        self._geom_trunk = self._geom_robot & ~np.array(
            [n.startswith(arm) for n in geom_names]
        )
        self._geom_static = m.body_weldid[m.geom_bodyid] == 0

    def _perturb(self, rng: np.random.Generator) -> None:
        """Make the links weigh a little other than the robot's model says."""
        m = self.model
        for i, name in enumerate(self.body_names):
            if name.startswith(("robot/left_", "robot/right_")):
                share = 1.0 + rng.normal(0.0, self.config.mass_error)
                m.body_mass[i] *= share
                m.body_inertia[i] *= share
        self.mj.mj_setConst(m, self.data)

    def _arm(self, side: str, arm: Any, rng: np.random.Generator) -> _Arm:
        from ..constants import ARM_JOINTS, urdf_arm_joint_names  # noqa: PLC0415

        names = urdf_arm_joint_names(is_left=side == "left")
        configs = [getattr(arm, j.value) for j in ARM_JOINTS]
        finger = f"{side}_finger_1_joint"
        return _Arm(
            qpos=np.array([self._qadr(n) for n in names]),
            dof=np.array([self._vadr(n) for n in names]),
            act=np.array([self._id("ACTUATOR", f"{n}/motor") for n in names]),
            grip_act=self._id("ACTUATOR", f"{side}_gripper/motor"),
            grip_qpos=self._qadr(finger),
            grip_dof=self._vadr(finger),
            kp=np.array([c.kp for c in configs]),
            kd=np.array([c.kd + 0.5 * c.kd_host for c in configs]),
            friction=np.array([c.friction.fc for c in configs]),
            slope=np.array([c.friction.k for c in configs]),
            offset=np.array([c.friction.fo for c in configs]),
            zero=np.radians(rng.normal(0, self.config.joint_zero_deg, 7)),
        )

    def _thing_of_geom(self) -> None:
        """Which thing each geom belongs to, the innermost one."""
        m = self.model
        roots = {t.body: t.name for t in self.things.values()}
        self.thing_names = list(self.things)
        number = {n: i for i, n in enumerate(self.thing_names)}
        body_thing = np.full(m.nbody, -1, np.int32)
        for i in range(1, m.nbody):
            name = roots.get(self.body_names[i])
            body_thing[i] = (
                number[name] if name is not None else body_thing[m.body_parentid[i]]
            )
        self.geom_thing = body_thing[m.geom_bodyid].copy()
        # Which thing each flex is.
        self.flex_thing = np.array(
            [
                number.get(
                    roots.get(
                        f"flex:{self.mj.mj_id2name(m, self.mj.mjtObj.mjOBJ_FLEX, i)}"
                    ),
                    -1,
                )
                for i in range(m.nflex)
            ],
            np.int32,
        )
        for i, n in enumerate(self.geom_names):
            # A part that is a geom, not a body: its thing names the geom.
            if n in roots:
                self.geom_thing[i] = number[roots[n]]

    # -- looking things up ---------------------------------------------------------------

    def _id(self, kind: str, name: str) -> int:
        i = self.mj.mj_name2id(
            self.model, getattr(self.mj.mjtObj, f"mjOBJ_{kind}"), name
        )
        if i < 0:
            raise KeyError(f"no {kind.lower()} called {name!r} in the scene")
        return int(i)

    def joint(self, name: str) -> int:
        return self._id("JOINT", name)

    def geom(self, name: str) -> int:
        return self._id("GEOM", name)

    def body(self, name: str) -> int:
        return self._id("BODY", name)

    def _qadr(self, joint: str) -> int:
        return int(self.model.jnt_qposadr[self.joint(joint)])

    def _vadr(self, joint: str) -> int:
        return int(self.model.jnt_dofadr[self.joint(joint)])

    def pose(self, body: str) -> np.ndarray:
        """A body's 4x4 pose in the world."""
        i = self.body(body)
        T = np.eye(4)
        T[:3, :3] = self.data.xmat[i].reshape(3, 3)
        T[:3, 3] = self.data.xpos[i]
        return T

    def at(self, body: str) -> np.ndarray:
        return self.data.xpos[self.body(body)].copy()

    def joint_value(self, name: str) -> float:
        return float(self.data.qpos[self._qadr(name)])

    def set_joint(self, name: str, value: float) -> None:
        self.data.qpos[self._qadr(name)] = value
        self.data.qvel[self._vadr(name)] = 0.0

    def set_free(
        self, body: str, pos: Iterable[float], quat: Iterable[float] = (1, 0, 0, 0)
    ) -> None:
        """Put a free body somewhere, at rest."""
        j = self.joint(f"{body}/free")
        a, v = int(self.model.jnt_qposadr[j]), int(self.model.jnt_dofadr[j])
        self.data.qpos[a : a + 7] = [*pos, *quat]
        self.data.qvel[v : v + 6] = 0.0

    def set_weld(self, name: str, on: bool) -> None:
        self.data.eq_active[self._id("EQUALITY", name)] = 1 if on else 0

    def place_of(self, body: str) -> np.ndarray:
        """Where a thing is: a body, a shape, or the middle of a wire."""
        if body.startswith("flex:"):
            i = self._id("FLEX", body[5:])
            a, n = int(self.model.flex_vertadr[i]), int(self.model.flex_vertnum[i])
            return self.data.flexvert_xpos[a : a + n].mean(axis=0)
        try:
            return self.at(body)
        except KeyError:
            return self.data.geom_xpos[self.geom(body)].copy()

    def geoms_under(self, body: str) -> np.ndarray:
        """Every geom of ``body`` and what hangs below it, as a mask."""
        m, top = self.model, self.body(body)
        inside = np.zeros(m.nbody, bool)
        inside[top] = True
        for i in range(top + 1, m.nbody):
            inside[i] |= inside[m.body_parentid[i]]
        return inside[m.geom_bodyid]

    def push(self, on: np.ndarray, by: np.ndarray | None = None) -> np.ndarray:
        """The contact force (N, world frame) on the geoms ``on`` from the
        geoms ``by`` (masks; None: from everything else)."""
        d = self.data
        total = np.zeros(3)
        if not d.ncon:
            return total
        # A wire isn't a geom: its contacts have -1 there, the extra last entry.
        pairs = d.contact.geom[: d.ncon]
        on = np.append(on, False)
        by = None if by is None else np.append(by, False)
        a, b = on[pairs[:, 0]], on[pairs[:, 1]]
        hit = a != b
        if by is not None:
            hit &= np.where(a, by[pairs[:, 1]], by[pairs[:, 0]])
        f = np.zeros(6)
        for i in np.flatnonzero(hit):
            self.mj.mj_contactForce(self.model, d, int(i), f)
            # The contact frame's x points from the first geom to the second.
            world = d.contact.frame[i].reshape(3, 3).T @ f[:3]
            total += world if b[i] else -world
        return total

    def touching(self, a: np.ndarray, b: np.ndarray) -> bool:
        d = self.data
        if not d.ncon:
            return False
        a, b = np.append(a, False), np.append(b, False)
        p = d.contact.geom[: d.ncon]
        near = d.contact.dist[: d.ncon] < 0.0005
        return bool(
            (near & ((a[p[:, 0]] & b[p[:, 1]]) | (a[p[:, 1]] & b[p[:, 0]]))).any()
        )

    @property
    def pads(self) -> np.ndarray:
        """The fingers' geoms, as a mask."""
        return self._geom_pad

    @property
    def robot_geoms(self) -> np.ndarray:
        return self._geom_robot

    def tip(self, side: str) -> np.ndarray:
        """Between the fingertips (world frame)."""
        T = self.pose(f"robot/{side}_gripper")
        return T[:3, 3] - T[:3, 2] * 0.1500

    # -- running -------------------------------------------------------------------------

    def place_robot(
        self, left: np.ndarray, right: np.ndarray, base: np.ndarray, raised: float
    ) -> None:
        """Put the robot in a pose (commands: 7 joints and the gripper)."""
        with self.lock:
            for side, q in (("left", left), ("right", right)):
                arm = self.arms[side]
                q = np.asarray(q, np.float64)
                self.data.qpos[arm.qpos] = q[:7] + arm.off
                arm.seen = q[:7].copy()
                arm.command = q[:7].copy()
                arm.grip_target = float(np.clip(q[7], 0, 1)) * STROKE_M
                for k in (1, 2):
                    self.set_joint(f"{side}_finger_{k}_joint", arm.grip_target)
            self.base = np.asarray(base, np.float64).copy()
            self.raised = float(raised)
            self._set_base(self.base, self.raised, np.zeros(5))
            self.mj.mj_forward(self.model, self.data)
            self._weigh()

    def _slack(self, dt: float) -> None:
        """Move each joint through its play, and its zero as it warms up."""
        c = self.config
        half = math.radians(c.play_deg) / 2.0
        least = math.radians(0.3)
        for arm in self.arms.values():
            if arm.command is None or arm.limp:
                continue
            turned, arm.seen = arm.command - arm.seen, arm.command.copy()
            # The motor turns first; the arm follows once the play is taken up.
            play = np.clip(arm.play - turned, -half, half)
            # A joint that has gone a way settles a little differently.
            arm.moved += np.abs(turned)
            fresh = (arm.moved > least) & (np.abs(turned) < 2e-5 * dt / 0.008)
            repeat = arm.repeat
            if fresh.any():
                new = self.rng.normal(0.0, math.radians(c.repeat_deg), 7)
                repeat = np.where(fresh, new, repeat)
                arm.moved[fresh] = 0.0
            if c.drift_deg_per_min:
                step = math.radians(c.drift_deg_per_min) * math.sqrt(dt / 60.0)
                arm.zero = arm.zero + self.rng.normal(0.0, step, 7)
            arm.play, arm.repeat = play, repeat

    def move_base(self, base: np.ndarray) -> None:
        """Put the base somewhere at once (the operator parked it)."""
        with self.lock:
            self.base = np.asarray(base, np.float64).copy()
            self._set_base(self.base, self.raised, np.zeros(5))
            self.mj.mj_forward(self.model, self.data)

    def _weigh(self) -> None:
        left, right = self.arms["left"], self.arms["right"]
        a, b = self.gravity.gravity(
            self.data.qpos[left.qpos] - left.off,
            self.data.qpos[right.qpos] - right.off,
        )
        left.held = np.asarray(a, np.float64)
        right.held = np.asarray(b, np.float64)

    def _set_base(self, base: np.ndarray, raised: float, speed: np.ndarray) -> None:
        self.data.qpos[self._base_q] = base
        self.data.qpos[self._lift_q] = (1.0 - raised) * self._lift_travel
        self.data.qvel[self._base_v] = speed[:3]
        self.data.qvel[self._lift_v] = speed[3]

    def step(
        self,
        left: np.ndarray | None,
        right: np.ndarray | None,
        base: np.ndarray,
        raised: float,
        dt: float,
    ) -> None:
        """Advance ``dt`` seconds with the arms sent to ``left`` and ``right``
        ((8,) commands; None: as before) while the base goes to ``base`` and
        the lift to ``raised``."""
        mj, m, d = self.mj, self.model, self.data
        n = max(1, round(dt / TIMESTEP))
        chunks = max(1, n // 2)
        per = max(1, n // chunks)
        span = chunks * per * TIMESTEP
        with self.lock:
            start_base, start_lift = self.base.copy(), self.raised
            turn = math.remainder(float(base[2] - start_base[2]), 2.0 * math.pi)
            goal = np.r_[np.asarray(base[:2], np.float64), start_base[2] + turn]
            speed = np.r_[
                (goal - start_base) / span,
                -(raised - start_lift) * self._lift_travel / span,
                0.0,
            ]
            plans = []
            for side, command in (("left", left), ("right", right)):
                arm = self.arms[side]
                before = arm.command
                now = before if command is None else np.asarray(command[:7], np.float64)
                if before is None:
                    before = now
                assert now is not None and before is not None
                if command is not None:
                    want = float(np.clip(command[7], 0.0, 1.0)) * STROKE_M
                    arm.grip_target = want
                rate = (now - before) / span
                ahead = (
                    arm.held
                    + arm.kd * rate
                    + FRICTION_KNOWN * arm.friction * np.tanh(arm.slope * rate)
                )
                plans.append((arm, before, now, ahead))
                arm.command = now.copy()
            taus = [np.zeros(7), np.zeros(7)]
            for k in range(chunks):
                f = (k + 1) / chunks
                for arm, before, now, ahead in plans:
                    if arm.limp:
                        d.ctrl[arm.act] = d.qpos[arm.qpos]
                        # Only its weight is held: what follows the command
                        # would push along with whatever moves the arm.
                        d.qfrc_applied[arm.dof] = arm.held
                    else:
                        d.ctrl[arm.act] = before + (now - before) * f + arm.off
                        d.qfrc_applied[arm.dof] = ahead
                    # The jaws go at most at the motor's rated speed.
                    at = d.qpos[arm.grip_qpos]
                    most = 10.0 * DRUM_M * per * TIMESTEP + 0.009
                    d.ctrl[arm.grip_act] = (
                        at
                        + np.clip(arm.grip_target - at, -most, most)
                        - (0.0015 if arm.grip_target <= 1e-4 else 0.0)
                    )
                g = k / chunks
                self._set_base(
                    start_base + (goal - start_base) * g,
                    start_lift + (raised - start_lift) * g,
                    speed,
                )
                mj.mj_step(m, d, per)
                for i, (arm, *_rest) in enumerate(plans):
                    taus[i] += d.actuator_force[arm.act] + d.qfrc_applied[arm.dof]
            for i, (arm, *_rest) in enumerate(plans):
                arm.tau = taus[i] / chunks
            self._set_base(goal, raised, speed)
            self.base = goal
            self.raised = float(raised)
            self.time += span
            self._slack(span)
            self._weigh()
            self.holds.tick(span)
            self._watch(start_base, start_lift)
            self.scene.tick(self, span)

    def _watch(self, before: np.ndarray, lift: float) -> None:
        """Note what the robot bumps into, and stop the base (or the lift) at
        something fixed."""
        d = self.data
        self.base_blocked = None
        if not d.ncon:
            return
        pairs = d.contact.geom[: d.ncon]
        robot = np.append(self._geom_robot, False)
        a, b = robot[pairs[:, 0]], robot[pairs[:, 1]]
        floor = (pairs == 0).any(axis=1) & (self.geom_names[0] == "floor")
        hits = np.flatnonzero((a != b) & ~floor & (pairs >= 0).all(axis=1))
        f = np.zeros(6)
        for i in hits:
            mine, other = pairs[i] if a[i] else pairs[i][::-1]
            if self._geom_pad[mine]:
                continue
            self.mj.mj_contactForce(self.model, d, int(i), f)
            force = float(np.linalg.norm(f[:3]))
            trunk = bool(self._geom_trunk[mine])
            if trunk and self._geom_static[other] and d.contact.dist[i] < -0.002:
                if np.any(np.abs(self.base - before) > 1e-9) or self.raised != lift:
                    self.base, self.raised = before.copy(), lift
                    self._set_base(before, lift, np.zeros(5))
                self.base_blocked = self._called(int(other))
            if force < 1.0:
                continue
            link = self.geom_names[mine].split("/")[1]
            key = (link, self._called(int(other)))
            bump = self.bumps.get(key)
            if bump is None:
                self.bumps[key] = Bump(*key, force, self.time, self.time)
            else:
                bump.force = max(bump.force, force)
                bump.last = self.time

    def _called(self, geom: int) -> str:
        k = int(self.geom_thing[geom])
        return self.thing_names[k] if k >= 0 else self.geom_names[geom]

    # -- what the robot measures ------------------------------------------------------------

    def measured(self, side: str) -> np.ndarray:
        """The arm's eight positions as the robot reports them: seven joints
        (rad) and the gripper's opening (0 closed, 1 open)."""
        arm = self.arms[side]
        q = self.data.qpos[arm.qpos] - arm.off
        gap = (
            self.data.qpos[arm.grip_qpos] * 2.0
            + self.config.grip_zero_m
            + self.rng.normal(0.0, self.config.grip_noise_m)
        )
        return np.append(q, gap / (2.0 * STROKE_M))

    def residuals(self, side: str) -> np.ndarray:
        """Measured less gravity torque of each joint (Nm), as
        ``AxolArm.torque_residuals``."""
        arm = self.arms[side]
        noise = self.rng.normal(0.0, 1.0, 7) * TORQUE_NOISE * self.config.torque_noise
        return arm.tau + arm.offset + noise - arm.held

    def set_limp(self, limp: bool) -> None:
        with self.lock:
            for arm in self.arms.values():
                arm.limp = limp

    def set_grip_torque(self, nm: float) -> None:
        """The grippers' torque limit (Nm), as the robot's setting."""
        with self.lock:
            force = float(nm) / DRUM_M
            for arm in self.arms.values():
                self.model.actuator_forcerange[arm.grip_act] = (-force, force)
            self.grip_torque = float(nm)

    # -- for the cameras ------------------------------------------------------------------------

    def snapshot(self) -> np.ndarray:
        """Everything that decides what the cameras see, in one vector."""
        with self.lock:
            d = self.data
            return np.concatenate(
                [
                    d.qpos, d.mocap_pos.ravel(), d.mocap_quat.ravel(),
                    self.model.geom_rgba.ravel(),
                ]
            )  # fmt: skip

    def load_snapshot(self, values: np.ndarray) -> None:
        load_snapshot(self.model, self.data, values)


def load_snapshot(model: Any, data: Any, values: np.ndarray) -> None:
    """Put a :meth:`World.snapshot` into ``model`` and ``data``."""
    nq, nm, ng = model.nq, model.nmocap, model.ngeom
    data.qpos[:] = values[:nq]
    data.mocap_pos[:] = values[nq : nq + 3 * nm].reshape(nm, 3)
    data.mocap_quat[:] = values[nq + 3 * nm : nq + 7 * nm].reshape(nm, 4)
    model.geom_rgba[:] = values[nq + 7 * nm : nq + 7 * nm + 4 * ng].reshape(ng, 4)
