"""The agent's simulator: Axol in an editable world, with cameras and lidar.

:class:`SimRobot` is a :class:`~.robot.Robot` that needs no hardware and no
running operation:

- **Arms** run the same :class:`~almond_axol.jog.controller.JogController`
  and IK model (:class:`~almond_axol.kinematics.arm_ik.ArmKinematics`) the
  Teleop page uses on the real robot: collision-aware planned moves, the
  rest pose, gripper ramps. The arms track their command exactly. Planned
  moves also keep clear of the world: every object, the walls and the
  floor are obstacles (:meth:`SimRobot.room_obstacles`), except an object a
  gripper holds or reaches into.
- **Base and lift** (Axol on Jelly): the Jelly models of
  :mod:`almond_axol.jog.sim`, with the real base's slew limit.
- **Grasping** is kinematic: closing a gripper with its tip inside a
  movable object holds it, and the object follows the tip until the gripper
  opens, then drops onto whatever is under it. There is no physics.
- **Cameras** are rendered from the URDF's camera frames at the arms' pose
  (:class:`~almond_axol.scene.sim.WorldRenderer`), with color and depth.
  The robot's own body is not drawn.
- **Lidar** is the Mid-360 model of :class:`~almond_axol.nav.sim.SimLidar`.

A loop thread ticks everything at ``rate`` Hz. With ``realtime=False`` there
is no thread: waits step the simulation as fast as it goes (tests).
"""

from __future__ import annotations

import copy
import logging
import math
import threading
import time
from typing import Any

import numpy as np

from ..constants import AxolModel, urdf_arm_joint_names, urdf_path
from ..jog.controller import JogController, JogError
from ..kinematics.arm_ik import Obstacles
from ..lidar.config import pose_matrix
from ..nav.geometry import Pose2D, planar_matrix
from ..nav.sim import SimLidar
from ..scene.posing import SIM_WRIST_LINKS, RobotPoser
from ..scene.sim import WorldRenderer, pinhole
from .obstacles import SceneBox
from .robot import (
    ARMS,
    Arm,
    CameraFrame,
    LidarScan,
    MoveResult,
    Pose,
    Robot,
    RobotError,
    Stopped,
    as_vector,
)
from .worlds import ObjectSpec, WorldSpec, load_world

_logger = logging.getLogger(__name__)

HEAD_LINK = "head_camera_left_optical"
CAMERA_LINKS = {"overhead": HEAD_LINK, **SIM_WRIST_LINKS}
# Rendered sizes and fields of view.
CAMERA_DIMS = {"overhead": (640, 400), "left_arm": (480, 300), "right_arm": (480, 300)}
CAMERA_HFOV = {"overhead": 90.0, "left_arm": 100.0, "right_arm": 100.0}
# A lidar where the URDF has none (Axol on Jelly in sim): on the head column.
DEFAULT_LIDAR = pose_matrix(0.2, 0.0, 0.9, 0.0, 0.0, 0.0)
# The torso's height on a model with no floor frame (Owl Mount, standalone).
DEFAULT_MOUNT_HEIGHT = 0.75
# Grasping: how far outside an object the tip may be (m), and the opening
# (fraction) a gripper must open past its grip to let go.
GRASP_MARGIN = 0.02
RELEASE_MARGIN = 0.05
# Obstacles for the arms: a wall's thickness, the slab under the floor, and
# how far outside a movable object a tip target may be for the object to be
# the one it reaches into (so not an obstacle).
WALL_THICKNESS = 0.05
FLOOR_SLAB = (10.0, 10.0, 0.1)
REACH_INTO_MARGIN = 0.03
LIFT_TOLERANCE = 0.01
# A move waits at most its planned duration plus this (s).
MOVE_SLACK_S = 3.0
LIFT_FULL_TRAVEL_TIMEOUT_S = 30.0
# Jelly's footprint (half length, half width, m, arms at rest) and the
# height under which an object blocks it.
BASE_HALF = (0.25, 0.265)
BASE_BLOCK_HEIGHT = 0.35
# go_to: proportional gains (1/s) and its time limit.
GOTO_GAIN = 1.2
GOTO_YAW_GAIN = 1.8
GOTO_TIMEOUT_S = 90.0
GOTO_YAW_TOLERANCE = math.radians(2.0)


class SimRobot(Robot):
    """Axol in a sim world (see the module docs)."""

    mode = "sim"

    def __init__(
        self,
        world: WorldSpec | str = "tabletop",
        *,
        robot_model: str = "mobile",
        gripper: str = "parallel",
        jelly: str = "standard",
        rate: float = 100.0,
        realtime: bool = True,
        lidar: bool = True,
    ) -> None:
        super().__init__()
        from ..robot.jelly import JellyConfig

        self.model = AxolModel(robot_model)
        self.gripper_type = gripper if self.model is AxolModel.MOBILE else "parallel"
        self.jelly_design = jelly if self.model is AxolModel.MOBILE else "standard"
        self.urdf = urdf_path(
            self.model, gripper=self.gripper_type, jelly=self.jelly_design
        )
        self._rate = float(rate)
        self._realtime = realtime
        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._world = copy.deepcopy(
            load_world(world) if isinstance(world, str) else world
        )
        self._world_version = 0
        self._carry_version = 0
        self._renderer: tuple[tuple[int, int], WorldRenderer] | None = None
        self._poser = RobotPoser.from_urdf(self.urdf)
        self._has_floor = self._poser.base == "floor"
        mobile = self.model is AxolModel.MOBILE
        # The arm, lift and base models Jog uses in sim.
        from ..jog.backends import SimBackend

        config = JellyConfig()
        self.backend = SimBackend(self.model.value, config)
        self._place_base(self._world.robot_start)
        self._mobile = mobile
        self.controller = JogController(
            self.backend,
            self._planner,
            rate=self._rate,
            name="the agent's sim",
            sim_navigation=True,
        )
        self._lidar_on = lidar and mobile
        self._lidar: SimLidar | None = None
        self._lidar_version: tuple[int, int] = (-1, -1)
        if self._poser.has_link("lidar"):
            self._t_base_lidar = self._poser.base_from("lidar")
        else:
            self._t_base_lidar = DEFAULT_LIDAR
        self._held: dict[str, tuple[str, np.ndarray, float] | None] = {
            a: None for a in ARMS
        }
        self._drive: tuple[float, float, float, float] | None = (
            None  # vx, vy, wz (normalized), until
        )
        self._lift_target: float | None = None
        self._thread: threading.Thread | None = None
        self._running = False
        self._ticks = 0
        self._sim_time = 0.0
        self._finger = self._finger_model()
        self._events: list[str] = []
        self._bumped: str | None = None

    # -- lifecycle ---------------------------------------------------------------

    def _planner(self):  # noqa: ANN202 - JogPlanner, built on the controller's thread
        from ..jog.planner import JogPlanner
        from ..kinematics.arm_ik import ArmKinematics

        return JogPlanner(
            ArmKinematics(
                self.model.value, gripper=self.gripper_type, jelly=self.jelly_design
            )
        )

    def _finger_model(self) -> tuple[float, float]:
        """``(closed, stroke)`` of the driving finger joint (m)."""
        try:
            from ..kinematics.model import finger_slide

            _axis, _side, closed, stroke = finger_slide(
                self.model, gripper=self.gripper_type, jelly=self.jelly_design
            )
            if stroke > 0:
                return float(closed), float(stroke)
        except Exception:  # noqa: BLE001 - grasp width falls back to a default
            _logger.debug("agent sim: no finger model", exc_info=True)
        return 0.0, 0.0475

    @property
    def max_opening(self) -> float:
        """Distance between the fingers fully open (m)."""
        return 2.0 * self._finger[1]

    def start(self) -> None:
        """Build the IK model and start the loop."""
        self.controller.start_planner()
        left, right = self.backend._left, self.backend._right  # noqa: SLF001
        left = left.copy()
        right = right.copy()
        left[7] = right[7] = 1.0  # grippers start open
        self.backend._left, self.backend._right = left, right  # noqa: SLF001
        self.controller.seed_arms(left, right)
        if not self.controller._planner_ready.wait(180.0):  # noqa: SLF001
            raise RobotError("The simulator's IK model did not start in time.")
        if self.controller.planner is None:
            raise RobotError(self.controller.state().get("solverError") or "IK failed.")
        if self._realtime:
            self._running = True
            self._thread = threading.Thread(
                target=self._loop, name="agent-sim", daemon=True
            )
            self._thread.start()

    def close(self) -> None:
        self._running = False
        thread = self._thread
        if thread is not None:
            thread.join(timeout=2.0)
        self._thread = None

    def _loop(self) -> None:
        dt = 1.0 / self._rate
        last = time.monotonic()
        while self._running:
            started = time.monotonic()
            elapsed = min(0.1, started - last)
            last = started
            try:
                self.step(elapsed)
            except Exception:  # noqa: BLE001 - keep the sim alive
                _logger.exception("agent sim: tick failed")
            time.sleep(max(0.0, dt - (time.monotonic() - started)))

    # -- the tick ----------------------------------------------------------------

    def step(self, dt: float | None = None) -> None:
        """Advance the simulation by ``dt`` seconds (one tick by default)."""
        dt = 1.0 / self._rate if dt is None else float(dt)
        controller = self.controller
        with self._cond:
            now = time.monotonic()
            self._feed_hold(now)
            hold = controller.effective_hold(now)
            arms = controller.step_arms(hold, dt)
            if arms is not None:
                self.backend._left = np.asarray(arms[0], np.float32).copy()  # noqa: SLF001
                self.backend._right = np.asarray(arms[1], np.float32).copy()  # noqa: SLF001
            base, _nav = controller.base_command(hold, now)
            # Agent and navigation commands are exact headings.
            before = self.base_pose()
            self.backend.drive(base, dt, exact=True)
            if before is not None and self.backend.base.moving:
                self._check_bump(before)
            self._update_grasps()
            if self._ticks % max(1, round(self._rate / 15)) == 0:
                controller.refresh_tips()
            self._ticks += 1
            self._sim_time += dt
            self._cond.notify_all()

    def _feed_hold(self, now: float) -> None:
        """Latch the agent's base and lift command while one is active."""
        drive = self._drive
        lift_dir = 0
        if self._lift_target is not None and self.backend.has_lift:
            raised = self.backend.lift.raised
            if raised is None or abs(self._lift_target - raised) <= LIFT_TOLERANCE:
                self._lift_target = None
            else:
                lift_dir = 1 if self._lift_target > raised else -1
        del now
        active_drive = drive is not None and self._sim_now() < drive[3]
        if drive is not None and not active_drive:
            self._drive = None
        if active_drive or lift_dir:
            vx, vy, wz = drive[:3] if active_drive and drive else (0.0, 0.0, 0.0)
            self.controller.hold(vx, vy, wz, lift_dir, source="agent")
        else:
            self.controller.release("agent")

    def _check_bump(self, before: tuple[float, float, float]) -> None:
        """Undo a base step that runs into something it was clear of."""
        after = self.base_pose()
        assert after is not None
        new = self._base_hits(*after) - self._base_hits(*before)
        if not new:
            return
        b = self.backend.base
        b.x, b.y, b.yaw = before
        b.command = (0.0, 0.0, 0.0)
        self._drive = None
        self.controller.release("agent")
        what = sorted(new)[0]
        self._bumped = what
        self._events.append(f"The base bumped into {what} and stopped.")

    def _base_hits(self, x: float, y: float, yaw: float) -> set[str]:
        """Objects and walls the base's footprint overlaps at a pose."""
        hits: set[str] = set()
        hl, hw = BASE_HALF
        held = {h[0] for h in self._held.values() if h is not None}
        for obj in self._world.objects:
            if obj.position[2] > BASE_BLOCK_HEIGHT or obj.name in held:
                continue
            ox, oy, _ = obj.position
            if _rects_overlap(
                (x, y, yaw, hl, hw), (ox, oy, 0.0, obj.size[0] / 2, obj.size[1] / 2)
            ):
                hits.add(obj.name)
        c, s = math.cos(yaw), math.sin(yaw)
        for k, wall in enumerate(self._world.walls):
            (x0, y0), (x1, y1) = wall.start, wall.end
            n = max(2, int(math.hypot(x1 - x0, y1 - y0) / 0.02) + 1)
            t = np.linspace(0.0, 1.0, n)
            wx = x0 + (x1 - x0) * t - x
            wy = y0 + (y1 - y0) * t - y
            px = c * wx + s * wy
            py = -s * wx + c * wy
            if np.any((np.abs(px) <= hl) & (np.abs(py) <= hw)):
                hits.add(f"wall {k + 1}")
        return hits

    def _advance(self, seconds: float) -> None:
        """Let ``seconds`` of sim time pass (stepping it without the loop thread)."""
        if self._realtime:
            if self.cancel.wait(max(0.0, seconds)):
                raise Stopped()
            return
        for _ in range(max(1, round(seconds * self._rate))):
            if self.cancel.is_set():
                raise Stopped()
            self.step()

    def _sim_now(self) -> float:
        """The clock drives and timeouts run on (sim time without the thread)."""
        return time.monotonic() if self._realtime else self._sim_time

    def _wait(self, done, timeout: float, what: str) -> None:  # noqa: ANN001 - predicate
        """Wait until ``done()``; step the sim ourselves without the loop thread."""
        deadline = self._sim_now() + timeout
        if self._realtime:
            with self._cond:
                while not done():
                    if self.cancel.is_set():
                        raise Stopped()
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise RobotError(f"Timed out waiting for {what}.")
                    self._cond.wait(min(0.05, remaining))
            return
        while not done():
            if self.cancel.is_set():
                raise Stopped()
            if self._sim_now() > deadline:
                raise RobotError(f"Timed out waiting for {what}.")
            self.step()

    # -- frames ------------------------------------------------------------------

    def _q(self) -> tuple[np.ndarray, np.ndarray]:
        return self.backend._left.copy(), self.backend._right.copy()  # noqa: SLF001

    def _lift_raised(self) -> float | None:
        if not self.backend.has_lift:
            return None
        return self.backend.lift.raised

    def _t_world_base(self) -> np.ndarray:
        if self.backend.has_base:
            b = self.backend.base
            return planar_matrix(b.x, b.y, b.yaw)
        x, y, yaw = self._world.robot_start
        T = planar_matrix(x, y, yaw)
        if not self._has_floor:
            lift = np.eye(4)
            lift[2, 3] = DEFAULT_MOUNT_HEIGHT
            T = T @ lift
        return T

    def _t_world_link(self, link: str) -> np.ndarray:
        left, right = self._q()
        return self._t_world_base() @ self._poser.base_from(
            link, left, right, self._lift_raised()
        )

    def t_world_torso(self) -> np.ndarray:
        with self._lock:
            return self._t_world_link("root")

    def world_to_torso(self, p_world: Any) -> np.ndarray:
        T = np.linalg.inv(self.t_world_torso())
        p = np.asarray(p_world, float)
        return T[:3, :3] @ p + T[:3, 3]

    def torso_to_world(self, p_torso: Any) -> np.ndarray:
        T = self.t_world_torso()
        p = np.asarray(p_torso, float)
        return T[:3, :3] @ p + T[:3, 3]

    def _place_base(self, start: tuple[float, float, float]) -> None:
        if self.backend.has_base:
            b = self.backend.base
            b.x, b.y, b.yaw = (float(v) for v in start)
            b.command = (0.0, 0.0, 0.0)

    # -- obstacles ---------------------------------------------------------------

    def room_obstacles(self, target_world: Any | None = None) -> Obstacles:
        """The world as boxes for the arm planner, in the torso frame.

        Every object, each wall and the floor, except the objects a gripper
        holds and a movable object ``target_world`` (a tip target, world
        frame) is inside of, give or take :data:`REACH_INTO_MARGIN`.
        """
        boxes = self._room_boxes(target_world)
        return Obstacles.from_boxes(
            [(b.name, b.centre, b.rotation, b.half) for b in boxes]
        )

    def scene_obstacles(self, refresh: bool = True) -> list[SceneBox]:
        """The obstacles the planner keeps the arms clear of (torso frame):
        the world's objects, walls and floor, except what a gripper holds."""
        return self._room_boxes(None)

    def _room_boxes(self, target_world: Any | None) -> list[SceneBox]:
        with self._lock:
            T = np.linalg.inv(self._t_world_link("root"))
            r, t = T[:3, :3], T[:3, 3]
            held = {h[0] for h in self._held.values() if h is not None}
            target = None if target_world is None else np.asarray(target_world, float)
            boxes: list[SceneBox] = []
            for obj in self._world.objects:
                if obj.name in held:
                    continue
                lo, hi = obj.bounds()
                if (
                    obj.movable
                    and target is not None
                    and np.all(target >= lo - REACH_INTO_MARGIN)
                    and np.all(target <= hi + REACH_INTO_MARGIN)
                ):
                    continue
                boxes.append(
                    SceneBox(
                        obj.name,
                        "object" if obj.movable else "structure",
                        r @ ((lo + hi) / 2) + t,
                        r.copy(),
                        (hi - lo) / 2,
                    )
                )
            for wall in self._world.walls:
                (x1, y1), (x2, y2) = wall.start, wall.end
                length = math.hypot(x2 - x1, y2 - y1)
                if length < 1e-6:
                    continue
                c, s = (x2 - x1) / length, (y2 - y1) / length
                axes = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
                centre = np.array([(x1 + x2) / 2, (y1 + y2) / 2, wall.height / 2])
                half = np.array([length / 2, WALL_THICKNESS / 2, wall.height / 2])
                boxes.append(
                    SceneBox("wall", "structure", r @ centre + t, r @ axes, half)
                )
            base = self._t_world_base()[:3, 3]
            slab = np.asarray(FLOOR_SLAB) / 2
            floor = np.array([base[0], base[1], -slab[2]])
            boxes.append(SceneBox("floor", "surface", r @ floor + t, r.copy(), slab))
        return boxes

    def _avoid(self, target_world: Any | None = None) -> None:
        """Point the planner at the world as it is now (see room_obstacles)."""
        self.controller.set_obstacles(self.room_obstacles(target_world))

    # -- grasping ----------------------------------------------------------------

    def _tip_world(self, arm: Arm) -> np.ndarray | None:
        planner = self.controller.planner
        if planner is None:
            return None
        left, right = self._q()
        q = np.concatenate([left[:7], right[:7]])
        tips = planner.tips(q)
        tip = tips[0] if arm == "left" else tips[1]
        T = self._t_world_link("root")
        return T[:3, :3] @ np.asarray(tip[0], float) + T[:3, 3]

    def _grip(self, arm: Arm) -> float:
        left, right = self._q()
        return float((left if arm == "left" else right)[7])

    def _update_grasps(self) -> None:
        state_target = self.controller._grip_target  # noqa: SLF001
        for i, arm in enumerate(ARMS):
            held = self._held[arm]
            grip = self._grip(arm)
            tip = None
            if held is not None:
                name, offset, held_grip = held
                if grip > held_grip + RELEASE_MARGIN:
                    self._release(arm)
                    continue
                tip = self._tip_world(arm)
                if tip is None:
                    continue
                try:
                    obj = self._world.object(name)
                except KeyError:
                    self._held[arm] = None
                    continue
                c = tip + offset
                pos = (float(c[0]), float(c[1]), float(c[2] - obj.size[2] / 2))
                if max(abs(a - b) for a, b in zip(pos, obj.position)) > 5e-4:
                    obj.position = pos
                    # Carried objects move without a new layout version (the
                    # page redraws them from the snapshot).
                    self._carry_version += 1
                continue
            target = state_target[i]
            closing = target is not None and target < grip - 1e-6
            if not closing:
                continue
            tip = self._tip_world(arm)
            if tip is None:
                continue
            width = grip * self.max_opening
            for obj in self._world.objects:
                if not obj.movable or self._held_by(obj.name):
                    continue
                lo, hi = obj.bounds()
                inside = np.all(tip >= lo - GRASP_MARGIN) and np.all(
                    tip <= hi + GRASP_MARGIN
                )
                if not inside:
                    continue
                span = float(min(obj.size[0], obj.size[1]))
                if span > self.max_opening:
                    continue
                if width <= span + 1e-3:
                    hold_at = min(1.0, span / self.max_opening)
                    self._held[arm] = (obj.name, obj.center - tip, hold_at)
                    self._stop_fingers(i, hold_at)
                    self._events.append(f"{arm} gripper grasped {obj.name}")
                    break

    def _stop_fingers(self, i: int, opening: float) -> None:
        """The fingers stop on a grasped object: end the ramp at ``opening``."""
        controller = self.controller
        with controller._lock:  # noqa: SLF001
            grip = list(controller._grip)  # noqa: SLF001
            grip[i] = opening
            controller._grip = (grip[0], grip[1])  # noqa: SLF001
            controller._grip_target[i] = None  # noqa: SLF001
        cmd = self.backend._left if i == 0 else self.backend._right  # noqa: SLF001
        cmd[7] = opening

    def _held_by(self, name: str) -> Arm | None:
        for arm, held in self._held.items():
            if held is not None and held[0] == name:
                return arm
        return None

    def _release(self, arm: Arm) -> None:
        held = self._held[arm]
        self._held[arm] = None
        if held is None:
            return
        try:
            obj = self._world.object(held[0])
        except KeyError:
            return
        x, y, z = obj.position
        support = self._world.support_height(x, y, z + 0.005, exclude=obj.name)
        obj.position = (x, y, support)
        self._world_version += 1
        self._events.append(f"{arm} gripper released {obj.name} at z={support:.3f}")

    def held(self) -> dict[str, str | None]:
        with self._lock:
            return {arm: (h[0] if h else None) for arm, h in self._held.items()}

    def drain_events(self) -> list[str]:
        with self._lock:
            out, self._events = self._events, []
            return out

    # -- Robot: description and state ----------------------------------------------

    def info(self) -> dict[str, Any]:
        return {
            "mode": "sim",
            "model": self.model.value,
            "gripper": self.gripper_type,
            "jelly": self.jelly_design if self._mobile else None,
            "urdf": self.urdf.name,
            "arms": True,
            "base": self.backend.has_base,
            "lift": self.backend.has_lift,
            "lidar": self._lidar_on,
            "cameras": self.cameras(),
            "gripperMaxOpeningM": round(self.max_opening, 4),
            "world": self._world.name,
        }

    def state(self) -> dict[str, Any]:
        with self._lock:
            left, right = self._q()
            planner = self.controller.planner
            tips = None
            if planner is not None:
                q = np.concatenate([left[:7], right[:7]])
                l_tip, r_tip = planner.tips(q)
                tips = {
                    "left": Pose.from_matrix(_pose_matrix(l_tip)).to_dict(),
                    "right": Pose.from_matrix(_pose_matrix(r_tip)).to_dict(),
                }
            base = None
            if self.backend.has_base:
                b = self.backend.base
                base = {
                    "x": round(b.x, 4),
                    "y": round(b.y, 4),
                    "yaw": round(b.yaw, 4),
                    "moving": b.moving,
                }
            return {
                "mode": "sim",
                "joints": {
                    "left": [round(float(v), 4) for v in left[:7]],
                    "right": [round(float(v), 4) for v in right[:7]],
                },
                "grippers": {
                    "left": round(float(left[7]), 3),
                    "right": round(float(right[7]), 3),
                },
                "tips": tips,
                "base": base,
                "lift": None
                if not self.backend.has_lift
                else round(float(self.backend.lift.raised or 0.0), 3),
                "moving": self.controller.executing
                or self.controller.gripper_moving
                or (self.backend.has_base and self.backend.base.moving),
                "held": self.held(),
            }

    @property
    def world_version(self) -> int:
        return self._world_version

    def snapshot(self, *, include_world: bool = True) -> dict[str, Any]:
        """Everything the Agent page's 3D view draws (the world only when
        ``include_world``: it changes rarely)."""
        with self._lock:
            left, right = self._q()
            joints: dict[str, float] = {}
            joints.update(
                zip(urdf_arm_joint_names(is_left=True), (float(v) for v in left[:7]))
            )
            joints.update(
                zip(urdf_arm_joint_names(is_left=False), (float(v) for v in right[:7]))
            )
            closed, stroke = self._finger
            for side, cmd in (("left", left), ("right", right)):
                joints[f"{side}_finger_1_joint"] = closed + float(cmd[7]) * stroke
            if self.backend.has_lift:
                raised = self.backend.lift.raised or 0.0
                joints["lift"] = (1.0 - raised) * self._poser.travel
            T = self._t_world_base()
            yaw = math.atan2(T[1, 0], T[0, 0])
            tips = {}
            for arm in ARMS:
                tip = self._tip_world(arm)
                if tip is not None:
                    tips[arm] = [round(float(v), 4) for v in tip]
            out = {
                "model": self.model.value,
                "gripper": self.gripper_type,
                "jelly": self.jelly_design,
                "urdf": self.urdf.name,
                "base": [float(T[0, 3]), float(T[1, 3]), float(T[2, 3]), float(yaw)],
                "joints": joints,
                "tips": tips,
                "held": self.held(),
                "carried": {
                    h[0]: list(self._world.object(h[0]).position)
                    for h in self._held.values()
                    if h is not None
                    and any(o.name == h[0] for o in self._world.objects)
                },
                "worldVersion": self._world_version,
                "moving": self.controller.executing
                or self.controller.gripper_moving
                or (self.backend.has_base and self.backend.base.moving),
            }
            if include_world:
                out["world"] = self._world.model_dump(mode="json")
            return out

    # -- Robot: arms -----------------------------------------------------------------

    def joints(self, arm: Arm) -> np.ndarray:
        left, right = self._q()
        return (left if arm == "left" else right)[:7].astype(float)

    def gripper(self, arm: Arm) -> float:
        return self._grip(arm)

    def tip_pose(self, arm: Arm) -> Pose:
        planner = self._planner_or_raise()
        left, right = self._q()
        tips = planner.tips(np.concatenate([left[:7], right[:7]]))
        tip = tips[0] if arm == "left" else tips[1]
        return Pose.from_matrix(_pose_matrix(tip))

    def _planner_or_raise(self):  # noqa: ANN202
        planner = self.controller.planner
        if planner is None:
            raise RobotError("The simulator's IK model is still starting.")
        return planner

    def _run_move(self, start: dict[str, Any], what: str) -> MoveResult:
        move_id = start.get("id")
        duration = float(start.get("duration") or 0.0)
        if move_id is None:
            return MoveResult("done", duration=0.0)
        t0 = self._sim_now()

        def finished() -> bool:
            return not self.controller.executing

        try:
            self._wait(finished, duration + MOVE_SLACK_S, what)
        except Stopped:
            self.controller.freeze()
            raise
        last = self.controller.state().get("lastExecution") or {}
        status = last.get("status", "done")
        return MoveResult(
            "done" if status == "done" else "stopped", duration=self._sim_now() - t0
        )

    def move_tip(
        self,
        arm: Arm,
        position: Any,
        quaternion: Any | None = None,
        *,
        wait: bool = True,
    ) -> MoveResult:
        self.check()
        _check_arm(arm)
        position = as_vector(position, 3, "A tip position")
        if quaternion is None:
            quaternion = self.tip_pose(arm).quaternion
        quaternion = as_vector(quaternion, 4, "A quaternion")
        self._avoid(self.torso_to_world(position))
        try:
            plan = self.controller.plan(arm, position.tolist(), quaternion.tolist())
            start = self.controller.execute(plan["id"])
        except JogError as exc:
            raise RobotError(str(exc)) from None
        result = MoveResult(
            "done",
            position_error=float(plan["positionError"]),
            orientation_error=float(plan["orientationError"]),
            duration=float(plan["duration"]),
        )
        if not plan["reachable"]:
            result.status = "unreachable"
            blocked = plan.get("blockedBy") or []
            if blocked:
                result.message = (
                    f"Reaching it would put the arm into {_listed(blocked)}, so the "
                    "arm went as close as it can."
                )
            else:
                result.message = (
                    "The target is out of reach or blocked by the body; the arm went "
                    "to the closest pose it can reach."
                )
        if not wait:
            return result
        done = self._run_move(start, f"the {arm} arm's move")
        if done.status != "done":
            result.status = done.status
        result.duration = done.duration
        return result

    def check_reach(
        self, arm: Arm, position: Any, quaternion: Any | None = None
    ) -> dict[str, Any]:
        _check_arm(arm)
        position = as_vector(position, 3, "A tip position")
        if quaternion is None:
            quaternion = self.tip_pose(arm).quaternion
        quaternion = as_vector(quaternion, 4, "A quaternion")
        self._avoid(self.torso_to_world(position))
        try:
            out = self.controller.preview(arm, position.tolist(), quaternion.tolist())
        except JogError as exc:
            raise RobotError(str(exc)) from None
        return {
            "reachable": bool(out["reachable"]),
            "blockedBy": list(out.get("blockedBy") or []),
            "positionErrorM": round(float(out["positionError"]), 4),
            "orientationErrorDeg": round(
                math.degrees(float(out["orientationError"])), 2
            ),
            "closestPosition": [round(float(v), 4) for v in out["reached"]["position"]],
        }

    def move_joints(self, arm: Arm, joints: Any, *, wait: bool = True) -> MoveResult:
        self.check()
        _check_arm(arm)
        target = as_vector(joints, 7, "Arm joints")
        self._avoid()
        try:
            start = self.controller.go_to_joints(arm, target.tolist())
        except JogError as exc:
            raise RobotError(str(exc)) from None
        result = MoveResult("done", duration=float(start.get("duration") or 0.0))
        if not start.get("reached", True):
            gap = float(np.max(np.abs(np.asarray(start["end"]) - target)))
            result.status = "unreachable"
            result.message = (
                "Going there would hit the body, the other arm or something in the "
                f"world, so the arm stops short (up to {gap:.2f} rad from the angles "
                "asked for)."
            )
        if not wait:
            return result
        done = self._run_move(start, f"the {arm} arm's move")
        if done.status != "done":
            result.status = done.status
        result.duration = done.duration
        return result

    def rest(self, *, wait: bool = True) -> MoveResult:
        self.check()
        self._avoid()
        try:
            start = self.controller.go_to_rest()
        except JogError as exc:
            raise RobotError(str(exc)) from None
        if not wait:
            return MoveResult("done", duration=float(start.get("duration") or 0.0))
        return self._run_move(start, "the arms to reach rest")

    def set_gripper(self, arm: Arm, opening: float, *, wait: bool = True) -> None:
        self.check()
        _check_arm(arm)
        try:
            self.controller.set_gripper(arm, opening)
        except JogError as exc:
            raise RobotError(str(exc)) from None
        if wait:
            i = ARMS.index(arm)
            self._wait(
                lambda: self.controller._grip_target[i] is None,  # noqa: SLF001
                3.0,
                f"the {arm} gripper",
            )

    def stop(self) -> None:
        with self._lock:
            self.controller.freeze()
            self._drive = None
            self._lift_target = None
            self.controller.release("agent")

    # -- Robot: base -----------------------------------------------------------------

    def has_base(self) -> bool:
        return self.backend.has_base

    def base_pose(self) -> tuple[float, float, float] | None:
        if not self.backend.has_base:
            return None
        b = self.backend.base
        return float(b.x), float(b.y), float(b.yaw)

    def base_speed(self) -> tuple[float, float]:
        speed = self.backend.base_speed()
        if speed is None:
            raise RobotError("This robot has no wheeled base.")
        return speed

    def drive(self, vx: float, vy: float, wz: float, seconds: float) -> dict[str, Any]:
        self.check()
        if not self.backend.has_base:
            raise RobotError(
                "This robot has no wheeled base. Use Axol on Jelly to drive."
            )
        linear, angular = self.base_speed()
        seconds = float(min(max(seconds, 0.0), 30.0))
        cmd = (
            float(np.clip(vx / linear, -1, 1)),
            float(np.clip(vy / linear, -1, 1)),
            float(np.clip(wz / angular, -1, 1)),
        )
        start = self.base_pose()
        with self._lock:
            self._bumped = None
            self._drive = (*cmd, self._sim_now() + seconds)
        try:
            self._wait(lambda: self._drive is None, seconds + 2.0, "the drive")
        finally:
            with self._lock:
                self._drive = None
        # Let the base ramp down.
        self._wait(lambda: not self.backend.base.moving, 6.0, "the base to stop")
        end = self.base_pose()
        assert start is not None and end is not None
        out: dict[str, Any] = {
            "start": [
                round(start[0], 3),
                round(start[1], 3),
                round(math.degrees(start[2]), 1),
            ],
            "end": [round(end[0], 3), round(end[1], 3), round(math.degrees(end[2]), 1)],
            "movedM": round(math.hypot(end[0] - start[0], end[1] - start[1]), 3),
            "turnedDeg": round(
                math.degrees(math.remainder(end[2] - start[2], 2 * math.pi)), 1
            ),
        }
        if self._bumped is not None:
            out["message"] = f"The base bumped into {self._bumped} and stopped."
        return out

    def go_to(
        self, x: float, y: float, yaw: float | None = None, *, tolerance: float = 0.05
    ) -> dict[str, Any]:
        """Drive straight to a world pose (no path planning: the base stops at
        the first thing it bumps into)."""
        self.check()
        if not self.backend.has_base:
            raise RobotError(
                "This robot has no wheeled base. Use Axol on Jelly to drive."
            )
        linear, angular = self.base_speed()
        start = self.base_pose()
        assert start is not None
        goal_yaw = start[2] if yaw is None else float(yaw)
        tolerance = float(min(max(tolerance, 0.01), 0.5))
        t0 = self._sim_now()
        self._bumped = None
        status = "done"
        try:
            while True:
                bx, by, byaw = self.base_pose() or start
                dx, dy = x - bx, y - by
                dist = math.hypot(dx, dy)
                dyaw = math.remainder(goal_yaw - byaw, 2 * math.pi)
                if dist <= tolerance and abs(dyaw) <= GOTO_YAW_TOLERANCE:
                    break
                if self._bumped is not None:
                    status = "blocked"
                    break
                if self._sim_now() - t0 > GOTO_TIMEOUT_S:
                    status = "timeout"
                    break
                c, s = math.cos(byaw), math.sin(byaw)
                ex, ey = c * dx + s * dy, -s * dx + c * dy
                speed = min(linear, GOTO_GAIN * dist)
                vx = ex / dist * speed if dist > tolerance / 2 else 0.0
                vy = ey / dist * speed if dist > tolerance / 2 else 0.0
                wz = float(np.clip(GOTO_YAW_GAIN * dyaw, -angular, angular))
                with self._lock:
                    self._drive = (
                        vx / linear,
                        vy / linear,
                        wz / angular,
                        self._sim_now() + 0.3,
                    )
                self._advance(0.05)
        finally:
            with self._lock:
                self._drive = None
        self._wait(lambda: not self.backend.base.moving, 6.0, "the base to stop")
        end = self.base_pose()
        assert end is not None
        out: dict[str, Any] = {
            "status": status,
            "pose": [
                round(end[0], 3),
                round(end[1], 3),
                round(math.degrees(end[2]), 1),
            ],
            "distanceLeftM": round(math.hypot(x - end[0], y - end[1]), 3),
        }
        if status == "blocked":
            out["message"] = f"The base bumped into {self._bumped} and stopped."
        elif status == "timeout":
            out["message"] = "The base did not get there in time."
        return out

    def set_lift(self, raised: float) -> dict[str, Any]:
        self.check()
        if not self.backend.has_lift:
            raise RobotError("This robot has no lift.")
        target = float(min(max(raised, 0.0), 1.0))
        with self._lock:
            self._lift_target = target
        self._wait(
            lambda: self._lift_target is None, LIFT_FULL_TRAVEL_TIMEOUT_S, "the lift"
        )
        return {"raised": round(float(self.backend.lift.raised or 0.0), 3)}

    def teleport_base(self, x: float, y: float, yaw: float) -> None:
        """Put the base somewhere in the world (sim only)."""
        with self._lock:
            if self.backend.has_base:
                self._place_base((x, y, yaw))
            else:
                self._world.robot_start = (float(x), float(y), float(yaw))
            self._world_version += 1

    # -- Robot: sensors --------------------------------------------------------------

    def cameras(self) -> list[str]:
        return [
            name for name, link in CAMERA_LINKS.items() if self._poser.has_link(link)
        ]

    def _renderer_now(self) -> WorldRenderer:
        key = (self._world_version, self._carry_version)
        cached = self._renderer
        if cached is None or cached[0] != key:
            cached = (key, WorldRenderer(self._world.to_nav_world()))
            self._renderer = cached
        return cached[1]

    def capture(self, camera: str) -> CameraFrame:
        self.check()
        return self.render_camera(camera)

    def render_camera(self, camera: str) -> CameraFrame:
        """A frame from one camera (also for the page, which ignores Stop)."""
        link = CAMERA_LINKS.get(camera)
        if link is None or not self._poser.has_link(link):
            raise RobotError(
                f"No camera named {camera!r}. Cameras: {', '.join(self.cameras()) or 'none'}."
            )
        with self._lock:
            T_world_cam = self._t_world_link(link)
            T_world_torso = self._t_world_link("root")
            renderer = self._renderer_now()
        w, h = CAMERA_DIMS[camera]
        K = pinhole(w, h, CAMERA_HFOV[camera])
        depth, rgb = renderer.render(T_world_cam, K, w, h)
        return CameraFrame(
            camera=camera,
            rgb=rgb,
            K=K,
            depth=depth.astype(np.float32),
            T_torso_cam=np.linalg.inv(T_world_torso) @ T_world_cam,
            T_world_cam=T_world_cam,
        )

    def lidar(self) -> LidarScan:
        self.check()
        if not self._lidar_on:
            raise RobotError("This robot has no lidar. Use Axol on Jelly in sim.")
        with self._lock:
            key = (self._world_version, self._carry_version)
            if self._lidar is None or self._lidar_version != key:
                self._lidar = SimLidar(
                    self._world.to_nav_world(),
                    self._t_base_lidar,
                    points_per_frame=12000,
                )
                self._lidar_version = key
            pose = self.base_pose() or (0.0, 0.0, 0.0)
            lidar = self._lidar
        frame = lidar.scan(Pose2D(*pose), time.time())
        T = self._t_base_lidar
        pts = np.asarray(frame.xyz, float) @ T[:3, :3].T + T[:3, 3]
        return LidarScan(points=pts)

    # -- the world (sim only) ----------------------------------------------------------

    @property
    def world(self) -> WorldSpec:
        return self._world

    def world_copy(self) -> WorldSpec:
        with self._lock:
            return copy.deepcopy(self._world)

    def set_world(self, world: WorldSpec) -> None:
        """Replace the world and put the robot at its start, arms as they are."""
        with self._lock:
            for arm in ARMS:
                self._held[arm] = None
            self._world = copy.deepcopy(world)
            self._place_base(self._world.robot_start)
            self._world_version += 1

    def edit_world(self, fn) -> Any:  # noqa: ANN001 - fn(world) -> result
        """Change the world under the lock; ``fn`` gets the live :class:`WorldSpec`."""
        with self._lock:
            result = fn(self._world)
            # Objects held by a gripper and removed are let go.
            names = {o.name for o in self._world.objects}
            for arm, held in self._held.items():
                if held is not None and held[0] not in names:
                    self._held[arm] = None
            self._world_version += 1
            return result

    def add_object(self, obj: ObjectSpec) -> None:
        self.edit_world(lambda w: w.add_object(obj))

    def object_in_torso(self, name: str) -> dict[str, Any]:
        """An object's centre and top in the torso frame (sim ground truth)."""
        with self._lock:
            obj = self._world.object(name)
            center = self.world_to_torso(obj.center)
            top = self.world_to_torso(obj.center + np.array([0, 0, obj.size[2] / 2]))
            return {
                "name": name,
                "centerTorso": [round(float(v), 4) for v in center],
                "topTorso": [round(float(v), 4) for v in top],
                "size": list(obj.size),
                "heldBy": self._held_by(name),
            }


def _rects_overlap(
    a: tuple[float, float, float, float, float],
    b: tuple[float, float, float, float, float],
) -> bool:
    """Whether two rotated rectangles ``(cx, cy, yaw, half_x, half_y)`` overlap
    (separating axis test)."""

    def corners(r: tuple[float, float, float, float, float]) -> np.ndarray:
        cx, cy, yaw, hx, hy = r
        c, s = math.cos(yaw), math.sin(yaw)
        local = np.array([[hx, hy], [-hx, hy], [-hx, -hy], [hx, -hy]])
        R = np.array([[c, -s], [s, c]])
        return local @ R.T + np.array([cx, cy])

    ca, cb = corners(a), corners(b)
    for yaw in (a[2], b[2]):
        for axis in (
            np.array([math.cos(yaw), math.sin(yaw)]),
            np.array([-math.sin(yaw), math.cos(yaw)]),
        ):
            pa, pb = ca @ axis, cb @ axis
            if pa.max() < pb.min() or pb.max() < pa.min():
                return False
    return True


def _listed(names: list[str]) -> str:
    """``["table", "wall"]`` as "the table and the wall"."""
    named = [f"the {n.replace('_', ' ')}" for n in dict.fromkeys(names)]
    if len(named) == 1:
        return named[0]
    return ", ".join(named[:-1]) + " and " + named[-1]


def _check_arm(arm: str) -> None:
    if arm not in ARMS:
        raise RobotError("Choose the left or right arm.")


def _pose_matrix(tip: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = np.asarray(tip[1], float)
    T[:3, 3] = np.asarray(tip[0], float)
    return T
