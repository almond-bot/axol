"""Integration tests for the agent's simulator (:mod:`almond_axol.agent.sim`).

They start the real :class:`~almond_axol.agent.sim.SimRobot` (Axol on Jelly,
the IK model, the rendered cameras) and drive it the way the agent does:
through the robot SDK, through the tool registry the Agent page uses, and
through ``skill_run`` with the ``pick_and_place_color`` starter skill.

Each class shares one simulator. The starter skill test takes about 40 s;
set ``AXOL_SKIP_SLOW_SIM_TESTS=1`` to skip it.
"""

from __future__ import annotations

import base64
import math
import os
import tempfile
import time
import unittest
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from almond_axol.agent import worlds as world_lib
from almond_axol.agent.perception import find_color
from almond_axol.agent.robot import ARMS, RobotError, Stopped, top_down_quaternion
from almond_axol.agent.sim import BASE_HALF, CAMERA_DIMS, SimRobot
from almond_axol.agent.tools import ToolContext, ToolOutput
from almond_axol.constants import urdf_arm_joint_names
from almond_axol.jog.backends import rest_q
from almond_axol.utils.paths import ALMOND_HOME_ENV

SKIP_SLOW = os.environ.get("AXOL_SKIP_SLOW_SIM_TESTS", "").strip() not in ("", "0")

# The starter skill's grasp: fingers closing across y, lifted 8 cm.
SIDEWAYS = math.pi / 2
LIFT = 0.08
# A spot on the tabletop world's table (torso x, y) that the left arm can't
# reach pointing straight down, but can with the fingers leaning forward.
FAR_SPOT = (0.55, 0.25)
# The tabletop world's table top (m, world z).
TABLE_TOP = 0.73


def _use_temp_home() -> tuple[str, Callable[[], None]]:
    """Point ``ALMOND_HOME`` at a new directory: its path and the undo."""
    home = tempfile.TemporaryDirectory(prefix="axol-agent-sim-")
    old = os.environ.get(ALMOND_HOME_ENV)
    os.environ[ALMOND_HOME_ENV] = home.name

    def restore() -> None:
        if old is None:
            os.environ.pop(ALMOND_HOME_ENV, None)
        else:
            os.environ[ALMOND_HOME_ENV] = old
        home.cleanup()

    return home.name, restore


def _grasp_point(sim: SimRobot, name: str) -> np.ndarray:
    """The starter skill's grasp point: 2 cm below an object's top (torso frame)."""
    top = np.array(sim.object_in_torso(name)["topTorso"])
    return top - [0.0, 0.0, 0.02]


def _angle_deg(a: Any, b: Any) -> float:
    """The angle between two quaternions ``[x, y, z, w]`` (deg)."""
    diff = Rotation.from_quat(a).inv() * Rotation.from_quat(b)
    return math.degrees(diff.magnitude())


class _SimCase(unittest.TestCase):
    """A temporary ``ALMOND_HOME`` and one simulator for the whole class."""

    sim: SimRobot
    home: str
    _undo: list[Callable[[], None]]

    @classmethod
    def setUpClass(cls) -> None:
        cls._undo = []
        cls.home, restore = _use_temp_home()
        cls._undo.append(restore)
        try:
            cls.start_sim()
        except BaseException:
            cls._cleanup()
            raise

    @classmethod
    def start_sim(cls) -> None:
        raise NotImplementedError

    @classmethod
    def tearDownClass(cls) -> None:
        cls._cleanup()

    @classmethod
    def _cleanup(cls) -> None:
        """Stop the sim, then restore ``ALMOND_HOME`` (each step runs)."""
        error: BaseException | None = None
        while cls._undo:
            try:
                cls._undo.pop()()
            except BaseException as exc:  # noqa: BLE001 - raised after the rest
                error = error or exc
        if error is not None:
            raise error

    def reset_sim(self) -> None:
        """The tabletop world, the base at its start, both arms at rest, open."""
        sim = self.sim
        sim.cancel.clear()
        sim.stop()
        sim.set_world(world_lib.load_world("tabletop"))
        sim.rest()
        for arm in ARMS:
            sim.set_gripper(arm, 1.0)
        sim.drain_events()


class SimRobotTest(_SimCase):
    """The default sim (Axol on Jelly, tabletop world) on its realtime loop
    thread, as the Agent page runs it."""

    @classmethod
    def start_sim(cls) -> None:
        cls.sim = SimRobot()
        cls._undo.append(cls.sim.close)
        cls.sim.start()

    def setUp(self) -> None:
        self.reset_sim()

    # -- startup, state and snapshot ----------------------------------------------

    def test_starts_axol_on_jelly_in_the_tabletop_world(self) -> None:
        info = self.sim.info()
        self.assertEqual(info["mode"], "sim")
        self.assertEqual(info["model"], "mobile")
        self.assertEqual(info["gripper"], "parallel")
        self.assertEqual(info["jelly"], "standard")
        self.assertTrue(info["arms"])
        self.assertTrue(info["base"])
        self.assertTrue(info["lift"])
        self.assertTrue(info["lidar"])
        self.assertEqual(info["cameras"], ["overhead", "left_arm", "right_arm"])
        self.assertEqual(info["world"], "tabletop")
        self.assertAlmostEqual(info["gripperMaxOpeningM"], self.sim.max_opening, 3)
        self.assertIsNotNone(self.sim._thread)  # noqa: SLF001
        self.assertTrue(self.sim._thread.is_alive())  # noqa: SLF001

    def test_state_reports_joints_tips_base_and_lift(self) -> None:
        state = self.sim.state()
        rest = rest_q()
        for i, arm in enumerate(ARMS):
            joints = state["joints"][arm]
            self.assertEqual(len(joints), 7)
            np.testing.assert_allclose(joints, rest[7 * i : 7 * i + 7], atol=1e-3)
            self.assertEqual(state["grippers"][arm], 1.0)
            tip = state["tips"][arm]
            self.assertEqual(len(tip["position"]), 3)
            self.assertAlmostEqual(float(np.linalg.norm(tip["quaternion"])), 1.0, 3)
        # The rest pose is mirrored across the torso.
        left, right = (
            state["tips"]["left"]["position"],
            state["tips"]["right"]["position"],
        )
        self.assertAlmostEqual(left[1], -right[1], 3)
        self.assertGreater(left[1], 0.1)
        base = state["base"]
        self.assertAlmostEqual(base["x"], 0.0, 3)
        self.assertAlmostEqual(base["y"], 0.0, 3)
        self.assertAlmostEqual(base["yaw"], 0.0, 3)
        self.assertFalse(base["moving"])
        self.assertEqual(state["lift"], 1.0)
        self.assertFalse(state["moving"])
        self.assertEqual(state["held"], {"left": None, "right": None})

    def test_snapshot_has_the_world_and_the_robot(self) -> None:
        sim = self.sim
        snap = sim.snapshot()
        self.assertEqual(snap["model"], "mobile")
        self.assertEqual(snap["urdf"], sim.info()["urdf"])
        np.testing.assert_allclose(snap["base"], [0.0, 0.0, 0.0, 0.0], atol=1e-6)
        for is_left in (True, False):
            for name in urdf_arm_joint_names(is_left=is_left):
                self.assertIn(name, snap["joints"])
        for name in ("left_finger_1_joint", "right_finger_1_joint", "lift"):
            self.assertIn(name, snap["joints"])
        objects = {o["name"]: o for o in snap["world"]["objects"]}
        self.assertEqual(snap["world"]["name"], "tabletop")
        for name in ("table", "red_block", "green_box", "blue_can", "yellow_tray"):
            self.assertIn(name, objects)
        self.assertTrue(objects["red_block"]["movable"])
        self.assertFalse(objects["table"]["movable"])
        self.assertEqual(snap["carried"], {})
        self.assertFalse(snap["moving"])
        # The page draws the tips in the world frame.
        state = sim.state()
        for arm in ARMS:
            in_world = sim.torso_to_world(state["tips"][arm]["position"])
            np.testing.assert_allclose(snap["tips"][arm], in_world, atol=2e-3)
        self.assertNotIn("world", sim.snapshot(include_world=False))

    # -- arms -------------------------------------------------------------------------

    def test_move_tip_reaches_the_red_block_grasp_point(self) -> None:
        sim = self.sim
        target = _grasp_point(sim, "red_block")
        q = top_down_quaternion(SIDEWAYS)
        reach = sim.check_reach("left", target, q)
        self.assertTrue(reach["reachable"], reach)
        self.assertLess(reach["positionErrorM"], 0.005)
        result = sim.move_tip("left", target, q)
        self.assertTrue(result.ok, result)
        self.assertLess(result.position_error, 0.005)
        tip = sim.tip_pose("left")
        np.testing.assert_allclose(tip.position, target, atol=0.01)
        self.assertLess(_angle_deg(tip.quaternion, q), 2.0)
        self.assertFalse(sim.state()["moving"])
        # The other arm stayed where it was.
        np.testing.assert_allclose(sim.joints("right"), rest_q()[7:], atol=1e-3)

    def test_unreachable_point_is_reported_and_rest_brings_the_arms_back(
        self,
    ) -> None:
        sim = self.sim
        far = np.array([1.5, 0.3, 0.2])
        reach = sim.check_reach("left", far)
        self.assertFalse(reach["reachable"])
        self.assertGreater(reach["positionErrorM"], 0.3)
        self.assertEqual(len(reach["closestPosition"]), 3)
        result = sim.move_tip("left", far)
        self.assertEqual(result.status, "unreachable")
        self.assertFalse(result.ok)
        self.assertGreater(result.position_error, 0.3)
        self.assertIn("out of reach", result.message)
        self.assertEqual(result.to_dict()["status"], "unreachable")
        # The arm went to the closest pose it reaches, not the target.
        self.assertGreater(
            float(np.linalg.norm(sim.tip_pose("left").position - far)), 0.3
        )
        self.assertGreater(
            float(np.max(np.abs(sim.joints("left") - rest_q()[:7]))), 0.1
        )
        back = sim.rest()
        self.assertTrue(back.ok, back)
        joints = np.concatenate([sim.joints("left"), sim.joints("right")])
        np.testing.assert_allclose(joints, rest_q(), atol=1e-3)
        # At rest already: nothing to do.
        again = sim.rest()
        self.assertTrue(again.ok)
        self.assertEqual(again.duration, 0.0)

    def test_bad_arm_commands_raise_robot_errors(self) -> None:
        sim = self.sim
        with self.assertRaisesRegex(RobotError, "3 finite numbers"):
            sim.move_tip("left", [0.3, 0.2])
        with self.assertRaisesRegex(RobotError, "3 finite numbers"):
            sim.check_reach("left", [0.3, math.nan, 0.2])
        with self.assertRaisesRegex(RobotError, "4 finite numbers"):
            sim.move_tip("left", [0.3, 0.2, 0.3], [0.0, 0.0, 1.0])
        with self.assertRaisesRegex(RobotError, "left or right"):
            sim.move_tip("middle", [0.3, 0.2, 0.3])  # type: ignore[arg-type]
        with self.assertRaisesRegex(RobotError, "left or right"):
            sim.set_gripper("both", 0.5)  # type: ignore[arg-type]
        self.assertFalse(sim.state()["moving"])

    def test_stop_flag_and_stop_end_motion(self) -> None:
        sim = self.sim
        sim.cancel.set()
        try:
            with self.assertRaises(Stopped):
                sim.move_tip("left", [0.3, 0.2, 0.3])
            with self.assertRaises(Stopped):
                sim.set_gripper("left", 0.0)
            with self.assertRaises(Stopped):
                sim.capture("overhead")
        finally:
            sim.cancel.clear()
        # Stop halts a running move where it is.
        target = _grasp_point(sim, "red_block")
        q = top_down_quaternion(SIDEWAYS)
        started = sim.move_tip("left", target, q, wait=False)
        self.assertEqual(started.status, "done", started)
        self.assertGreaterEqual(started.duration, 1.0)
        time.sleep(0.25)
        self.assertTrue(sim.controller.executing)
        sim.stop()
        self.assertFalse(sim.controller.executing)
        self.assertEqual(sim.controller.state()["lastExecution"]["status"], "stopped")
        held = sim.joints("left")
        time.sleep(0.2)
        np.testing.assert_allclose(sim.joints("left"), held, atol=1e-6)
        self.assertGreater(
            float(np.linalg.norm(sim.tip_pose("left").position - target)), 0.02
        )

    def test_tilted_grasp_reaches_a_far_block_and_carries_it(self) -> None:
        sim = self.sim
        torso = sim.t_world_torso()[:3, 3]

        def move_block(world: world_lib.WorldSpec) -> None:
            block = world.object("red_block")
            x, y = torso[0] + FAR_SPOT[0], torso[1] + FAR_SPOT[1]
            block.position = (float(x), float(y), block.position[2])

        sim.edit_world(move_block)
        grasp = _grasp_point(sim, "red_block")
        np.testing.assert_allclose(grasp[:2], FAR_SPOT, atol=1e-3)
        above = grasp + [0.0, 0.0, LIFT]
        straight = top_down_quaternion(SIDEWAYS)
        self.assertFalse(sim.check_reach("left", grasp, straight)["reachable"])
        # Lean forward as the starter skill does: 20, then 30 degrees.
        grip = None
        for tilt in (20, 30):
            q = top_down_quaternion(SIDEWAYS, math.radians(tilt))
            if all(sim.check_reach("left", p, q)["reachable"] for p in (grasp, above)):
                grip = (tilt, q)
                break
        self.assertIsNotNone(
            grip, "Neither a 20 nor a 30 degree tilt reaches the block."
        )
        assert grip is not None
        tilt, q = grip

        for point in (above, grasp):
            result = sim.move_tip("left", point, q)
            self.assertTrue(result.ok, result)
        tip = sim.tip_pose("left")
        np.testing.assert_allclose(tip.position, grasp, atol=0.01)
        self.assertLess(_angle_deg(tip.quaternion, q), 2.0)
        # The fingers approach along the tip's -z: forward and down by the tilt.
        approach = -Rotation.from_quat(tip.quaternion).as_matrix()[:, 2]
        lean = math.degrees(math.atan2(approach[0], -approach[2]))
        self.assertAlmostEqual(lean, tilt, delta=2.0)

        sim.set_gripper("left", 0.0)
        self.assertEqual(sim.held(), {"left": "red_block", "right": None})
        # The fingers stop on the 8 cm block.
        self.assertAlmostEqual(sim.gripper("left"), 0.08 / sim.max_opening, delta=0.02)
        result = sim.move_tip("left", above, q)
        self.assertTrue(result.ok, result)
        carried = sim.world_copy().object("red_block")
        self.assertAlmostEqual(carried.position[2], TABLE_TOP + LIFT, delta=0.01)
        snap = sim.snapshot(include_world=False)
        self.assertEqual(snap["held"]["left"], "red_block")
        np.testing.assert_allclose(
            snap["carried"]["red_block"], carried.position, atol=1e-6
        )
        self.assertEqual(sim.object_in_torso("red_block")["heldBy"], "left")

        # Opening lets go: the block drops back onto the table.
        sim.set_gripper("left", 1.0)
        self.assertEqual(sim.held(), {"left": None, "right": None})
        dropped = sim.world_copy().object("red_block")
        self.assertAlmostEqual(dropped.position[2], TABLE_TOP, 3)
        np.testing.assert_allclose(
            dropped.position[:2], carried.position[:2], atol=0.01
        )
        events = sim.drain_events()
        self.assertIn("left gripper grasped red_block", events)
        self.assertTrue(
            any(e.startswith("left gripper released red_block") for e in events)
        )

    # -- sensors ------------------------------------------------------------------------

    def test_cameras_render_color_and_depth(self) -> None:
        sim = self.sim
        for camera in sim.cameras():
            with self.subTest(camera=camera):
                frame = sim.capture(camera)
                w, h = CAMERA_DIMS[camera]
                self.assertEqual(frame.camera, camera)
                self.assertEqual(frame.size, (w, h))
                self.assertEqual(frame.rgb.shape, (h, w, 3))
                self.assertEqual(frame.rgb.dtype, np.uint8)
                self.assertGreater(float(frame.rgb.std()), 5.0)
                self.assertIsNotNone(frame.depth)
                assert frame.depth is not None
                self.assertEqual(frame.depth.shape, (h, w))
                self.assertEqual(frame.depth.dtype, np.float32)
                valid = np.isfinite(frame.depth) & (frame.depth > 0)
                self.assertGreater(float(valid.mean()), 0.5)
                self.assertEqual(len(frame.K), 4)
                assert frame.T_torso_cam is not None
                self.assertEqual(frame.T_torso_cam.shape, (4, 4))
                np.testing.assert_allclose(frame.T_torso_cam[3], [0, 0, 0, 1])
                self.assertTrue(frame.jpeg().startswith(b"\xff\xd8"))
                depth_jpeg = frame.depth_jpeg()
                self.assertIsNotNone(depth_jpeg)
        # The head camera is above the torso, looking forward and down.
        head = sim.capture("overhead").T_torso_cam
        assert head is not None
        self.assertGreater(head[2, 3], 0.5)
        self.assertGreater(head[0, 2], 0.0)
        self.assertLess(head[2, 2], 0.0)
        with self.assertRaisesRegex(RobotError, "No camera named 'top'"):
            sim.capture("top")

    def test_find_color_locates_items_near_their_true_pose(self) -> None:
        sim = self.sim
        frame = sim.capture("overhead")
        for color, name in (("red", "red_block"), ("yellow", "yellow_tray")):
            with self.subTest(color=color):
                blobs = find_color(frame, color)
                self.assertTrue(blobs, f"No {color} blob in the head camera.")
                blob = blobs[0]
                truth = sim.object_in_torso(name)
                center = np.array(truth["centerTorso"])
                np.testing.assert_allclose(
                    blob["pointTorso"][:2], center[:2], atol=0.03
                )
                self.assertAlmostEqual(
                    blob["topZTorso"], truth["topTorso"][2], delta=0.01
                )
                # The item's top projects inside its blob.
                pixel = frame.project(np.array(truth["topTorso"]))
                assert pixel is not None
                x0, y0, x1, y1 = blob["box"]
                self.assertTrue(x0 <= pixel[0] <= x1 and y0 <= pixel[1] <= y1, pixel)
                # The point under the blob's centre is on the item.
                point = frame.point_in_torso(*blob["pixel"])
                np.testing.assert_allclose(point[:2], center[:2], atol=0.03)
        self.assertEqual(find_color(frame, "purple"), [])

    def test_lidar_sees_the_room(self) -> None:
        scan = self.sim.lidar()
        self.assertEqual(scan.points.ndim, 2)
        self.assertEqual(scan.points.shape[1], 3)
        self.assertGreater(len(scan.points), 1000)
        summary = scan.summary()
        self.assertEqual(summary["points"], len(scan.points))
        self.assertEqual(len(summary["nearestBySector"]), 16)
        # The tabletop room is 4 x 4 m around the robot.
        self.assertLess(summary["nearestM"], 3.0)

    # -- worlds ---------------------------------------------------------------------------

    def test_loading_a_builtin_world_swaps_the_objects(self) -> None:
        sim = self.sim
        version = sim.world_version
        for name in ("office", "teleop", "empty"):
            with self.subTest(world=name):
                spec = world_lib.load_world(name)
                sim.set_world(spec)
                self.assertGreater(sim.world_version, version)
                version = sim.world_version
                self.assertEqual(sim.info()["world"], name)
                names = [o.name for o in sim.world.objects]
                self.assertEqual(names, [o.name for o in spec.objects])
                np.testing.assert_allclose(sim.base_pose(), spec.robot_start, atol=1e-9)
                frame = sim.capture("overhead")
                if name == "teleop":
                    # The robot stands at a table with the four items.
                    self.assertIn("red_block", names)
                    blobs = find_color(frame, "red")
                    self.assertTrue(blobs)
                    truth = sim.object_in_torso("red_block")["centerTorso"]
                    np.testing.assert_allclose(
                        blobs[0]["pointTorso"][:2], truth[:2], atol=0.03
                    )
                else:
                    self.assertNotIn("red_block", names)
                    self.assertEqual(find_color(frame, "red"), [])
        self.assertEqual(sim.world.objects, [])

        # Loading a world again resets it.
        sim.set_world(world_lib.load_world("tabletop"))
        sim.edit_world(
            lambda w: setattr(w.object("red_block"), "position", (0.6, 0.0, 0.73))
        )
        sim.set_world(world_lib.load_world("tabletop"))
        np.testing.assert_allclose(
            sim.world.object("red_block").position, (0.55, 0.25, 0.73), atol=1e-9
        )
        np.testing.assert_allclose(sim.base_pose(), (0.0, 0.0, 0.0), atol=1e-9)

    def test_set_world_lets_go_of_a_held_object(self) -> None:
        sim = self.sim
        q = top_down_quaternion(SIDEWAYS)
        self.assertTrue(sim.move_tip("left", _grasp_point(sim, "red_block"), q).ok)
        sim.set_gripper("left", 0.0)
        self.assertEqual(sim.held()["left"], "red_block")
        sim.set_world(world_lib.load_world("tabletop"))
        self.assertEqual(sim.held(), {"left": None, "right": None})
        self.assertEqual(sim.snapshot(include_world=False)["carried"], {})


class SteppedSimTest(_SimCase):
    """A sim without its loop thread (``realtime=False``): waits step it as
    fast as it goes, so base drives and the lift take no wall time."""

    @classmethod
    def start_sim(cls) -> None:
        cls.sim = SimRobot("tabletop", realtime=False)
        cls._undo.append(cls.sim.close)
        cls.sim.start()

    def setUp(self) -> None:
        self.reset_sim()
        self.sim.set_lift(1.0)

    def test_runs_without_a_loop_thread(self) -> None:
        self.assertIsNone(self.sim._thread)  # noqa: SLF001
        self.assertEqual(self.sim.info()["world"], "tabletop")

    def test_go_to_drives_to_a_free_spot(self) -> None:
        sim = self.sim
        out = sim.go_to(0.0, -1.0)
        self.assertEqual(out["status"], "done", out)
        self.assertNotIn("message", out)
        self.assertLessEqual(out["distanceLeftM"], 0.05)
        x, y, yaw = sim.base_pose()
        self.assertAlmostEqual(x, 0.0, delta=0.01)
        self.assertAlmostEqual(y, -1.0, delta=0.05)
        self.assertAlmostEqual(yaw, 0.0, delta=math.radians(2.0))
        self.assertFalse(sim.state()["base"]["moving"])
        # The torso rides on the base.
        self.assertAlmostEqual(sim.t_world_torso()[1, 3], y, delta=1e-3)

    def test_go_to_into_a_wall_is_blocked(self) -> None:
        sim = self.sim
        # The tabletop room's first wall runs along y = -2.
        out = sim.go_to(0.0, -3.5)
        self.assertEqual(out["status"], "blocked", out)
        self.assertEqual(out["message"], "The base bumped into wall 1 and stopped.")
        x, y, _ = sim.base_pose()
        self.assertGreater(y - BASE_HALF[1], -2.0)
        self.assertLess(y, -1.5)
        self.assertAlmostEqual(
            out["distanceLeftM"], math.hypot(x, -3.5 - y), delta=0.01
        )
        self.assertIn("The base bumped into wall 1 and stopped.", sim.drain_events())

    def test_go_to_into_the_table_is_blocked(self) -> None:
        sim = self.sim
        table = sim.world.object("table")
        near_edge = table.position[0] - table.size[0] / 2
        out = sim.go_to(2.0, 0.0)
        self.assertEqual(out["status"], "blocked", out)
        self.assertEqual(out["message"], "The base bumped into table and stopped.")
        x = sim.base_pose()[0]
        self.assertLessEqual(x + BASE_HALF[0], near_edge)
        # Driving on from there bumps it again.
        drive = sim.drive(0.3, 0.0, 0.0, 1.0)
        self.assertEqual(drive["message"], "The base bumped into table and stopped.")
        self.assertLess(drive["movedM"], 0.01)

    def test_driving_turning_and_leaving_an_empty_room(self) -> None:
        sim = self.sim
        sim.set_world(world_lib.load_world("empty"))
        out = sim.go_to(1.0, 0.5, math.pi / 2)
        self.assertEqual(out["status"], "done", out)
        x, y, yaw = sim.base_pose()
        self.assertAlmostEqual(x, 1.0, delta=0.05)
        self.assertAlmostEqual(y, 0.5, delta=0.05)
        self.assertAlmostEqual(yaw, math.pi / 2, delta=math.radians(2.5))
        # Facing +y, forward is +y.
        drive = sim.drive(0.3, 0.0, 0.0, 1.0)
        self.assertNotIn("message", drive)
        self.assertGreater(drive["movedM"], 0.15)
        self.assertGreater(sim.base_pose()[1], y + 0.15)
        # The room's walls are at +-3 m: driving out of it stops at the wall.
        out = sim.go_to(4.5, sim.base_pose()[1])
        self.assertEqual(out["status"], "blocked", out)
        self.assertEqual(out["message"], "The base bumped into wall 2 and stopped.")
        self.assertLess(sim.base_pose()[0], 3.0)

    def test_lift_lowers_and_raises_the_torso(self) -> None:
        sim = self.sim
        z_up = sim.t_world_torso()[2, 3]
        block_up = sim.object_in_torso("red_block")["topTorso"][2]
        out = sim.set_lift(0.5)
        self.assertAlmostEqual(out["raised"], 0.5, delta=0.02)
        self.assertAlmostEqual(sim.state()["lift"], 0.5, delta=0.02)
        drop = z_up - sim.t_world_torso()[2, 3]
        self.assertGreater(drop, 0.05)
        # The table comes up by as much in the torso frame.
        block_half = sim.object_in_torso("red_block")["topTorso"][2]
        self.assertAlmostEqual(block_half - block_up, drop, delta=1e-3)
        out = sim.set_lift(1.0)
        self.assertAlmostEqual(out["raised"], 1.0, delta=0.02)
        self.assertAlmostEqual(sim.t_world_torso()[2, 3], z_up, delta=0.02)

    def test_move_joints_lands_on_the_joint_angles(self) -> None:
        sim = self.sim
        target = rest_q()[:7].astype(float) + np.array(
            [0.3, 0.2, 0.0, 0.3, 0.0, 0.0, 0.0]
        )
        # In the tabletop world these angles put the forearm into the table.
        result = sim.move_joints("left", target)
        self.assertEqual(result.status, "unreachable", result)
        self.assertIn("something in the world", result.message)
        sim.set_world(world_lib.load_world("empty"))
        result = sim.move_joints("left", target)
        self.assertTrue(result.ok, result)
        np.testing.assert_allclose(sim.joints("left"), target, atol=0.02)

    def test_move_joints_stops_short_of_the_body(self) -> None:
        # These angles put the forearm about 5 cm into the body.
        sim = self.sim
        target = np.array([-0.5, 0.3, 0.4, 1.2, 0.0, 0.3, 0.0])
        result = sim.move_joints("left", target)
        self.assertEqual(result.status, "unreachable", result)
        self.assertIn("stops short", result.message)
        planner = sim.controller.planner
        assert planner is not None
        q = rest_q().astype(float)
        q[:7] = sim.joints("left")
        kin = planner.kinematics
        self.assertGreater(float(np.min(kin.clearances(q) - kin.floors)), -0.005)

    def test_move_joints_refuses_angles_outside_the_limits(self) -> None:
        with self.assertRaisesRegex(RobotError, "outside the joint limits"):
            self.sim.move_joints("left", [10.0, 0, 0, 0, 0, 0, 0])

    def test_arm_moves_go_around_the_table(self) -> None:
        # From rest, the straight way to above the red block swings the
        # forearm through the table's edge.
        sim = self.sim
        planner = sim.controller.planner
        assert planner is not None
        kin = planner.kinematics
        room = sim.room_obstacles()
        self.assertIn("table", room.names)
        self.assertIn("floor", room.names)
        samples: list[np.ndarray] = []
        step = sim.step

        def record(dt: float | None = None) -> None:
            step(dt)
            left, right = sim._q()  # noqa: SLF001
            samples.append(np.concatenate([left[:7], right[:7]]))

        sim.step = record  # type: ignore[method-assign]
        self.addCleanup(lambda: delattr(sim, "step"))
        quat = top_down_quaternion(SIDEWAYS, math.radians(20))
        above = _grasp_point(sim, "red_block") + [0.0, 0.0, LIFT]
        result = sim.move_tip("left", above.tolist(), quat)
        self.assertTrue(result.ok, result)
        self.assertTrue(sim.rest().ok)
        self.assertGreater(len(samples), 100)
        for q in samples:
            self.assertEqual(kin.obstacle_hits(q, "left", room, margin=-0.002), [])

    def test_a_target_inside_the_table_is_reported(self) -> None:
        sim = self.sim
        quat = top_down_quaternion(SIDEWAYS, math.radians(20))
        inside = _grasp_point(sim, "red_block") - [0.0, 0.0, 0.2]
        out = sim.check_reach("left", inside.tolist(), quat)
        self.assertFalse(out["reachable"])
        self.assertIn("table", out["blockedBy"])
        result = sim.move_tip("left", inside.tolist(), quat)
        self.assertEqual(result.status, "unreachable", result)
        self.assertIn("into the table", result.message)
        planner = sim.controller.planner
        assert planner is not None
        q = np.concatenate([sim.joints("left"), sim.joints("right")])
        self.assertEqual(
            planner.kinematics.obstacle_hits(
                q, "left", sim.room_obstacles(), margin=-0.002
            ),
            [],
        )


class AgentToolsSimTest(_SimCase):
    """The built-in tools end to end, from the registry ``AgentManager``
    builds, against the simulator it starts."""

    manager: Any

    @classmethod
    def start_sim(cls) -> None:
        from almond_axol.agent.manager import AgentManager

        cls.manager = AgentManager(load_plugins=False)
        cls._undo.append(cls.manager.close)
        cls.sim = cls.manager.sim()

    def setUp(self) -> None:
        self.reset_sim()
        self.ctx = ToolContext(
            robot=self.sim,
            mode="sim",
            session_id="test-sim",
            registry=self.manager.registry,
            services=dict(self.manager.services),
        )

    def run_tool(
        self, name: str, args: dict[str, Any] | None = None, *, ok: bool = True
    ) -> ToolOutput:
        out = self.manager.registry.run(name, args or {}, self.ctx)
        if ok:
            self.assertFalse(out.is_error, f"{name} failed: {out.summary()}")
        else:
            self.assertTrue(out.is_error, f"{name} should have failed: {out.summary()}")
        return out

    def test_manager_starts_the_default_sim(self) -> None:
        self.assertEqual(self.manager.plugin_errors, [])
        status = self.manager.sim_status()
        self.assertTrue(status["running"])
        self.assertFalse(status["starting"])
        self.assertIsNone(status["error"])
        self.assertEqual(status["config"]["model"], "mobile")
        self.assertEqual(status["info"]["model"], "mobile")
        self.assertEqual(status["info"]["world"], "tabletop")
        names = {t.name for t in self.manager.registry.tools("sim")}
        for name in (
            "robot_info",
            "arm_move_to",
            "arm_check_reach",
            "base_go_to",
            "camera_capture",
            "camera_find_color",
            "sim_object_pose",
            "sim_world",
            "python_run",
            "skill_run",
        ):
            self.assertIn(name, names)
        info = self.run_tool("robot_info").data
        self.assertEqual(info["mode"], "sim")
        self.assertEqual(info["cameras"], ["overhead", "left_arm", "right_arm"])
        self.assertIn("Torso frame", info["frames"])
        state = self.run_tool("robot_state").data
        self.assertEqual(len(state["joints"]["left"]), 7)
        self.assertEqual(state["held"], {"left": None, "right": None})

    def test_sim_tools_are_refused_in_robot_mode(self) -> None:
        ctx = ToolContext(robot=self.sim, mode="robot")
        out = self.manager.registry.run("sim_world", {}, ctx)
        self.assertTrue(out.is_error)
        self.assertIn("not available in robot mode", out.summary())

    def test_bad_tool_input_is_reported(self) -> None:
        out = self.run_tool(
            "arm_move_to",
            {
                "arm": "left",
                "position": [0.4, 0.2, 0.4],
                "orientation": "top_down",
                "tilt_deg": 90,
            },
            ok=False,
        )
        self.assertIn("Invalid input for arm_move_to", out.summary())
        self.assertIn("tilt_deg", out.summary())
        out = self.run_tool(
            "arm_move_to", {"arm": "left", "position": [0.4, 0.2]}, ok=False
        )
        self.assertIn("position needs 3 finite numbers", out.summary())
        out = self.run_tool("camera_capture", {"camera": "top"}, ok=False)
        self.assertIn("No camera named 'top'", out.summary())
        out = self.run_tool("camera_find_color", {}, ok=False)
        self.assertIn("Give a color name or rgb", out.summary())
        self.assertFalse(self.sim.state()["moving"])

    def test_sim_world_and_object_pose(self) -> None:
        world = self.run_tool("sim_world").data
        names = [o["name"] for o in world["objects"]]
        for name in ("table", "red_block", "yellow_tray"):
            self.assertIn(name, names)
        self.assertEqual(world["base"], [0.0, 0.0, 0.0])
        self.assertEqual(world["held"], {"left": None, "right": None})
        self.assertEqual(len(world["torsoInWorld"]), 3)
        red = self.run_tool("sim_object_pose", {"name": "red_block"}).data
        center = self.sim.world_to_torso(self.sim.world.object("red_block").center)
        np.testing.assert_allclose(red["centerTorso"], center, atol=1e-3)
        self.assertAlmostEqual(red["topTorso"][2] - red["centerTorso"][2], 0.04, 3)
        self.assertIsNone(red["heldBy"])
        out = self.run_tool("sim_object_pose", {"name": "purple_cup"}, ok=False)
        self.assertIn("No object named 'purple_cup'", out.summary())
        self.assertIn("red_block", out.summary())

    def test_camera_capture_and_find_color(self) -> None:
        out = self.run_tool("camera_capture", {"camera": "overhead", "depth": True})
        self.assertEqual(out.data["width"], 640)
        self.assertEqual(out.data["height"], 400)
        self.assertTrue(out.data["depth"])
        self.assertEqual(len(out.data["cameraPositionTorso"]), 3)
        images = [b for b in out.content if b["type"] == "image"]
        self.assertEqual(len(images), 2)
        for image in images:
            self.assertEqual(image["source"]["media_type"], "image/jpeg")
            self.assertTrue(
                base64.b64decode(image["source"]["data"]).startswith(b"\xff\xd8")
            )
        self.assertIn("Depth", out.summary())

        blobs = self.run_tool("camera_find_color", {"color": "red"}).data["blobs"]
        self.assertTrue(blobs)
        truth = self.run_tool("sim_object_pose", {"name": "red_block"}).data
        np.testing.assert_allclose(
            blobs[0]["pointTorso"][:2], truth["centerTorso"][:2], atol=0.03
        )
        self.assertAlmostEqual(blobs[0]["topZTorso"], truth["topTorso"][2], delta=0.01)
        u, v = blobs[0]["pixel"]
        points = self.run_tool(
            "camera_point",
            {
                "camera": "overhead",
                "points": [{"u": u, "v": v, "label": "red"}, {"u": 5000, "v": 10}],
            },
        ).data["points"]
        np.testing.assert_allclose(
            points[0]["pointTorso"][:2], truth["centerTorso"][:2], atol=0.03
        )
        self.assertIn("outside", points[1]["error"])
        self.assertEqual(
            self.run_tool("camera_find_color", {"color": "purple"}).data["blobs"], []
        )

    def test_check_reach_and_move_with_tilt(self) -> None:
        torso = self.sim.t_world_torso()[:3, 3]
        x, y = torso[0] + FAR_SPOT[0], torso[1] + FAR_SPOT[1]
        self.run_tool(
            "sim_move_object", {"name": "red_block", "position": [float(x), float(y)]}
        )
        top = self.run_tool("sim_object_pose", {"name": "red_block"}).data["topTorso"]
        self.assertAlmostEqual(
            top[2], self.sim.world_to_torso([x, y, TABLE_TOP + 0.08])[2], 3
        )
        grasp = [top[0], top[1], top[2] - 0.02]
        reach = {"arm": "left", "position": grasp, "top_down": True, "yaw_deg": 90}
        self.assertFalse(self.run_tool("arm_check_reach", reach).data["reachable"])
        for tilt in (20, 30):
            out = self.run_tool("arm_check_reach", {**reach, "tilt_deg": tilt}).data
            self.assertTrue(out["reachable"], (tilt, out))

        move = {
            "arm": "left",
            "position": grasp,
            "orientation": "top_down",
            "yaw_deg": 90,
        }
        moved = self.run_tool("arm_move_to", {**move, "tilt_deg": 20}).data
        self.assertEqual(moved["status"], "done", moved)
        self.assertLess(moved["positionErrorM"], 0.005)
        np.testing.assert_allclose(moved["tip"]["position"], grasp, atol=0.01)
        self.assertEqual(moved["held"], {"left": None, "right": None})
        grip = self.run_tool("gripper_set", {"arm": "left", "opening": 0.0}).data
        self.assertEqual(grip["holding"], "red_block")
        lifted = self.run_tool("arm_move_by", {"arm": "left", "dz": LIFT}).data
        self.assertEqual(lifted["status"], "done", lifted)
        self.assertEqual(lifted["held"]["left"], "red_block")
        raised = self.run_tool("sim_object_pose", {"name": "red_block"}).data
        self.assertAlmostEqual(raised["topTorso"][2], top[2] + LIFT, delta=0.01)
        self.assertEqual(raised["heldBy"], "left")
        grip = self.run_tool("gripper_set", {"arm": "left", "opening": 1.0}).data
        self.assertIsNone(grip["holding"])
        rest = self.run_tool("arms_rest").data
        self.assertEqual(rest["status"], "done", rest)
        dropped = self.run_tool("sim_object_pose", {"name": "red_block"}).data
        self.assertAlmostEqual(dropped["topTorso"][2], top[2], delta=0.005)

    def test_world_editing_tools_show_up_in_the_camera(self) -> None:
        torso = self.sim.t_world_torso()[:3, 3]
        added = self.run_tool(
            "sim_add_object",
            {
                "name": "purple_cup",
                "size": [0.06, 0.06, 0.1],
                "position": [float(torso[0] + 0.45), float(torso[1])],
                "color": "purple",
            },
        ).data
        self.assertAlmostEqual(added["top"], TABLE_TOP + 0.1, 3)
        blobs = self.run_tool("camera_find_color", {"color": "purple"}).data["blobs"]
        self.assertTrue(blobs, "The new object is not in the head camera.")
        truth = self.run_tool("sim_object_pose", {"name": "purple_cup"}).data
        np.testing.assert_allclose(
            blobs[0]["pointTorso"][:2], truth["centerTorso"][:2], atol=0.03
        )

        tray = self.sim.world.object("yellow_tray")
        moved = self.run_tool(
            "sim_move_object", {"name": "purple_cup", "on": "yellow_tray"}
        ).data
        np.testing.assert_allclose(moved["center"][:2], tray.position[:2], atol=1e-3)
        self.assertAlmostEqual(moved["top"], tray.top + 0.1, 3)
        out = self.run_tool(
            "sim_add_object",
            {"name": "purple_cup", "size": [0.05] * 3, "on": "table"},
            ok=False,
        )
        self.assertIn("already in the world", out.summary())
        self.assertEqual(
            self.run_tool("sim_remove_object", {"name": "purple_cup"}).summary(),
            "Removed purple_cup.",
        )
        self.assertEqual(
            self.run_tool("camera_find_color", {"color": "purple"}).data["blobs"], []
        )

    def test_world_load_and_save_tools(self) -> None:
        office = self.run_tool("sim_load_world", {"name": "office"}).data
        names = {o["name"] for o in office["objects"]}
        self.assertIn("cabinet", names)
        self.assertNotIn("red_block", names)
        self.assertEqual(self.sim.info()["world"], "office")
        base = self.run_tool("sim_world").data["base"]
        start = office["robotStart"]
        np.testing.assert_allclose(
            base, [start[0], start[1], math.degrees(start[2])], atol=1e-3
        )
        out = self.run_tool("sim_load_world", {"name": "nowhere"}, ok=False)
        self.assertIn("nowhere", out.summary())
        self.assertEqual(self.sim.info()["world"], "office")

        tabletop = self.run_tool("sim_load_world", {"name": "tabletop"}).data
        self.assertIn("red_block", {o["name"] for o in tabletop["objects"]})
        self.run_tool("sim_move_object", {"name": "red_block", "on": "yellow_tray"})
        saved = self.run_tool(
            "sim_save_world",
            {"name": "red_on_tray", "description": "Red block on the tray."},
        )
        self.assertEqual(saved.summary(), "Saved the world as red_on_tray.")
        self.assertTrue(
            (Path(self.home) / "agent" / "worlds" / "red_on_tray.json").is_file()
        )
        listed = {w["name"]: w for w in self.run_tool("worlds_list").data}
        self.assertEqual(listed["red_on_tray"]["source"], "custom")
        self.assertEqual(listed["tabletop"]["source"], "builtin")
        out = self.run_tool("sim_save_world", {"name": "tabletop"}, ok=False)
        self.assertIn("built-in world", out.summary())

        self.run_tool("sim_load_world", {"name": "tabletop"})
        self.assertAlmostEqual(
            self.sim.world.object("red_block").position[2], TABLE_TOP, 6
        )
        self.run_tool("sim_load_world", {"name": "red_on_tray"})
        self.assertEqual(self.sim.info()["world"], "red_on_tray")
        tray = self.sim.world.object("yellow_tray")
        self.assertAlmostEqual(
            self.sim.world.object("red_block").position[2], tray.top, 6
        )

    def test_base_tools_report_a_bump(self) -> None:
        out = self.run_tool("base_go_to", {"x": 2.0, "y": 0.0}).data
        self.assertEqual(out["status"], "blocked", out)
        self.assertEqual(out["message"], "The base bumped into table and stopped.")
        self.assertLess(out["pose"][0], 0.1)
        moved = self.run_tool("base_move", {"left": -0.5}).data
        self.assertEqual(moved["status"], "done", moved)
        self.assertAlmostEqual(moved["pose"][1], -0.5, delta=0.05)
        placed = self.run_tool(
            "sim_set_robot_pose", {"x": 0.0, "y": 0.0, "yaw_deg": 0.0}
        )
        self.assertIn("(0.00, 0.00)", placed.summary())
        np.testing.assert_allclose(self.sim.base_pose(), (0.0, 0.0, 0.0), atol=1e-9)

    def test_python_run_uses_the_robot_sdk(self) -> None:
        code = (
            "frame = robot.capture('overhead')\n"
            "blobs = find_color(frame, 'red')\n"
            "print('blobs', len(blobs))\n"
            "show(robot.capture('left_arm'))\n"
            "q = top_down(math.pi / 2, math.radians(20))\n"
            "robot.check_reach('left', blobs[0]['pointTorso'], q)['reachable']\n"
        )
        out = self.run_tool("python_run", {"code": code})
        self.assertTrue(out.data["ok"])
        self.assertIn("blobs 1", out.summary())
        self.assertIn("Result: True", out.summary())
        self.assertEqual(sum(1 for b in out.content if b["type"] == "image"), 1)
        out = self.run_tool(
            "python_run", {"code": "robot.move_tip('left', [0.4, 0.2])"}, ok=False
        )
        self.assertFalse(out.data["ok"])
        self.assertIn("RobotError", out.summary())
        self.assertIn("3 finite numbers", out.summary())
        self.assertFalse(self.sim.cancel.is_set())

    @unittest.skipIf(SKIP_SLOW, "AXOL_SKIP_SLOW_SIM_TESTS is set")
    def test_skill_run_pick_and_place_color_puts_red_on_the_tray(self) -> None:
        started = time.monotonic()
        out = self.run_tool(
            "skill_run",
            {
                "name": "pick_and_place_color",
                "args": {"item": "red", "target": "yellow"},
                "timeout_s": 90,
            },
        )
        elapsed = time.monotonic() - started
        self.assertTrue(out.data["ok"], out.summary())
        self.assertLess(elapsed, 90.0)
        self.assertIn("placed_on", out.summary())
        world = self.sim.world_copy()
        red, tray = world.object("red_block"), world.object("yellow_tray")
        self.assertAlmostEqual(red.position[2], tray.top, 3)
        lo, hi = tray.bounds()
        self.assertTrue(lo[0] <= red.position[0] <= hi[0], red.position)
        self.assertTrue(lo[1] <= red.position[1] <= hi[1], red.position)
        self.assertEqual(self.sim.held(), {"left": None, "right": None})
        joints = np.concatenate([self.sim.joints("left"), self.sim.joints("right")])
        np.testing.assert_allclose(joints, rest_q(), atol=1e-3)
        skills = {s["name"]: s for s in self.run_tool("skill_list").data}
        record = skills["pick_and_place_color"]
        self.assertEqual(record["runs"], {"sim": 1})
        self.assertEqual(record["worked"], {"sim": 1})
        self.assertTrue(record["lastRun"]["ok"])
        self.assertEqual(record["lastRun"]["mode"], "sim")


if __name__ == "__main__":
    unittest.main()
