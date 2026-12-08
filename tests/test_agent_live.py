"""The agent's real robot (:mod:`almond_axol.agent.live`), without hardware.

The robot is lent by a fake ``robot_hardware`` service and driven by a real
jog session on the simulated arms (:class:`~almond_axol.jog.backends.SimBackend`)
with the real arm planner. The head camera's depth comes from the sim's
tabletop world, so obstacle avoidance runs on a realistic picture.
"""

from __future__ import annotations

import threading
import time
import unittest
from types import SimpleNamespace
from typing import Any
from unittest import mock

import numpy as np

from almond_axol.agent import live as live_mod
from almond_axol.agent.hardware import HEAD_CAMERA, OFF, ON, RobotDriver
from almond_axol.agent.live import (
    BLIND,
    IDLE,
    IS_OFF,
    NO_HARDWARE,
    TURNING_ON,
    LiveRobot,
    _BaseGuard,
)
from almond_axol.agent.robot import RobotError, Stopped, top_down_quaternion

_SHARED: dict[str, Any] = {}


def setUpModule() -> None:
    from almond_axol.agent.sim import SimRobot

    sim = SimRobot("tabletop", realtime=False)
    sim.start()
    _SHARED["sim"] = sim
    _SHARED["planner"] = sim.controller.planner
    _SHARED["frame"] = sim.capture(HEAD_CAMERA)
    table = sim.world.object("table")
    top = np.append(np.asarray(table.position, float), 1.0)
    top[2] += table.size[2]  # the position is the table's base
    _SHARED["table_top"] = float((np.linalg.inv(sim.t_world_torso()) @ top)[2])


def tearDownModule() -> None:
    sim = _SHARED.pop("sim", None)
    if sim is not None:
        sim.close()


def _planner() -> Any:
    return _SHARED["planner"]


def _wait(predicate: Any, timeout: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


class FakeHardware:
    """The control panel's ``robot_hardware`` service."""

    def __init__(
        self,
        *,
        busy: str | None = None,
        refuse: str | None = None,
        release_message: str | None = None,
    ) -> None:
        self.busy_text = busy
        self.refuse = refuse
        self.release_message = release_message
        self.claims = 0
        self.released: list[bool] = []
        self.on_lost: Any = None

    def busy(self) -> str | None:
        return self.busy_text

    def claim(self, on_lost: Any) -> tuple[Any, Any]:
        if self.refuse:
            raise RuntimeError(self.refuse)
        self.claims += 1
        self.on_lost = on_lost
        return object(), SimpleNamespace(cameras={HEAD_CAMERA: {}})

    def release(self, hold: Any, *, cleanup_uncertain: bool = False) -> str | None:
        self.released.append(cleanup_uncertain)
        return self.release_message


class FakeCameras:
    """The cameras set to stream, with the sim's head camera picture."""

    def __init__(self, frame: Any = None, depth_error: str | None = None) -> None:
        self.slots = [HEAD_CAMERA]
        self.opened = True
        self.error = None
        self.frame = frame
        self.no_depth = depth_error
        self.reads = 0
        self.closed = False

    def wait(self, timeout: float = 0.0, cancel: Any = None) -> None:
        return None

    def depth_error(self, slot: str) -> str | None:
        if slot != HEAD_CAMERA:
            return f"The {slot} camera gives no depth."
        return self.no_depth

    def read_depth(self, slot: str, cancel: Any = None) -> Any:
        self.reads += 1
        if self.no_depth:
            raise RobotError(self.no_depth)
        frame = self.frame
        return np.array(frame.depth, copy=True), frame.rgb, frame.K

    def preview(self) -> Any:
        return None

    def close(self) -> None:
        self.closed = True


class FakePoser:
    """Poses the head camera where the sim's head camera is."""

    def __init__(self, T_torso_cam: np.ndarray) -> None:
        self.T = np.asarray(T_torso_cam, float)

    def has_link(self, link: str) -> bool:
        return True

    def base_from(self, link: str, *_: Any) -> np.ndarray:
        return self.T if link == live_mod.CAMERA_LINKS[HEAD_CAMERA] else np.eye(4)

    def robot_mask(self, depth: np.ndarray, *_: Any, **__: Any) -> np.ndarray:
        return np.zeros(depth.shape, bool)


def _session(cfg: Any, planner_gate: threading.Event | None = None) -> Any:
    from almond_axol.jog.backends import SimBackend
    from almond_axol.jog.session import JogSession

    def planner() -> Any:
        if planner_gate is not None:
            planner_gate.wait(10)
        return _planner()

    return JogSession(SimBackend("mobile"), planner, rate=200.0)


def _robot(
    hardware: FakeHardware | None = None,
    *,
    cameras: FakeCameras | None = None,
    session_factory: Any = _session,
    **kwargs: Any,
) -> LiveRobot:
    hardware = hardware or FakeHardware()
    driver = RobotDriver(
        hardware,
        session_factory=session_factory,
        cameras_factory=(lambda cfg: cameras) if cameras is not None else None,
        realtime=False,
    )
    kwargs.setdefault("poser", FakePoser(_SHARED["frame"].T_torso_cam))
    robot = LiveRobot(driver=driver, **kwargs)
    return robot


class _LiveCase(unittest.TestCase):
    def turn_on(self, robot: LiveRobot, **kwargs: Any) -> dict[str, Any]:
        self.addCleanup(robot.release)
        return robot.enable(**kwargs)


class OnOffTest(_LiveCase):
    def test_the_robot_starts_off_and_says_how_to_turn_it_on(self) -> None:
        hardware = FakeHardware()
        robot = _robot(hardware)
        self.assertEqual(robot.status(), {"on": False, "state": OFF, "message": IDLE})
        self.assertFalse(robot.state()["on"])
        info = robot.info()
        self.assertFalse(info["on"])
        self.assertEqual(info["message"], IS_OFF)
        with self.assertRaises(RobotError) as caught:
            robot.move_tip("left", [0.4, 0.2, 0.1])
        self.assertEqual(str(caught.exception), IS_OFF)
        self.assertEqual(hardware.claims, 0)

    def test_turning_on_holds_the_arms_and_turning_off_gives_the_robot_back(
        self,
    ) -> None:
        hardware = FakeHardware()
        cameras = FakeCameras(_SHARED["frame"])
        robot = _robot(hardware, cameras=cameras)
        notes: list[str] = []
        status = self.turn_on(robot, notify=notes.append)
        self.assertEqual(notes, [TURNING_ON])
        self.assertTrue(status["on"])
        self.assertEqual(status["state"], ON)
        self.assertTrue(status["arms"])
        self.assertTrue(status["base"])
        self.assertEqual(
            status["cameras"], {"open": True, "error": None, "depth": True}
        )
        self.assertEqual(hardware.claims, 1)
        state = robot.state()
        self.assertTrue(state["on"])
        self.assertEqual(len(state["joints"]["left"]), 7)
        self.assertEqual(robot.cameras(), [HEAD_CAMERA])

        # Turning on again keeps the same robot.
        robot.enable()
        self.assertEqual(hardware.claims, 1)

        status = robot.disable()
        self.assertFalse(status["on"])
        self.assertEqual(status["message"], IDLE)
        self.assertEqual(hardware.released, [False])
        self.assertTrue(cameras.closed)
        with self.assertRaises(RobotError):
            robot.rest()

    def test_without_the_control_panel_there_is_nothing_to_turn_on(self) -> None:
        robot = LiveRobot()
        self.assertEqual(robot.status()["message"], NO_HARDWARE)
        with self.assertRaises(RobotError) as caught:
            robot.enable()
        self.assertEqual(str(caught.exception), NO_HARDWARE)

    def test_a_refused_claim_says_why(self) -> None:
        hardware = FakeHardware(refuse="Teleop is running. Stop it, then try again.")
        robot = _robot(hardware)
        with self.assertRaises(RobotError) as caught:
            robot.enable()
        self.assertEqual(
            str(caught.exception), "Teleop is running. Stop it, then try again."
        )
        status = robot.status()
        self.assertFalse(status["on"])
        self.assertEqual(status["error"], "Teleop is running. Stop it, then try again.")
        self.assertEqual(hardware.released, [])
        # Tools name the reason too.
        with self.assertRaises(RobotError) as caught:
            robot.rest()
        self.assertTrue(str(caught.exception).endswith(IS_OFF))
        self.assertIn("Teleop is running", str(caught.exception))

    def test_what_keeps_the_robot_from_turning_on_shows_while_it_is_off(
        self,
    ) -> None:
        robot = _robot(FakeHardware(busy="Calibrate is running."))
        status = robot.status()
        self.assertEqual(status["busy"], "Calibrate is running.")
        self.assertEqual(status["message"], "Calibrate is running.")

    def test_stop_while_turning_on_gives_the_robot_back(self) -> None:
        hardware = FakeHardware()
        gate = threading.Event()
        self.addCleanup(gate.set)
        robot = _robot(
            hardware, session_factory=lambda cfg: _session(cfg, planner_gate=gate)
        )
        cancel = threading.Event()
        threading.Timer(0.3, cancel.set).start()
        with self.assertRaises(Stopped):
            robot.enable(cancel=cancel)
        self.assertTrue(_wait(lambda: robot.driver.state == OFF))
        self.assertEqual(hardware.released, [False])
        self.assertNotIn("error", robot.status())

    def test_a_motor_power_loss_turns_the_robot_off(self) -> None:
        hardware = FakeHardware()
        robot = _robot(hardware)
        self.turn_on(robot)
        hardware.on_lost("The arms lost motor power.")
        self.assertTrue(_wait(lambda: robot.driver.state == OFF))
        status = robot.status()
        self.assertEqual(
            status["error"], "The arms lost motor power. The robot turned off."
        )
        self.assertEqual(hardware.released, [False])
        with self.assertRaises(RobotError) as caught:
            robot.move_joints("left", [0.0] * 7)
        self.assertEqual(
            str(caught.exception),
            f"The arms lost motor power. The robot turned off. {IS_OFF}",
        )

    def test_motors_not_shown_off_keep_the_robot_reserved(self) -> None:
        message = "The motors may still be on. Power-cycle the robot."
        robot = _robot(FakeHardware(release_message=message))
        robot.enable()
        with self.assertRaises(RobotError) as caught:
            robot.disable()
        self.assertEqual(str(caught.exception), message)
        self.assertEqual(robot.status()["error"], message)

    def test_a_robot_nobody_uses_turns_off(self) -> None:
        in_use = [True]
        hardware = FakeHardware()
        robot = _robot(hardware, in_use=lambda: in_use[0], idle_off_s=0.2)
        with mock.patch.object(live_mod, "IDLE_CHECK_S", 0.05):
            self.turn_on(robot)
            # A chat using it keeps it on.
            time.sleep(0.5)
            self.assertTrue(robot.is_on())
            in_use[0] = False
            self.assertTrue(_wait(lambda: robot.driver.state == OFF))
        self.assertEqual(hardware.released, [False])


class ObstacleTest(_LiveCase):
    """Arm moves avoid what the head camera sees."""

    def setUp(self) -> None:
        self.cameras = FakeCameras(_SHARED["frame"])
        self.robot = _robot(cameras=self.cameras)
        self.turn_on(self.robot)
        self.boxes = self.robot.scene_obstacles()
        self.table = next(b for b in self.boxes if b.name == "table")
        self.top = float(self.table.centre[2] + self.table.half[2])

    def controller(self) -> Any:
        return self.robot.driver.session.controller

    def test_the_head_camera_finds_the_table_and_what_stands_on_it(self) -> None:
        kinds = {b.kind for b in self.boxes}
        self.assertIn("surface", kinds)
        self.assertIn("object", kinds)
        self.assertAlmostEqual(self.top, _SHARED["table_top"], delta=0.02)
        objects = [b for b in self.boxes if b.kind == "object"]
        for box in objects:
            self.assertGreater(box.centre[2] + box.half[2], self.top)
        self.assertIsNotNone(self.robot.scene_frame().depth)

    def test_a_move_into_the_table_comes_back_blocked(self) -> None:
        target = np.array([0.45, 0.1, self.top - 0.04])
        self.assertTrue(self.table.contains(target))
        quat = top_down_quaternion()
        reach = self.robot.check_reach("left", target, quat)
        self.assertFalse(reach["reachable"])
        self.assertIn("table", reach["blockedBy"])
        result = self.robot.move_tip("left", target, quat)
        self.assertEqual(result.status, "unreachable")
        self.assertIn("inside table", result.message)
        # The arm stops at the closest pose clear of the table.
        tip = self.robot.tip_pose("left").position
        self.assertFalse(self.table.contains(tip))

    def test_a_move_above_the_table_goes_around_what_it_sees(self) -> None:
        target = np.array([0.45, 0.2, self.top + 0.15])
        result = self.robot.move_tip("left", target, top_down_quaternion())
        self.assertEqual(result.status, "done", result.message)
        names = self.controller().obstacles.names
        self.assertIn("table", names)
        tip = self.robot.tip_pose("left").position
        self.assertLess(float(np.linalg.norm(tip - target)), 0.02)

    def test_an_object_the_gripper_reaches_into_is_not_an_obstacle(self) -> None:
        box = next(b for b in self.boxes if b.kind == "object")
        target = box.centre + np.array([0.0, 0.0, box.half[2] - 0.02])
        self.robot.check_reach("left", target, top_down_quaternion())
        names = self.controller().obstacles.names
        self.assertNotIn(box.name, names)
        self.assertIn("table", names)

    def test_without_depth_a_move_avoids_only_the_robot_and_says_so(self) -> None:
        self.robot._scene = None  # noqa: SLF001 - no earlier look to reuse
        self.cameras.no_depth = "The overhead camera's depth is not ready yet."
        result = self.robot.rest()
        self.assertEqual(result.status, "done")
        self.assertEqual(
            result.message,
            BLIND.format(reason="The overhead camera's depth is not ready yet."),
        )
        self.assertIsNone(self.controller().obstacles)

    def test_a_recent_look_is_reused_when_the_camera_cannot_look(self) -> None:
        self.cameras.no_depth = "No depth came from the overhead camera. Try again."
        reach = self.robot.check_reach(
            "left", [0.45, 0.2, self.top + 0.15], top_down_quaternion()
        )
        self.assertIn("used the last look", reach["note"])
        self.assertIn("table", self.controller().obstacles.names)


class FakeHub:
    """The control panel's lidar hub, with a fixed scan (base frame)."""

    def __init__(self, scan: np.ndarray | None) -> None:
        self.scan = scan
        self.subscribed = 0
        self.unsubscribed = 0

    def subscribe_internal(self, *, map: bool = True) -> object:
        self.subscribed += 1
        return object()

    def unsubscribe(self, sub: Any) -> None:
        self.unsubscribed += 1

    def last_scan(self, max_age: float = 0.5) -> np.ndarray | None:
        return self.scan

    def latest_scan(self, timeout: float = 3.0) -> np.ndarray | None:
        return self.scan


def _wall(x: float) -> np.ndarray:
    """A wall across the way at ``x`` m in front of the base."""
    ys, zs = np.meshgrid(np.linspace(-0.5, 0.5, 21), np.linspace(0.1, 0.6, 6))
    return np.column_stack([np.full(ys.size, x), ys.ravel(), zs.ravel()])


class BaseGuardTest(_LiveCase):
    def test_without_a_lidar_the_move_says_nothing_watched(self) -> None:
        with _BaseGuard(None, threading.Event()) as guard:
            self.assertIsNone(guard.check(0.3, 0.0))
        self.assertIn("no lidar", guard.note)

    def test_something_in_the_way_stops_the_base(self) -> None:
        hub = FakeHub(_wall(0.5))
        with _BaseGuard(hub, threading.Event()) as guard:
            blocked = guard.check(0.3, 0.0)
            # Driving away from it is fine.
            self.assertIsNone(guard.check(-0.3, 0.0))
        self.assertIsNotNone(blocked)
        self.assertIn("in the way, so the base stopped", blocked)
        self.assertIsNone(guard.note)
        self.assertEqual((hub.subscribed, hub.unsubscribed), (1, 1))

    def test_no_scan_keeps_the_base_still(self) -> None:
        hub = FakeHub(None)
        with self.assertRaises(RobotError) as caught:
            _BaseGuard(hub, threading.Event()).__enter__()
        self.assertIn("No scan came from the lidar", str(caught.exception))
        self.assertEqual(hub.unsubscribed, 1)
        cancel = threading.Event()
        cancel.set()
        with self.assertRaises(Stopped):
            _BaseGuard(hub, cancel).__enter__()
        self.assertEqual(hub.unsubscribed, 2)

    def test_a_drive_toward_a_wall_comes_back_blocked(self) -> None:
        hub = FakeHub(_wall(0.5))
        robot = _robot(lidar_hub=hub, lidar_present=lambda: True)
        self.turn_on(robot)
        start = robot.base_pose()
        out = robot.drive(0.3, 0.0, 0.0, 1.0)
        self.assertEqual(out["status"], "blocked")
        self.assertIn("in the way", out["message"])
        self.assertLess(out["movedM"], 0.01)
        self.assertAlmostEqual(robot.base_pose()[0], start[0], delta=0.01)

    def test_a_drive_without_a_lidar_runs_and_says_so(self) -> None:
        robot = _robot()
        self.turn_on(robot)
        out = robot.drive(0.2, 0.0, 0.0, 0.5)
        self.assertEqual(out["status"], "done")
        self.assertIn("no lidar", out["note"])
        self.assertGreater(out["movedM"], 0.01)


if __name__ == "__main__":
    unittest.main()
