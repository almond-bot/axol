"""What ``RobotLink.status()`` reports per motor, idle and while a task runs."""

from __future__ import annotations

import threading
import time
import unittest
from typing import Any

from almond_axol.serve.robot_link import (
    STATE_BUSY,
    STATE_CONNECTED,
    RobotLink,
    motor_key,
)
from almond_axol.serve.telemetry import TelemetryHub
from almond_axol.constants import Joint

_JOINTS = [Joint.SHOULDER_1, Joint.WRIST_2]


class _Observer:
    """The passive observer's decode of a task's own traffic."""

    def __init__(self, slow: dict[Joint, dict[str, Any]]) -> None:
        self.slow = slow
        self.fails = False

    def slow_snapshot(self) -> dict[Joint, dict[str, Any]]:
        if self.fails:
            raise RuntimeError("proxy gone")
        return self.slow


class _Arm:
    def __init__(self, side: str, observer: _Observer | None = None) -> None:
        self.side = side
        self.channel = f"can_{side}"
        self.health: dict[str, dict[str, Any]] = {}
        self.motors: dict[Joint, Any] = {}
        self.observer = observer


def _link(arms: list[_Arm], state: str) -> RobotLink:
    link = object.__new__(RobotLink)
    link._lock = threading.Lock()
    link._arms = arms  # type: ignore[assignment]
    link._state = state
    link._error = None
    link._last_ping = None
    link._profile = "axol"
    link._active_joints = list(_JOINTS)
    link.hub = TelemetryHub()
    return link


def _by_joint(status: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {f"{m['arm']}:{m['joint']}": m for m in status["motors"]}


class RobotLinkStatusTest(unittest.TestCase):
    def test_idle_reports_the_ping_and_where_each_joint_is(self) -> None:
        arm = _Arm("left")
        arm.health = {
            "SHOULDER_1": {
                "reachable": True,
                "status": "OK",
                "temperature": 31.0,
                "voltage": 26.4,
            },
            "WRIST_2": {
                "reachable": False,
                "status": None,
                "temperature": None,
                "voltage": None,
            },
        }
        link = _link([arm], STATE_CONNECTED)
        link.hub.push_frame({motor_key("left", "SHOULDER_1"): [1.57, 0.0, 0.0]})

        status = link.status()
        motors = _by_joint(status)

        self.assertEqual(motors["left:SHOULDER_1"]["temperature"], 31.0)
        self.assertEqual(motors["left:SHOULDER_1"]["position"], 1.57)
        self.assertIs(motors["left:WRIST_2"]["reachable"], False)
        self.assertIsNone(motors["left:WRIST_2"]["position"])
        self.assertEqual(status["reachableCount"], 1)
        self.assertEqual(
            [fault["problem"] for fault in status["faults"]], ["unreachable"]
        )

    def test_a_running_task_still_shows_the_motors_it_drives(self) -> None:
        observer = _Observer(
            {
                Joint.SHOULDER_1: {
                    "reachable": True,
                    "status": "OK",
                    "temperature": 44.0,
                    "voltage": 26.1,
                }
            }
        )
        # The link dropped its own readings when it handed the bus over.
        link = _link([_Arm("left", observer)], STATE_BUSY)
        link.hub.push_frame({motor_key("left", "SHOULDER_1"): [-0.35, 0.2, 1.5]})

        status = link.status()
        motors = _by_joint(status)

        self.assertEqual(
            motors["left:SHOULDER_1"],
            {
                "arm": "left",
                "joint": "SHOULDER_1",
                "type": None,
                "reachable": True,
                "status": "OK",
                "temperature": 44.0,
                "voltage": 26.1,
                "position": -0.35,
            },
        )
        # A joint the task sends nothing to stays unknown, not unreachable.
        self.assertIsNone(motors["left:WRIST_2"]["reachable"])
        self.assertIsNone(motors["left:WRIST_2"]["temperature"])
        self.assertEqual(status["reachableCount"], 1)
        self.assertEqual(status["faults"], [])

    def test_a_fault_seen_during_a_task_is_reported(self) -> None:
        observer = _Observer(
            {
                Joint.WRIST_2: {
                    "reachable": True,
                    "status": "MOS_OVER_TEMP",
                    "temperature": 91.0,
                    "voltage": 26.0,
                }
            }
        )
        link = _link([_Arm("right", observer)], STATE_BUSY)

        faults = link.status()["faults"]

        self.assertEqual(len(faults), 1)
        self.assertEqual(faults[0]["joint"], "WRIST_2")
        self.assertEqual(faults[0]["problem"], "mos over temp")

    def test_readings_nobody_refreshed_are_not_reported(self) -> None:
        # The observer heard nothing recently (motor power cut mid-task), and
        # the newest telemetry frame is old.
        link = _link([_Arm("left", _Observer({}))], STATE_BUSY)
        link.hub.push_frame({motor_key("left", "SHOULDER_1"): [0.5, 0.0, 0.0]})
        link.hub._frames[-1]["t"] = time.time() - 10.0

        motors = _by_joint(link.status())

        self.assertIsNone(motors["left:SHOULDER_1"]["reachable"])
        self.assertIsNone(motors["left:SHOULDER_1"]["position"])

    def test_the_observer_is_not_asked_while_the_link_reads_the_motors(self) -> None:
        observer = _Observer(
            {Joint.SHOULDER_1: {"reachable": True, "status": "OK", "temperature": 99.0}}
        )
        link = _link([_Arm("left", observer)], STATE_CONNECTED)

        motors = _by_joint(link.status())

        # Idle, the link's own ping is the reading. It has none yet.
        self.assertIsNone(motors["left:SHOULDER_1"]["temperature"])

    def test_a_failing_observer_does_not_fail_the_status(self) -> None:
        observer = _Observer({})
        observer.fails = True
        link = _link([_Arm("left", observer)], STATE_BUSY)

        status = link.status()

        self.assertEqual(status["state"], STATE_BUSY)
        self.assertEqual(status["reachableCount"], 0)


if __name__ == "__main__":
    unittest.main()
