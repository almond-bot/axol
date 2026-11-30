"""Wrist joints whose position is unknown: detection, unwrap and the Jog recovery."""

from __future__ import annotations

import asyncio
import math
import threading
import time
import unittest
from typing import Any

import numpy as np

from almond_axol.constants import Joint
from almond_axol.jog import recovery as rec
from almond_axol.jog.backends import HardwareBackend
from almond_axol.jog.recovery import JointRecovery
from almond_axol.jog.session import JogError, JogSession, active_session
from almond_axol.motor import ControlMode, MotorError
from almond_axol.robot.axol import (
    LIMITS,
    AxolArm,
    UnknownJointPositionError,
    either_stop_zero,
    end_stop_offset_from_position,
)
from tests.safety_isolation import setUpModule, tearDownModule  # noqa: F401

D = math.radians
L = D(90.0)  # wrist limits are ±90°


class EitherStopZeroTest(unittest.TestCase):
    def test_reading_sign_picks_the_zeroed_stop(self) -> None:
        for joint in (Joint.WRIST_2, Joint.WRIST_3):
            self.assertEqual(either_stop_zero(joint, D(40)), (-L, 0.0))
            self.assertEqual(either_stop_zero(joint, D(-40)), (L, 0.0))

    def test_far_stop_reading_is_unknown(self) -> None:
        # The reported case: +178.5° fits a lower-stop zero at the upper stop
        # and an upper-stop zero that powered up just past the lower stop.
        with self.assertRaises(UnknownJointPositionError) as caught:
            either_stop_zero(Joint.WRIST_3, D(178.5))
        self.assertEqual(caught.exception.joint, Joint.WRIST_3)
        self.assertAlmostEqual(caught.exception.motor_pos, D(178.5))
        self.assertIn("far end stop", str(caught.exception))
        self.assertIn("Jog", str(caught.exception))
        with self.assertRaises(UnknownJointPositionError):
            either_stop_zero(Joint.WRIST_3, D(-170))

    def test_calibration_stop_reading_is_unknown(self) -> None:
        with self.assertRaises(UnknownJointPositionError) as caught:
            either_stop_zero(Joint.WRIST_2, D(1.0))
        self.assertNotIn("far end stop", str(caught.exception))

    def test_a_wrapped_reading_off_the_stop_unwraps(self) -> None:
        # Upper-stop zero, powered up past the lower stop, then turned clear:
        # the reading carries the +360° wrap.
        stop, wrap = either_stop_zero(Joint.WRIST_3, D(200))
        self.assertEqual((stop, wrap), (L, -math.tau))
        self.assertAlmostEqual(
            D(200) + end_stop_offset_from_position(Joint.WRIST_3, D(200)), D(-70)
        )
        stop, wrap = either_stop_zero(Joint.WRIST_3, D(-200))
        self.assertEqual((stop, wrap), (-L, math.tau))
        self.assertAlmostEqual(
            D(-200) + end_stop_offset_from_position(Joint.WRIST_3, D(-200)), D(70)
        )

    def test_a_reading_outside_the_travel_needs_rezeroing(self) -> None:
        for reading in (D(400), D(-400)):
            with self.assertRaises(MotorError) as caught:
                either_stop_zero(Joint.WRIST_2, reading)
            self.assertNotIsInstance(caught.exception, UnknownJointPositionError)
            self.assertIn("set-zero-pos", str(caught.exception))

    def test_every_resolved_reading_gives_the_true_angle(self) -> None:
        """Sweep every physical position under both zeros, wrapped or not."""
        lo, hi = LIMITS[Joint.WRIST_3]
        for stop in (lo, hi):
            # The zero sits at its stop (under 3° of compliance); the
            # far stop's placement varies by up to the slack.
            near, far = (
                (lo - D(2.5), hi + D(14.5))
                if stop == lo
                else (lo - D(14.5), hi + D(2.5))
            )
            for angle in np.arange(near, far + 1e-9, D(0.5)):
                angle = float(angle)
                true_motor = angle - stop
                readings = [true_motor]
                # The boot wrap adds or removes a turn, toward the zero.
                readings.append(true_motor + (math.tau if stop == hi else -math.tau))
                for reading in readings:
                    try:
                        offset = end_stop_offset_from_position(Joint.WRIST_3, reading)
                    except UnknownJointPositionError:
                        continue
                    self.assertAlmostEqual(
                        reading + offset, angle, msg=f"stop {stop}, reading {reading}"
                    )

    def test_bring_up_keeps_the_unknown_type_and_names_the_arm(self) -> None:
        class Arm:
            async def _read_motor_position(
                self, joint: Joint, use_cache: bool
            ) -> float:
                return D(178.5)

        with self.assertRaises(UnknownJointPositionError) as caught:
            asyncio.run(AxolArm._detect_stop_side(Arm(), Joint.WRIST_3, "right"))  # type: ignore[arg-type]
        self.assertEqual(caught.exception.side, "right")
        self.assertTrue(str(caught.exception).startswith("right arm: "))


# -- the recovery controller ----------------------------------------------


class FakeWrist:
    """A Damiao wrist between two hard stops, in its own motor frame.

    A position-force target is followed at once up to the stops, so a held
    push into a stop makes the target run away from the measured position.
    """

    def __init__(
        self, joint: Joint, reading: float, stops: tuple[float, float]
    ) -> None:
        self.joint = joint
        self.reading = reading
        self.stops = stops
        self.mode: ControlMode | None = None
        self.enabled = False
        self.holding = False
        self.calls: list[str] = []
        self.commands: list[tuple[float, float, float]] = []
        self.fail = False

    async def get_position(self) -> float:
        if self.fail:
            raise MotorError("no reply")
        return self.reading

    async def is_holding(self) -> bool:
        return self.holding

    async def set_control_mode(self, mode: ControlMode) -> None:
        assert not self.enabled, "a Damiao takes a mode change only while disabled"
        self.calls.append("mode")
        self.mode = mode

    async def enable(self) -> None:
        self.calls.append("enable")
        self.enabled = True

    async def disable(self) -> None:
        self.calls.append("disable")
        self.enabled = False
        self.holding = False

    async def set_position_force(
        self, position: float, speed: float, torque: float
    ) -> None:
        assert self.enabled and self.mode == ControlMode.POSITION_FORCE
        self.commands.append((position, speed, torque))
        self.reading = min(self.stops[1], max(self.stops[0], position))


class FakeArm:
    def __init__(self, motors: dict[Joint, Any]) -> None:
        self.motors = motors


def _stuck_right_wrist() -> FakeWrist:
    # Zeroed at the lower stop, parked at the upper stop: free toward lower
    # readings only.
    return FakeWrist(Joint.WRIST_3, D(178.5), (D(-1.0), D(179.0)))


def _ticks(
    recovery: JointRecovery, command: Any, seconds: float, dt: float = 0.01
) -> None:
    async def run() -> None:
        for _ in range(round(seconds / dt)):
            await recovery.step(command, dt)

    asyncio.run(run())


class JointRecoveryTest(unittest.TestCase):
    def test_probe_offers_only_joints_at_an_end_stop(self) -> None:
        arms = {
            "left": FakeArm(
                {
                    Joint.WRIST_2: FakeWrist(Joint.WRIST_2, D(40), (0, 0)),
                    Joint.WRIST_3: FakeWrist(Joint.WRIST_3, D(400), (0, 0)),
                    Joint.ELBOW: FakeWrist(Joint.ELBOW, D(0.5), (0, 0)),
                }
            ),
            "right": FakeArm({Joint.WRIST_3: _stuck_right_wrist()}),
        }
        recovery = asyncio.run(JointRecovery.probe(arms))
        assert recovery is not None
        self.assertEqual(recovery.keys(), {("right", "wrist_3")})
        healthy = {
            "left": FakeArm({Joint.WRIST_2: FakeWrist(Joint.WRIST_2, D(40), (0, 0))})
        }
        self.assertIsNone(asyncio.run(JointRecovery.probe(healthy)))

    def test_turning_clear_of_the_stop_finds_the_position(self) -> None:
        wrist = _stuck_right_wrist()
        recovery = asyncio.run(
            JointRecovery.probe({"right": FakeArm({Joint.WRIST_3: wrist})})
        )
        assert recovery is not None
        # Nothing is sent until a button is held.
        _ticks(recovery, None, 0.5)
        self.assertEqual(wrist.calls, [])
        _ticks(recovery, ("right", "wrist_3", -1), 2.0)
        self.assertEqual(wrist.calls[:2], ["mode", "enable"])
        _, speed, torque = wrist.commands[-1]
        self.assertEqual((speed, torque), (rec.SPEED, rec.TORQUE))
        self.assertAlmostEqual(wrist.reading, D(178.5) - 2.0 * rec.SPEED, places=3)
        [state] = recovery.state()
        self.assertTrue(state["engaged"] and state["found"])
        self.assertAlmostEqual(state["angle"], wrist.reading - L)
        # Let go: it holds where it is, the motor still fed.
        sent = len(wrist.commands)
        _ticks(recovery, None, 0.2)
        self.assertGreater(len(wrist.commands), sent)
        self.assertAlmostEqual(wrist.commands[-1][0], wrist.reading)

    def test_pushing_into_the_stop_stops_and_blocks_that_way(self) -> None:
        wrist = _stuck_right_wrist()
        recovery = asyncio.run(
            JointRecovery.probe({"right": FakeArm({Joint.WRIST_3: wrist})})
        )
        assert recovery is not None
        _ticks(recovery, ("right", "wrist_3", 1), 2.0)
        [state] = recovery.state()
        self.assertEqual((state["blocked"], state["blockedBy"]), (1, "stop"))
        self.assertFalse(state["found"])
        # Never pushes far past the stop.
        self.assertLessEqual(
            max(c[0] for c in wrist.commands),
            D(179.0) + rec.STALL_LAG + rec.SPEED * 0.01 + 1e-6,
        )
        self.assertAlmostEqual(wrist.commands[-1][0], D(179.0))
        # The other way is free and clears the block.
        _ticks(recovery, ("right", "wrist_3", -1), 0.5)
        [state] = recovery.state()
        self.assertEqual(state["blocked"], 0)
        self.assertLess(wrist.reading, D(178.5))

    def test_travel_is_capped(self) -> None:
        wrist = _stuck_right_wrist()
        recovery = asyncio.run(
            JointRecovery.probe({"right": FakeArm({Joint.WRIST_3: wrist})})
        )
        assert recovery is not None
        _ticks(recovery, ("right", "wrist_3", -1), 10.0, dt=0.05)
        self.assertAlmostEqual(wrist.reading, D(178.5) - rec.TRAVEL, places=6)
        [state] = recovery.state()
        self.assertEqual((state["blocked"], state["blockedBy"]), (-1, "limit"))

    def test_a_joint_left_holding_is_disabled_before_its_mode_changes(self) -> None:
        wrist = _stuck_right_wrist()
        wrist.holding = wrist.enabled = True
        recovery = asyncio.run(
            JointRecovery.probe({"right": FakeArm({Joint.WRIST_3: wrist})})
        )
        assert recovery is not None
        _ticks(recovery, ("right", "wrist_3", -1), 0.1)
        self.assertEqual(wrist.calls[:3], ["disable", "mode", "enable"])

    def test_a_motor_error_is_reported_and_turns_the_joint_off(self) -> None:
        wrist = _stuck_right_wrist()
        recovery = asyncio.run(
            JointRecovery.probe({"right": FakeArm({Joint.WRIST_3: wrist})})
        )
        assert recovery is not None
        _ticks(recovery, ("right", "wrist_3", -1), 0.1)
        wrist.fail = True
        _ticks(recovery, ("right", "wrist_3", -1), 0.05)
        [state] = recovery.state()
        self.assertFalse(state["engaged"])
        self.assertIn("did not respond", state["error"])
        self.assertFalse(wrist.enabled)

    def test_close_turns_off_only_what_was_turned_on(self) -> None:
        moved, untouched = (
            _stuck_right_wrist(),
            FakeWrist(Joint.WRIST_2, D(1.0), (0, 0)),
        )
        arms = {"right": FakeArm({Joint.WRIST_3: moved, Joint.WRIST_2: untouched})}
        recovery = asyncio.run(JointRecovery.probe(arms))
        assert recovery is not None
        _ticks(recovery, ("right", "wrist_3", -1), 0.1)
        asyncio.run(recovery.close())
        self.assertFalse(moved.enabled)
        self.assertEqual(untouched.calls, [])


# -- the Jog session in recovery ------------------------------------------


class RefusingAxol:
    """An Axol whose startup is refused, then whose buses open for reads."""

    def __init__(self, error: BaseException, wrist: FakeWrist | None = None) -> None:
        self.error = error
        self.left = None
        self.right = FakeArm({Joint.WRIST_3: wrist} if wrist else {})
        self.connected = False
        self.disconnects = 0
        self.exited = False

    async def __aenter__(self) -> RefusingAxol:
        raise self.error

    async def __aexit__(self, *exc: object) -> None:
        self.exited = True

    async def connect(self) -> None:
        self.connected = True

    async def disconnect(self) -> None:
        self.connected = False
        self.disconnects += 1


def _refused() -> MotorError:
    cause = UnknownJointPositionError(
        "right arm: Cannot tell", joint=Joint.WRIST_3, motor_pos=D(178.5), side="right"
    )
    try:
        raise cause
    except UnknownJointPositionError:
        try:
            raise MotorError("Arm connection refused") from cause
        except MotorError as exc:
            return exc


def _run(session: JogSession) -> tuple[threading.Thread, threading.Event, list]:
    stop = threading.Event()
    errors: list[BaseException] = []

    def target() -> None:
        try:
            asyncio.run(session.run(stop))
        except BaseException as exc:  # noqa: BLE001 - checked by the test
            errors.append(exc)

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    return thread, stop, errors


def _wait(predicate: Any, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


class _NoPlanner:
    kinematics = None

    def tips(self, *a: Any, **kw: Any) -> None:
        return None


class JogRecoverySessionTest(unittest.TestCase):
    def test_unknown_wrist_runs_jog_in_recovery(self) -> None:
        wrist = _stuck_right_wrist()
        axol = RefusingAxol(_refused(), wrist)
        session = JogSession(HardwareBackend(axol, None), _NoPlanner, rate=100.0)
        thread, stop, errors = _run(session)
        try:
            self.assertTrue(_wait(lambda: active_session() is session))
            state = session.state()
            self.assertFalse(state["hasArms"])
            [joint] = state["recovery"]
            self.assertEqual((joint["arm"], joint["joint"]), ("right", "wrist_3"))
            self.assertTrue(axol.connected)
            # Only the offered joint can be turned.
            with self.assertRaises(JogError):
                session.hold(
                    0,
                    0,
                    0,
                    0,
                    joint={"arm": "left", "joint": "wrist_3", "direction": 1},
                )
            with self.assertRaises(JogError):
                session.hold(
                    0,
                    0,
                    0,
                    0,
                    joint={"arm": "right", "joint": "wrist_3", "direction": 2},
                )
            turn = {"arm": "right", "joint": "wrist_3", "direction": -1}
            deadline = time.monotonic() + 3.0
            while not session.state()["recovery"][0]["found"]:
                self.assertLess(time.monotonic(), deadline)
                session.hold(0, 0, 0, 0, joint=turn)
                time.sleep(0.05)
            # A page that stops sending lets go.
            time.sleep(0.4)
            self.assertEqual(session.state()["recovery"][0]["moving"], 0)
        finally:
            stop.set()
            thread.join(5)
        self.assertEqual(errors, [])
        self.assertFalse(wrist.enabled)
        self.assertFalse(axol.connected)
        self.assertFalse(axol.exited)

    def test_other_startup_errors_still_fail_jog(self) -> None:
        axol = RefusingAxol(MotorError("Left arm not found"))
        session = JogSession(HardwareBackend(axol, None), _NoPlanner, rate=100.0)
        thread, _stop, errors = _run(session)
        thread.join(5)
        self.assertEqual([str(e) for e in errors], ["Left arm not found"])
        self.assertFalse(axol.connected)

    def test_refusal_stands_when_no_joint_is_at_a_stop(self) -> None:
        wrist = FakeWrist(Joint.WRIST_3, D(100), (0, 0))  # moved since
        axol = RefusingAxol(_refused(), wrist)
        session = JogSession(HardwareBackend(axol, None), _NoPlanner, rate=100.0)
        thread, _stop, errors = _run(session)
        thread.join(5)
        self.assertEqual(len(errors), 1)
        self.assertIn("Arm connection refused", str(errors[0]))
        self.assertEqual(axol.disconnects, 1)
        self.assertIsNone(active_session())
