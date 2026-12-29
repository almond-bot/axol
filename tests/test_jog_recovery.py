"""Wrist joints whose position is unknown: detection, unwrap and the Jog recovery."""

from __future__ import annotations

import asyncio
import math
import threading
import time
import unittest
from typing import Any
from unittest import mock

import numpy as np

from almond_axol.constants import ARM_JOINTS, Joint
from almond_axol.jog import recovery as rec
from almond_axol.jog.backends import HardwareBackend, SimBackend, rest_q
from almond_axol.jog.recovery import JointRecovery
from almond_axol.jog.session import JogError, JogSession, active_session
from almond_axol.motor import MotorError
from almond_axol.robot.axol import (
    LIMITS,
    AxolArm,
    UnknownJointPositionError,
    arm_limits,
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


# -- bring-up on a stand-in zero -------------------------------------------


class _OffsetArm:
    """Just enough of an AxolArm to run its offset resolution."""

    resolve_joint_offsets = AxolArm.resolve_joint_offsets
    _detect_stop_side = AxolArm._detect_stop_side
    unknown_positions = AxolArm.unknown_positions

    def __init__(self, readings: dict[Joint, float]) -> None:
        self._readings = readings
        self._is_left = False
        self._joint_offsets = np.full(len(Joint), math.nan)
        self._unresolved_offsets = set(readings)
        self._unverified_zeros: set[Joint] = set()
        self._offset_lock = asyncio.Lock()
        self._unknown_positions: dict[Joint, float] = {}
        self.accept_unknown_position = False

    async def _read_motor_position(self, joint: Joint, use_cache: bool) -> float:
        return self._readings[joint]

    def offset(self, joint: Joint) -> float:
        return float(self._joint_offsets[list(Joint).index(joint)])


class StandInZeroTest(unittest.TestCase):
    def test_an_unknown_wrist_refuses_by_default(self) -> None:
        arm = _OffsetArm({Joint.WRIST_3: D(178.5)})
        with self.assertRaises(UnknownJointPositionError):
            asyncio.run(arm.resolve_joint_offsets())
        self.assertEqual(arm.unknown_positions, {})

    def test_jog_brings_it_up_reading_zero_where_it_stands(self) -> None:
        arm = _OffsetArm({Joint.WRIST_2: D(-40), Joint.WRIST_3: D(178.5)})
        arm.accept_unknown_position = True
        asyncio.run(arm.resolve_joint_offsets())
        self.assertEqual(arm.unknown_positions, {Joint.WRIST_3: D(178.5)})
        self.assertAlmostEqual(D(178.5) + arm.offset(Joint.WRIST_3), 0.0)
        # A wrist whose position is known resolves as usual.
        self.assertAlmostEqual(arm.offset(Joint.WRIST_2), L)
        self.assertEqual(arm._unresolved_offsets, set())


# -- the recovery controller ----------------------------------------------

R_W3 = 7 + ARM_JOINTS.index(Joint.WRIST_3)
L_ELBOW = ARM_JOINTS.index(Joint.ELBOW)
TICK = 0.01


def _recovery(command: np.ndarray | None = None) -> JointRecovery:
    command = np.zeros(14) if command is None else command
    return JointRecovery(
        [("right", Joint.WRIST_3, D(178.5))], command, {"left", "right"}
    )


def _turn(
    rec_: JointRecovery,
    command: np.ndarray,
    turn: tuple[str, str, int] | None,
    ticks: int,
    measured: Any = None,
) -> np.ndarray:
    """Tick ``ticks`` times; ``measured(command)`` gives the joints' pose."""
    for _ in range(ticks):
        now = command if measured is None else measured(command)
        command = rec_.step(command, now, turn, TICK)
    return command


class JointRecoveryTest(unittest.TestCase):
    def test_offers_every_joint_of_the_arms_present(self) -> None:
        rec_ = JointRecovery([], np.zeros(14), {"right"})
        self.assertTrue(rec_.offers("right", "shoulder_1"))
        self.assertTrue(rec_.offers("right", "wrist_3"))
        self.assertFalse(rec_.offers("left", "wrist_3"))
        self.assertFalse(rec_.offers("right", "gripper"))
        self.assertFalse(rec_.offers("right", "nose"))

    def test_a_held_turn_moves_one_joint_at_the_set_speed(self) -> None:
        rec_ = _recovery()
        command = _turn(rec_, np.zeros(14), ("left", "elbow", 1), 100)
        self.assertAlmostEqual(command[L_ELBOW], rec.SPEED * 100 * TICK, places=5)
        others = np.delete(command, L_ELBOW)
        self.assertTrue(np.all(others == 0.0))
        # Let go: it holds there.
        held = _turn(rec_, command, None, 10)
        self.assertTrue(np.array_equal(held, command))

    def test_release_holds_where_a_lagging_joint_is(self) -> None:
        rec_ = _recovery()
        command = _turn(
            rec_, np.zeros(14), ("left", "elbow", 1), 100, lambda q: q * 0.5
        )
        released = rec_.step(command, command * 0.5, None, TICK)
        self.assertAlmostEqual(released[L_ELBOW], command[L_ELBOW] * 0.5)

    def test_a_joint_that_stops_following_is_stopped_and_blocked(self) -> None:
        rec_ = _recovery()
        start = np.zeros(14)

        def blocked(q: np.ndarray) -> np.ndarray:
            out = q.copy()
            out[L_ELBOW] = min(out[L_ELBOW], D(5))  # an obstacle at 5°
            return out

        turn = ("left", "elbow", 1)
        command = _turn(rec_, start, turn, 300, blocked)
        self.assertAlmostEqual(command[L_ELBOW], D(5))
        [elbow] = [
            j
            for j in rec_.state(command)["joints"]
            if (j["arm"], j["joint"]) == ("left", "elbow")
        ]
        self.assertEqual((elbow["blocked"], elbow["blockedBy"]), (1, "stop"))
        # Holding on that way does nothing; the other way clears it.
        self.assertTrue(
            np.array_equal(_turn(rec_, command, turn, 50, blocked), command)
        )
        back = _turn(rec_, command, ("left", "elbow", -1), 10, blocked)
        self.assertLess(back[L_ELBOW], command[L_ELBOW])
        again = _turn(rec_, back, turn, 1, blocked)
        self.assertGreater(again[L_ELBOW], back[L_ELBOW])

    def test_a_known_joint_stays_inside_its_limits(self) -> None:
        rec_ = _recovery()
        lo, _hi = arm_limits(Joint.ELBOW, True)
        command = _turn(rec_, np.full(14, 0.0), ("left", "elbow", -1), 50)
        self.assertEqual(command[L_ELBOW], lo)
        [elbow] = [j for j in rec_.state(command)["joints"] if j["joint"] == "elbow"][
            :1
        ]
        self.assertEqual(elbow["blockedBy"], "limit")

    def test_an_unknown_joint_moves_at_most_the_travel(self) -> None:
        rec_ = _recovery()
        turn = ("right", "wrist_3", -1)
        command = _turn(
            rec_, np.zeros(14), turn, int(2 * rec.TRAVEL / rec.SPEED / TICK)
        )
        self.assertAlmostEqual(command[R_W3], -rec.TRAVEL)

    def test_the_unknown_wrist_is_found_once_it_reads_clear_of_the_stop(self) -> None:
        rec_ = _recovery()
        command = np.zeros(14)

        def state() -> dict[str, Any]:
            [w] = [j for j in rec_.state(command)["joints"] if j["unknown"]]
            return w

        self.assertFalse(state()["found"])
        self.assertIsNone(state()["angle"])
        command = _turn(rec_, command, ("right", "wrist_3", -1), 250)
        rec_.update_readings(lambda side, joint: D(178.5) + float(command[R_W3]))
        self.assertTrue(state()["found"])
        self.assertAlmostEqual(state()["foundAngle"], D(178.5 - 25.0) - L, places=4)
        self.assertAlmostEqual(state()["moved"], -D(25.0), places=4)

    def test_parking_leaves_the_unknown_joint_where_it_is(self) -> None:
        rec_ = _recovery()
        command = np.full(14, 0.3)
        target = rec_.park_target(rest_q(), command)
        self.assertAlmostEqual(target[R_W3], 0.3)
        expected = rest_q()
        expected[R_W3] = target[R_W3]
        self.assertTrue(np.allclose(target, expected))


# -- the Jog session in recovery ------------------------------------------


class StuckWristBackend(SimBackend):
    """A sim whose right wrist 3 came up on a stand-in zero at its upper stop.

    The motor is zeroed at the lower stop and parked at the upper one, so
    the joint cannot turn up and is free to turn down.
    """

    def __init__(self) -> None:
        super().__init__("classic")
        self._start = float(self._right[6])
        self.caps: Any = "unset"

    def arm_sides(self) -> list[str]:
        return ["left", "right"]

    def unknown_joints(self) -> list[tuple[str, Joint, float]]:
        return [("right", Joint.WRIST_3, D(178.5))]

    def motor_position(self, side: str, joint: Joint) -> float | None:
        if (side, joint) != ("right", Joint.WRIST_3):
            return None
        return D(178.5) + float(self._right[6]) - self._start

    def set_spring_caps(self, caps: Any) -> None:
        self.caps = caps

    async def send_arms(self, left: np.ndarray, right: np.ndarray) -> None:
        right = np.asarray(right, dtype=np.float32).copy()
        right[6] = min(right[6], self._start)
        await super().send_arms(left, right)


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


class _Planner:
    """Planner stand-in: a straight joint-space path."""

    kinematics = None

    def tips(self, *a: Any, **kw: Any) -> None:
        return None

    def joint_trajectory(self, q_from: np.ndarray, q_to: np.ndarray, **kw: Any) -> list:
        return [q_from + (q_to - q_from) * (i + 1) / 20 for i in range(20)]


def _joint(session: JogSession, arm: str, joint: str) -> dict[str, Any]:
    [entry] = [
        j
        for j in session.state()["recovery"]["joints"]
        if (j["arm"], j["joint"]) == (arm, joint)
    ]
    return entry


def _hold(session: JogSession, arm: str, joint: str, direction: int) -> None:
    session.hold(0, 0, 0, 0, joint={"arm": arm, "joint": joint, "direction": direction})


class JogRecoverySessionTest(unittest.TestCase):
    def setUp(self) -> None:
        patch = mock.patch.object(rec, "SPEED", D(60.0))
        patch.start()
        self.addCleanup(patch.stop)

    def test_an_unknown_wrist_offers_every_joint_and_nothing_else(self) -> None:
        backend = StuckWristBackend()
        session = JogSession(backend, _Planner, rate=100.0)
        thread, stop, errors = _run(session)
        try:
            self.assertTrue(_wait(lambda: session.state()["recovery"] is not None))
            state = session.state()
            self.assertTrue(state["hasArms"])
            joints = state["recovery"]["joints"]
            self.assertEqual(len(joints), 14)
            self.assertEqual(
                [(j["arm"], j["joint"]) for j in joints if j["unknown"]],
                [("right", "wrist_3")],
            )
            self.assertEqual(backend.caps, rec.SPRING_CAPS)
            # Plans and moves to rest need the true angle.
            with self.assertRaises(JogError):
                session.plan("left", [0.3, 0.2, 0.1], [0, 0, 0, 1])
            with self.assertRaises(JogError):
                session.go_to_rest()
            with self.assertRaises(JogError):
                _hold(session, "right", "gripper", 1)
            with self.assertRaises(JogError):
                _hold(session, "right", "wrist_3", 2)
        finally:
            stop.set()
            thread.join(5)
        self.assertEqual(errors, [])

    def test_turning_the_wrist_off_its_stop_finds_it(self) -> None:
        backend = StuckWristBackend()
        session = JogSession(backend, _Planner, rate=100.0)
        thread, stop, errors = _run(session)
        try:
            self.assertTrue(_wait(lambda: session.state()["recovery"] is not None))
            # Up is against the stop: it stops and refuses that way.
            deadline = time.monotonic() + 3.0
            while _joint(session, "right", "wrist_3")["blockedBy"] != "stop":
                self.assertLess(time.monotonic(), deadline)
                _hold(session, "right", "wrist_3", 1)
                time.sleep(0.05)
            # Down is free.
            deadline = time.monotonic() + 3.0
            while not _joint(session, "right", "wrist_3")["found"]:
                self.assertLess(time.monotonic(), deadline)
                _hold(session, "right", "wrist_3", -1)
                time.sleep(0.05)
            wrist = _joint(session, "right", "wrist_3")
            self.assertEqual(wrist["blocked"], 0)
            self.assertLess(wrist["moved"], -D(15))
            # Another joint turns too, to clear whatever is in the way.
            before = _joint(session, "left", "shoulder_2")["angle"]
            for _ in range(5):
                _hold(session, "left", "shoulder_2", -1)
                time.sleep(0.05)
            self.assertLess(_joint(session, "left", "shoulder_2")["angle"], before)
            # A page that stops sending lets go.
            time.sleep(0.4)
            self.assertEqual(_joint(session, "left", "shoulder_2")["moving"], 0)
            wrist_q = session.current_q()[R_W3]
        finally:
            stop.set()
            thread.join(5)
        self.assertEqual(errors, [])
        # Stopping parks the rest of the arms and leaves the wrist turned.
        left, right = asyncio.run(backend.arm_positions())
        parked = np.concatenate([left[:7], right[:7]])
        expected = rest_q()
        expected[R_W3] = wrist_q
        self.assertTrue(np.allclose(parked, expected, atol=1e-5))

    def test_without_an_unknown_wrist_joints_cannot_be_turned(self) -> None:
        session = JogSession(SimBackend("classic"), _Planner, rate=100.0)
        thread, stop, errors = _run(session)
        try:
            self.assertTrue(_wait(lambda: active_session() is session))
            self.assertTrue(_wait(lambda: session.state()["arms"] is not None))
            self.assertIsNone(session.state()["recovery"])
            with self.assertRaises(JogError):
                _hold(session, "right", "wrist_3", 1)
        finally:
            stop.set()
            thread.join(5)
        self.assertEqual(errors, [])


# -- the hardware backend --------------------------------------------------


class _Motor:
    def __init__(self, position: float | None) -> None:
        self.has_position = position is not None
        self.position = position


class _Arm:
    def __init__(self, unknown: dict[Joint, float]) -> None:
        self.accept_unknown_position = False
        self.unknown_positions = unknown
        self.motors = {Joint.WRIST_3: _Motor(D(170.0)), Joint.ELBOW: _Motor(None)}
        self.accepted_at_enable: bool | None = None


class _Axol:
    def __init__(self) -> None:
        self.left = None
        self.right = _Arm({Joint.WRIST_3: D(178.5)})
        self.caps: Any = None

    async def __aenter__(self) -> _Axol:
        self.right.accepted_at_enable = self.right.accept_unknown_position
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None

    def set_spring_caps(self, caps: Any) -> None:
        self.caps = caps


class HardwareBackendRecoveryTest(unittest.TestCase):
    def test_jog_brings_an_unknown_wrist_up_and_reports_it(self) -> None:
        axol = _Axol()
        backend = HardwareBackend(axol, None)
        self.assertEqual(backend.unknown_joints(), [])
        asyncio.run(backend.start())
        self.assertTrue(axol.right.accepted_at_enable)
        self.assertEqual(backend.arm_sides(), ["right"])
        self.assertEqual(backend.unknown_joints(), [("right", Joint.WRIST_3, D(178.5))])
        self.assertAlmostEqual(backend.motor_position("right", Joint.WRIST_3), D(170))
        self.assertIsNone(backend.motor_position("right", Joint.ELBOW))
        self.assertIsNone(backend.motor_position("left", Joint.WRIST_3))
        backend.set_spring_caps(rec.SPRING_CAPS)
        self.assertEqual(axol.caps, rec.SPRING_CAPS)
        asyncio.run(backend.stop())
