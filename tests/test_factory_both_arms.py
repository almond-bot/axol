"""Factory calibration runs both arms together, taking turns on shoulder_3."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import io
import os
import signal
import sys
import time
import unittest
from unittest import mock

from almond_axol.cli.tune import factory, friction
from almond_axol.motor import Joint
from almond_axol.motor.errors import MotorError
from almond_axol.tuning.joint_frame import JointFrameMotor


def _args(**overrides: object) -> argparse.Namespace:
    args = argparse.Namespace(
        hub_serial="HUB",
        velocities=[1.0],
        profile="slow",
        arms="both",
        left_channel="can_l",
        right_channel="can_r",
        mass=[],
        com=[],
        keep_gravity=False,
        one_arm_at_a_time=False,
    )
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


class _Bus:
    log: list[tuple[str, str]] = []

    def __init__(self, channel: str) -> None:
        self.channel = channel

    async def __aenter__(self) -> _Bus:
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None


class _Motor:
    def __init__(self, bus: _Bus, joint: Joint) -> None:
        self.bus, self.joint = bus, joint

    async def enable(self) -> None:
        return None

    async def disable(self) -> None:
        if self.joint == Joint.GRIPPER:
            self.bus.log.append(("off", self.bus.channel))


class FactoryBothArmsTest(unittest.TestCase):
    """Drives ``_run`` with the hardware and the per-joint sweep faked."""

    def _run(
        self,
        args: argparse.Namespace,
        fail: tuple[str, Joint] | None = None,
        gripper: str | None = "parallel",
        stop: bool = False,
    ) -> tuple[list[tuple[float, str, str, Joint]], list[str], str]:
        events: list[tuple[float, str, str, Joint]] = []
        torque_off = self.torque_off = []
        _Bus.log = []

        async def close_gripper(gripper, kind, is_left):
            self.assertEqual(gripper.joint, Joint.GRIPPER)
            events.append(
                (time.monotonic(), "grip", "left" if is_left else "right", None)
            )

        async def calibrate_joint(motors, joint, is_left, *rest, **kw):
            side = "left" if is_left else "right"
            events.append((time.monotonic(), "start", side, joint))
            print(f"  sweeping {joint.value}")
            # Uneven sweep times, so the arms drift apart between turns.
            if stop and not is_left:
                os.kill(os.getpid(), signal.SIGINT)
            await asyncio.sleep(0.004 if is_left else 0.007)
            if fail == (side, joint):
                raise RuntimeError(f"{side} {joint.value} failed")
            events.append((time.monotonic(), "end", side, joint))
            return {"friction": {}}

        async def joint_frame_motors(raw, is_left):
            return {j: mock.MagicMock(_is_left=is_left) for j in raw}

        async def hold_phase(motors, is_left, results, serial, args, overrides):
            side = "left" if is_left else "right"
            events.append((time.monotonic(), "hold", side, Joint.SHOULDER_1))

        async def home_all(motors):
            # The arms get back to rest at different times.
            is_left = next(iter(motors.values()))._is_left
            await asyncio.sleep(0.005 if is_left else 0.05)

        async def safe_torque_off(motors):
            is_left = next(iter(motors.values()))._is_left
            torque_off.append("left" if is_left else "right")

        out = io.StringIO()
        with (
            mock.patch.object(factory, "wheels_config", return_value=None),
            mock.patch.object(factory, "CanBus", _Bus),
            mock.patch.object(factory, "Motor", _Motor),
            mock.patch.object(factory, "note_motor_models"),
            mock.patch.object(factory, "joint_frame_motors", joint_frame_motors),
            mock.patch.object(factory, "_enter_impedance_hold", mock.AsyncMock()),
            mock.patch.object(factory, "_home_all", home_all),
            mock.patch.object(factory, "_safe_torque_off", safe_torque_off),
            mock.patch.object(factory, "_fitted_gripper", return_value=gripper),
            mock.patch.object(factory, "_close_gripper", close_gripper),
            mock.patch.object(factory, "_calibrate_joint", calibrate_joint),
            mock.patch.object(factory, "_hold_phase", hold_phase),
            mock.patch.object(factory, "settings_link_overrides", return_value={}),
            mock.patch.object(factory, "_warn_stock_gravity"),
            mock.patch.object(factory, "supabase_credentials", return_value=None),
            contextlib.redirect_stdout(out),
        ):
            asyncio.run(factory._run(args))
        return events, torque_off, out.getvalue()

    @staticmethod
    def _spans(events, side, joint=None):
        starts = {}
        spans = []
        for t, kind, s, j in events:
            if s != side or (joint is not None and j != joint):
                continue
            if kind in ("hold", "grip"):
                continue
            if kind == "start":
                starts[j] = t
            else:
                spans.append((starts.pop(j), t, j))
        return spans

    def test_arms_overlap_except_on_shoulder_3(self) -> None:
        events, torque_off, _ = self._run(_args())
        left, right = self._spans(events, "left"), self._spans(events, "right")
        self.assertEqual(len(left), 7)
        self.assertEqual(len(right), 7)
        self.assertEqual(sorted(torque_off), ["left", "right"])

        def overlaps(a, b):
            return a[0] < b[1] and b[0] < a[1]

        # Both arms sweep at the same time on the shared joints.
        self.assertTrue(any(overlaps(a, b) for a in left for b in right))
        # Nothing on the other arm overlaps either arm's shoulder_3.
        for mine, theirs in ((left, right), (right, left)):
            (solo,) = [span for span in mine if span[2] == Joint.SHOULDER_3]
            self.assertFalse([b[2] for b in theirs if overlaps(solo, b)])
        # Left goes first.
        (l_s3,) = self._spans(events, "left", Joint.SHOULDER_3)
        (r_s3,) = self._spans(events, "right", Joint.SHOULDER_3)
        self.assertLessEqual(l_s3[1], r_s3[0])

    def test_each_line_starts_with_its_arm(self) -> None:
        _, _, out = self._run(_args())
        sweeping = [line for line in out.splitlines() if "sweeping" in line]
        self.assertEqual(len(sweeping), 14)
        self.assertEqual(sum(s.startswith("Left  | ") for s in sweeping), 7)
        self.assertEqual(sum(s.startswith("Right | ") for s in sweeping), 7)

    def test_one_arm_at_a_time_runs_left_then_right(self) -> None:
        events, _, out = self._run(_args(one_arm_at_a_time=True))
        sides = [side for _, kind, side, _ in events if kind == "start"]
        self.assertEqual(sides, ["left"] * 7 + ["right"] * 7)
        self.assertNotIn("Left  | ", out)

    def test_each_arm_holds_its_poses_after_its_sweeps(self) -> None:
        events, _, _ = self._run(_args())
        for side, other in (("left", "right"), ("right", "left")):
            holds = [t for t, kind, s, _ in events if kind == "hold" and s == side]
            self.assertEqual(len(holds), 1)
            # After every sweep of its own arm ...
            self.assertGreater(
                holds[0], max(e for _, e, _ in self._spans(events, side))
            )
            # ... and never while the other arm sweeps shoulder_3.
            (solo,) = self._spans(events, other, Joint.SHOULDER_3)
            self.assertGreater(holds[0], solo[1])

    def test_the_held_poses_can_be_skipped(self) -> None:
        events, _, _ = self._run(_args(held_poses=False))
        self.assertFalse([e for e in events if e[1] == "hold"])

    def test_only_the_named_joints_are_swept_then_the_poses_held(self) -> None:
        events, _, out = self._run(_args(joints=["shoulder_1", "shoulder_2"]))
        for side in ("left", "right"):
            swept = [j for _, _, j in self._spans(events, side)]
            self.assertEqual(swept, [Joint.SHOULDER_2, Joint.SHOULDER_1])
        self.assertEqual(len([e for e in events if e[1] == "hold"]), 2)
        self.assertIn("shoulder_2, shoulder_1", out)

    def test_the_held_poses_can_run_alone(self) -> None:
        events, torque_off, out = self._run(_args(held_poses_only=True))
        self.assertFalse([e for e in events if e[1] == "start"])
        self.assertEqual(len([e for e in events if e[1] == "hold"]), 2)
        self.assertEqual(sorted(torque_off), ["left", "right"])
        self.assertIn("held poses only", out)
        with self.assertRaises(SystemExit):
            self._run(_args(held_poses_only=True, joints=["elbow"]))

    def test_shoulder_3_stays_alone_when_joints_are_skipped(self) -> None:
        events, _, _ = self._run(_args(joints=["wrist_1", "shoulder_3"]))
        for side, other in (("left", "right"), ("right", "left")):
            (solo,) = self._spans(events, side, Joint.SHOULDER_3)
            for start, end, joint in self._spans(events, other):
                self.assertFalse(start < solo[1] and solo[0] < end, joint)
            (hold,) = [t for t, k, s, _ in events if k == "hold" and s == other]
            self.assertGreater(hold, solo[1])

    def test_a_failure_stops_both_arms(self) -> None:
        """One arm failing cancels the other; both turn off, the error is raised."""
        stdout = sys.stdout
        with self.assertRaisesRegex(RuntimeError, "right wrist_1 failed"):
            self._run(_args(), fail=("right", Joint.WRIST_1))
        self.assertEqual(sorted(self.torque_off), ["left", "right"])
        self.assertEqual(sorted(_Bus.log), [("off", "can_l"), ("off", "can_r")])
        self.assertIs(sys.stdout, stdout)

    def test_a_stop_turns_off_the_arm_that_is_slower_to_rest(self) -> None:
        # asyncio turns Ctrl-C into KeyboardInterrupt only from Python's own
        # handler, and a test run before this one may have replaced it.
        before = signal.signal(signal.SIGINT, signal.default_int_handler)
        self.addCleanup(signal.signal, signal.SIGINT, before)
        with self.assertRaises(KeyboardInterrupt):
            self._run(_args(), stop=True)
        self.assertEqual(sorted(self.torque_off), ["left", "right"])
        self.assertEqual(sorted(_Bus.log), [("off", "can_l"), ("off", "can_r")])

    def test_each_gripper_closes_before_its_arm_sweeps(self) -> None:
        events, _, _ = self._run(_args())
        for side in ("left", "right"):
            self.assertEqual([e[1] for e in events if e[2] == side][0], "grip")
        self.assertEqual(sorted(_Bus.log), [("off", "can_l"), ("off", "can_r")])

    def test_a_robot_without_grippers_is_left_alone(self) -> None:
        events, _, _ = self._run(_args(), gripper=None)
        self.assertFalse([e for e in events if e[1] == "grip"])
        self.assertEqual(_Bus.log, [])


class CloseGripperTest(unittest.TestCase):
    """A jaw that follows its target until a hard stop, then pushes back."""

    class _Jaw:
        def __init__(self, stop: float, sign: int) -> None:
            self.stop, self.sign = stop, sign
            self.target = 0.0
            self.enable = mock.AsyncMock()
            self.disable = mock.AsyncMock()
            self.set_control_mode = mock.AsyncMock()

        async def get_position(self) -> float:
            return self.sign * min(self.sign * self.target, self.stop)

        async def get_torque(self) -> float:
            return 50.0 * (self.target - await self.get_position())

        async def set_impedance(self, p, v, kp, kd, t_ff) -> None:
            self.target = p

    def _close(self, jaw: _Jaw, kind: str, is_left: bool) -> str:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            asyncio.run(factory._close_gripper(jaw, kind, is_left))
        return out.getvalue()

    def test_closes_to_the_stop_and_holds_lightly(self) -> None:
        for kind, is_left, sign in (("parallel", True, 1), ("parcel_v1", False, -1)):
            jaw = self._Jaw(stop=0.4, sign=sign)
            self._close(jaw, kind, is_left)
            self.assertAlmostEqual(
                asyncio.run(jaw.get_torque()), sign * factory._GRIPPER_HOLD_NM
            )
            jaw.disable.assert_not_awaited()

    def test_a_gripper_that_fails_is_turned_off_and_the_run_goes_on(self) -> None:
        jaw = self._Jaw(stop=0.4, sign=1)
        jaw.enable.side_effect = MotorError("no reply")
        out = self._close(jaw, "parallel", True)
        self.assertIn("left gripper did not close: no reply", out)
        jaw.disable.assert_awaited_once()


class PositionReadRetryTest(unittest.TestCase):
    def _read(self, replies: list[object]) -> tuple[float, mock.AsyncMock]:
        motor = mock.MagicMock(joint=Joint.WRIST_3)
        motor.get_position = mock.AsyncMock(side_effect=replies)
        jm = JointFrameMotor(motor, 0.5, True)
        with contextlib.redirect_stdout(io.StringIO()):
            return asyncio.run(jm.get_position()), motor.get_position

    def test_a_missed_reply_is_read_again(self) -> None:
        pos, read = self._read([MotorError("no reply"), MotorError("no reply"), 1.0])
        self.assertAlmostEqual(pos, 1.5)
        self.assertEqual(read.await_count, 3)

    def test_a_silent_motor_still_fails_and_is_named(self) -> None:
        with self.assertRaisesRegex(MotorError, "left wrist_3 motor did not answer"):
            self._read([MotorError("no reply")] * 10)


class ShoulderMotorCheckTest(unittest.TestCase):
    """The last step checks only the shoulders the run calibrated."""

    def _checked(self, **flags) -> list[tuple[str, str]]:
        done: list[tuple[str, str]] = []

        def tune_joint(joint, is_left, channel, *, hub):
            done.append(("left" if is_left else "right", joint.value))
            return factory.Outcome(factory.Result.HEALTHY)

        order = factory._joint_order(argparse.Namespace(**flags))
        document = {"hub_serial": "x", "left": {}, "right": {}}
        with (
            mock.patch.object(factory, "tune_joint", tune_joint),
            mock.patch.object(factory, "report_motor"),
            mock.patch.object(
                factory, "load_calibration", return_value={"left": {}, "right": {}}
            ),
        ):
            sides = [("left", "l"), ("right", "r")]
            self.assertEqual(factory._correct_motors(document, sides, order), [])
        return done

    def test_a_full_run_checks_both_shoulder_motors_of_each_arm(self) -> None:
        self.assertEqual(len(self._checked()), 4)

    def test_a_partial_run_checks_only_the_shoulders_it_swept(self) -> None:
        self.assertEqual(
            self._checked(joints=["wrist_1", "shoulder_2"]),
            [("left", "shoulder_2"), ("right", "shoulder_2")],
        )

    def test_held_poses_alone_check_no_motor(self) -> None:
        self.assertEqual(self._checked(held_poses_only=True), [])


class ArmTurnsTest(unittest.TestCase):
    def test_waits(self) -> None:
        turns = factory._ArmTurns()
        self.assertEqual(turns.waits("left", Joint.WRIST_3), [])
        self.assertEqual(turns.waits("right", Joint.ELBOW), [])
        self.assertEqual(
            turns.waits("left", Joint.SHOULDER_3), [("right", Joint.ELBOW)]
        )
        self.assertEqual(
            turns.waits("right", Joint.SHOULDER_3),
            [("left", Joint.ELBOW), ("left", Joint.SHOULDER_3)],
        )
        self.assertEqual(
            turns.waits("left", Joint.SHOULDER_2), [("right", Joint.SHOULDER_3)]
        )
        self.assertEqual(
            turns.waits("right", Joint.SHOULDER_2), [("left", Joint.SHOULDER_3)]
        )
        self.assertEqual(turns.waits("left", Joint.SHOULDER_1), [])


class LabelledOutputTest(unittest.TestCase):
    def test_partial_lines_wait_for_their_newline(self) -> None:
        out = io.StringIO()
        labelled = factory._LabelledOutput(out)

        def write(label: str, text: str) -> None:
            token = factory._ARM_LABEL.set(label)
            try:
                labelled.write(text)
            finally:
                factory._ARM_LABEL.reset(token)

        write("L| ", "one")
        write("R| ", "two\n")
        write("L| ", " and more\nnext")
        write("", "plain\n")
        labelled.flush()
        self.assertEqual(out.getvalue(), "R| two\nL| one and more\nplain\nL| next\n")


class RampStallTest(unittest.IsolatedAsyncioTestCase):
    async def test_ramp_keeps_its_pace_after_a_stall(self) -> None:
        """A blocked event loop pauses the ramp; it doesn't rush to catch up."""
        sent: list[float] = []
        target = 0.1

        class Motor:
            hold = None

            async def get_position(self) -> float:
                return target if len(sent) > 20 else 0.0

        async def send_holds(motors, q, v=None) -> None:
            sent.append(time.monotonic())
            if len(sent) == 10:
                time.sleep(0.2)  # the event loop is blocked elsewhere

        with mock.patch.object(friction, "_send_holds", send_holds):
            await friction._ramp_verified({Joint.ELBOW: Motor()}, {Joint.ELBOW: target})
        after = sent[10:-1]  # the ramp's own steps after the stall
        gaps = [b - a for a, b in zip(after, after[1:])]
        period = 1.0 / friction._MOVE_HZ
        # Back to back would be about 20 steps with no wait between them.
        rushed = sum(gap < 0.5 * period for gap in gaps)
        self.assertLessEqual(rushed, 2)


if __name__ == "__main__":
    unittest.main()
