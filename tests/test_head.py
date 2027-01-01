"""The pan/tilt head: angles, limits, detection, bring-up, motion and faults."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import logging
import math
import struct
import tempfile
import time
import unittest
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import can

from almond_axol.robot import head as head_mod
from almond_axol.robot.head import (
    AxisProfile,
    AxisZero,
    Head,
    HeadConfig,
    HeadError,
    SimHead,
    detect_head,
    headset_angles,
    load_zero,
    save_zero,
)

DEG = math.radians(1.0)
_ENABLE, _DISABLE, _CLEAR, _ZERO = 0xFC, 0xFD, 0xFB, 0xFE


def quat(yaw: float, pitch: float) -> SimpleNamespace:
    """WebXR head orientation: yaw left about +Y, then pitch up about +X."""
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    return SimpleNamespace(x=cy * sp, y=sy * cp, z=-sy * sp, w=cy * cp)


def frame(yaw: float, pitch: float, *, neutral: float | None = None, reset=False):
    return SimpleNamespace(
        head=SimpleNamespace(quaternion=quat(yaw, pitch)),
        head_neutral_yaw=neutral,
        reset=reset,
    )


def until(check, timeout: float = 4.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if check():
            return True
        time.sleep(0.005)
    return False


class FakeMotor:
    """A Damiao that jumps to its position target and answers every frame."""

    def __init__(self, position: float) -> None:
        self.position = position
        self.status = 0x0
        self.registers: dict[int, int | float] = {21: 12.5, 22: 30.0, 23: 10.0}
        self.targets: list[tuple[float, float]] = []
        self.silent = False


class FakeBus:
    """Stands in for CanBus with two motors on it."""

    motors: dict[int, FakeMotor] = {}

    def __init__(self, channel: str, **_kwargs: object) -> None:
        self.channel = channel
        self._listeners: list = []

    async def __aenter__(self) -> FakeBus:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        return None

    def _add_listener(self, listener) -> None:  # noqa: ANN001
        self._listeners.append(listener)

    def _emit(self, can_id: int, data: bytes) -> None:
        message = can.Message(
            arbitration_id=can_id, data=data, is_extended_id=False, timestamp=1.0
        )
        loop = asyncio.get_running_loop()
        for listener in self._listeners:
            loop.call_soon(listener, message)

    def _feedback(self, motor_id: int, motor: FakeMotor) -> None:
        raw = round((motor.position + 12.5) / 25.0 * 65535)
        self._emit(
            0x10 + motor_id,
            bytes(
                [motor.status << 4 | motor_id, raw >> 8, raw & 0xFF, 0x80, 0x08, 0]
                + [30, 31]
            ),
        )

    async def _send(self, can_id: int, data: bytes) -> bool:
        if can_id == 0x7FF:
            motor_id, command, register = data[0], data[2], data[3]
            motor = self.motors.get(motor_id)
            if motor is None or motor.silent:
                return True
            if command == 0xCC:
                self._feedback(motor_id, motor)
            elif command == 0x55:
                motor.registers[register] = struct.unpack("<I", data[4:8])[0]
            elif command == 0x33:
                value = motor.registers.get(register, 0)
                packed = struct.pack("<f" if register > 20 else "<I", value)
                self._emit(
                    0x10 + motor_id, bytes([motor_id, 0, 0x33, register]) + packed
                )
            return True
        motor_id = can_id & 0xFF
        motor = self.motors.get(motor_id)
        if motor is None or motor.silent:
            return True
        if can_id & 0xF00 == 0x300:
            position, _speed, current = struct.unpack("<fHH", data)
            motor.targets.append((position, current / 10000 * 10.0))
            if motor.status == 0x1:
                motor.position = position
        elif data[7] == _ENABLE:
            motor.status = 0x1
        elif data[7] == _DISABLE:
            motor.status = 0x0
        elif data[7] == _CLEAR:
            motor.status = 0x0 if motor.status != 0x1 else 0x1
        self._feedback(motor_id, motor)
        return True


class HeadCase(unittest.TestCase):
    def setUp(self) -> None:
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.zero = root / "head_zero.json"
        self.net = root / "net"
        stack.enter_context(patch.object(head_mod, "zero_path", lambda: self.zero))
        stack.enter_context(patch.object(head_mod, "_SYS_NET", self.net))
        stack.enter_context(patch.object(head_mod, "CanBus", FakeBus))
        # Pan starts 40 deg left of centre; tilt has drooped onto its stop. The
        # pan motor counts backwards.
        self.pan = FakeMotor(-(40 - 80) * DEG)
        self.tilt = FakeMotor(0.0)
        FakeBus.motors = {1: self.pan, 2: self.tilt}
        save_zero("pan", AxisZero(-1), self.zero)
        save_zero("tilt", AxisZero(1), self.zero)

    def attach(self, up: bool = True) -> None:
        iface = self.net / "can_alm_axol_h"
        iface.mkdir(parents=True)
        (iface / "flags").write_text("0x40081\n" if up else "0x40080\n")

    @contextlib.contextmanager
    def running(self, **settings: object) -> Iterator[Head]:
        head = Head(HeadConfig(**settings))
        head.start()
        try:
            yield head
        finally:
            head.stop()

    def forward(self) -> bool:
        return (
            abs(self.pan.position - 80 * DEG) < 0.1 * DEG
            and abs(self.tilt.position - 60 * DEG) < 0.1 * DEG
        )


class AnglesTest(unittest.TestCase):
    def test_headset_angles_are_positive_left_and_up(self) -> None:
        for yaw, pitch in ((0, 0), (0.6, 0), (-0.6, 0.3), (1.2, -0.9), (2.9, 0.2)):
            with self.subTest(yaw=yaw, pitch=pitch):
                got = headset_angles(quat(yaw, pitch))
                self.assertAlmostEqual(got[0], yaw, places=6)
                self.assertAlmostEqual(got[1], pitch, places=6)

    def test_zero_maps_a_stop_reading_to_the_stop_angle(self) -> None:
        for sign in (1, -1):
            zero = AxisZero(sign)
            self.assertAlmostEqual(zero.to_public("pan", 0.0), 80 * DEG)
            self.assertAlmostEqual(zero.to_public("tilt", 0.0), -60 * DEG)
            for angle in (-0.5, 0.0, 0.5):
                back = zero.to_public("tilt", zero.to_motor("tilt", angle))
                self.assertAlmostEqual(back, angle)

    def test_default_limits_sit_inside_the_stops(self) -> None:
        config = HeadConfig()
        config.validate()
        self.assertEqual(
            [round(v / DEG) for v in (*config.limits("pan"), *config.limits("tilt"))],
            [-75, 75, -55, 35],
        )
        for bad in (
            {"pan_max_deg": 80.0},
            {"tilt_min_deg": -61.0},
            {"tilt_max_deg": -5.0},
            {"max_torque": 0.0},
            {"can_timeout_ms": 20.0},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                HeadConfig(**bad).validate()


class ProfileTest(unittest.TestCase):
    def test_reaches_the_target_within_its_limits_and_without_overshoot(self) -> None:
        for smoothing in (0.02, 0.06, 0.3):
            with self.subTest(smoothing=smoothing):
                accel, speed, dt = 900 * DEG, 180 * DEG, 0.01
                axis = AxisProfile(-60 * DEG, accel, smoothing)
                last_v = 0.0
                for _ in range(400):
                    axis.step(35 * DEG, speed, dt)
                    self.assertLessEqual(axis.position, 35.05 * DEG)
                    self.assertLessEqual(abs(axis.velocity), speed + 1e-9)
                    self.assertLessEqual(
                        abs(axis.velocity - last_v), 2 * accel * dt + 1e-9
                    )
                    last_v = axis.velocity
                self.assertAlmostEqual(axis.position, 35 * DEG, places=4)


class DetectTest(HeadCase):
    def test_a_hub_with_no_head_on_its_head_bus_has_no_head(self) -> None:
        self.assertIsNone(detect_head(HeadConfig()))  # no interface at all
        self.attach()
        self.assertIsNotNone(detect_head(HeadConfig()))
        self.assertIsNone(detect_head(HeadConfig(enabled=False)))
        self.tilt.silent = True
        self.assertIsNone(detect_head(HeadConfig()))
        self.pan.silent = True
        self.assertIsNone(detect_head(HeadConfig()))

    def test_an_interface_that_is_down_is_never_opened(self) -> None:
        self.attach(up=False)
        with patch.object(head_mod, "_query", side_effect=AssertionError):
            self.assertIsNone(detect_head(HeadConfig()))

    def test_detection_works_inside_a_running_event_loop(self) -> None:
        self.attach()

        async def run() -> HeadConfig | None:
            return detect_head(HeadConfig())

        self.assertIsNotNone(asyncio.run(run()))

    def test_detection_moves_nothing(self) -> None:
        self.attach()
        detect_head(HeadConfig())
        self.assertEqual((self.pan.status, self.pan.targets), (0, []))


class ZeroFileTest(HeadCase):
    def test_axes_are_saved_independently(self) -> None:
        save_zero("tilt", AxisZero(-1, "2026-01-01T00:00:00Z", 0.25), self.zero)
        zeros = load_zero(self.zero)
        self.assertEqual(zeros["pan"].sign, -1)
        self.assertEqual(zeros["tilt"].sign, -1)
        self.assertEqual(zeros["tilt"].reading_before_rad, 0.25)

    def test_a_broken_file_says_what_to_run(self) -> None:
        self.zero.write_text("{")
        with self.assertRaisesRegex(HeadError, "set-zero-pos --head --guided"):
            load_zero(self.zero)


class HeadRunTest(HeadCase):
    def test_start_holds_then_turns_to_straight_ahead(self) -> None:
        with self.running() as head:
            # start() can return just before the first command goes out.
            self.assertTrue(until(lambda: self.pan.targets and self.tilt.targets))
            # The first command is where the head already was.
            self.assertAlmostEqual(self.pan.targets[0][0], 40 * DEG, delta=1 * DEG)
            self.assertAlmostEqual(self.tilt.targets[0][0], 0.0, delta=1 * DEG)
            self.assertTrue(until(self.forward))
            self.assertTrue(until(lambda: abs(head.position.pan) < 0.2 * DEG))
            self.assertTrue(head.running)
            # Torque ceiling and loss-of-comms alarm (50 us ticks).
            self.assertAlmostEqual(self.pan.targets[-1][1], 2.0, places=3)
            self.assertEqual(self.pan.registers[9], 6000)
            self.assertEqual(self.tilt.registers[10], 4)
        self.assertEqual((self.pan.status, self.tilt.status), (0, 0))
        self.assertFalse(head.running)

    def test_targets_stop_at_the_soft_limits_with_the_right_sign(self) -> None:
        with self.running() as head:
            head.set_target(math.radians(170), -math.pi)
            self.assertAlmostEqual(head.target.pan, 75 * DEG)
            self.assertAlmostEqual(head.target.tilt, -55 * DEG)
            self.assertTrue(until(lambda: head.position.pan > 74.9 * DEG))
            # The pan motor counts down to the left; the zero is at +80.
            self.assertAlmostEqual(self.pan.position, 5 * DEG, delta=0.2 * DEG)
            self.assertTrue(until(lambda: head.position.tilt < -54.9 * DEG))
            self.assertAlmostEqual(self.tilt.position, 5 * DEG, delta=0.2 * DEG)
        # Stopping returned it to straight ahead first.
        self.assertAlmostEqual(self.pan.position, 80 * DEG, delta=3 * DEG)

    def test_jog_turns_while_held_and_stops_when_the_calls_do(self) -> None:
        with self.running() as head:
            self.assertTrue(until(self.forward))
            for _ in range(10):
                head.jog(1.0, 0.0)
                time.sleep(0.05)
            self.assertGreater(head.position.pan, 8 * DEG)
            time.sleep(0.5)
            stopped = head.position.pan
            time.sleep(0.2)
            self.assertAlmostEqual(head.position.pan, stopped, delta=0.1 * DEG)
            self.assertAlmostEqual(head.position.tilt, 0.0, delta=0.2 * DEG)

    def test_watching_reads_the_angles_without_power(self) -> None:
        self.attach()
        head = Head(HeadConfig())
        head.watch()
        try:
            self.assertTrue(until(lambda: head.watching))
            self.assertAlmostEqual(head.position.pan, 40 * DEG, delta=0.5 * DEG)
            self.tilt.position = 30 * DEG  # turned by hand
            self.assertTrue(
                until(lambda: abs(head.position.tilt + 30 * DEG) < 0.5 * DEG)
            )
            self.assertFalse(head.running)
            self.assertNotEqual(self.pan.status, 0x1)
            self.assertNotEqual(self.tilt.status, 0x1)
        finally:
            head.stop()
        self.assertFalse(head.watching)

    def test_an_unzeroed_head_is_never_powered(self) -> None:
        self.zero.unlink()
        with self.assertRaisesRegex(HeadError, "pan and tilt zero was never set"):
            Head(HeadConfig()).start()
        self.assertEqual(self.pan.targets, [])
        self.assertEqual(self.pan.status, 0)

    def test_a_reading_outside_the_travel_is_refused(self) -> None:
        self.tilt.position = 3.0
        with self.assertRaisesRegex(HeadError, "power-cycle Axol"):
            Head(HeadConfig()).start()
        self.assertEqual(self.tilt.targets, [])

    def test_a_lost_comms_alarm_resumes_from_where_the_head_is(self) -> None:
        with self.running() as head:
            self.assertTrue(until(self.forward))
            self.tilt.status = 0xD
            self.tilt.position = 20 * DEG  # drooped meanwhile
            mark = len(self.tilt.targets)
            self.assertTrue(until(lambda: self.tilt.status == 0x1))
            self.assertTrue(until(self.forward))
            resumed = [t for t, _ in self.tilt.targets[mark:]]
            self.assertTrue(any(abs(t - 20 * DEG) < 2 * DEG for t in resumed))
            self.assertIsNone(head.fault)

    def test_a_motor_fault_or_silence_stops_the_head_and_turns_it_off(self) -> None:
        for name in ("overload", "silent"):
            with self.subTest(name=name):
                self.setUp()
                head = Head(HeadConfig())
                head.start()
                self.assertTrue(until(self.forward))
                if name == "overload":
                    self.pan.status = 0xE
                else:
                    self.pan.silent = True
                self.assertTrue(until(lambda: head.fault is not None))
                self.assertTrue(until(lambda: self.tilt.status == 0))
                self.assertFalse(head.running)
                head.stop()


class FollowTest(unittest.TestCase):
    def head(self, **settings: object) -> SimHead:
        return SimHead(HeadConfig(**settings))

    def test_the_head_turns_with_the_headset_from_the_screens(self) -> None:
        head = self.head()
        head.apply_vr_frame(frame(1.0, -0.3, neutral=0.6))
        self.assertAlmostEqual(head.target.pan, 0.4, places=5)
        self.assertAlmostEqual(head.target.tilt, -0.3, places=5)

    def test_without_a_neutral_the_first_look_is_straight_ahead(self) -> None:
        head = self.head()
        head.apply_vr_frame(frame(2.0, 0.1))
        self.assertAlmostEqual(head.target.pan, 0.0, places=5)
        head.apply_vr_frame(frame(2.2, 0.1))
        self.assertAlmostEqual(head.target.pan, 0.2, places=5)

    def test_turning_around_does_not_swing_the_head_across(self) -> None:
        head = self.head()
        head.apply_vr_frame(frame(2.0, 0.0, neutral=0.0))
        self.assertAlmostEqual(head.target.pan, 75 * DEG)
        for yaw in (2.9, 3.1, -3.1, -2.9):
            head.apply_vr_frame(frame(yaw, 0.0, neutral=0.0))
            self.assertAlmostEqual(head.target.pan, 75 * DEG)

    def test_a_reset_looks_forward_and_follow_off_keeps_it_there(self) -> None:
        head = self.head()
        head.apply_vr_frame(frame(0.5, 0.2, neutral=0.0))
        head.apply_vr_frame(frame(0.5, 0.2, neutral=0.0, reset=True))
        self.assertEqual(head.target, (0.0, 0.0))
        head.apply_vr_frame(frame(0.5, 0.2, neutral=0.0), resetting=True)
        self.assertEqual(head.target, (0.0, 0.0))
        head.apply_vr_frame(frame(0.5, 0.2, neutral=0.0))
        self.assertAlmostEqual(head.target.pan, 0.5, places=5)
        head.set_follow(False)
        head.apply_vr_frame(frame(0.5, 0.2, neutral=0.0))
        self.assertEqual(head.target, (0.0, 0.0))

    def test_an_older_headset_without_a_head_pose_changes_nothing(self) -> None:
        head = self.head()
        head.apply_vr_frame(frame(0.5, 0.2, neutral=0.0))
        head.apply_vr_frame(SimpleNamespace(head=None, reset=False))
        self.assertAlmostEqual(head.target.pan, 0.5, places=5)

    def test_tilt_is_measured_from_where_the_screen_rests(self) -> None:
        head = self.head()
        gaze = frame(0.0, -0.3, neutral=0.0)
        gaze.head_neutral_pitch = -0.2
        head.apply_vr_frame(gaze)
        self.assertAlmostEqual(head.target.tilt, -0.1, places=5)

    def test_the_headset_setting_turns_following_on_and_off(self) -> None:
        from almond_axol.teleop.config import VRTeleopConfig
        from almond_axol.teleop.core import VRTeleopCore
        from almond_axol.teleop.live import LiveSettings

        core = VRTeleopCore(
            VRTeleopConfig(), logging.getLogger("test"), lambda _on: None
        )
        head = self.head()
        published: list[dict] = []
        live = LiveSettings(core, object(), published.append, head)
        self.assertIs(live.values()["head_follow"], True)
        live.apply("head_follow", False)
        self.assertFalse(head.follow)
        self.assertIs(published[-1]["values"]["head_follow"], False)
        live.set_head(None)
        self.assertNotIn("head_follow", live.values())

    def test_smoothed_frames_keep_the_headset_pose(self) -> None:
        from almond_axol.vr.interp import _build_frame
        from almond_axol.vr.models import VRFrame

        turn = quat(0.4, 0.1)
        hand = {
            "position": {"x": 0, "y": 0, "z": 0},
            "quaternion": {"x": 0, "y": 0, "z": 0, "w": 1},
        }
        raw = VRFrame.model_validate(
            {
                "l_ee": hand,
                "r_ee": hand,
                "l_elbow": hand["position"],
                "r_elbow": hand["position"],
                "head": {"position": hand["position"], "quaternion": vars(turn)},
                "head_neutral_yaw": 0.2,
                "head_neutral_pitch": -0.1,
            }
        )
        names = list(inspect.signature(_build_frame).parameters)
        arguments = {
            "latest": raw,
            "l_grip": 1.0,
            "r_grip": 1.0,
            "l_tracked": True,
            "r_tracked": True,
            "play": None,
            "t_host": None,
        }
        for name in names:
            if name not in arguments:
                quaternion = name.endswith("_q")
                arguments[name] = [0.0, 0.0, 0.0, 1.0] if quaternion else [0.0] * 3
        smoothed, _ = _build_frame(**arguments)
        self.assertEqual(smoothed.head, raw.head)
        self.assertEqual(smoothed.head_neutral_yaw, 0.2)
        self.assertEqual(smoothed.head_neutral_pitch, -0.1)

    def test_the_headset_gets_the_measured_angles(self) -> None:
        import numpy as np

        from almond_axol.teleop.config import VRTeleopConfig
        from almond_axol.teleop.core import VRTeleopCore

        sent: list[dict] = []
        core = VRTeleopCore(
            VRTeleopConfig(),
            logging.getLogger("test"),
            lambda _on: None,
            broadcast_json=sent.append,
        )
        with self.head() as head:
            head.set_target(0.3, 0.0)
            self.assertTrue(until(lambda: abs(head.position.pan - 0.3) < 1e-3))
            core.maybe_broadcast_joints(np.zeros(16), object(), head=head)
        self.assertAlmostEqual(sent[-1]["value"]["head"]["pan"], 0.3, places=2)

    def test_sim_head_moves_to_its_target(self) -> None:
        with self.head() as head:
            head.set_target(0.5, -0.4)
            self.assertTrue(until(lambda: abs(head.position.pan - 0.5) < 1e-3))
            self.assertEqual(set(head.joints()), {"head_pan_0", "head_tilt_0"})


if __name__ == "__main__":
    unittest.main()
