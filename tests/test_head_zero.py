"""Zeroing the motorized head: ``axol motor.set-zero-pos --head``."""

from __future__ import annotations

import argparse
import contextlib
import io
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from almond_axol.cli.motor import head_zero, set_zero_pos
from almond_axol.robot.head import AxisZero, load_zero, save_zero


class _Motor:
    def __init__(self, reading: float) -> None:
        self.reading = reading
        self.zeroed_at: float | None = None

    async def get_position(self) -> float:
        return self.reading

    async def set_zero_position(self) -> None:
        self.zeroed_at = self.reading


class _Bus:
    def __init__(self, channel: str, **_kwargs: object) -> None:
        self.channel = channel

    async def __aenter__(self) -> _Bus:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        return None


class HeadZeroTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.record = Path(tmp.name) / "head_zero.json"
        self.motors = {"pan": _Motor(1.0), "tilt": _Motor(-0.4)}
        self.prompts: list[str] = []
        self.power_cycled: list[str] = []

    def _run(self, *argv: str, moves: list[dict[str, float]] = ()) -> str:  # type: ignore[assignment]
        """Run the command. ``moves`` are how far (deg) the motors' readings
        move before each prompt after the first is confirmed."""
        parser = argparse.ArgumentParser()
        set_zero_pos.add_parser(parser.add_subparsers())
        args = parser.parse_args(["motor.set-zero-pos", "--head", *argv])
        script = iter([{}, *moves])
        start = {axis: motor.reading for axis, motor in self.motors.items()}

        def prompt(instruction: str, _web: bool, button: str | None = None) -> bool:
            self.prompts.append(instruction)
            step = next(script, None)
            if step is None:
                return False
            for axis, degrees in step.items():
                self.motors[axis].reading = start[axis] + math.radians(degrees)
            return True

        async def apply(motors, _web) -> bool:  # noqa: ANN001
            self.power_cycled = [m.joint.name for m in motors]
            return False

        out = io.StringIO()
        with (
            patch.object(head_zero, "CanBus", _Bus),
            patch.object(head_zero, "make_motor", lambda _bus, axis: self.motors[axis]),
            patch("almond_axol.robot.head.zero_path", return_value=self.record),
            patch.object(set_zero_pos, "_prompt", prompt),
            patch.object(set_zero_pos, "_apply_damiao_zeros", apply),
            contextlib.redirect_stdout(out),
        ):
            set_zero_pos.run(args)
        return out.getvalue()

    def test_guided_zeroes_both_axes_and_learns_their_directions(self) -> None:
        # Pan counts up to the left; tilt counts up on the way down.
        self._run("--guided", moves=[{"pan": 81}, {"tilt": 58}])
        zeros = load_zero(self.record)
        self.assertEqual((zeros["pan"].sign, zeros["tilt"].sign), (1, -1))
        self.assertIsNotNone(self.motors["pan"].zeroed_at)
        self.assertEqual(self.power_cycled, ["head pan", "head tilt"])
        # Straight ahead is 0 on both axes, measured from the new zeros.
        self.assertAlmostEqual(zeros["pan"].to_public("pan", math.radians(-80)), 0.0)
        self.assertAlmostEqual(zeros["tilt"].to_public("tilt", math.radians(-60)), 0.0)

    def test_the_wrong_tilt_stop_is_refused(self) -> None:
        out = self._run("--guided", "--joints", "tilt", moves=[{"tilt": 40}])
        self.assertIsNone(self.motors["tilt"].zeroed_at)
        self.assertIn("other end stop", out)
        self.assertFalse(self.record.exists())

    def test_a_reversed_pan_asks_before_it_replaces_the_last_zero(self) -> None:
        save_zero("pan", AxisZero(1), self.record)
        self._run("--guided", "--joints", "pan", moves=[{"pan": -80}])
        self.assertIsNone(self.motors["pan"].zeroed_at)
        self.assertIn("opposite way", self.prompts[-1])
        # Turned to the right stop by mistake, then to the left one.
        self.motors["pan"].reading = 1.0
        self._run("--guided", "--joints", "pan", moves=[{"pan": -80}, {"pan": 80}])
        self.assertEqual(load_zero(self.record)["pan"].sign, 1)

    def test_single_keeps_the_known_direction(self) -> None:
        with self.assertRaisesRegex(SystemExit, "--guided"):
            self._run("--id", "2")
        save_zero("tilt", AxisZero(-1), self.record)
        self._run("--id", "2")
        self.assertIsNotNone(self.motors["tilt"].zeroed_at)
        self.assertEqual(load_zero(self.record)["tilt"].sign, -1)
        with self.assertRaisesRegex(SystemExit, "0x01"):
            self._run("--id", "3")

    def test_an_arm_is_never_zeroed_as_the_head(self) -> None:
        for argv in (["--l", "--guided"], ["--channel", "can_alm_axol_r", "--guided"]):
            with self.subTest(argv), self.assertRaises(SystemExit):
                self._run(*argv)
        self.assertEqual(self.prompts, [])


if __name__ == "__main__":
    unittest.main()
