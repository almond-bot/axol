"""diag.base-cycle against a simulated Jelly (no hardware)."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import io
import math
import unittest
import unittest.mock
from dataclasses import replace

from almond_axol import cli
from almond_axol.diagnostics.base import cycle
from almond_axol.recording.mcap.odometry import WHEEL_RADIUS_M, wheel_rims
from almond_axol.robot.jelly import WHEEL_SIGNS, JellyConfig, WheelSample
from almond_axol.robot.lift import DOWN, STOP, UP, LiftStatus


class SimClock:
    def __init__(self) -> None:
        self.t = 100.0
        self.on_step: list = []

    def now(self) -> float:
        return self.t

    async def sleep(self, dt: float) -> None:
        self.t += dt
        for step in self.on_step:
            step(dt)


class FakeJelly:
    """Integrates the latched command into wheel angles and lift height.

    ``gain`` scales how fast the base really moves for a command, and
    ``drift`` is a body velocity added whatever the command (a slipping or
    runaway base).
    """

    def __init__(
        self,
        clock: SimClock,
        *,
        config: JellyConfig | None = None,
        lift_percent: float | None = 50.0,
        homed: bool = True,
        gain: float = 1.0,
        drift: tuple[float, float, float] = (0.0, 0.0, 0.0),
        wheels_report: bool = True,
    ) -> None:
        self.config = config or JellyConfig()
        self.clock = clock
        self.has_wheels = self.config.channel is not None
        self.has_lift = lift_percent is not None
        self.wheel_fault = False
        self.send_failed = False
        self.command = (0.0, 0.0, 0.0, STOP)
        self.commands = 0
        self.gain = gain
        self.drift = drift
        self.wheels_report = wheels_report
        self.angles = [0.0] * 4
        self.speeds = [0.0] * 4
        self.wheel_sample: WheelSample | None = None
        self.x = self.y = self.yaw = 0.0
        self.max_radius = 0.0
        self.lift = lift_percent
        self.lift_max = lift_percent or 0.0
        self.lift_min = lift_percent or 0.0
        self.homed = homed
        self.lift_drift = 0
        self.lift_stalled = False
        clock.on_step.append(self.step)

    @property
    def lift_status(self) -> LiftStatus | None:
        if self.lift is None:
            return None
        return LiftStatus(
            position_permille=round(self.lift * 10) if self.homed else None,
            velocity=0,
            drift=self.lift_drift,
            homed=self.homed,
            moving=self.command[3] != STOP,
            pos_move=False,
            stall_fault=self.lift_stalled,
            at_lower=self.lift <= 0.0,
            at_upper=self.lift >= 100.0,
            homing=False,
            jog=self.command[3] != STOP,
        )

    @property
    def lift_raised(self) -> float | None:
        if self.lift is None or not self.homed:
            return None
        return self.lift / 100.0

    def set_command(self, vx: float, vy: float, wz: float, lift: int = STOP) -> None:
        for v in (vx, vy, wz):
            assert -1.0 <= v <= 1.0
        self.command = (vx, vy, wz, lift)
        self.commands += 1

    def step(self, dt: float) -> None:
        vx, vy, wz, lift = self.command
        bvx = vx * cycle.linear_speed_per_command(self.config) * self.gain
        bvy = vy * cycle.linear_speed_per_command(self.config) * self.gain
        bwz = wz * cycle.turn_speed_per_command(self.config) * self.gain
        bvx += self.drift[0]
        bvy += self.drift[1]
        bwz += self.drift[2]
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        self.x += (bvx * c - bvy * s) * dt
        self.y += (bvx * s + bvy * c) * dt
        self.yaw += bwz * dt
        self.max_radius = max(self.max_radius, math.hypot(self.x, self.y))
        rims = wheel_rims(bvx, bvy, bwz)
        for i, (rim, motor_id) in enumerate(zip(rims, (1, 2, 3, 4))):
            rate = rim / (WHEEL_RADIUS_M * WHEEL_SIGNS[motor_id])
            self.speeds[i] = rate
            self.angles[i] += rate * dt
        if self.wheels_report and self.has_wheels:
            self.wheel_sample = WheelSample(
                positions=tuple(self.angles),
                velocities=tuple(self.speeds),
                at=self.clock.t,
            )
        if self.lift is not None and lift != STOP:
            rate = 100.0 / cycle.lift_travel_time_s(self.config)
            self.lift = min(100.0, max(0.0, self.lift + lift * rate * dt))
            self.lift_max = max(self.lift_max, self.lift)
            self.lift_min = min(self.lift_min, self.lift)


def _run(test: cycle.BaseCycle, cycles: int = 1) -> int:
    return asyncio.run(test.run(cycles))


def _make(
    plan: cycle.CyclePlan | None = None, **jelly_kwargs
) -> tuple[cycle.BaseCycle, FakeJelly, list[str]]:
    clock = SimClock()
    jelly = FakeJelly(clock, **jelly_kwargs)
    lines: list[str] = []
    test = cycle.BaseCycle(
        jelly,
        plan or cycle.CyclePlan(pause=0.2),
        clock=clock.now,
        sleep=clock.sleep,
        out=lines.append,
    )
    return test, jelly, lines


class CycleMovesTest(unittest.TestCase):
    def test_full_cycle_order(self) -> None:
        moves = cycle.cycle_moves(cycle.CyclePlan())
        self.assertEqual(
            [m.kind for m in moves],
            ["drive"] * 4 + ["turn"] * 2 + ["lift"] * 2,
        )
        self.assertEqual(
            [(m.x, m.y) for m in moves[:4]], [(0.5, 0), (0, 0), (0, 0.5), (0, 0)]
        )
        self.assertEqual([m.direction for m in moves[6:]], [UP, DOWN])

    def test_every_drive_target_is_within_the_distance(self) -> None:
        for d in (0.1, 0.3, 0.5):
            for m in cycle.cycle_moves(cycle.CyclePlan(distance=d)):
                self.assertLessEqual(math.hypot(m.x, m.y), d + 1e-9)

    def test_lift_only_and_drive_only(self) -> None:
        self.assertEqual(
            {m.kind for m in cycle.cycle_moves(cycle.CyclePlan(drive=False))}, {"lift"}
        )
        self.assertEqual(
            {m.kind for m in cycle.cycle_moves(cycle.CyclePlan(lift=False))},
            {"drive", "turn"},
        )

    def test_plan_limits(self) -> None:
        bad = [
            cycle.CyclePlan(distance=0.51),
            cycle.CyclePlan(distance=0.0),
            cycle.CyclePlan(speed=1.0),
            cycle.CyclePlan(angle=math.radians(200)),
            cycle.CyclePlan(lift_low=80, lift_high=20),
            cycle.CyclePlan(lift_low=50, lift_high=52),
            cycle.CyclePlan(drive=False, lift=False),
        ]
        for plan in bad:
            with self.subTest(plan=plan), self.assertRaises(ValueError):
                plan.validate()


class SpeedScaleTest(unittest.TestCase):
    def test_full_translation_command_matches_the_wheel_mix(self) -> None:
        from almond_axol.recording.mcap.odometry import XDriveOdometry
        from almond_axol.robot.jelly import mix

        cfg = JellyConfig()
        odom = XDriveOdometry(WHEEL_SIGNS)
        vx, vy, wz = odom.command_twist(
            mix(0.5, 0.0, 0.0, cfg.max_speed, cfg.turn_scale)
        )
        self.assertAlmostEqual(vx, 0.5 * cycle.linear_speed_per_command(cfg))
        self.assertAlmostEqual(vy, 0.0)
        vx, vy, wz = odom.command_twist(
            mix(0.0, 0.0, 0.25, cfg.max_speed, cfg.turn_scale)
        )
        self.assertAlmostEqual(wz, 0.25 * cycle.turn_speed_per_command(cfg))
        self.assertAlmostEqual(vx, 0.0)


class BaseCycleSimTest(unittest.TestCase):
    def test_one_cycle_stays_within_half_a_meter_and_returns(self) -> None:
        test, jelly, lines = _make()
        self.assertEqual(_run(test), 1)
        self.assertLessEqual(jelly.max_radius, 0.5 + 0.02)
        self.assertGreaterEqual(jelly.max_radius, 0.5 - 0.02)
        self.assertLess(math.hypot(jelly.x, jelly.y), 0.02)
        self.assertLess(abs(jelly.yaw), math.radians(2))
        self.assertGreaterEqual(jelly.lift_max, 90.0 - cycle.LIFT_TOLERANCE)
        self.assertLessEqual(jelly.lift, 10.0 + cycle.LIFT_TOLERANCE)
        self.assertEqual(sum(1 for line in lines if line.startswith("  ")), 8)

    def test_reaches_every_target(self) -> None:
        test, jelly, _ = _make(cycle.CyclePlan(pause=0.0, lift=False))
        reached: list[tuple[float, float, float]] = []
        original = test.run_move

        async def record(move: cycle.Move) -> None:
            await original(move)
            reached.append((jelly.x, jelly.y, jelly.yaw))

        test.run_move = record  # type: ignore[method-assign]
        _run(test)
        expected = [
            (0.5, 0, 0),
            (0, 0, 0),
            (0, 0.5, 0),
            (0, 0, 0),
            (0, 0, math.pi / 2),
            (0, 0, 0),
        ]
        for (x, y, yaw), (ex, ey, eyaw) in zip(reached, expected, strict=True):
            self.assertAlmostEqual(x, ex, delta=0.03)
            self.assertAlmostEqual(y, ey, delta=0.03)
            self.assertAlmostEqual(yaw, eyaw, delta=math.radians(3))

    def test_closed_loop_when_the_base_is_slower_than_commanded(self) -> None:
        test, jelly, _ = _make(cycle.CyclePlan(pause=0.0, lift=False), gain=0.5)
        _run(test, cycles=2)
        self.assertLessEqual(jelly.max_radius, 0.52)
        self.assertLess(math.hypot(jelly.x, jelly.y), 0.02)

    def test_several_cycles_do_not_drift(self) -> None:
        test, jelly, _ = _make(cycle.CyclePlan(pause=0.0, lift=False))
        _run(test, cycles=5)
        self.assertLess(math.hypot(jelly.x, jelly.y), 0.02)
        self.assertLessEqual(jelly.max_radius, 0.52)

    def test_runaway_base_stops_the_test(self) -> None:
        test, jelly, _ = _make(drift=(0.6, 0.0, 0.0))
        with self.assertRaises(cycle.DiagnosticFailure) as ctx:
            _run(test)
        self.assertIn("past the", str(ctx.exception))
        self.assertLessEqual(jelly.max_radius, 0.5 + cycle.OVERSHOOT_LIMIT_M + 0.05)

    def test_stuck_base_times_out(self) -> None:
        test, _, _ = _make(gain=0.0)
        with self.assertRaises(cycle.DiagnosticFailure) as ctx:
            _run(test)
        self.assertIn("didn't reach", str(ctx.exception))

    def test_wheel_fault_stops_the_test(self) -> None:
        test, jelly, _ = _make()
        jelly.wheel_fault = True
        with self.assertRaises(cycle.DiagnosticFailure) as ctx:
            _run(test)
        self.assertIn("wheel motor faulted", str(ctx.exception))

    def test_no_wheel_positions_refuses_to_drive(self) -> None:
        test, jelly, _ = _make(wheels_report=False)
        with self.assertRaises(cycle.DiagnosticFailure) as ctx:
            _run(test)
        self.assertIn("aren't reporting their positions", str(ctx.exception))
        self.assertEqual(jelly.max_radius, 0.0)

    def test_unhomed_lift_is_refused(self) -> None:
        test, _, _ = _make(cycle.CyclePlan(drive=False), homed=False)
        with self.assertRaises(cycle.DiagnosticFailure) as ctx:
            _run(test)
        self.assertIn("lift.home", str(ctx.exception))

    def test_uneven_lift_legs_stop_the_test(self) -> None:
        test, jelly, _ = _make(cycle.CyclePlan(drive=False))
        # Firmware reports uneven legs as a stall too: the legs must win.
        jelly.lift_drift = 127
        jelly.lift_stalled = True
        with self.assertRaises(cycle.DiagnosticFailure) as ctx:
            _run(test)
        self.assertIn("different heights", str(ctx.exception))
        self.assertIn("Don't move the lift", str(ctx.exception))

    def test_lift_stall_stops_the_test_without_asking_to_home(self) -> None:
        test, jelly, _ = _make(cycle.CyclePlan(drive=False))
        jelly.lift_stalled = True
        with self.assertRaises(cycle.DiagnosticFailure) as ctx:
            _run(test)
        self.assertIn("The lift stalled", str(ctx.exception))
        self.assertNotIn("lift.home", str(ctx.exception))

    def test_missing_lift_is_refused(self) -> None:
        test, _, _ = _make(lift_percent=None)
        with self.assertRaises(cycle.DiagnosticFailure) as ctx:
            _run(test)
        self.assertIn("--no-lift", str(ctx.exception))

    def test_lift_only_never_moves_the_base(self) -> None:
        test, jelly, _ = _make(
            cycle.CyclePlan(drive=False, pause=0.0),
            config=replace(JellyConfig(), channel=None),
        )
        _run(test, cycles=2)
        self.assertEqual(jelly.max_radius, 0.0)
        self.assertGreaterEqual(jelly.lift_max, 89.0)
        self.assertLessEqual(jelly.lift_min, 11.0)

    def test_stop_leaves_a_zero_command(self) -> None:
        test, jelly, _ = _make(cycle.CyclePlan(pause=0.0, lift=False))
        _run(test)
        asyncio.run(test.stop())
        self.assertEqual(jelly.command, (0.0, 0.0, 0.0, STOP))


class CliTest(unittest.TestCase):
    def _args(self, *argv: str) -> argparse.Namespace:
        parser = argparse.ArgumentParser()
        cycle._add_arguments(parser)
        return parser.parse_args(list(argv))

    def test_registered(self) -> None:
        self.assertIn("diag.base-cycle", cli._DIAG_COMMANDS)
        self.assertEqual(
            cli._DIAG_COMMANDS["diag.base-cycle"][0],
            "almond_axol.diagnostics.base.cycle",
        )

    def test_old_arm_cycle_names_still_work(self) -> None:
        self.assertEqual(
            cli._DIAG_ALIASES,
            {
                "diag.rom-enable": "diag.arm-cycle",
                "diag.rom-disable": "diag.arm-cycle-release",
            },
        )
        for target in cli._DIAG_ALIASES.values():
            self.assertIn(target, cli._DIAG_COMMANDS)

    def test_defaults(self) -> None:
        plan = cycle.plan_from_args(self._args())
        self.assertEqual(plan.distance, 0.5)
        self.assertTrue(plan.drive and plan.lift)

    def test_distance_over_half_a_meter_is_refused(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            cycle.plan_from_args(self._args("--distance", "0.6"))

    def test_config_overrides(self) -> None:
        base = JellyConfig(imu=True, lift_channel="can9")
        cfg = cycle.jelly_config(self._args("--no-drive"), base)
        self.assertIsNone(cfg.channel)
        self.assertFalse(cfg.imu)
        self.assertEqual(cfg.lift_channel, "can9")
        cfg = cycle.jelly_config(self._args("--no-lift", "--channel", "can5"), base)
        self.assertEqual(cfg.channel, "can5")
        self.assertFalse(cfg.lift)

    def test_duration_defaults_to_one_hour(self) -> None:
        args = self._args()
        self.assertEqual(args.duration, 60.0)
        self.assertEqual(args.cycles, 0)

    def test_needs_a_terminal_or_the_panel(self) -> None:
        args = self._args()
        with unittest.mock.patch("sys.stdin", io.StringIO()):
            with self.assertRaises(SystemExit) as ctx:
                cycle._confirm(args, cycle.CyclePlan())
        self.assertIn("control panel", str(ctx.exception))

    def test_panel_start_button(self) -> None:
        args = self._args("--web-prompts")
        out = io.StringIO()
        with (
            unittest.mock.patch("sys.stdin", io.StringIO("\n")),
            contextlib.redirect_stdout(out),
        ):
            cycle._confirm(args, cycle.CyclePlan())
        lines = out.getvalue().splitlines()
        self.assertTrue(lines[0].startswith("[prompt] Clear at least 1.0 m"))
        self.assertTrue(lines[0].endswith("[button: Start]"))
        self.assertEqual(lines[-1], "[prompt-done]")

    def test_closing_the_panel_prompt_cancels(self) -> None:
        args = self._args("--web-prompts")
        with (
            unittest.mock.patch("sys.stdin", io.StringIO("")),
            contextlib.redirect_stdout(io.StringIO()),
            self.assertRaises(SystemExit) as ctx,
        ):
            cycle._confirm(args, cycle.CyclePlan())
        self.assertIn("Cancelled", str(ctx.exception))

    def test_panel_card(self) -> None:
        from almond_axol.serve.commands import COMMANDS

        cmd = COMMANDS["diag.base-cycle"]
        self.assertEqual(cmd.label, "Base cycle")
        self.assertEqual(cmd.section, "test")
        self.assertEqual(cmd.hardware_profiles, ("axol",))
        self.assertTrue(cmd.uses_can_bus)
        # No arm motors move, so the Axol motor-fault gate doesn't apply.
        self.assertFalse(cmd.drives_motors)

    def test_test_names_match(self) -> None:
        from almond_axol.serve.commands import COMMANDS

        self.assertEqual(
            [
                COMMANDS[c].label
                for c in ("diag.arm-cycle", "diag.lift-cycle", "diag.base-cycle")
            ],
            ["Arm cycle", "Lift cycle", "Base cycle"],
        )


if __name__ == "__main__":
    unittest.main()
