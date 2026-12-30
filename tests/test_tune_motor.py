"""tune.motor on a simulated arm: a motor that pushes unevenly, read through an
encoder with a fixed error, answered by a real MotorCorrection message."""

import json
import math
import re
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from almond_axol.cli.tune import motor as tune_motor
from almond_axol.constants import ARM_JOINTS
from almond_axol.motor import Joint
from almond_axol.robot import calibration, config
from almond_axol.robot.axol import closer_end_stop
from almond_axol.robot.motor_correction import MotorCorrection, MotorIdentity
from almond_axol.tuning import motor_push as push
from almond_axol.tuning.motion import load_motion

N = push.CYCLES_PER_TURN
MOTOR = MotorIdentity(2026051001, 260516, 1841, 1, 11765, 524288)


def reading_error(q: np.ndarray) -> np.ndarray:  # rad, joint frame
    return 0.0015 * np.sin(40 * q) + 0.001 * np.cos(27 * q)


class Core:
    """The parts of the core's correction the message drives, in the motor frame."""

    def __init__(self, text: str) -> None:
        self.reading = lambda p: np.zeros_like(p)
        self.push: dict[tuple[str, int], list[tuple[float, float, complex]]] = {}
        for line in text.splitlines():
            key, *rest = line.split()
            v = [float(x) for x in rest]
            if key == "reading":
                grid = v[0] + v[1] * np.arange(len(v) - 2)
                errors = v[2:]
                self.reading = lambda p, g=grid, e=errors: np.interp(p, g, e, 0, 0)
            elif key == "push":
                self.cycles, self.delay = v
            elif key in ("up", "dn"):
                self.push.setdefault((key, int(v[0])), []).append(
                    (v[1], v[2], complex(v[3], v[4]))
                )

    def amplitude(self, key: str, h: int, speed: float, load: float) -> complex:
        rows = self.push.get((key, h), [])
        speeds = sorted({r[0] for r in rows})
        if not speeds:
            return 0j
        at = [
            np.interp(
                load,
                [r[1] for r in rows if r[0] == s],
                [r[2] for r in rows if r[0] == s],
            )
            for s in speeds
        ]
        return complex(np.interp(speed, speeds, at))


class Arm:
    """Flies a swing: each harmonic's ripple is ``answer * (uneven - push)``."""

    def __init__(self, uneven: float, turns: int = 0, coupling: float = 1.0) -> None:
        self.uneven, self.turns, self.coupling = uneven, turns, coupling
        self.flown: list[MotorCorrection | None] = []

    def fly(self, session: tune_motor._Session, correction) -> Path:
        self.flown.append(correction)
        rng = np.random.default_rng(len(self.flown))
        offset = session.offset - self.turns * 2 * math.pi
        core = Core(
            correction.message(session.side_index, session.motor_id, offset)
            if correction
            else ""
        )
        motion = load_motion(str(session.motion_path))
        column = (0 if session.is_left else 7) + ARM_JOINTS.index(session.joint)
        q = motion.q[:, column].astype(float)
        v = np.convolve(np.gradient(q) * motion.rate, np.ones(5) / 5, "same")
        # Turns round where the arm hangs straight down, as on the robot.
        gravity = 20 * np.sin(q)
        wobble = np.zeros_like(q)
        total = np.zeros_like(q)
        fade = np.clip(np.abs(v) / 0.05, 0, 1)
        for h in push.HARMONICS:
            omega = h * N * v  # rad/s, negative while the angle falls
            uneven = self.uneven * (0.04 + 0.05 * h) * gravity * np.exp(1.3j * h)
            uneven = np.where(v < 0, uneven, 0.8 * uneven)
            pushed = np.array(
                [
                    core.amplitude("up" if s < 0 else "dn", h, abs(math.degrees(s)), g)
                    for s, g in zip(v, gravity)
                ]
            ) * np.exp(-1j * h * N * offset)
            # A real force answers with the conjugate when the phase runs back.
            answer = 0.12 * np.exp(1j * np.sign(v) * (0.6 - np.abs(omega) / 190))
            speed = (uneven + self.coupling * pushed) * answer * fade
            moving = np.abs(omega) > 6
            swing = speed * np.exp(1j * h * N * q)
            wobble[moving] += np.real(swing[moving] / (1j * omega[moving]))
            # The core works from the reply to the tick before.
            seen = np.r_[q[0], q[:-1]] + v * push.APPLY_DELAY_S
            total += np.real(pushed * np.exp(1j * h * N * seen)) * fade
        actual = q + wobble
        raw = actual - offset
        t = np.arange(len(q)) / motion.rate
        rows = {k: [] for k in ("side", "motor_id", "t", "meas_p", "cmd_v_fast")}
        extra = {k: [] for k in ("motor_v", "gravity_ff", "total_ff")}
        kp = session._config().kp
        for i, joint in enumerate(ARM_JOINTS):
            own = joint is session.joint
            seen = raw + reading_error(actual) if own else 0.2 * wobble
            seen = seen + rng.normal(0, 2e-6, len(q))
            lead = np.r_[seen[0], seen[:-1]] + v * push.READING_LEAD_S
            rows["side"].append(np.full(len(q), session.side_index))
            rows["motor_id"].append(np.full(len(q), i + 1))
            rows["t"].append(t)
            rows["meas_p"].append(seen)
            rows["cmd_v_fast"].append(v if own else 0 * v)
            extra["motor_v"].append(np.gradient(actual, t) if own else 0 * v)
            extra["gravity_ff"].append(gravity if own else 0 * v)
            extra["total_ff"].append(
                gravity + total + kp * core.reading(lead) if own else 0 * v
            )
        names = "friction inertia damping stiction dither stribeck".split()
        path = session.folder / f"swing{len(self.flown):02d}_rt.npz"
        np.savez(
            path,
            **{k: np.concatenate(x) for k, x in (rows | extra).items()},
            **{f"{n}_ff": np.zeros(len(q) * len(ARM_JOINTS)) for n in names},
        )
        return path


class MeasureTest(unittest.TestCase):
    def measure(
        self, arm: Arm, joint=Joint.SHOULDER_1, is_left=False, saved=None, **kw
    ):
        with tempfile.TemporaryDirectory() as folder:
            offset = closer_end_stop(joint, is_left)[0]
            session = tune_motor._Session(joint, is_left, MOTOR, offset, Path(folder))
            entry = {"motor_correction": saved.to_json()} if saved else {}
            with (
                patch.object(tune_motor, "joint_calibration", lambda *_: entry),
                patch.object(tune_motor._Session, "fly", lambda s, c: arm.fly(s, c)),
                patch("builtins.print"),
            ):
                return tune_motor.measure(session, **kw)

    def test_even_motor_needs_nothing(self) -> None:
        arm = Arm(uneven=0.05)
        outcome = self.measure(arm)
        self.assertIs(outcome.result, tune_motor.Result.HEALTHY)
        self.assertEqual(arm.flown, [None])

    def test_check_only_flies_once(self) -> None:
        arm = Arm(uneven=1.0)
        outcome = self.measure(arm, check_only=True)
        self.assertIs(outcome.result, tune_motor.Result.NEEDS_CORRECTION)
        self.assertEqual(len(arm.flown), 1)

    def test_uneven_motor_is_corrected(self) -> None:
        for joint, is_left, turns in (
            (Joint.SHOULDER_1, False, 0),
            (Joint.SHOULDER_1, True, 1),
            (Joint.SHOULDER_2, False, -1),
        ):
            with self.subTest(joint=joint, is_left=is_left, turns=turns):
                arm = Arm(uneven=1.0, turns=turns)
                outcome = self.measure(arm, joint, is_left)
                self.assertIs(outcome.result, tune_motor.Result.CORRECTED, outcome)
                self.assertLess(outcome.correction.shake["change"], -0.6)
                self.assertIn(len(arm.flown), range(14, 19))
                self.assertEqual(outcome.correction.motor, MOTOR)
                # Survives the calibration file.
                doc = json.loads(json.dumps(outcome.correction.to_json()))
                again = MotorCorrection.from_json(doc)
                self.assertEqual(again.speeds_deg, (50.0,))

    def test_running_it_again_starts_from_the_saved_correction(self) -> None:
        first = self.measure(Arm(uneven=1.0)).correction
        arm = Arm(uneven=1.0, turns=1)
        again = self.measure(arm, saved=first)
        self.assertIs(again.result, tune_motor.Result.CORRECTED, again)
        self.assertLess(again.correction.shake["change"], first.shake["change"] + 0.02)
        # Its first swing after the test pushes is the saved push itself.
        for old, new in zip(
            np.ravel(np.array(first.push)), np.ravel(np.array(arm.flown[5].push))
        ):
            self.assertAlmostEqual(abs(old - new), 0.0, places=4)

    def test_reading_too_far_off_to_correct_saves_nothing(self) -> None:
        far = push.ReadingMap(0.0, 0.1, np.array([0.0, 0.02, 0.0]))
        arm = Arm(uneven=1.0)
        with patch.object(push, "fit_reading_error", lambda _: far):
            outcome = self.measure(arm)
        self.assertIs(outcome.result, tune_motor.Result.FAILED)
        self.assertIn("Contact Almond", outcome.reason)
        self.assertEqual(len(arm.flown), 1)

    def test_push_that_does_nothing_is_not_saved(self) -> None:
        arm = Arm(uneven=1.0, coupling=0.0)
        outcome = self.measure(arm)
        self.assertIs(outcome.result, tune_motor.Result.FAILED)
        self.assertIsNone(outcome.correction)

    def test_moves_are_named_as_the_operator_sees_them(self) -> None:
        for joint, away in ((Joint.SHOULDER_1, "forward"), (Joint.SHOULDER_2, "out")):
            for is_left in (True, False):
                q = tune_motor.swing_motion(joint, is_left).q
                q = q[:, (0 if is_left else 7) + ARM_JOINTS.index(joint)]
                first = np.diff(q)[np.flatnonzero(np.abs(np.diff(q)) > 1e-6)[0]]
                session = tune_motor._Session.__new__(tune_motor._Session)
                session.joint, session.is_left = joint, is_left
                leg = push.DOWN if first > 0 else push.UP
                self.assertEqual(session.ways[leg], away)

    def test_swing_stays_inside_the_limits_and_clear_of_the_body(self) -> None:
        from almond_axol.tuning.motion import _motion_limits

        lo, hi = _motion_limits()
        for joint in tune_motor.JOINTS:
            for is_left in (True, False):
                motion = tune_motor.swing_motion(joint, is_left)
                self.assertTrue((motion.q >= lo - 1e-6).all())
                self.assertTrue((motion.q <= hi + 1e-6).all())
                self.assertEqual(int((np.ptp(motion.q, axis=0) > 1e-6).sum()), 1)
                self.assertLess(math.degrees(motion.peak_velocity().max()), 51)
                # shoulder_2 never crosses to the body's side.
                out = -motion.q[:, 1] if is_left else motion.q[:, 8]
                self.assertGreater(math.degrees(out.min()), 9.9)


class JudgeTest(unittest.TestCase):
    KEYS = [(d, s) for d in (push.UP, push.DOWN) for s in push.SPEEDS_DEG]
    WAYS = {push.UP: "back", push.DOWN: "forward"}

    def rounds(self, **changes):
        run = {k: push.Shake(0.05, 0.10, 0.05) for k in self.KEYS}
        run |= {k: push.Shake(*v) for k, v in changes.get("cells", {}).items()}
        return run

    def test_one_worse_move_is_refused(self) -> None:
        before = [self.rounds()] * 3
        good = {k: push.Shake(0.05, 0.03, 0.03) for k in self.KEYS}
        self.assertTrue(push.judge(before, [good] * 3, self.WAYS).better)
        bad = good | {(push.DOWN, 50.0): push.Shake(0.05, 0.12, 0.03)}
        verdict = push.judge(before, [bad] * 3, self.WAYS)
        self.assertFalse(verdict.better)
        self.assertIn("forward at 50", verdict.reason)
        self.assertFalse(
            push.judge(before, [good, good, self.rounds()], self.WAYS).better
        )


def correction(**changes) -> MotorCorrection:
    row = (1 + 1j, 2 + 0j)
    speed = (row, row)
    values = dict(
        motor=MOTOR,
        cycles_per_turn=N,
        delay_s=0.0055,
        speeds_deg=(25.0, 50.0),
        loads_nm=(0.0, 20.0),
        push=((speed, speed), (speed, speed)),
        reading_start=0.0,
        reading_step=0.1,
        reading_error=(0.0, 0.001, 0.0),
        gains={"kd": 5.0},
    )
    return MotorCorrection(**(values | changes))


class CorrectionTest(unittest.TestCase):
    def test_unusable_values_are_refused(self) -> None:
        for bad in (
            {"loads_nm": (20.0, 0.0)},
            {"speeds_deg": (25.0,)},
            {"reading_error": (0.0, 0.02, 0.0)},
            {"reading_error": (0.0, 0.001, 0.001)},
            {"gains": {"kp": 900.0}},
            {"gains": {"kd": 9.0}},
            {"cycles_per_turn": math.nan},
        ):
            with self.subTest(bad), self.assertRaises(ValueError):
                correction(**bad)
        for doc in (None, {}, {"motor": {}}, []):
            with self.assertRaises(ValueError):
                MotorCorrection.from_json(doc)

    def test_saved_push_is_found_again_after_zeroing(self) -> None:
        old = replace(
            correction(),
            speeds_deg=tune_motor._TABLE_SPEEDS_DEG,
            loads_nm=push.LOADS_NM,
            push=(
                (((1 + 1j,) * len(push.LOADS_NM),) * 2,)
                * len(tune_motor._TABLE_SPEEDS_DEG),
            )
            * 2,
        )
        entry = {"motor_correction": old.to_json()}

        def saved(counts: int):
            motor = replace(MOTOR, encoder_zero=MOTOR.encoder_zero + counts)
            with (
                tempfile.TemporaryDirectory() as folder,
                patch.object(tune_motor, "joint_calibration", lambda *_: entry),
                patch.object(tune_motor, "hub_serial", lambda: "hub"),
            ):
                session = tune_motor._Session(
                    Joint.SHOULDER_1, False, motor, 0.3, Path(folder)
                )
                return session.saved()

        before, after = saved(0), saved(1337)
        less = 2 * math.pi * 1337 / MOTOR.encoder_counts  # the motor now reads
        h = np.array(push.HARMONICS)[:, None]
        for d in (push.UP, push.DOWN):
            np.testing.assert_allclose(
                after[d] * np.exp(-1j * h * N * less), before[d], atol=1e-9
            )
        self.assertIsNone(saved(MOTOR.encoder_counts // 8))

    def test_message_follows_the_zero(self) -> None:
        text = correction().message(1, 1, 0.5)
        self.assertIn("motor 1 1\n", text)
        start = float(re.search(r"^reading (\S+)", text, re.M).group(1))
        self.assertAlmostEqual(start, -0.5)
        first = re.search(r"^up 1 25.0 0.0 (\S+) (\S+)$", text, re.M)
        got = complex(float(first.group(1)), float(first.group(2)))
        want = (1 + 1j) * np.exp(1j * N * 0.5)
        self.assertAlmostEqual(abs(got - want), 0.0, places=4)


class CalibrationFileTest(unittest.TestCase):
    def test_saved_loaded_and_cleared(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            local, factory = Path(folder) / "c.json", Path(folder) / "f.json"
            with (
                patch.object(calibration, "FACTORY_CALIBRATION_PATH", factory),
                patch.object(calibration, "CALIBRATION_PATH", local),
                patch.object(config, "FACTORY_CALIBRATION_PATH", factory),
                patch.object(config, "CALIBRATION_PATH", local),
                patch.object(config, "MOTOR_MODELS_PATH", Path(folder) / "m.json"),
                patch.object(config, "hub_serial", lambda: "hub"),
                patch.object(calibration.load_calibration, "__defaults__", (local,)),
                patch.dict(
                    calibration.load_factory_calibration.__globals__,
                    FACTORY_CALIBRATION_PATH=factory,
                ),
            ):
                plain = config.AxolConfig().right.shoulder_1.kd
                calibration.update_joint_calibration(
                    "right",
                    "shoulder_1",
                    motor_correction=correction(),
                    hub_serial="hub",
                    path=local,
                )
                loaded = calibration.load_motor_corrections("hub")
                self.assertEqual(loaded, {("right", "shoulder_1"): correction()})
                self.assertEqual(calibration.load_motor_corrections("other"), {})
                self.assertEqual(config.AxolConfig().right.shoulder_1.kd, 5.0)
                self.assertEqual(config.AxolConfig().left.shoulder_1.kd, plain)
                with config.without_motor_corrections():
                    self.assertEqual(config.AxolConfig().right.shoulder_1.kd, plain)
                # A later friction calibration sets it aside.
                both = {"stribeck_dfs": 0.5, "motor_correction": correction().to_json()}
                with (
                    patch.object(calibration, "joint_calibration", lambda *_: both),
                    self.assertLogs(calibration._logger),
                ):
                    self.assertEqual(calibration.load_motor_corrections("hub"), {})
                # "Measured, needs none" also overrides the factory's.
                factory.write_text(local.read_text())
                calibration.update_joint_calibration(
                    "right",
                    "shoulder_1",
                    motor_correction=None,
                    hub_serial="hub",
                    path=local,
                )
                self.assertEqual(calibration.load_motor_corrections("hub"), {})
                self.assertEqual(config.AxolConfig().right.shoulder_1.kd, plain)
                # A damaged one is dropped, the rest of the joint stays.
                doc = json.loads(local.read_text())
                doc["right"]["shoulder_1"] = {"kp": 200.0, "motor_correction": {"x": 1}}
                local.write_text(json.dumps(doc))
                factory.unlink()
                self.assertEqual(calibration.load_motor_corrections("hub"), {})
                self.assertEqual(config.AxolConfig().right.shoulder_1.kp, 200.0)


if __name__ == "__main__":
    unittest.main()
