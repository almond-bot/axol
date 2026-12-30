"""The whole-arm gravity fit from held poses (tuning/arm_gravity.py) and
tune.factory's last step, which holds the poses, fits, saves and reports
how accurately the arm will hold a pose."""

from __future__ import annotations

import asyncio
import io
import math
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from unittest import mock

import numpy as np

from almond_axol.cli.tune import factory
from almond_axol.constants import ARM_JOINTS, Joint
from almond_axol.robot.config import AxolConfig
from almond_axol.robot.gravity import GravityCompensator
from almond_axol.tuning import arm_gravity as ag

LEFT = True


def _truth(cfg: AxolConfig) -> AxolConfig:
    """The arm as built: a heavier wrist (a camera the model doesn't
    know), and a forearm heavier with its CoM off."""
    arm = cfg.left
    w3, el = arm.wrist_3, arm.elbow
    return replace(
        cfg,
        left=replace(
            arm,
            wrist_3=replace(w3, mass=w3.mass + 0.12),
            elbow=replace(
                el,
                mass=el.mass * 1.08,
                com=(el.com[0] + 0.01, el.com[1], el.com[2] - 0.008),
            ),
        ),
    )


def _poses(truth: AxolConfig, noise: float = 0.03, seed: int = 0) -> list[ag.HeldPose]:
    rng = np.random.default_rng(seed)
    gc = GravityCompensator(truth)
    fo = ag._offsets(AxolConfig(), LEFT)
    out = []
    for joint in factory._HOLD_GROUPS:
        for pose in factory._hold_pose_targets(joint, LEFT):
            q = np.array([pose[j] for j in ARM_JOINTS])
            tau = gc.gravity_arm(q, is_left=LEFT) + fo + rng.normal(0, noise, 7)
            out.append(ag.HeldPose(q, tau, np.full(7, 0.3), joint.value))
    return out


class FitTest(unittest.TestCase):
    def test_the_fit_finds_the_load_the_model_misses(self) -> None:
        cfg = AxolConfig()
        truth = _truth(cfg)
        fit = ag.fit_arm_gravity(_poses(truth), LEFT, cfg)
        self.assertTrue(fit.accepted, fit.reason)
        self.assertLess(fit.cv_after, 0.4 * fit.cv_before)
        # It predicts poses it never saw: random ones across the joint limits.
        from almond_axol.robot.axol import arm_limits

        rng = np.random.default_rng(1)
        true_gc = GravityCompensator(truth)
        before = GravityCompensator(cfg)
        after = GravityCompensator(ag.apply_fit(cfg, LEFT, fit))
        e0, e1 = [], []
        for _ in range(100):
            q = np.array([rng.uniform(*arm_limits(j, LEFT)) for j in ARM_JOINTS])
            t = true_gc.gravity_arm(q, is_left=LEFT)
            e0.append(t - before.gravity_arm(q, is_left=LEFT))
            e1.append(t - after.gravity_arm(q, is_left=LEFT))
        self.assertLess(
            np.sqrt(np.mean(np.square(e1))), 0.3 * np.sqrt(np.mean(np.square(e0)))
        )

    def test_a_weighed_mass_is_kept(self) -> None:
        cfg = AxolConfig()
        fit = ag.fit_arm_gravity(
            _poses(_truth(cfg)), LEFT, cfg, fixed_mass={Joint.WRIST_3}
        )
        (wrist,) = [link for link in fit.links if link.joint == Joint.WRIST_3]
        self.assertAlmostEqual(wrist.mass, wrist.mass_before, places=4)

    def test_a_right_model_is_left_alone(self) -> None:
        cfg = AxolConfig()
        fit = ag.fit_arm_gravity(_poses(cfg, noise=0.05), LEFT, cfg)
        self.assertFalse(fit.accepted)
        self.assertIn("already predict", fit.reason)

    def test_a_motor_offset_is_not_taken_for_a_link_weight(self) -> None:
        """A sweep fitted against a wrong model leaves a false offset (1 Nm on
        one robot's shoulder_2). The links are right, so only it may change."""
        cfg = AxolConfig()
        arm = cfg.left
        friction = replace(arm.shoulder_2.friction, fo=arm.shoulder_2.friction.fo + 1.0)
        wrong = replace(
            cfg,
            left=replace(arm, shoulder_2=replace(arm.shoulder_2, friction=friction)),
        )
        fit = ag.fit_arm_gravity(_poses(cfg), LEFT, wrong)
        self.assertTrue(fit.accepted, fit.reason)
        self.assertAlmostEqual(
            fit.offsets[1], cfg.left.shoulder_2.friction.fo, delta=0.2
        )
        for link in fit.links:
            self.assertLess(link.com_shift_m, 0.015, link.joint)
        kept = ag.fit_arm_gravity(_poses(cfg), LEFT, wrong, fit_offsets=False)
        np.testing.assert_allclose(kept.offsets, ag._offsets(wrong, LEFT), atol=1e-4)

    def test_a_large_change_is_kept_and_pointed_out(self) -> None:
        cfg = AxolConfig()
        poses = _poses(cfg)
        # Something pushing on the arm: 3 Nm on the elbow in every pose.
        pushed = [replace(p, tau=p.tau + np.eye(7)[3] * 3.0) for p in poses]
        with (
            mock.patch.object(ag, "LARGE_COM_SHIFT_M", 0.005),
            mock.patch.object(ag, "LARGE_OFFSET_NM", 1.0),
        ):
            fit = ag.fit_arm_gravity(pushed, LEFT, cfg)
        self.assertTrue(fit.accepted, fit.reason)
        self.assertTrue([n for n in fit.notes if n.startswith("elbow needs")])
        self.assertIn("Large change: elbow", "\n".join(ag.summarize(fit)))

    def test_accuracy_turns_torque_error_into_degrees_and_mm(self) -> None:
        cfg = AxolConfig()
        q = np.array([0.0, -0.3, 0.0, -1.2, 0.0, 0.0, 0.0])
        g = GravityCompensator(cfg).gravity_arm(q, is_left=LEFT)
        fo = ag._offsets(cfg, LEFT)
        kp = np.full(7, 200.0)
        err = np.zeros(7)
        err[3] = 1.0  # 1 Nm the elbow needs and isn't given
        pose = ag.HeldPose(q, g + fo + err, np.zeros(7))
        (row,) = ag.accuracy([pose], LEFT, cfg, kp)
        self.assertAlmostEqual(row.gravity_deg[3], math.degrees(1.0 / 200.0), places=6)
        self.assertAlmostEqual(
            float(np.max(np.abs(np.delete(row.gravity_deg, 3)))), 0.0
        )
        self.assertGreater(row.tip_gravity_mm, 0.5)
        self.assertEqual(row.tip_band_mm, 0.0)


class _Arm:
    """A simulated arm: each joint holds the true gravity torque at its
    pose, plus friction against the side it was approached from."""

    def __init__(self, truth: AxolConfig, band: float = 0.25) -> None:
        self.gc = GravityCompensator(truth)
        self.fo = ag._offsets(AxolConfig(), LEFT)
        self.band = band
        self.q = {j: 0.0 for j in ARM_JOINTS}
        self.came_from = {j: 0.0 for j in ARM_JOINTS}
        self.motors = {j: _Motor(self, j) for j in ARM_JOINTS}

    def torque(self, j: Joint) -> float:
        q = np.array([self.q[k] for k in ARM_JOINTS])
        g = self.gc.gravity_arm(q, is_left=LEFT)
        i = ARM_JOINTS.index(j)
        return float(g[i] + self.fo[i] + self.band * self.came_from[j])

    async def ramp(self, motors, targets) -> None:
        for j, t in targets.items():
            if abs(t - self.q[j]) > 1e-9:
                self.came_from[j] = math.copysign(1.0, self.q[j] - t)
            self.q[j] = t


class _Motor:
    def __init__(self, arm: _Arm, joint: Joint) -> None:
        self.arm, self.joint, self._is_left, self.hold = arm, joint, LEFT, None

    @property
    def position(self) -> float:
        return self.arm.q[self.joint]

    @property
    def torque(self) -> float:
        return self.arm.torque(self.joint)

    async def set_impedance(self, *args) -> None:
        pass


class HoldPhaseTest(unittest.TestCase):
    def _run(self, args) -> tuple[dict, list, str]:
        cfg = AxolConfig()
        arm = _Arm(_truth(cfg))
        saved: list[tuple] = []
        results: dict = {}

        async def home(motors) -> None:
            await arm.ramp(motors, {j: 0.0 for j in ARM_JOINTS})

        out = io.StringIO()
        with (
            mock.patch.object(factory, "_ramp_verified", arm.ramp),
            mock.patch.object(factory, "_home_all", home),
            mock.patch.object(factory, "_HOLD_SETTLE_S", 0.0),
            mock.patch.object(factory, "_HOLD_MEASURE_S", 0.04),
            mock.patch.object(factory, "_HOLD_HZ", 100.0),
            mock.patch.object(
                factory,
                "update_joint_calibration",
                lambda *a, **k: saved.append((a, k)),
            ),
            mock.patch.object(factory, "AxolConfig", lambda: cfg),
            redirect_stdout(out),
        ):
            asyncio.run(factory._hold_phase(arm.motors, LEFT, results, "HUB", args))
        return results, saved, out.getvalue()

    def test_the_held_poses_fit_save_and_report(self) -> None:
        results, saved, out = self._run(None)
        self.assertIn("Whole-arm gravity fit saved.", out)
        self.assertTrue(saved)
        wrist = [k for a, k in saved if a[1] == "wrist_3" and "mass" in k]
        self.assertTrue(wrist)
        self.assertGreater(wrist[0]["mass"], AxolConfig().left.wrist_3.mass)
        self.assertIn("mass", results["wrist_3"])
        # The motors' offsets are saved with the links they were fitted with.
        offsets = [k["friction"] for _, k in saved if "friction" in k]
        self.assertEqual(len(offsets), 7)
        self.assertIn("fo", results["elbow"]["friction"])
        self.assertIn("Accuracy check", out)
        # The two-sided holds cancel the friction: the fit isn't thrown by it,
        # and the band is reported.
        self.assertIn("friction can add up to", out)

    def test_keep_gravity_only_reports(self) -> None:
        import argparse

        results, saved, out = self._run(argparse.Namespace(keep_gravity=True))
        self.assertFalse(saved)
        self.assertFalse(results)
        self.assertNotIn("Whole-arm gravity fit", out)
        self.assertIn("Accuracy check", out)

    def test_an_error_friction_cannot_explain_is_warned_about(self) -> None:
        cfg = AxolConfig()
        for band, warned in ((0.0, True), (2.0, False)):
            poses = [replace(p, band=np.full(7, band)) for p in _poses(_truth(cfg))]
            out = io.StringIO()
            with (
                mock.patch.object(factory, "AxolConfig", lambda: cfg),
                redirect_stdout(out),
            ):
                self.assertEqual(
                    factory._report_accuracy(poses, LEFT, "left"), not warned
                )
            self.assertEqual("larger than friction" in out.getvalue(), warned)


class HoldPosesTest(unittest.TestCase):
    def test_poses_are_the_sweep_postures_inside_the_limits(self) -> None:
        from almond_axol.robot.axol import arm_limits

        self.assertNotIn(Joint.SHOULDER_3, factory._HOLD_GROUPS)
        for is_left in (True, False):
            for joint in factory._HOLD_GROUPS:
                for pose in factory._hold_pose_targets(joint, is_left):
                    for sign in (1.0, -1.0):
                        for j, q in factory._approach(pose, sign, is_left).items():
                            lo, hi = arm_limits(j, is_left)
                            self.assertTrue(lo <= q <= hi, (joint, j, q))


if __name__ == "__main__":
    unittest.main()


class RefitFromSettlesTest(unittest.TestCase):
    def test_settles_logged_in_use_refit_the_model(self) -> None:
        import argparse
        import tempfile
        from pathlib import Path

        from almond_axol.cli.tune import gravity_refit
        from almond_axol.jog import settle_log

        cfg = AxolConfig()
        truth = _truth(cfg)
        kp = np.array(
            [float(getattr(cfg.resolved().left, j.value).kp) for j in ARM_JOINTS]
        )
        true_gc, model_gc = GravityCompensator(truth), GravityCompensator(cfg)
        rng = np.random.default_rng(3)
        records = []
        poses = [
            p for g in factory._HOLD_GROUPS for p in factory._hold_pose_targets(g, LEFT)
        ]
        for k in range(40):
            pose = poses[k % len(poses)]
            q = np.array([pose[j] for j in ARM_JOINTS]) + rng.normal(0, 0.05, 7)
            # The settle's offset is the torque the model misses over kp.
            missing = true_gc.gravity_arm(q, is_left=LEFT) - model_gc.gravity_arm(
                q, is_left=LEFT
            )
            offset = np.concatenate(
                [missing / kp + rng.normal(0, 2e-4, 7), np.zeros(7)]
            )
            records.append(
                {
                    "t": 1.0,
                    "arms": ["left"],
                    "target": [*q, *np.zeros(7)],
                    "offset": list(offset),
                }
            )
        saved = []
        with tempfile.TemporaryDirectory() as tmp:
            out = io.StringIO()
            with (
                mock.patch.object(settle_log, "read", return_value=records),
                mock.patch.object(
                    gravity_refit, "CALIBRATION_PATH", Path(tmp) / "none.json"
                ),
                mock.patch.object(gravity_refit, "AxolConfig", lambda: cfg),
                mock.patch.object(
                    gravity_refit,
                    "update_joint_calibration",
                    lambda *a, **k: saved.append((a, k)),
                ),
                redirect_stdout(out),
            ):
                gravity_refit.run(argparse.Namespace(save=True, arms="left"))
        self.assertIn("Saved.", out.getvalue())
        wrist = [k for a, k in saved if a[1] == "wrist_3"]
        self.assertGreater(wrist[0]["mass"], cfg.left.wrist_3.mass)

    def test_too_few_settles_say_what_to_do(self) -> None:
        import argparse

        from almond_axol.cli.tune import gravity_refit
        from almond_axol.jog import settle_log

        out = io.StringIO()
        with (
            mock.patch.object(settle_log, "read", return_value=[]),
            redirect_stdout(out),
        ):
            gravity_refit.run(argparse.Namespace(save=True, arms="both"))
        self.assertIn("Not enough yet", out.getvalue())
