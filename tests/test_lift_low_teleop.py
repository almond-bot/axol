"""Teleop on the parcel Jelly with the lift low.

With the lift fully down the deck sits close under the shoulders: the upper
arms rest in its collision shell, and an arm pulled in near the middle can
end up pinned between the deck and the shoulder bar.

- Box mode keeps the pair square when one hand can't reach its slot: the
  free hand is held back by as much as the pinned one misses.
- Only a hand held up by the deck raises its target (or the box), not an
  upper arm or elbow resting in the deck's shell.
"""

from __future__ import annotations

import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import almond_axol.teleop.worker as worker_mod
from almond_axol.kinematics.config import KinematicsConfig
from almond_axol.teleop.config import VRTeleopConfig
from almond_axol.teleop.worker import (
    _PAIR_SQUARE_MAX_M,
    _PAIR_SQUARE_RATE_M_S,
    IKWorker,
)
from almond_axol.vr.models import VRFrame, VRPose, VRPosition, VRQuaternion

_EYE = np.eye(3, dtype=np.float32)


def _targets() -> dict:
    return {
        "left": (np.array((0.3, 0.15, 0.5), np.float32), _EYE),
        "right": (np.array((0.3, -0.15, 0.5), np.float32), _EYE),
    }


class SquarePairTest(unittest.TestCase):
    """_square_pair against a fake solver whose hands land where told."""

    def _worker(self, miss: dict[str, np.ndarray]) -> IKWorker:
        worker = IKWorker.__new__(IKWorker)
        self.fed = {
            side: np.asarray(p, np.float64) for side, (p, _) in _targets().items()
        }

        def fk(_q):
            # Each hand lands on the target it was fed, off by ``miss``.
            return tuple(
                (self.fed[side] + miss[side], _EYE) for side in ("left", "right")
            )

        worker._solver = SimpleNamespace(fk=fk)
        return worker

    def setUp(self) -> None:
        self.clock = _Clock()
        patcher = patch.object(worker_mod, "time", self.clock)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _tick(self, worker: IKWorker, box: object) -> dict:
        self.clock.t += 1.0 / 120.0
        out = worker._square_pair(box, _targets(), np.zeros(14), _EYE, self.clock.t)
        self.fed = {side: np.asarray(out[side][0], np.float64) for side in out}
        return out

    def test_free_hand_matches_the_hand_that_cannot_reach(self) -> None:
        stuck = np.array((0.010, 0.02, -0.004))  # 0.02 along the width
        worker = self._worker({"left": np.zeros(3), "right": stuck})
        box = object()
        first = self._tick(worker, box)
        for side, (pos, _) in _targets().items():
            np.testing.assert_allclose(first[side][0], pos)
        for _ in range(120):
            out = self._tick(worker, box)
        # The left hand is held back by the right's miss across the pair
        # (not along the width, which is the squeeze's), and the right's
        # target stays where it was.
        np.testing.assert_allclose(
            out["left"][0] - _targets()["left"][0], (0.010, 0.0, -0.004), atol=1e-6
        )
        np.testing.assert_allclose(out["right"][0], _targets()["right"][0], atol=1e-6)

    def test_a_lag_both_hands_share_is_left_alone(self) -> None:
        lag = np.array((-0.006, 0.0, 0.002))
        worker = self._worker({"left": lag, "right": lag})
        box = object()
        for _ in range(120):
            out = self._tick(worker, box)
        for side, (pos, _) in _targets().items():
            np.testing.assert_allclose(out[side][0], pos, atol=1e-6)

    def test_a_mirrored_lag_is_left_alone(self) -> None:
        # Both hands behind a turn of the box: one forward, one back.
        lag = np.array((0.006, 0.0, 0.0))
        worker = self._worker({"left": lag, "right": -lag})
        box = object()
        for _ in range(120):
            out = self._tick(worker, box)
        for side, (pos, _) in _targets().items():
            np.testing.assert_allclose(out[side][0], pos, atol=1e-6)

    def test_hold_back_ramps_in(self) -> None:
        worker = self._worker(
            {"left": np.zeros(3), "right": np.array((0.02, 0.0, 0.0))}
        )
        box = object()
        self._tick(worker, box)
        out = self._tick(worker, box)
        shift = out["left"][0] - _targets()["left"][0]
        self.assertAlmostEqual(
            float(np.linalg.norm(shift)), _PAIR_SQUARE_RATE_M_S / 120.0, 6
        )

    def test_hold_back_is_capped(self) -> None:
        worker = self._worker(
            {"left": np.zeros(3), "right": np.array((0.08, 0.0, 0.0))}
        )
        box = object()
        for _ in range(120):
            out = self._tick(worker, box)
        shift = out["left"][0] - _targets()["left"][0]
        self.assertAlmostEqual(float(np.linalg.norm(shift)), _PAIR_SQUARE_MAX_M, 5)

    def test_a_new_box_starts_square(self) -> None:
        worker = self._worker(
            {"left": np.zeros(3), "right": np.array((0.01, 0.0, 0.0))}
        )
        self._tick(worker, object())
        out = self._tick(worker, object())
        for side, (pos, _) in _targets().items():
            np.testing.assert_allclose(out[side][0], pos)


class _Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def perf_counter(self) -> float:
        return self.t

    monotonic = time = perf_counter

    def sleep(self, s: float) -> None:
        self.t += s


def _vr(p: np.ndarray) -> VRPosition:
    # FLU (x forward, y left, z up) to the headset's (x down, y left, z forward).
    return VRPosition(x=-float(p[2]), y=float(p[1]), z=float(p[0]))


class LowLiftSimTest(unittest.TestCase):
    """A real IK worker on the parcel Jelly with the lift fully down."""

    HZ = 120.0

    @classmethod
    def setUpClass(cls) -> None:
        cls.worker = IKWorker(
            VRTeleopConfig(box_mode=True, gripper="parcel_v1", box_grasp="straight"),
            KinematicsConfig(
                robot_model="mobile", gripper="parcel_v1", jelly_design="parcel"
            ),
        )

    def _frame(self, clock, left, right, lock=True, leader=None) -> VRFrame:
        q = VRQuaternion(x=0.0, y=0.0, z=0.0, w=1.0)
        zero = VRPosition(x=0.0, y=0.0, z=0.0)
        return VRFrame(
            l_ee=VRPose(position=_vr(left), quaternion=q),
            r_ee=VRPose(position=_vr(right), quaternion=q),
            l_elbow=zero,
            r_elbow=zero,
            l_lock=lock,
            r_lock=lock,
            box_leader=leader,
            t=clock.t * 1000.0,
        )

    def _ctrl(self, delta, snap) -> np.ndarray:
        """The controller position whose relative mapping moves the gripper
        by ``delta`` (world) from its snap."""
        (cpos, crot), (_fpos, frot) = snap
        v = frot.T @ np.asarray(delta, np.float64)
        return cpos + crot @ np.array((v[2], -v[1], v[0]))

    def _start(self, w, clock):
        w.reset()
        w.set_lift(0.0)
        w._solver.set_posture_pose(w.get_rest_q())
        return w.rest_goal()

    def test_upper_arm_on_the_deck_does_not_lift_a_hand(self) -> None:
        # Per-arm teleop: both hands go down toward the front of the deck
        # and back along it, staying above it while the upper arms rest in
        # its shell.
        w = self.worker
        clock = _Clock()
        with patch.object(worker_mod, "time", clock):
            q = self._start(w, clock)
            l0 = np.array((0.30, 0.20, 1.0))
            r0 = np.array((0.30, -0.20, 1.0))
            for _ in range(30):
                q = np.asarray(w.step(self._frame(clock, l0, r0, lock=False), q))
                clock.t += 1.0 / self.HZ
            q = np.asarray(w.step(self._frame(clock, l0, r0), q))
            clock.t += 1.0 / self.HZ
            snap = {s: (w._snap_ctrl[s], w._snap_fk[s]) for s in ("left", "right")}
            anchor = {s: float(snap[s][1][0][2]) for s in snap}
            m = {"left": 1.0, "right": -1.0}
            p0 = {s: snap[s][1][0].astype(np.float64) for s in snap}
            z = p0["left"][2]
            path = [(0.45, z - 0.08), (0.20, z - 0.02), (0.45, z - 0.08)]
            prev = {s: p0[s] for s in snap}
            rise = 0.0
            for x, zz in path:
                goal = {s: np.array((x, 0.2 * m[s], zz)) for s in snap}
                n = int(1.5 * self.HZ)
                for k in range(n):
                    a = (k + 1) / n
                    a = a**3 * (10 - 15 * a + 6 * a * a)
                    c = {
                        s: self._ctrl(
                            prev[s] + a * (goal[s] - prev[s]) - p0[s], snap[s]
                        )
                        for s in snap
                    }
                    q = np.asarray(w.step(self._frame(clock, c["left"], c["right"]), q))
                    clock.t += 1.0 / self.HZ
                    rise = max(
                        rise, *(float(w._snap_fk[s][0][2]) - anchor[s] for s in snap)
                    )
                prev = goal
        # Read from the upper arm, the clutch anchors rose by up to 47 mm.
        self.assertLess(rise * 1e3, 2.0)

    def _run(self, x0: float, dz: float, y0: float, period: float):
        """Engage, move the hands to the box slots, start box mode, then
        carry the box 0.2 m out and back once. Returns per-tick
        (q, box centre height) for the carry."""
        w = self.worker
        clock = _Clock()
        with patch.object(worker_mod, "time", clock):
            w.reset()
            w.set_lift(0.0)
            w._solver.set_posture_pose(w.get_rest_q())
            q = w.rest_goal()
            out = []
            targets: list = []
            orig_ik = w._solver.ik

            def ik(q_in, **kw):
                targets.append((kw["left_pose"][0], kw["right_pose"][0]))
                return orig_ik(q_in, **kw)

            def step(frame) -> np.ndarray:
                nonlocal q
                targets.clear()
                q = np.asarray(w.step(frame, q), np.float32)
                clock.t += 1.0 / self.HZ
                return q

            l0 = np.array((0.30, 0.20, 1.0))
            r0 = np.array((0.30, -0.20, 1.0))
            with patch.object(w._solver, "ik", ik):
                for _ in range(30):
                    step(self._frame(clock, l0, r0, lock=False))
                step(self._frame(clock, l0, r0))
                snap = {s: (w._snap_ctrl[s], w._snap_fk[s]) for s in ("left", "right")}
                z = float(w._solver.shoulder_positions["left"][2]) - dz
                goal = {
                    "left": np.array((x0, y0 + 0.15, z)),
                    "right": np.array((x0, y0 - 0.15, z)),
                }
                start = {s: snap[s][1][0].astype(np.float64) for s in snap}
                n = int(2.5 * self.HZ)
                for k in range(n + int(0.7 * self.HZ)):
                    a = min(k / n, 1.0)
                    a = a**3 * (10 - 15 * a + 6 * a * a)
                    c = {s: self._ctrl(a * (goal[s] - start[s]), snap[s]) for s in snap}
                    step(self._frame(clock, c["left"], c["right"]))
                hold = {s: self._ctrl(goal[s] - start[s], snap[s]) for s in snap}
                step(self._frame(clock, hold["left"], hold["right"], leader="right"))
                box_snap = w._box_snap
                for _ in range(int(1.5 * self.HZ)):
                    step(
                        self._frame(clock, hold["left"], hold["right"], leader="right")
                    )
                for k in range(int(period * self.HZ)):
                    u = 0.5 * (1 - math.cos(2 * math.pi * k / self.HZ / period))
                    c = self._ctrl((0.2 * u, 0.0, 0.0), box_snap)
                    step(self._frame(clock, hold["left"], c, leader="right"))
                    out.append((q.copy(), float(w._box.center[2])))
        return out

    def test_box_stays_square_with_one_arm_pinned(self) -> None:
        # Box shifted toward the right arm: its hand is pulled in near the
        # middle, where its elbow is pinned between the deck and the
        # shoulder bar and its hand stays ahead of its slot until the box
        # is carried out. The box isn't turned, so the line between the
        # hands should keep its heading all the way out and back.
        s = self.worker._solver
        pair = []
        for q, _ in self._run(x0=0.3, dz=0.2, y0=0.05, period=3.0):
            (pl, _), (pr, _) = s.fk(q)
            pair.append(np.asarray(pl - pr, np.float64))
        pair = np.asarray(pair)
        mean = pair.mean(axis=0)
        across = np.cross((0.0, 0.0, 1.0), mean)
        across /= np.linalg.norm(across)
        skew = pair @ across
        # Unsquared, the hands' offset along the box changed by 16 mm
        # between pulled in and carried out.
        self.assertLess(float(skew.max() - skew.min()) * 1e3, 5.0)

    def test_upper_arm_on_the_deck_does_not_lift_the_box(self) -> None:
        # Hands well above the deck, upper arms resting in its shell. Only a
        # hand held up by the deck may raise the box.
        heights = [z for _, z in self._run(x0=0.25, dz=0.2, y0=0.0, period=2.0)]
        # Read from the upper arm, the box rose 37 mm and fell back each cycle.
        self.assertLess((max(heights) - min(heights)) * 1e3, 3.0)


if __name__ == "__main__":
    unittest.main()
