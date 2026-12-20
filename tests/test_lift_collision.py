"""IK places the Jelly deck by the live lift height.

IK freezes the lift fully raised and solves in the torso frame, which the
lift carries with the arms; lowering it brings the deck (and the lower
column) up toward them. The solver moves those links by the height the lift
reports, and the teleop core forwards that height to the IK worker.
"""

from __future__ import annotations

import logging
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

import jax.numpy as jnp
import numpy as np

from almond_axol.constants import torso_links, upper_arm_guard_links
from almond_axol.kinematics.config import KinematicsConfig
from almond_axol.kinematics.model import lift_link_shift, shared_robot
from almond_axol.kinematics.solver import KinematicsSolver, body_collision_distance
from almond_axol.robot.jelly import Jelly
from almond_axol.teleop.config import VRTeleopConfig
from almond_axol.teleop.core import VRTeleopCore
from almond_axol.teleop.worker import IKWorker, _DeckPlane

_DECK = ("deck",)


class LiftShiftTest(unittest.TestCase):
    def test_jelly_lift_leaves_the_deck_and_lower_column_behind(self) -> None:
        shift, travel = lift_link_shift("mobile", gripper="parallel")
        self.assertAlmostEqual(travel, 0.336)
        names = list(shared_robot("mobile", gripper="parallel").links.names)
        row = {n: shift[names.index(n)] for n in names}
        # Two equal stages: the deck rises twice as fast as the middle one.
        for link in ("jelly", *_DECK):
            np.testing.assert_allclose(row[link], [0, 0, 2], atol=1e-6)
        np.testing.assert_allclose(row["lift_stage"], [0, 0, 1], atol=1e-6)
        # The top section, plate, shoulder bar and arms ride the lift.
        for link in ("base", "lift_plate", "s1", "head", "left_e1", "right_gripper"):
            np.testing.assert_allclose(row[link], 0, atol=1e-6)

    def test_the_parcel_jelly_lift_leaves_its_deck_and_housing_behind(self) -> None:
        kw = {"gripper": "parcel_v1", "jelly": "parcel"}
        shift, travel = lift_link_shift("mobile", **kw)
        self.assertAlmostEqual(travel, 0.3335)
        names = list(shared_robot("mobile", **kw).links.names)
        row = {n: shift[names.index(n)] for n in names}
        # The deck link carries the housing behind the column too.
        for link in ("jelly", *_DECK):
            np.testing.assert_allclose(row[link], [0, 0, 2], atol=1e-6)
        np.testing.assert_allclose(row["lift_stage"], [0, 0, 1], atol=1e-6)
        for link in ("base", "lift_plate", "s1", "head", "left_e1", "right_gripper"):
            np.testing.assert_allclose(row[link], 0, atol=1e-6)

    def test_versions_without_a_driven_lift_have_none(self) -> None:
        shift, travel = lift_link_shift("owl")
        self.assertEqual(travel, 0.0)
        self.assertFalse(np.any(shift))

    def test_the_deck_is_collided_but_not_hard_stopped(self) -> None:
        self.assertTrue(set(_DECK) <= set(torso_links("mobile")))
        self.assertFalse(set(_DECK) & set(upper_arm_guard_links("mobile")))


class SolverLiftTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.solver = KinematicsSolver(
            KinematicsConfig(robot_model="mobile", gripper="parallel")
        )
        rc = cls.solver.robot_coll
        cls.deck = [
            k
            for k, (i, j) in enumerate(zip(rc.active_idx_i, rc.active_idx_j))
            if {rc.link_names[int(i)], rc.link_names[int(j)]} & set(_DECK)
        ]

    def tearDown(self) -> None:
        self.solver.set_lift(1.0)
        self.solver.set_gripper(1.0, 1.0)

    def _deck_clearance(self, q: np.ndarray) -> float:
        s = self.solver
        d = body_collision_distance(
            s.robot, s.robot_coll, jnp.asarray(s.to_pyroki_order(q)), s.link_shift
        )
        return float(np.asarray(d)[self.deck].min())

    def test_raised_and_closed_is_the_frozen_model(self) -> None:
        s = self.solver
        s.set_gripper(0.0, 0.0)
        q = jnp.zeros(s.robot.joints.num_actuated_joints)
        np.testing.assert_allclose(
            body_collision_distance(s.robot, s.robot_coll, q, s.link_shift),
            s.robot_coll.compute_self_collision_distance(s.robot, q),
            atol=1e-6,
        )
        self.assertEqual(s.lift_lowered, 0.0)

    def test_lowering_brings_the_deck_to_the_hanging_arms(self) -> None:
        home = np.zeros(14, np.float32)
        self.assertGreater(self._deck_clearance(home), 0.15)
        self.solver.set_lift(0.5)
        self.assertAlmostEqual(self.solver.lift_lowered, 0.168, places=6)
        # Hanging straight down with the lift half lowered, the hands are in
        # the deck (the physics hulls agree).
        self.assertLess(self._deck_clearance(home), 0.0)

    def test_ik_keeps_the_hands_off_the_risen_deck(self) -> None:
        s = self.solver
        q = np.zeros(14, np.float32)
        (lp, lr), (rp, rr) = s.fk(q)
        # Over the deck's front half (it ends 0.19 m ahead of the torso).
        targets = dict(
            left_pose=(lp + [0.15, 0.0, -0.05], lr),
            right_pose=(rp + [0.15, 0.0, -0.05], rr),
        )
        for _ in range(150):
            q = s.ik(q, **targets)
        # The torso 0.30 m lower (each stage 0.151 m).
        s.set_lift(0.55)
        # The lift came down with the hands just over the deck: now in it.
        self.assertLess(self._deck_clearance(q), -0.02)
        for _ in range(150):
            q = s.ik(q, **targets)
        # The soft cost lifts them back out, holding the same target.
        self.assertGreater(self._deck_clearance(q), 0.0)


class LiftClearanceTest(unittest.TestCase):
    """Arms that aren't tracking are moved out of the way of the rising deck,
    the return-to-rest goal clears it, and an engaged arm's target keeps the
    plane the deck holds it at."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.solver = KinematicsSolver(
            KinematicsConfig(robot_model="mobile", gripper="parallel")
        )
        config = VRTeleopConfig()
        cls.rest = np.concatenate(
            [config.rest_pose_left, config.rest_pose_right]
        ).astype(np.float32)
        rc = cls.solver.robot_coll
        cls.deck = [
            k
            for k, (i, j) in enumerate(zip(rc.active_idx_i, rc.active_idx_j))
            if {rc.link_names[int(i)], rc.link_names[int(j)]} & set(_DECK)
        ]

    def setUp(self) -> None:
        self.solver.set_posture_pose(self.rest)

    def tearDown(self) -> None:
        self.solver.set_lift(1.0)

    def _deck_clearance(self, q: np.ndarray) -> float:
        s = self.solver
        d = body_collision_distance(
            s.robot, s.robot_coll, jnp.asarray(s.to_pyroki_order(q)), s.link_shift
        )
        return float(np.asarray(d)[self.deck].min())

    def _worker(self) -> IKWorker:
        worker = object.__new__(IKWorker)
        worker._solver = self.solver
        worker._mink_backend = False
        worker._config = VRTeleopConfig()
        worker._lift_clear_t = None
        worker._deck_plane = {}
        worker._rest_goal = None
        worker._rest_pose_left = self.rest[:7].copy()
        worker._rest_pose_right = self.rest[7:].copy()
        return worker

    def test_contact_reports_the_deck_rising_under_the_hands(self) -> None:
        s = self.solver
        self.assertTrue(s.has_lift_contact)
        self.assertEqual(s.lift_contact(self.rest), {})
        s.set_lift(0.48)
        contact = s.lift_contact(self.rest)
        self.assertEqual(set(contact), {"left", "right"})
        for depth, normal in contact.values():
            self.assertGreater(depth, 0.03)
            self.assertGreater(normal[2], 0.9)  # out of the deck is up

    def test_clearance_is_the_closest_arm_to_the_parts_left_behind(self) -> None:
        s = self.solver
        raised = s.lift_clearance(self.rest)
        self.assertGreater(raised, 0.0)
        self.assertLessEqual(raised, self._deck_clearance(self.rest) + 1e-6)
        s.set_lift(0.48)
        self.assertLess(s.lift_clearance(self.rest), -0.03)

    def test_versions_without_a_lift_report_none(self) -> None:
        owl = KinematicsSolver(KinematicsConfig(robot_model="owl"))
        self.assertFalse(owl.has_lift_contact)
        self.assertEqual(owl.lift_contact(self.rest), {})
        self.assertIsNone(owl.lift_clearance(self.rest))
        self.assertIsNone(owl.lift_clear_step(self.rest))

    def test_the_rest_goal_clears_the_lowered_deck(self) -> None:
        worker = self._worker()
        np.testing.assert_array_equal(worker.rest_goal(), self.rest)
        s = self.solver
        s.set_lift(0.3)
        posture = s.posture_pose
        self.assertLess(self._deck_clearance(self.rest), -0.1)
        goal = worker.rest_goal()
        self.assertGreater(self._deck_clearance(goal), 0.0)
        # The solver is left as it was.
        self.assertAlmostEqual(s.lift_lowered, 0.7 * 0.336, places=6)
        np.testing.assert_allclose(s.posture_pose, posture)
        # The planned return ends there.
        np.testing.assert_array_equal(worker.path_goal("rest"), goal)

    def test_a_disengaged_arm_is_moved_out_of_the_deck(self) -> None:
        worker = self._worker()
        s = self.solver
        s.set_lift(0.48)
        q = self.rest.copy()
        self.assertLess(self._deck_clearance(q), 0.0)
        for _ in range(300):
            q = worker.clear_lift(q)
            if self._deck_clearance(q) > 0.0:
                break
        self.assertGreater(self._deck_clearance(q), 0.0)

    def test_an_idle_arm_goes_back_once_the_deck_drops_away(self) -> None:
        worker = self._worker()
        s = self.solver
        s.set_lift(0.48)
        q = self.rest.copy()
        for _ in range(300):
            q = worker.clear_lift(q)
            if self._deck_clearance(q) > 0.0:
                break
        cleared = q.copy()
        self.assertGreater(float(np.max(np.abs(cleared - self.rest))), 0.05)
        # Still low: the arms hold clear of the deck.
        for _ in range(20):
            q = worker.clear_lift(q)
        self.assertGreater(self._deck_clearance(q), 0.0)
        # Raised again: back to rest, paced.
        s.set_lift(1.0)
        q_next = worker.clear_lift(q)
        self.assertLessEqual(float(np.max(np.abs(q_next - q))), 0.3 * 4 / 30 + 1e-6)
        q = q_next
        for _ in range(400):
            q = worker.clear_lift(q)
        np.testing.assert_allclose(q, self.rest, atol=1e-6)
        self.assertEqual(worker._lift_home, {})

    def test_an_arm_moved_by_something_else_does_not_go_back(self) -> None:
        worker = self._worker()
        s = self.solver
        s.set_lift(0.48)
        q = worker.clear_lift(self.rest.copy())
        self.assertEqual(set(worker._lift_home), {"left", "right"})
        s.set_lift(1.0)
        q = q.copy()
        q[0] += 0.1  # the left arm tracked the headset since
        moved = q.copy()
        for _ in range(50):
            q = worker.clear_lift(q)
        self.assertNotIn("left", worker._lift_home)
        np.testing.assert_array_equal(q[:7], moved[:7])
        np.testing.assert_allclose(q[7:], self.rest[7:], atol=1e-6)

    def test_a_raised_rest_goes_on_to_rest_when_the_lift_rises(self) -> None:
        worker = self._worker()
        s = self.solver
        s.set_lift(0.3)
        goal = worker.rest_goal()
        worker.note_rest(goal)
        # Still low: it stays at the raised rest (give or take the clearance
        # margin).
        q = worker.clear_lift(goal)
        np.testing.assert_allclose(q, goal, atol=0.005)
        s.set_lift(1.0)
        for _ in range(400):
            q = worker.clear_lift(q)
        np.testing.assert_allclose(q, self.rest, atol=1e-6)

    def test_a_clear_step_is_paced_and_moves_only_the_sides_asked(self) -> None:
        s = self.solver
        s.set_lift(0.48)
        q = s.lift_clear_step(self.rest, max_step=0.002, sides=("left",))
        self.assertIsNotNone(q)
        np.testing.assert_array_equal(q[7:], self.rest[7:])
        (before, _), _ = s.fk(self.rest)
        (after, _), _ = s.fk(q)
        self.assertGreater(after[2], before[2])
        self.assertLess(float(np.linalg.norm(after - before)), 0.003)

    def test_an_engaged_target_keeps_the_plane_it_is_held_at(self) -> None:
        worker = self._worker()
        s = self.solver
        s.set_lift(0.48)
        contact = s.lift_contact(self.rest)
        (lp, lr), (rp, rr) = s.fk(self.rest)
        # The hand pressed 4 cm further into the deck and moved forward: only
        # the press is given up.
        deeper = lp + np.array([0.03, 0.0, -0.04], np.float32)
        shifts = worker._hold_lift_plane(
            self.rest, {"left": (deeper, lr), "right": (rp + [0, 0, 0.02], rr)}, contact
        )
        self.assertEqual(set(shifts), {"left"})
        shifted = deeper + shifts["left"]
        self.assertAlmostEqual(
            float(np.dot(contact["left"][1], shifted - lp)), 0.0, places=4
        )
        self.assertAlmostEqual(float(shifted[0] - lp[0]), 0.03, places=2)


class LiftBodyDistanceTest(unittest.TestCase):
    """The numpy distance box mode's elbow clearing reads matches the solve's."""

    def test_matches_the_collision_model_along_the_upper_arm(self) -> None:
        s = KinematicsSolver(
            KinematicsConfig(
                robot_model="mobile", gripper="parcel_v1", jelly_design="parcel"
            )
        )
        rc = s.robot_coll
        q = np.zeros(14, np.float32)
        q[:7] = (0.3, 0.2, 0.1, 0.9, 0.0, 0.2, 0.0)
        q[7:] = (0.3, -0.2, -0.1, 0.9, 0.0, -0.2, 0.0)
        names = [
            (rc.link_names[int(i)], rc.link_names[int(j)])
            for i, j in zip(rc.active_idx_i, rc.active_idx_j)
        ]
        arm_link = [a if a.startswith(("left_", "right_")) else b for a, b in names]
        for lift in (0.6, 0.2):
            s.set_lift(lift)
            d = np.asarray(
                body_collision_distance(
                    s.robot, rc, jnp.asarray(s.to_pyroki_order(q)), s.link_shift
                )
            )
            for side, caps in s.elbow_capsules(q).items():
                self.assertEqual(len(caps), 2)
                t = np.linspace(0.0, 1.0, 400)[:, None]
                near = min(
                    float(
                        (
                            s.lift_body_distance(c[None, :3] + t * (c[3:6] - c[:3]))
                            - c[6]
                        ).min()
                    )
                    for c in caps
                )
                model = min(
                    float(d[k])
                    for k in np.flatnonzero(s._lift_pairs)
                    if arm_link[k] in (f"{side}_e1", f"{side}_e2")
                )
                self.assertAlmostEqual(near, model, delta=0.002)


class HandLiftContactTest(unittest.TestCase):
    """The deck hold reads only the hand: with the lift low the upper arm
    rests in the deck's shell while the hand is well clear of it."""

    def test_upper_arm_on_the_deck_is_not_a_hand_contact(self) -> None:
        s = KinematicsSolver(
            KinematicsConfig(
                robot_model="mobile", gripper="parcel_v1", jelly_design="parcel"
            )
        )
        s.set_lift(0.0)
        q = np.zeros(14, np.float32)
        q[:7] = (0.0, 0.2, 0.0, 1.6, 0.0, 0.0, 0.0)
        q[7:] = -q[:7]
        self.assertEqual(set(s.lift_contact(q)), {"left", "right"})
        self.assertEqual(s.lift_contact(q, hand=True), {})
        # Hands down on the deck count either way.
        q[:7] = (-0.5, 0.1, 0.0, 1.8, 0.0, 0.0, 0.0)
        q[7:] = -q[:7]
        self.assertEqual(set(s.lift_contact(q, hand=True)), {"left", "right"})


class SharedDeckHoldTest(unittest.TestCase):
    """Box mode raises the box centre for both hands at once."""

    def _worker(self, solved: dict[str, float]) -> IKWorker:
        worker = IKWorker.__new__(IKWorker)
        eye = np.eye(3, dtype=np.float32)

        def fk(_q):
            return tuple(
                (np.array([0.3, y, solved[side]], np.float32), eye)
                for side, y in (("left", 0.15), ("right", -0.15))
            )

        worker._solver = SimpleNamespace(fk=fk)
        worker._deck_plane = {}
        return worker

    def test_an_arm_off_the_deck_does_not_lower_the_box_held_up_by_the_other(
        self,
    ) -> None:
        # The right hand rests on the deck's top. The left hand left the top
        # and sits above the height it remembers, so on its own it would give
        # that back. Lowering the shared box would press the right hand into
        # the deck, the next solve would raise it again, and the box would
        # chatter.
        worker = self._worker({"left": 0.560, "right": 0.561})
        worker._deck_plane["left"] = _DeckPlane(
            z=0.550, hand_z=0.553, raised=0.008, t=time.perf_counter()
        )
        eye = np.eye(3, dtype=np.float32)
        targets = {
            side: (np.array([0.3, y, 0.5605], np.float32), eye)
            for side, y in (("left", 0.15), ("right", -0.15))
        }
        up = np.array([0.0, 0.0, 1.0], np.float32)
        shifts = worker._hold_lift_plane(
            np.zeros(14, np.float32), targets, {"right": (0.001, up)}, shared=True
        )
        self.assertEqual(shifts, {})
        self.assertAlmostEqual(worker._deck_plane["left"].raised, 0.008)
        # With neither hand on the deck, the box gives the height back.
        shifts = worker._hold_lift_plane(
            np.zeros(14, np.float32), targets, {}, shared=True
        )
        self.assertLess(float(shifts["left"][2]), 0.0)


class IdleLiftClearTest(unittest.TestCase):
    def test_steps_the_arms_clear_with_no_frames_arriving(self) -> None:
        core = VRTeleopCore(
            VRTeleopConfig(ik_frequency=1000.0),
            logging.getLogger("test"),
            broadcast_tracking=lambda _enabled: None,
        )
        core.set_target(np.zeros(16, np.float32))
        cleared = np.full(14, 0.1, np.float32)
        stop = threading.Event()

        class Conn(_Conn):
            replies = [("cleared", cleared, True), ("cleared", cleared, False)]

            def recv(self):
                if self.sent and self.sent[-1] == ("clear",):
                    if not self.replies:
                        stop.set()
                        return ("cleared", cleared, False)
                    return self.replies.pop(0)
                return super().recv()

        conn = Conn()
        heights = iter([0.5] * 20)

        def get_lift():
            try:
                return next(heights)
            except StopIteration:
                stop.set()
                return 0.5

        core.run_ik_loop(
            conn,
            MagicMock(return_value=None),
            stop,
            lambda: True,
            lambda _t: None,
            get_lift=get_lift,
        )
        # One lift reading, then clear steps until the arms stop moving.
        self.assertEqual(conn.sent.count(("clear",)), 2)
        np.testing.assert_array_equal(core.q, cleared)


class JellyLiftRaisedTest(unittest.TestCase):
    def _jelly(self, lift) -> Jelly:
        jelly = Jelly.__new__(Jelly)
        jelly._lift = lift
        return jelly

    def test_reads_the_homed_height(self) -> None:
        lift = SimpleNamespace(height_percent=40.0, status_is_fresh=lambda _s: True)
        self.assertAlmostEqual(self._jelly(lift).lift_raised, 0.4)

    def test_unknown_without_a_fresh_homed_reading(self) -> None:
        self.assertIsNone(self._jelly(None).lift_raised)
        stale = SimpleNamespace(height_percent=40.0, status_is_fresh=lambda _s: False)
        self.assertIsNone(self._jelly(stale).lift_raised)
        unhomed = SimpleNamespace(height_percent=None, status_is_fresh=lambda _s: True)
        self.assertIsNone(self._jelly(unhomed).lift_raised)


class _Conn:
    def __init__(self) -> None:
        self.sent: list = []

    def send(self, msg) -> None:
        self.sent.append(msg)

    def poll(self, _timeout=None) -> bool:
        return True

    def recv(self):
        return (np.zeros(16, np.float32), None)


class ForwardLiftTest(unittest.TestCase):
    def test_sends_the_height_when_it_moves(self) -> None:
        core = VRTeleopCore(
            VRTeleopConfig(ik_frequency=1000.0),
            logging.getLogger("test"),
            broadcast_tracking=lambda _enabled: None,
        )
        core.set_target(np.zeros(16, np.float32))
        heights = iter([None, 1.0, 1.0, 0.9995, 0.5, None, 0.5, 0.25])
        stop = threading.Event()

        def get_lift():
            try:
                return next(heights)
            except StopIteration:
                stop.set()
                return 0.25

        conn = _Conn()
        core.run_ik_loop(
            conn,
            MagicMock(return_value=None),
            stop,
            lambda: True,
            lambda _t: None,
            get_lift=get_lift,
        )
        lifts = [m[1] for m in conn.sent if isinstance(m, tuple) and m[0] == "lift"]
        # Unknown heights send nothing; sub-permille moves are dropped.
        self.assertEqual(lifts, [1.0, 0.5, 0.25])


if __name__ == "__main__":
    unittest.main()
