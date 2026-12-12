"""Arm planning around the 3D scene: :class:`Obstacles` in ``ArmKinematics``
(``solve``, ``path``, ``scene_obstacles``) and the jog planner's routes.

The scene here is a table like the sim Teleop world's, in the torso frame:
its top at z 0.186 from x 0.24 out, its front face below that, and a cube on
it. The arms start at rest, under the table top's height.
"""

from __future__ import annotations

import time
import unittest

import numpy as np

from almond_axol.jog.backends import rest_q
from almond_axol.jog.planner import JogPlanner
from almond_axol.kinematics.arm_ik import (
    OBSTACLE_MARGIN_M,
    ArmKinematics,
    Obstacles,
)

_STEP = 0.02
TABLE_TOP = 0.186
TABLE_EDGE = 0.24
CUBE = (0.44, 0.25)  # centre, seen from above
CUBE_TOP = TABLE_TOP + 0.08
# A gap below this is inside the margin (the checks allow a little slack).
_INSIDE = OBSTACLE_MARGIN_M - 1.5e-3


def _grid(xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    return np.stack([gx.ravel(), gy.ravel()], axis=1)


def _table() -> np.ndarray:
    top = _grid(np.arange(TABLE_EDGE, 0.95, _STEP), np.arange(-0.5, 0.5, _STEP))
    top = np.column_stack([top, np.full(len(top), TABLE_TOP)])
    yz = _grid(np.arange(-0.5, 0.5, _STEP), np.arange(-0.3, TABLE_TOP, _STEP))
    front = np.column_stack([np.full(len(yz), TABLE_EDGE), yz])
    half = 0.04
    xs = np.arange(CUBE[0] - half, CUBE[0] + half + 1e-6, _STEP)
    ys = np.arange(CUBE[1] - half, CUBE[1] + half + 1e-6, _STEP)
    zs = np.arange(TABLE_TOP, CUBE_TOP + 1e-6, _STEP)
    cube = np.array(
        [
            (x, y, z)
            for x in xs
            for y in ys
            for z in zs
            if z >= CUBE_TOP - 1e-6
            or min(abs(x - xs[0]), abs(x - xs[-1]), abs(y - ys[0]), abs(y - ys[-1]))
            < 1e-6
        ]
    )
    return np.concatenate([top, front, cube])


class _Scene(unittest.TestCase):
    kin: ArmKinematics
    planner: JogPlanner
    q: np.ndarray
    table: Obstacles

    @classmethod
    def setUpClass(cls) -> None:
        cls.kin = ArmKinematics("mobile", gripper="parallel", jelly="standard")
        cls.planner = JogPlanner(cls.kin)
        cls.q = rest_q().astype(np.float64)
        cls.table = Obstacles(_table())
        (_, cls.left_rot), (_, cls.right_rot) = cls.planner.tips(cls.q)

    def target(self, position: tuple[float, float, float], arm: str = "left"):
        rot = self.left_rot if arm == "left" else self.right_rot
        return np.asarray(position, dtype=np.float32), rot

    def gaps(self, trajectory, scene: Obstacles, arm: str = "left") -> np.ndarray:
        return np.array(
            [self.kin.obstacle_clearance(w, scene, arm) for w in trajectory]
        )


class ObstaclesTest(_Scene):
    def test_points_inside_the_arms_near_targets_and_out_of_reach_are_dropped(
        self,
    ) -> None:
        kin, q = self.kin, self.q
        tip = kin.tip(q, "left")[0]
        far = np.array([[3.0, 0.0, 0.0]])
        on_tip = tip[None, :]
        free = np.array([[TABLE_EDGE + 0.1, 0.0, TABLE_TOP]])
        obstacles = Obstacles(np.concatenate([far, on_tip, free]))
        kept = kin.scene_obstacles(obstacles, q)
        self.assertIsNotNone(kept)
        np.testing.assert_allclose(kept.points, free)
        # Near a target: dropped for every capsule.
        target = free[0]
        self.assertIsNone(kin.scene_obstacles(Obstacles(free), q, [target]))
        # Only the hand ignores points a little further from the target.
        ring = free + np.array([[0.11, 0.0, 0.0]])
        kept = kin.scene_obstacles(Obstacles(ring), q, [target])
        np.testing.assert_allclose(kept.points, ring)
        self.assertEqual(len(kept.hand), 0)

    def test_empty_or_missing_obstacles_are_none(self) -> None:
        self.assertIsNone(self.kin.scene_obstacles(None, self.q))
        self.assertIsNone(self.kin.scene_obstacles(Obstacles(np.zeros((0, 3))), self.q))

    def test_no_obstacles_leave_paths_unchanged(self) -> None:
        kin, q = self.kin, self.q
        goal = self.planner.solve(q, "left", self.target((0.3, 0.1, 0.25))).q
        q_to = q.copy()
        q_to[:7] = goal[:7]
        plain = kin.path(q, q_to, 200)
        far = Obstacles(np.array([[3.0, 3.0, 3.0]]))
        np.testing.assert_array_equal(
            np.asarray(kin.path(q, q_to, 200, obstacles=None)), plain
        )
        np.testing.assert_array_equal(
            np.asarray(kin.path(q, q_to, 200, obstacles=far)), plain
        )

    def test_solve_keeps_the_margin(self) -> None:
        kin, q = self.kin, self.q
        scene = kin.scene_obstacles(self.table, q)
        # A tip target inside the table: the free solve goes there, the
        # solve with obstacles stops above the margin.
        target = (np.array([0.45, 0.0, TABLE_TOP - 0.05]), self.left_rot)
        free = kin.solve(q, "left", target)
        held = kin.solve(q, "left", target, obstacles=scene)
        self.assertLess(kin.obstacle_clearance(free.q, scene, "left"), 0.0)
        self.assertGreaterEqual(kin.obstacle_clearance(held.q, scene, "left"), _INSIDE)
        self.assertGreater(held.position_error, 0.01)

    def test_a_path_into_a_wall_stops_short_outside_the_margin(self) -> None:
        kin, q = self.kin, self.q
        tip = kin.tip(q, "left")[0]
        # A wall 12 cm in front of the left gripper, wider than the arm.
        ys = np.arange(tip[1] - 0.3, tip[1] + 0.3, _STEP)
        zs = np.arange(tip[2] - 0.3, tip[2] + 0.3, _STEP)
        wall = _grid(ys, zs)
        wall = Obstacles(np.column_stack([np.full(len(wall), tip[0] + 0.12), wall]))
        target = (tip + np.array([0.25, 0.0, 0.0]), self.left_rot)
        goal = q.copy()
        goal[:7] = kin.solve(q, "left", target).q[:7]
        free = kin.path(q, goal, 150)
        scene = kin.scene_obstacles(wall, q)
        held = kin.path(q, goal, 150, obstacles=scene)
        self.assertLess(self.gaps(free, scene).min(), 0.0)
        self.assertGreaterEqual(self.gaps(held, scene).min(), _INSIDE)
        self.assertGreater(float(np.max(np.abs(held[-1] - goal))), 1e-3)


class GhostTest(_Scene):
    def test_the_arms_smeared_outline_is_its_ghost(self) -> None:
        # Neural depth smears the arm's outline a few centimetres out; the
        # scene keeps those cells, and they must not hold the arm in place.
        kin, q = self.kin, self.q
        tip = kin.tip(q, "left")[0]
        ghost = tip[None, :] + np.array([[0.08, 0.0, 0.0], [0.0, 0.0, -0.04]])
        self.assertIsNone(kin.scene_obstacles(Obstacles(ghost), q))
        wall = tip[None, :] + np.array([[0.14, 0.0, 0.0]])
        kept = kin.scene_obstacles(Obstacles(wall), q)
        self.assertIsNotNone(kept)
        np.testing.assert_allclose(kept.points, wall)


class PlannerSceneTest(_Scene):
    def plan(self, arm: str, position, obstacles=None):
        return self.planner.plan(
            self.q,
            arm,
            self.target(position, arm),
            speed=0.6,
            rate=125.0,
            min_duration=1.0,
            obstacles=obstacles,
        )

    def test_without_the_scene_nothing_changes(self) -> None:
        plain = self.plan("left", (0.3, 0.1, 0.25))
        self.assertFalse(plain.avoided)
        self.assertFalse(plain.moves["left"].blocked)

    def test_a_move_over_the_table_goes_around_it(self) -> None:
        above = (CUBE[0], CUBE[1], CUBE_TOP + 0.1)
        free = self.plan("left", above)
        start = time.perf_counter()
        plan = self.plan("left", above, self.table)
        elapsed = time.perf_counter() - start
        scene = self.kin.scene_obstacles(self.table, self.q, [above])
        self.assertTrue(plan.avoided)
        self.assertTrue(plan.moves["left"].solution.reached)
        self.assertFalse(plan.moves["left"].blocked)
        self.assertLess(self.gaps(free.trajectory, scene).min(), 0.0)
        self.assertGreaterEqual(self.gaps(plan.trajectory, scene).min(), _INSIDE)
        self.assertLess(elapsed, 2.0)

    def test_a_target_on_a_surface_is_reached(self) -> None:
        for arm, position in (
            ("left", (CUBE[0], CUBE[1], CUBE_TOP)),
            ("left", (0.36, 0.42, TABLE_TOP)),
            ("right", (0.45, -0.2, TABLE_TOP)),
        ):
            with self.subTest(arm=arm, position=position):
                plan = self.plan(arm, position, self.table)
                move = plan.moves[arm]
                self.assertTrue(move.solution.reached)
                self.assertFalse(move.blocked)
                np.testing.assert_allclose(
                    self.kin.tip(np.asarray(plan.trajectory[-1], np.float64), arm)[0],
                    position,
                    atol=5e-3,
                )

    def test_a_pick_from_above_reaches_the_cube_top(self) -> None:
        # The Teleop page's pick: the gripper pointing down (tip +Z up),
        # 10 cm above the point, then on it.
        x = self.left_rot[:, 0].astype(np.float64)
        x[2] = 0.0
        x /= np.linalg.norm(x)
        down = np.column_stack([x, np.cross([0.0, 0.0, 1.0], x), [0.0, 0.0, 1.0]])
        for lift in (0.1, 0.0):
            position = np.array([CUBE[0], CUBE[1], CUBE_TOP + lift])
            target = (position.astype(np.float32), down.astype(np.float32))
            plan = self.planner.plan(
                self.q,
                "left",
                target,
                speed=0.6,
                rate=125.0,
                min_duration=1.0,
                obstacles=self.table,
            )
            with self.subTest(lift=lift):
                self.assertTrue(plan.moves["left"].solution.reached)
                scene = self.kin.scene_obstacles(self.table, self.q, [position])
                self.assertGreaterEqual(
                    self.gaps(plan.trajectory, scene).min(), _INSIDE
                )

    def test_a_pick_over_a_table_above_the_gripper_crosses_at_height(self) -> None:
        # A table top above the resting gripper, its edge close: rising
        # by the body and swinging out in joint space would take the
        # forearm down through the edge, so the arm crosses at height.
        top, edge = 0.465, 0.33
        sheet = _grid(np.arange(edge, 1.0, _STEP), np.arange(-0.5, 0.5, _STEP))
        table = Obstacles(np.column_stack([sheet, np.full(len(sheet), top)]))
        down = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        position = np.array([0.6, 0.0, 0.6])
        plan = self.planner.plan(
            self.q,
            "left",
            (position.astype(np.float32), down.astype(np.float32)),
            speed=0.6,
            rate=125.0,
            min_duration=1.0,
            obstacles=table,
        )
        move = plan.moves["left"]
        self.assertTrue(move.solution.reached)
        self.assertFalse(move.blocked)
        scene = self.kin.scene_obstacles(table, self.q, [position])
        self.assertGreaterEqual(self.gaps(plan.trajectory, scene).min(), _INSIDE)

    def test_a_target_the_scene_hides_is_blocked(self) -> None:
        # Under the table, behind its front face.
        plan = self.plan("left", (0.32, 0.25, 0.05), self.table)
        move = plan.moves["left"]
        self.assertTrue(plan.avoided)
        self.assertFalse(move.solution.reached)
        self.assertTrue(move.blocked)
        scene = self.kin.scene_obstacles(self.table, self.q, [(0.32, 0.25, 0.05)])
        self.assertGreaterEqual(self.gaps(plan.trajectory, scene).min(), _INSIDE)

    def test_both_arms_go_around_the_table(self) -> None:
        targets = {
            "left": self.target((CUBE[0], CUBE[1], CUBE_TOP + 0.1)),
            "right": self.target((0.55, -0.2, TABLE_TOP + 0.1), "right"),
        }
        plan = self.planner.plan_arms(
            self.q,
            targets,
            speed=0.6,
            rate=125.0,
            min_duration=1.0,
            obstacles=self.table,
        )
        scene = self.kin.scene_obstacles(
            self.table, self.q, [t[0] for t in targets.values()]
        )
        for arm in ("left", "right"):
            self.assertTrue(plan.moves[arm].solution.reached, arm)
            self.assertGreaterEqual(
                self.gaps(plan.trajectory, scene, arm).min(), _INSIDE, arm
            )

    def test_going_to_rest_from_over_the_table_goes_around_it(self) -> None:
        # The left gripper just above the cube, as after a pick; rest is
        # below the table top, so the straight way back runs through it.
        above = (CUBE[0], CUBE[1], CUBE_TOP + 0.03)
        reach = self.plan("left", above, self.table)
        self.assertTrue(reach.moves["left"].solution.reached)
        start = np.asarray(reach.trajectory[-1], np.float64)
        rest = self.q
        kw = {"speed": 0.6, "rate": 125.0, "min_duration": 1.0}
        straight, avoided = self.planner.route_to(start, rest, **kw)
        self.assertFalse(avoided)
        path, avoided = self.planner.route_to(start, rest, obstacles=self.table, **kw)
        self.assertTrue(avoided)
        scene = self.planner.obstacles_for(
            self.table, start, list(self.planner.tips(rest))
        )
        self.assertLess(self.gaps(straight, scene).min(), 0.0)
        self.assertGreaterEqual(self.gaps(path, scene).min(), _INSIDE)
        np.testing.assert_allclose(path[-1], rest, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
