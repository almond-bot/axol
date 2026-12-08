"""Obstacle boxes from depth points (:mod:`almond_axol.agent.obstacles`).

Synthetic torso-frame point clouds: a table, the floor beyond it, a block
standing on the table, a post beside it, and an arm reaching over it.
"""

from __future__ import annotations

import unittest

import numpy as np

from almond_axol.agent.obstacles import SceneBox, boxes_from_points, to_obstacles

TABLE_Z = -0.1
FLOOR_Z = -0.85
STEP = 0.01


def _grid(x: tuple[float, float], y: tuple[float, float], z: float) -> np.ndarray:
    xs, ys = np.meshgrid(np.arange(*x, STEP), np.arange(*y, STEP))
    return np.column_stack([xs.ravel(), ys.ravel(), np.full(xs.size, z)])


def _wall_x(x: float, y: tuple[float, float], z: tuple[float, float]) -> np.ndarray:
    ys, zs = np.meshgrid(np.arange(*y, STEP), np.arange(*z, STEP))
    return np.column_stack([np.full(ys.size, x), ys.ravel(), zs.ravel()])


def _scene() -> tuple[np.ndarray, np.ndarray]:
    """``(points, level)`` as the head camera sees the scene."""
    level_parts = [
        _grid((0.3, 0.9), (-0.5, 0.5), TABLE_Z),  # the table top
        _grid((0.95, 1.25), (-1.0, 1.0), FLOOR_Z),  # the floor beyond it
        _grid((0.56, 0.64), (0.16, 0.24), TABLE_Z + 0.1),  # the block's top
    ]
    upright_parts = [
        _wall_x(0.56, (0.16, 0.24), (TABLE_Z, TABLE_Z + 0.1)),  # the block's front
        _wall_x(0.5, (-0.84, -0.76), (FLOOR_Z, 0.4)),  # a post beside the table
    ]
    level = np.concatenate(
        [np.ones(len(p), bool) for p in level_parts]
        + [np.zeros(len(p), bool) for p in upright_parts]
    )
    return np.concatenate(level_parts + upright_parts), level


def _by_name(boxes: list[SceneBox]) -> dict[str, SceneBox]:
    return {b.name: b for b in boxes}


def _top(box: SceneBox) -> float:
    return float(box.corners()[:, 2].max())


class BoxesFromPointsTest(unittest.TestCase):
    def test_the_table_floor_block_and_post_become_boxes(self) -> None:
        points, level = _scene()
        boxes = _by_name(boxes_from_points(points, level=level))
        table, floor = boxes["table"], boxes["floor"]
        self.assertEqual((table.kind, floor.kind), ("surface", "surface"))
        self.assertAlmostEqual(_top(table), TABLE_Z, delta=0.015)
        self.assertAlmostEqual(_top(floor), FLOOR_Z, delta=0.015)
        self.assertTrue(table.contains([0.6, -0.3, TABLE_Z - 0.05]))

        block = boxes["object 1"]
        self.assertEqual(block.kind, "object")
        self.assertTrue(block.contains([0.6, 0.2, TABLE_Z + 0.05]))
        self.assertAlmostEqual(_top(block), TABLE_Z + 0.1, delta=0.02)
        # It reaches down to the table it stands on.
        self.assertLess(float(block.corners()[:, 2].min()), TABLE_Z + 0.02)
        self.assertFalse(block.contains([0.6, -0.2, TABLE_Z + 0.05]))

        post = [b for b in boxes.values() if b.kind == "structure"]
        self.assertTrue(post)
        self.assertTrue(any(b.contains([0.5, -0.8, 0.0], 0.02) for b in post))

    def test_points_on_the_arms_are_not_obstacles(self) -> None:
        points, level = _scene()
        # An arm reaching over the table, and a gripper at its end.
        arm = np.linspace([0.3, 0.3, 0.2], [0.6, 0.3, 0.1], 200)
        tip = np.array([0.65, 0.3, 0.08])
        gripper = tip + np.random.default_rng(0).uniform(-0.03, 0.03, (100, 3))
        cloud = np.concatenate([points, arm, gripper])
        flags = np.concatenate([level, np.zeros(len(arm) + len(gripper), bool)])
        seen = boxes_from_points(cloud, level=flags)
        self.assertTrue(any(b.contains([0.45, 0.3, 0.15], 0.02) for b in seen))

        capsules = (
            np.array([[0.3, 0.3, 0.2]]),
            np.array([[0.6, 0.3, 0.1]]),
            np.array([0.04]),
        )
        masked = boxes_from_points(cloud, level=flags, capsules=capsules, tips=[tip])
        self.assertFalse(any(b.contains([0.45, 0.3, 0.15], 0.02) for b in masked))
        self.assertFalse(
            any(b.contains(tip, 0.0) for b in masked if b.kind != "surface")
        )
        self.assertIn("table", _by_name(masked))

    def test_points_out_of_reach_are_left_out(self) -> None:
        far = _grid((2.0, 2.5), (-0.5, 0.5), TABLE_Z)
        self.assertEqual(boxes_from_points(far), [])
        self.assertEqual(boxes_from_points(np.zeros((0, 3))), [])


class ToObstaclesTest(unittest.TestCase):
    def setUp(self) -> None:
        points, level = _scene()
        self.boxes = boxes_from_points(points, level=level)

    def test_every_box_is_an_obstacle_without_a_target(self) -> None:
        names = to_obstacles(self.boxes).names
        self.assertEqual(set(names), {b.name for b in self.boxes})

    def test_an_object_the_gripper_reaches_into_is_left_out(self) -> None:
        names = to_obstacles(self.boxes, [0.6, 0.2, TABLE_Z + 0.08]).names
        self.assertNotIn("object 1", names)
        self.assertIn("table", names)

    def test_a_target_inside_the_table_keeps_the_table(self) -> None:
        names = to_obstacles(self.boxes, [0.6, -0.3, TABLE_Z - 0.05]).names
        self.assertIn("table", names)
        self.assertIn("object 1", names)


class SceneBoxTest(unittest.TestCase):
    def test_a_turned_box_reports_its_size_turn_and_bounds(self) -> None:
        c, s = np.cos(np.pi / 4), np.sin(np.pi / 4)
        box = SceneBox(
            "object 1",
            "object",
            np.array([0.5, 0.0, 0.05]),
            np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]),
            np.array([0.1, 0.02, 0.05]),
        )
        out = box.to_dict()
        self.assertEqual(out["size"], [0.2, 0.04, 0.1])
        self.assertEqual(out["yawDeg"], 45.0)
        self.assertEqual(out["top"], 0.1)
        self.assertTrue(box.contains([0.5 + 0.06, 0.06, 0.05]))
        self.assertFalse(box.contains([0.5 + 0.06, -0.06, 0.05]))
        self.assertTrue(box.contains([0.5 + 0.06, -0.06, 0.05], margin=0.07))


if __name__ == "__main__":
    unittest.main()
