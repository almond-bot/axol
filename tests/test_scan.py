"""The coverage record and the arm-camera scan (no hardware)."""

from __future__ import annotations

import threading
from typing import Any

import numpy as np
import pytest

from almond_axol.jog.scan import (
    CELL,
    GapBox,
    ScanJob,
    ScanView,
    ViewPlan,
    WristCamera,
    find_gaps,
    look_rotation,
    order_views,
    plan_views,
    visible,
)
from almond_axol.scene.coverage import FREE, HIT, UNKNOWN, Coverage


def _down_camera(height: float) -> np.ndarray:
    """A camera ``height`` m above the origin looking straight down."""
    T = np.eye(4)
    T[:3, :3] = np.diag([1.0, -1.0, -1.0])
    T[2, 3] = height
    return T


def test_coverage_marks_free_space_and_the_surface_but_not_behind_it() -> None:
    cov = Coverage()
    K = np.array([[100.0, 0, 50], [0, 100.0, 40], [0, 0, 1]])
    depth = np.full((80, 100), 1.0, np.float32)
    depth[:, :10] = 0.0  # no depth: says nothing
    T = _down_camera(1.0)
    assert cov.observe(depth, K, T) > 0
    # A column under the camera, in a box from z -0.2 to 1.0.
    T_box = np.eye(4)
    T_box[:3, 3] = [-0.02, -0.02, -0.2]
    states = cov.states(T_box, (1, 1, 30), 0.04)[0, 0]
    z = -0.2 + (np.arange(30) + 0.5) * 0.04
    assert np.all(states[(z > 0.1) & (z < 0.9)] == FREE)
    assert states[np.argmin(np.abs(z - 0.02))] == HIT
    assert np.all(states[z < -0.05] == UNKNOWN)
    # The left edge had no depth: nothing there is marked, beyond the rays
    # of its neighbours.
    T_side = np.eye(4)
    T_side[:3, 3] = [-0.6, -0.02, 0.4]
    assert cov.states(T_side, (1, 1, 1), 0.04)[0, 0, 0] == UNKNOWN
    cov.clear()
    assert len(cov) == 0


def _table_scene() -> tuple[np.ndarray, GapBox, np.ndarray]:
    """States for a table top at torso z = -0.4 with a box on it at x 0.6,
    seen from above and in front: the far side of the box is unknown."""
    box = GapBox(np.array([0.1, -0.6, -0.6]), (25, 30, 25), CELL)
    c = box.centres()
    states = np.full(box.shape, FREE, np.uint8)
    below = c[..., 2] < -0.4
    states[below] = UNKNOWN
    states[np.abs(c[..., 2] + 0.4) < CELL / 2 + 1e-9] = HIT
    solid = (
        (np.abs(c[..., 0] - 0.6) < 0.06)
        & (np.abs(c[..., 1]) < 0.1)
        & ((c[..., 2] > -0.42) & (c[..., 2] < -0.2))
    )
    states[solid] = HIT
    # The head camera, behind and above, never saw past the box.
    shadow = (
        (c[..., 0] > 0.66)
        & (c[..., 0] < 0.86)
        & (np.abs(c[..., 1]) < 0.1)
        & ((c[..., 2] > -0.42) & (c[..., 2] < -0.26))
    )
    states[shadow] = UNKNOWN
    T_scene_torso = np.eye(4)
    T_scene_torso[2, 3] = 0.8  # the floor is 0.8 m below the torso
    return states, box, T_scene_torso


SHOULDERS = {"left": np.array([0.0, 0.2, 0.0]), "right": np.array([0.0, -0.2, 0.0])}


def _camera(arm: str) -> WristCamera:
    T = np.eye(4)
    T[:3, 3] = [0.0, 0.05, 0.1]
    return WristCamera(arm, T, (100.0, 70.0), 0.15)  # type: ignore[arg-type]


def test_gaps_are_the_unseen_edges_of_seen_space() -> None:
    states, box, T = _table_scene()
    gaps = find_gaps(states, box, T, list(SHOULDERS.values()))
    assert len(gaps) > 0
    # Behind the box, and not under the table (no free neighbour there).
    assert np.all(gaps[:, 2] > -0.44)
    assert np.mean(gaps[:, 0] > 0.6) > 0.8


def test_the_scan_looks_behind_the_box_from_a_free_spot() -> None:
    states, box, T = _table_scene()
    asked: list[str] = []

    def reach(arm: str, pose: Any) -> bool:
        asked.append(arm)
        return True

    plan = plan_views(
        states, box, T, SHOULDERS, [_camera("left"), _camera("right")], reach
    )
    assert plan.views, plan
    assert plan.covered >= 0.5 * plan.gaps
    first = plan.views[0]
    # It looks from beyond or above the box, not through it.
    assert first.eye[0] > 0.6 or first.eye[2] > -0.1
    # The tip target puts the camera at the eye.
    cam = _camera(first.arm)
    tip = np.eye(4)
    tip[:3, :3] = first.target[1]
    tip[:3, 3] = first.target[0]
    np.testing.assert_allclose((tip @ cam.T_tip_cam)[:3, 3], first.eye, atol=1e-5)


def test_unreachable_views_are_skipped() -> None:
    states, box, T = _table_scene()
    plan = plan_views(
        states, box, T, SHOULDERS, [_camera("left")], lambda arm, pose: False
    )
    assert plan.views == []
    assert plan.gaps > 0


def test_a_surface_hides_what_is_behind_it() -> None:
    states, box, _ = _table_scene()
    cam = _camera("left")
    gap = np.array([[0.75, 0.0, -0.34]])
    # From the robot's side, low: through the box.
    eye = np.array([0.3, 0.0, -0.3])
    assert not visible(eye, look_rotation(gap[0] - eye), gap, states, box, cam)[0]
    # From above and beyond.
    eye = np.array([0.8, 0.0, 0.05])
    assert visible(eye, look_rotation(gap[0] - eye), gap, states, box, cam)[0]


def test_look_rotation_is_a_rotation_facing_forward() -> None:
    for f in ([1.0, 0, 0], [0, 0, -1.0], [0.3, -0.2, -0.9]):
        R = look_rotation(np.array(f))
        np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-9)
        assert np.linalg.det(R) == pytest.approx(1.0)
        np.testing.assert_allclose(R[:, 2], np.array(f) / np.linalg.norm(f), atol=1e-9)


def _view(arm: str, x: float) -> ScanView:
    pose = (np.array([x, 0.0, 0.0], np.float32), np.eye(3, dtype=np.float32))
    return ScanView(arm, pose, np.zeros(3), np.zeros(3), 10)  # type: ignore[arg-type]


def test_views_go_one_arm_at_a_time_nearest_first() -> None:
    views = [_view("right", 0.5), _view("left", 0.9), _view("left", 0.3)]
    out = order_views(views, {"left": np.zeros(3), "right": np.zeros(3)})
    assert [(v.arm, float(v.target[0][0])) for v in out] == [
        ("left", pytest.approx(0.3)),
        ("left", pytest.approx(0.9)),
        ("right", pytest.approx(0.5)),
    ]


class _Host:
    """Moves finish at once; a move to x >= 5 falls short."""

    def __init__(self, views: list[ScanView]) -> None:
        self.views = views
        self.moves: list[tuple[str, float]] = []
        self.last: dict[str, Any] | None = None
        self.cancelled = 0
        self.gate: threading.Event | None = None

    def view_plan(self) -> ViewPlan:
        return ViewPlan(self.views, 40, 30)

    def tips(self) -> dict[str, Any]:
        z = (np.zeros(3, np.float32), np.eye(3, dtype=np.float32))
        return {"left": z, "right": z}

    def plan(self, arm: str, pose: Any) -> dict[str, Any]:
        x = round(float(pose[0][0]), 4)
        self.moves.append((arm, x))
        return {"id": len(self.moves), "positionError": 0.1 if x >= 5 else 0.0}

    def execute(self, plan_id: int) -> dict[str, Any]:
        if self.gate is not None:
            self.gate.wait(5)
        self.last = {"id": plan_id, "status": "done"}
        return {"id": plan_id}

    def last_execution(self) -> dict[str, Any] | None:
        return self.last

    def cancel(self) -> bool:
        self.cancelled += 1
        return True


def test_a_scan_visits_each_view_then_puts_each_arm_back() -> None:
    host = _Host([_view("left", 0.4), _view("right", 0.6), _view("left", 5.0)])
    job = ScanJob(host, dwell_s=0.0)  # type: ignore[arg-type]
    job.start()
    job.join(5)
    status = job.status()
    assert status["state"] == "done"
    assert status["views"] == 3
    assert status["seen"] == 2  # the view at x 5 fell short
    assert host.moves == [
        ("left", 0.4),
        ("left", 5.0),
        ("left", 0.0),  # back to the start
        ("right", 0.6),
        ("right", 0.0),
    ]


def test_stopping_a_scan_cancels_the_move() -> None:
    host = _Host([_view("left", 0.4), _view("left", 0.6)])
    host.gate = threading.Event()
    job = ScanJob(host, dwell_s=0.0)  # type: ignore[arg-type]
    job.start()
    job.stop()
    host.gate.set()
    job.join(5)
    assert job.status()["state"] == "stopped"
    assert host.cancelled >= 1
    assert len(host.moves) <= 1


def test_nothing_to_scan_says_so() -> None:
    job = ScanJob(_Host([]), dwell_s=0.0)  # type: ignore[arg-type]
    job.start()
    job.join(5)
    status = job.status()
    assert status["state"] == "done"
    assert "can't reach" in status["message"]


def test_camera_mounts_put_the_camera_where_the_scene_does() -> None:
    from almond_axol.constants import AxolModel, urdf_path
    from almond_axol.jog.backends import rest_q
    from almond_axol.kinematics.arm_ik import ArmKinematics
    from almond_axol.scene.posing import RobotPoser
    from almond_axol.serve.scan_link import tip_camera_mounts

    kin = ArmKinematics(robot_model=AxolModel.MOBILE, gripper="parcel", jelly="parcel")
    poser = RobotPoser.from_urdf(
        urdf_path(AxolModel.MOBILE, gripper="parcel", jelly="parcel")
    )
    mounts = tip_camera_mounts(kin, 0.5)
    assert set(mounts) == {"left_arm", "right_arm"}
    rng = np.random.default_rng(1)
    for lift in (0.2, 0.8):
        kin.set_lift(lift)
        for _ in range(3):
            q = rest_q() + rng.normal(0, 0.3, 14)
            for slot, arm in (("left_arm", "left"), ("right_arm", "right")):
                p, R = kin.tip(q, arm)
                tip = np.eye(4)
                tip[:3, :3], tip[:3, 3] = R, p
                cam = tip @ mounts[slot]
                want = poser.base_from(
                    f"{arm}_wrist_nano_left_optical", q[:7], q[7:], lift
                )
                np.testing.assert_allclose(cam[:3, :3], want[:3, :3], atol=1e-5)
                # The torso and base frames differ by a shift that depends
                # only on the lift: the same for the gripper and the camera.
                G = poser.base_from(f"{arm}_gripper", q[:7], q[7:], lift)
                shift = G[:3, 3] + G[:3, :3] @ np.array([0, 0, -0.145]) - p
                np.testing.assert_allclose(cam[:3, 3] + shift, want[:3, 3], atol=1e-5)
