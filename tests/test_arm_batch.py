"""Many arm configurations at once: the same numbers as one at a time."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from almond_axol.kinematics.arm_batch import FarField
from almond_axol.kinematics.arm_ik import ArmKinematics, Obstacles

LIFT = 0.9


@pytest.fixture(scope="module")
def kin() -> ArmKinematics:
    kin = ArmKinematics("mobile", gripper="parallel", jelly="v2")
    kin.set_lift(LIFT)
    kin.set_gripper(0.4, 0.7)
    return kin


def _configurations(kin: ArmKinematics, n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    low, high = np.asarray(kin.lower), np.asarray(kin.upper)
    return low + rng.random((n, 14)) * (high - low)


def _desk() -> Obstacles:
    xs, ys = np.meshgrid(np.arange(0.2, 0.9, 0.02), np.arange(-0.6, 0.6, 0.02))
    top = np.column_stack([xs.ravel(), ys.ravel(), np.full(xs.size, 0.35)])
    return Obstacles(top, margin=0.04)


def test_frames_gaps_and_distances_match_one_at_a_time(kin: ArmKinematics) -> None:
    q = _configurations(kin, 60)
    left, right = (
        kin.batch.frames(q[:, :7], "left"),
        kin.batch.frames(q[:, 7:], "right"),
    )
    one = kin.frames(q[3, :7], "left")
    np.testing.assert_allclose(left.tip_p[3], one.tip[0], atol=1e-12)
    np.testing.assert_allclose(left.cap_b[3], one.cap_b, atol=1e-12)
    pairs = np.arange(kin.num_pairs)
    each = np.array([kin.clearances(row) + kin.floors for row in q])
    np.testing.assert_allclose(
        kin.batch.pair_distances(left, right, pairs), each, atol=1e-9
    )
    desk = _desk()
    for side, frames in (("left", left), ("right", right)):
        each = np.array([kin.capsule_clearances(row, side, desk) for row in q])
        got = kin.batch.obstacle_gaps(side, frames, desk)
        near = np.isfinite(each)
        assert near.any() and np.array_equal(near, np.isfinite(got))
        np.testing.assert_allclose(got[near], each[near], atol=1e-9)
        # A quick look gives the same answer wherever it matters.
        quick = kin.batch.obstacle_gaps(side, frames, desk, enough=0.04)
        close = each < 0.04
        assert close.any()
        np.testing.assert_allclose(quick[close], each[close], atol=1e-9)
        assert np.all(quick[~close] >= 0.04)
        low, high = np.array([-1.0, -1.2, -0.6]), np.array([1.2, 1.2, 1.6])
        field = FarField(desk.points, low, high)
        helped = kin.batch.obstacle_gaps(side, frames, desk, enough=0.04, field=field)
        np.testing.assert_allclose(helped[close], each[close], atol=1e-9)
        assert np.all(helped[~close] >= 0.04)


def test_a_far_field_is_never_further_than_the_truth() -> None:
    desk = _desk()
    low, high = np.array([0.0, -0.8, 0.0]), np.array([1.1, 0.8, 0.9])
    field = FarField(desk.points, low, high)
    p = np.random.default_rng(1).uniform(low - 0.1, high + 0.1, (4000, 3))
    true, _ = desk.tree.query(p)
    assert np.all(field(p) <= true + 1e-6)
    assert float(field(np.array([[0.5, 0.0, 0.7]]))[0]) > 0.15


def test_clear_agrees_with_one_at_a_time(kin: ArmKinematics) -> None:
    desk = _desk()
    q = _configurations(kin, 120, seed=3)
    start = q[0]
    scene = kin._scene_floors(desk, {"left": kin.frames(start[:7], "left")})  # noqa: SLF001
    floors = np.minimum(kin.floors, kin._distances(start))  # noqa: SLF001
    each = np.array([kin._clear(row, floors, scene) for row in q])  # noqa: SLF001
    assert 0 < each.sum() < len(each)
    assert np.array_equal(kin.batch.clear(q, floors, scene), each)


def test_the_gap_between_the_arms_is_that_of_their_closest_parts(
    kin: ArmKinematics,
) -> None:
    q = _configurations(kin, 25, seed=5)
    left, right = (
        kin.batch.frames(q[:, :7], "left"),
        kin.batch.frames(q[:, 7:], "right"),
    )
    gaps = kin.batch.arm_gaps(left, right, 0.3)
    arms = np.flatnonzero(~kin.body_pairs)
    exact = kin.batch.pair_distances(left, right, arms).min(axis=1)
    for k in range(len(q)):
        assert gaps[k, k] == pytest.approx(min(exact[k], 0.3), abs=2e-6)


def test_screening_ik_reaches_what_the_arm_reaches(kin: ArmKinematics) -> None:
    """From starts near the target it finds a posture for every pose an
    arm is known to reach, inside the joint limits."""
    batch: Any = kin.batch
    for q in _configurations(kin, 40, seed=8)[:, :7]:
        target = batch.frames(q[None], "left", capsules=False)
        starts = batch.seeds("left", target.tip_p[0], target.tip_r[0], 12)
        got = batch.solve(starts, "left", target.tip_p[0], target.tip_r[0])
        good = (got.position_error < 2e-3) & (got.orientation_error < 0.03)
        assert good.any()
        tip = kin.frames(got.q[int(np.argmax(good))], "left").tip
        assert np.linalg.norm(tip[0] - target.tip_p[0]) < 2e-3
        assert np.all(got.q >= np.asarray(kin.lower)[:7] - 1e-9)
        assert np.all(got.q <= np.asarray(kin.upper)[:7] + 1e-9)
