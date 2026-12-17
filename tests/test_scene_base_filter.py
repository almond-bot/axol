"""Steadying the lidar's base pose (``scene/base_filter``) and its use in the history."""

from __future__ import annotations

import math

import numpy as np

from almond_axol.scene.base_filter import (
    BasePoseFilter,
    params_pose,
    pose_params,
)
from almond_axol.scene.feed import BaseSample, FeedBatch
from almond_axol.scene.history import RobotHistory, pose_distance

RATE = 10.0


def _noisy(rng: np.random.Generator, x: float, y: float, yaw: float) -> np.ndarray:
    """A lidar pose with parked-robot noise: 1 cm, and 0.5 degrees of tilt."""
    p = np.array([x, y, 0.0, 0.0, 0.0, yaw])
    p[:3] += rng.normal(0, 0.01, 3)
    p[3:5] += rng.normal(0, math.radians(0.5), 2)
    p[5] += rng.normal(0, math.radians(0.2))
    return params_pose(p)


def _odom(x: float, y: float, yaw: float) -> np.ndarray:
    return params_pose(np.array([x, y, 0.0, 0.0, 0.0, yaw]))


def _camera_spread(poses: list[np.ndarray]) -> tuple[float, float]:
    """Frame-to-frame motion of a camera 1.2 m above the base (median m, rad)."""
    up = np.eye(4)
    up[2, 3] = 1.2
    cams = [T @ up for T in poses]
    steps = [pose_distance(a, b) for a, b in zip(cams, cams[1:], strict=False)]
    return float(np.median([s[0] for s in steps])), float(
        np.median([s[1] for s in steps])
    )


def test_params_round_trip() -> None:
    p = np.array([0.3, -1.2, 0.05, 0.02, -0.03, 2.9])
    np.testing.assert_allclose(pose_params(params_pose(p)), p, atol=1e-12)


def test_a_parked_base_holds_still_with_odometry() -> None:
    rng = np.random.default_rng(0)
    f = BasePoseFilter()
    raw, out = [], []
    for i in range(100):
        t = i / RATE
        f.odometry(t, _odom(5.0, 5.0, 1.0))  # another frame: only motion counts
        T = _noisy(rng, 1.0, 2.0, 0.5)
        raw.append(T)
        out.append(f.update(t, T))
    assert f.still(10.0)
    raw_lin, raw_ang = _camera_spread(raw[30:])
    lin, ang = _camera_spread(out[30:])
    # The camera's scan-to-scan shake drops by an order of magnitude.
    assert lin < raw_lin / 8 and ang < raw_ang / 8
    assert lin < 0.002 and ang < math.radians(0.05)
    # And it stays on the true pose.
    truth = params_pose(np.array([1.0, 2.0, 0.0, 0.0, 0.0, 0.5]))
    lin_err, ang_err = pose_distance(out[-1], truth)
    assert lin_err < 0.01 and ang_err < math.radians(0.3)


def test_a_driving_base_is_followed_through_its_odometry() -> None:
    rng = np.random.default_rng(1)
    f = BasePoseFilter()
    out = []
    for i in range(60):
        t = i / RATE
        x = 0.0 if i < 20 else 0.4 * (t - 2.0)  # drives off at 0.4 m/s
        f.odometry(t, _odom(10.0 + x, 0.0, 0.0))
        out.append(f.update(t, _noisy(rng, x, 0.0, 0.0)))
    assert not f.still(5.9)
    # No lag behind the driving base.
    x_end = 0.4 * (5.9 - 2.0)
    assert abs(out[-1][0, 3] - x_end) < 0.02


def test_without_odometry_it_catches_up_with_a_driving_base() -> None:
    rng = np.random.default_rng(2)
    f = BasePoseFilter()
    out = []
    for i in range(80):
        t = i / RATE
        x = 0.0 if i < 20 else 0.3 * (t - 2.0)
        out.append(f.update(t, _noisy(rng, x, 0.0, 0.0)))
    assert not f.still(7.9)
    assert abs(out[-1][0, 3] - 0.3 * (7.9 - 2.0)) < 0.06


def test_a_new_localization_is_taken_at_once() -> None:
    f = BasePoseFilter()
    for i in range(10):
        f.update(i / RATE, _odom(0.0, 0.0, 0.0))
    jumped = _odom(2.0, 0.0, 0.0)
    np.testing.assert_allclose(f.update(1.0, jumped), jumped)


def _sample(seq: int, t: float, T: np.ndarray, source: str, epoch: int = 1):
    return BaseSample(seq, t, T, source, epoch)  # type: ignore[arg-type]


def test_the_history_steadies_lidar_poses_and_keeps_odometry_out() -> None:
    rng = np.random.default_rng(3)
    h = RobotHistory()
    seq = 0
    for i in range(60):
        t = i / RATE
        seq += 1
        odom = _sample(seq, t + 0.01, _odom(7.0, 7.0, 0.0), "odometry", 0)
        seq += 1
        lidar = _sample(seq, t, _noisy(rng, 1.0, 0.0, 0.0), "lidar")
        h.add(FeedBatch((), (odom, lidar)))
    assert h.base_source == "lidar"
    _s, a = h.base_at(5.0)
    _s, b = h.base_at(5.5)
    assert a is not None and b is not None
    # Odometry, in its own frame, never lands among the poses.
    assert abs(a.T_world_base[0, 3] - 1.0) < 0.02
    lin, ang = pose_distance(a.T_world_base, b.T_world_base)
    assert lin < 0.005 and ang < math.radians(0.1)
    # Parked: the pose isn't carried forward on noise.
    ahead = h.base_predict(5.9 + 0.3)
    assert ahead is not None
    np.testing.assert_allclose(ahead.T_world_base, h.base_at(5.9)[1].T_world_base)
    # A lidar pose older than the newest one is dropped, not steadied wrong.
    h.add_base(_sample(999, 5.85, _odom(3.0, 0.0, 0.0), "lidar"))
    assert abs(h.base_at(5.85)[1].T_world_base[0, 3] - 1.0) < 0.02


def test_lidar_replaces_odometry_poses_of_the_same_epoch() -> None:
    h = RobotHistory()
    h.add_base(_sample(1, 0.0, _odom(5.0, 0.0, 0.0), "odometry"))
    h.add_base(_sample(2, 0.1, _odom(5.0, 0.0, 0.0), "odometry"))
    h.add_base(_sample(3, 0.2, _odom(1.0, 0.0, 0.0), "lidar"))
    assert h.take_epoch_change()
    _s, base = h.base_at(0.2)
    assert base is not None and base.source == "lidar"
    assert base.T_world_base[0, 3] == 1.0


def test_the_live_pose_follows_the_odometry_and_stops_when_the_base_stops() -> None:
    h = RobotHistory()
    seq = 0

    def odom(t: float, x: float) -> None:
        nonlocal seq
        seq += 1
        h.add_base(_sample(seq, t, _odom(10.0 + x, 0.0, 0.0), "odometry", 0))

    def lidar(t: float, x: float) -> None:
        nonlocal seq
        seq += 1
        h.add_base(_sample(seq, t, _odom(x, 0.0, 0.0), "lidar"))

    # Drives at 0.5 m/s until 2.0 s, then stops.
    for i in range(41):
        t = i * 0.05
        odom(t, 0.5 * min(t, 2.0))
    for i in range(20):
        lidar(i * 0.1, 0.5 * i * 0.1)
    # The lidar lags: its newest pose is at 1.9 s; the frame is at 2.0 s.
    ahead = h.base_predict(2.0)
    assert ahead is not None and abs(ahead.T_world_base[0, 3] - 1.0) < 0.005
    # Stopped at 2.0 s: later frames don't run on past it.
    for i in range(41, 50):
        odom(i * 0.05, 1.0)
    later = h.base_predict(2.3)
    assert later is not None and abs(later.T_world_base[0, 3] - 1.0) < 0.005


def test_a_turn_moves_the_live_pose_every_frame_between_odometry_batches() -> None:
    # Measured on a Jelly: odometry at 20 Hz reaches the scene in batches
    # every 0.1 s, frames come at 15 Hz soon after capture. A frame newer
    # than the last batch's samples must not stop, and the next one jump.
    h = RobotHistory()
    seq = 0
    rate = math.radians(60.0)
    odom_t = [i * 0.05 for i in range(80)]
    lidar_t = [i * 0.1 for i in range(40)]
    sent_odom = sent_lidar = 0
    yaws = []
    for k in range(30, 50):
        t_frame = k / 15.0
        now = t_frame + 0.03
        batch = math.floor(now / 0.1) * 0.1  # the last forwarded batch
        while sent_odom < len(odom_t) and odom_t[sent_odom] <= batch:
            seq += 1
            t = odom_t[sent_odom]
            h.add_base(_sample(seq, t, _odom(0.0, 0.0, rate * t), "odometry", 0))
            sent_odom += 1
        while sent_lidar < len(lidar_t) and lidar_t[sent_lidar] + 0.15 <= batch:
            seq += 1
            t = lidar_t[sent_lidar]
            h.add_base(_sample(seq, t, _odom(0.0, 0.0, rate * t), "lidar"))
            sent_lidar += 1
        state = h.base_predict(t_frame)
        assert state is not None
        T = state.T_world_base
        yaws.append(math.atan2(T[1, 0], T[0, 0]))
    steps = np.degrees(np.diff(np.unwrap(yaws)))
    assert np.allclose(steps, 4.0, atol=0.3), steps
