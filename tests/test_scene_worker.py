"""The scene worker: engine rules, sim end to end, stereo-shm path, the handle."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import pytest

from almond_axol.constants import AxolModel, urdf_path
from almond_axol.nav.sim import TABLE_HEIGHT, tabletop_world
from almond_axol.scene import worker as worker_mod
from almond_axol.scene.feed import BaseSample, FeedBatch, JointSample
from almond_axol.scene.posing import NO_WRIST_LINK, RobotPoser
from almond_axol.scene.protocol import (
    FLAG_DELETE_CHUNK,
    FLAG_REPLACE_ALL,
    chunk_points,
    decode_chunk,
)
from almond_axol.scene.sim import WorldRenderer, pinhole, sim_spec
from almond_axol.scene.types import DepthSourceSpec
from almond_axol.scene.worker import (
    EngineOptions,
    SceneEngine,
    SceneWorkerHandle,
    pack_batch,
    unpack_batch,
)

JELLY = urdf_path(AxolModel.MOBILE)
HEAD = "head_camera_left_optical"
TABLE = (0.65, 0.0)  # tabletop_world() table centre
BARE_TABLE = (0.85, 0.4)  # a spot on the table with no items near it


class Rig:
    """A SceneEngine on a fake clock, fed like the Teleop loop feeds it."""

    def __init__(self, sources: list[DepthSourceSpec], **options: object) -> None:
        self.now = 100.0
        self.seq = 0
        self.poser = RobotPoser.from_urdf(JELLY)
        self.engine = SceneEngine(
            self.poser, EngineOptions(**options), clock=lambda: self.now
        )
        self.engine.set_sources(sources)
        self.lift = 1.0
        self.base: Callable[[float], tuple[np.ndarray, str, int]] = lambda t: (
            np.eye(4),
            "fixed",
            0,
        )
        self.updates: list[bytes] = []

    def run(self, seconds: float, *, dt: float = 0.1) -> int:
        """Advance ``seconds``: joints every 10 ms, a batch every ``dt``."""
        fused = 0
        for _ in range(round(seconds / dt)):
            joints, base = [], []
            for k in range(round(dt / 0.01)):
                t = self.now + k * 0.01
                self.seq += 1
                joints.append(
                    JointSample(self.seq, t, np.zeros(8), np.zeros(8), self.lift)
                )
                T, src, epoch = self.base(t)
                self.seq += 1
                base.append(BaseSample(self.seq, t, T, src, epoch))  # type: ignore[arg-type]
            self.now += dt
            self.engine.feed(FeedBatch(tuple(joints), tuple(base)))
            fused += self.engine.step()
            self.updates.extend(self.engine.take_updates())
        return fused

    def points(self) -> np.ndarray:
        msgs = [decode_chunk(m) for m in self.engine.snapshot(0)]
        pts = [chunk_points(m) for m in msgs if m.n]
        return np.concatenate(pts) if pts else np.zeros((0, 3))


def _look_at_table(rig: Rig) -> tuple[np.ndarray, np.ndarray]:
    T = rig.poser.base_from(HEAD, lift_raised=rig.lift)
    origin = T[:3, 3]
    target = np.array([*BARE_TABLE, TABLE_HEIGHT])
    return origin, target - origin


# -- sim end to end ----------------------------------------------------------------


def test_sim_tabletop_to_chunks_to_a_pick_on_the_table() -> None:
    rig = Rig([sim_spec("overhead", world="tabletop")])
    assert rig.run(3.0) >= 6
    chunks = [decode_chunk(m) for m in rig.updates]
    assert chunks and {c.lod for c in chunks} == {0, 1}
    pts = rig.points()
    on_table = (
        (np.abs(pts[:, 0] - TABLE[0]) < 0.3)
        & (np.abs(pts[:, 1] - TABLE[1]) < 0.55)
        & (np.abs(pts[:, 2] - TABLE_HEIGHT) < 0.03)
    )
    assert on_table.sum() > 1000
    hit = rig.engine.pick(*_look_at_table(rig))
    assert hit is not None
    assert hit.point[2] == pytest.approx(TABLE_HEIGHT, abs=0.03)
    assert abs(hit.point[0] - TABLE[0]) < 0.35
    np.testing.assert_allclose(hit.normal, [0, 0, 1], atol=0.15)
    status = rig.engine.status()
    assert status["state"] == "live" and status["frame"] == "base"
    assert status["voxels"] == rig.engine.scene.voxel_count > 0
    cam = status["cameras"][0]
    assert cam["slot"] == "overhead" and cam["state"] == "live" and cam["fps"] > 2
    poses = rig.engine.camera_poses()
    assert poses[0]["slot"] == "overhead" and len(poses[0]["m"]) == 12
    assert poses[0]["fov"][0] == pytest.approx(100.0)
    torso = np.array(rig.engine.torso_from_scene()).reshape(3, 4)
    np.testing.assert_allclose(torso[:, :3], np.eye(3), atol=1e-6)


def test_an_item_taken_off_the_table_fades_from_the_scene() -> None:
    rig = Rig([sim_spec("overhead", world="tabletop")])
    rig.run(2.0)
    world = tabletop_world()
    red = next(b for b in world.boxes if b.color == (200, 40, 40))
    lo, hi = red.bounds()

    def in_red(p: np.ndarray) -> np.ndarray:
        return np.all((p >= lo - 0.01) & (p <= hi + 0.01), axis=1) & (
            p[:, 2] > TABLE_HEIGHT + 0.025
        )

    assert in_red(rig.points()).sum() > 10
    world.boxes.remove(red)
    rig.engine.cams["overhead"].sim.renderer = WorldRenderer(world)
    rig.run(3.0)
    assert in_red(rig.points()).sum() == 0


def test_frames_from_a_moving_camera_are_skipped() -> None:
    rig = Rig([sim_spec("overhead", world="tabletop")])
    rig.lift = 0.0

    def ramp(seconds: float) -> None:
        for _ in range(round(seconds / 0.1)):
            rig.lift = (rig.lift + 0.06) % 1.0  # 0.6 of the travel per second
            rig.run(0.1)

    ramp(2.0)
    cam = rig.engine.status()["cameras"][0]
    assert cam["skipped"]["moving"] >= 3
    assert rig.engine.scene.voxel_count == 0
    assert rig.engine.status()["pose"]["quality"] == "moving"


def test_odometry_pauses_while_driving_and_clears_after_travel() -> None:
    rig = Rig([sim_spec("overhead", world="tabletop")])
    x = {"v": 0.0, "x0": 0.0, "t0": 0.0}

    def odom(t: float) -> tuple[np.ndarray, str, int]:
        T = np.eye(4)
        T[0, 3] = x["x0"] + x["v"] * max(0.0, t - x["t0"])
        return T, "odometry", 0

    rig.base = odom
    assert rig.run(1.5) > 0
    epoch = rig.engine.scene.epoch
    # Drive forward at 0.1 m/s for 1.5 s: no frames are fused meanwhile.
    x.update(v=0.1, t0=rig.now)
    fused_before = rig.engine.status()["cameras"][0]["skipped"]["moving"]
    assert rig.run(1.5) == 0
    assert rig.engine.status()["cameras"][0]["skipped"]["moving"] > fused_before
    # Stop 15 cm on: the scene starts over once the base has settled.
    x.update(x0=0.1 * (rig.now - x["t0"]), v=0.0, t0=rig.now)
    rig.updates.clear()
    assert rig.run(2.0) > 0
    assert rig.engine.scene.epoch == epoch + 1
    clears = [
        decode_chunk(m)
        for m in rig.updates
        if decode_chunk(m).flags == FLAG_REPLACE_ALL | FLAG_DELETE_CHUNK
    ]
    assert clears and clears[0].epoch == epoch + 1


def test_a_new_map_epoch_clears_the_scene() -> None:
    rig = Rig([sim_spec("overhead", world="tabletop")])
    epoch = {"e": 1}
    rig.base = lambda t: (np.eye(4), "lidar", epoch["e"])
    rig.run(1.5)
    assert rig.engine.scene.voxel_count > 0
    assert rig.engine.status()["frame"] == "map"
    assert rig.engine.status()["mapEpoch"] == 1
    before = rig.engine.scene.epoch
    epoch["e"] = 2
    rig.updates.clear()
    rig.run(0.1)
    assert rig.engine.scene.epoch == before + 1
    assert decode_chunk(rig.updates[0]).flags == FLAG_REPLACE_ALL | FLAG_DELETE_CHUNK
    assert rig.engine.status()["mapEpoch"] == 2


def test_pause_and_a_lost_robot_stop_fusion() -> None:
    rig = Rig([sim_spec("overhead", world="tabletop")])
    rig.base = lambda t: (np.eye(4), "lidar", 1)
    rig.engine.set_paused(True)
    assert rig.run(1.0) == 0
    assert rig.engine.status()["state"] == "paused"
    assert rig.engine.status()["cameras"][0]["state"] == "paused"
    rig.engine.set_paused(False)
    rig.engine.set_pose_lost(True)
    assert rig.run(1.0) == 0
    status = rig.engine.status()
    assert status["pose"]["quality"] == "lost" and "lost" in status["message"]
    rig.engine.set_pose_lost(False)
    assert rig.run(1.0) > 0


def test_cameras_without_a_frame_in_the_model_are_unavailable() -> None:
    spec = DepthSourceSpec("left_arm", 7, "ZED X Nano", "stereo-shm", {}, "SVGA")
    rig = Rig([spec])
    status = rig.engine.status()
    assert status["state"] == "error"
    assert status["cameras"][0]["state"] == "unavailable"
    assert status["cameras"][0]["message"] == NO_WRIST_LINK
    rig.engine.set_sources([])
    assert rig.engine.status()["state"] == "off"


def test_reset_clears_and_bumps_the_epoch() -> None:
    rig = Rig([sim_spec("overhead", world="tabletop")])
    rig.run(1.5)
    rig.engine.take_updates()
    rig.engine.reset()
    out = rig.engine.take_updates()
    assert {decode_chunk(m).flags for m in out} == {
        FLAG_REPLACE_ALL | FLAG_DELETE_CHUNK
    }
    assert rig.engine.scene.voxel_count == 0
    assert decode_chunk(rig.engine.snapshot(1)[0]).lod == 1


# -- the stereo-shm path -------------------------------------------------------------

_SVGA_CONF = """
[LEFT_CAM_SVGA]
fx={fx}
fy={fx}
cx=479.5
cy=299.5

[RIGHT_CAM_SVGA]
fx={fx}
fy={fx}
cx=479.5
cy=299.5

[STEREO]
Baseline=50.0
"""


def test_stereo_pairs_from_shared_memory_reach_the_scene(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fx_full = 480.0 / np.tan(np.radians(50.0))
    (tmp_path / "SN1234.conf").write_text(_SVGA_CONF.format(fx=fx_full))
    world = WorldRenderer(tabletop_world())
    poser = RobotPoser.from_urdf(JELLY)
    T_cam = poser.base_from(HEAD, lift_raised=1.0)
    K = pinhole(640, 400, 100.0)
    shift = np.eye(4)
    shift[0, 3] = 0.05
    _d, left = world.render(T_cam, K, 640, 400)
    _d, right = world.render(T_cam @ shift, K, 640, 400)
    right = cv2.cvtColor(right, cv2.COLOR_RGB2GRAY)
    clock = {"now": 0.0}

    class FakeReader:
        def __init__(self, meta: dict) -> None:
            assert meta == {"name": "axol-depth-overhead"}

        def read_latest(self) -> tuple[np.ndarray, np.ndarray, float]:
            return left, right, round(clock["now"] - 0.08, 1)

        def close(self) -> None:
            pass

    import almond_axol.video.depth_frames as depth_frames

    monkeypatch.setattr(depth_frames, "StereoPairReader", FakeReader)
    spec = DepthSourceSpec(
        "overhead",
        1234,
        "ZED X Mini",
        "stereo-shm",
        {"name": "axol-depth-overhead"},
        "SVGA",
    )
    rig = Rig([spec], backend="sgbm", calib_dir=str(tmp_path))
    clock["now"] = rig.now
    for _ in range(30):
        rig.run(0.1)
        clock["now"] = rig.now
    status = rig.engine.status()
    assert status["backend"] == "sgbm"
    assert status["cameras"][0]["fps"] > 2
    hit = rig.engine.pick(*_look_at_table(rig))
    assert hit is not None
    assert hit.point[2] == pytest.approx(TABLE_HEIGHT, abs=0.05)


def test_a_missing_calibration_file_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class FakeReader:
        def __init__(self, meta: dict) -> None:
            pass

        def read_latest(self) -> tuple[np.ndarray, np.ndarray, float]:
            return (
                np.zeros((400, 640, 3), np.uint8),
                np.zeros((400, 640), np.uint8),
                round(rig.now - 0.08, 2),
            )

    import almond_axol.video.depth_frames as depth_frames

    monkeypatch.setattr(depth_frames, "StereoPairReader", FakeReader)
    spec = DepthSourceSpec("overhead", 99, "ZED X Mini", "stereo-shm", {}, "SVGA")
    rig = Rig([spec], calib_dir=str(tmp_path))
    rig.run(0.5)
    cam = rig.engine.status()["cameras"][0]
    assert cam["state"] == "unavailable"
    assert cam["message"] == worker_mod.CALIBRATION_FAILED


# -- batches and the handle ---------------------------------------------------------


def test_batches_survive_the_pipe_format() -> None:
    batch = FeedBatch(
        (
            JointSample(1, 1.0, np.arange(8.0), -np.arange(8.0), None),
            JointSample(3, 1.01, np.ones(8), np.zeros(8), 0.25),
        ),
        (BaseSample(2, 0.9, np.eye(4), "lidar", 4),),
    )
    out = unpack_batch(pack_batch(batch))
    assert [s.seq for s in out.joints] == [1, 3]
    assert out.joints[0].lift_raised is None and out.joints[1].lift_raised == 0.25
    np.testing.assert_array_equal(out.joints[0].q_right, -np.arange(8.0))
    assert out.base[0].source == "lidar" and out.base[0].epoch == 4
    empty = unpack_batch(pack_batch(FeedBatch((), ())))
    assert not empty


class Feeder:
    """Publishes joints at 100 Hz and forwards them to a handle at 10 Hz."""

    def __init__(self, handle: SceneWorkerHandle) -> None:
        self.handle = handle
        self.stop = threading.Event()
        self.seq = 0
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        self.seq += 1
        self.handle.feed(
            FeedBatch(
                (), (BaseSample(self.seq, time.perf_counter(), np.eye(4), "fixed", 0),)
            )
        )
        while not self.stop.is_set():
            joints = []
            for _ in range(10):
                self.seq += 1
                joints.append(
                    JointSample(
                        self.seq, time.perf_counter(), np.zeros(8), np.zeros(8), 1.0
                    )
                )
                time.sleep(0.01)
            self.handle.feed(FeedBatch(tuple(joints), ()))

    def close(self) -> None:
        self.stop.set()
        self.thread.join(timeout=2.0)


def _wait(cond: Callable[[], bool], timeout: float) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.05)
    return cond()


@pytest.mark.parametrize("mode", ["thread", "process"])
def test_the_handle_runs_the_worker(mode: str) -> None:
    handle = SceneWorkerHandle(urdf=JELLY, mode=mode)  # type: ignore[arg-type]
    assert not handle.running
    assert handle.status()["state"] == "off"
    feeder = None
    try:
        handle.start([sim_spec("overhead", world="tabletop")])
        assert handle.running
        feeder = Feeder(handle)
        got: list[bytes] = []
        assert _wait(lambda: bool(got.extend(handle.take_updates()) or got), 30.0)
        assert _wait(lambda: handle.status()["state"] == "live", 10.0)
        assert all(decode_chunk(m).epoch == 1 for m in got)
        snap = handle.snapshot(lod=0)
        assert snap and decode_chunk(snap[0]).replace_all
        assert {decode_chunk(m).lod for m in snap} == {0}
        poser = RobotPoser.from_urdf(JELLY)
        origin = poser.base_from(HEAD, lift_raised=1.0)[:3, 3]
        target = np.array([*BARE_TABLE, TABLE_HEIGHT])
        hit = handle.pick(origin, target - origin, timeout=5.0)
        assert hit is not None and hit.point[2] == pytest.approx(TABLE_HEIGHT, abs=0.03)
        assert handle.camera_poses() and handle.torso_from_scene() is not None
        handle.take_updates()
        handle.reset()
        assert _wait(
            lambda: any(
                decode_chunk(m).flags == FLAG_REPLACE_ALL | FLAG_DELETE_CHUNK
                and decode_chunk(m).epoch == 2
                for m in handle.take_updates()
            ),
            10.0,
        )
        handle.set_paused(True)
        assert _wait(lambda: handle.status()["state"] == "paused", 10.0)
    finally:
        if feeder is not None:
            feeder.close()
        handle.stop()
    assert not handle.running
    assert handle.status()["state"] == "off"
    assert handle.pick([0, 0, 1], [1, 0, 0]) is None
    assert handle.snapshot() == []
