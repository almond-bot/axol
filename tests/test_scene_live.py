"""The live view: coding, the grid's UVs into the raw video, the worker's
frames, the hub's byte allowance, and the socket end to end in the sim."""

from __future__ import annotations

import asyncio
import json
import threading
import time
import zlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest
from fastapi import FastAPI, WebSocket
from fastapi.testclient import TestClient

from almond_axol.constants import AxolModel, urdf_path
from almond_axol.nav.sim import TABLE_HEIGHT
from almond_axol.recording.mcap.zed_conf import load_calibration, stereo_transform
from almond_axol.scene import feed, live
from almond_axol.scene import protocol as scn
from almond_axol.scene.feed import BaseSample, FeedBatch, JointSample
from almond_axol.scene.posing import RobotPoser
from almond_axol.scene.sim import sim_spec
from almond_axol.scene.types import DepthSourceSpec
from almond_axol.scene.worker import EngineOptions, SceneEngine, SceneWorkerHandle
from almond_axol.serve import scene_link
from almond_axol.serve.scene_link import SceneHub
from almond_axol.serve.sockets import handle_scene_message, scene_socket

JELLY = urdf_path(AxolModel.MOBILE)
SERIAL = 51617969
# A ZED X Mini's factory file: the rational lens model the SDK calibrates,
# and a small rotation between the eyes.
CONF = """
[LEFT_CAM_FHD1200]
fx=734.95
fy=734.77
cx=947.04
cy=607.01

[RIGHT_CAM_FHD1200]
fx=737.51
fy=737.48
cx=930.83
cy=614.44

[LEFT_DISTO]
k1=0.10938
k2=0.06317
k3=-0.03925
k4=0.11709
k5=0.11350
k6=-0.05260
p1=-0.00021
p2=-0.00016

[RIGHT_DISTO]
k1=0.02642
k2=0.01897
k3=-0.00788
k4=0.04366
k5=0.04987
k6=-0.01504
p1=-0.00012
p2=-0.00012

[STEREO]
Baseline=49.7965
TY=-0.0883
TZ=0.1420
CV_FHD1200=0.008643
RX_FHD1200=0.002208
RZ_FHD1200=0.001044
"""


@pytest.fixture
def calib(tmp_path: Path) -> Path:
    (tmp_path / f"SN{SERIAL}.conf").write_text(CONF)
    return tmp_path


def head_spec(kind: str = "depth-shm") -> DepthSourceSpec:
    return DepthSourceSpec("overhead", SERIAL, "ZED X Mini", kind, {}, "HD1200")  # type: ignore[arg-type]


def _plane_depth(w: int, h: int, K: tuple[float, ...]) -> np.ndarray:
    """Depth of a tilted plane (a table seen from above and in front)."""
    fx, fy, cx, cy = K
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    # Plane n . p = d with n tilted toward the camera.
    n = np.array([0.0, -0.6, -0.8])
    rays = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u, float)], -1)
    return (-1.2 / (rays @ n)).astype(np.float32)


def _points(frame: live.LiveFrame, K: tuple[float, ...]) -> np.ndarray:
    """A frame's depth as points in the scene frame."""
    fx, fy, cx, cy = K
    vv, uu = np.nonzero(frame.depth > 0)
    z = frame.depth[vv, uu].astype(np.float64)
    p = np.stack([(uu - cx) / fx * z, (vv - cy) / fy * z, z], axis=1)
    T = frame.T_scene_cam
    return p @ T[:3, :3].T + T[:3, 3]


# -- coding ------------------------------------------------------------------------


def test_a_frame_round_trips_depth_pose_and_time() -> None:
    rng = np.random.default_rng(3)
    depth = rng.uniform(0.3, 6.0, (200, 320)).astype(np.float32)
    depth[10:20, 30:40] = 0.0
    depth[0, 0] = np.nan
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(np.array([0.1, -0.2, 0.3]))[0]
    T[:3, 3] = [1.5, -2.25, 0.875]
    msg = live.encode_frame(77, 5, 9, 1234.5, T, depth)
    assert live.message_kind(msg) == "frame" and not scn.is_scene_chunk(msg)
    out = live.decode_frame(msg)
    assert (out.setup, out.epoch, out.seq, out.t) == (77, 5, 9, 1234.5)
    np.testing.assert_allclose(out.T_scene_cam, T, atol=1e-6)
    want = np.nan_to_num(depth)
    np.testing.assert_allclose(out.depth, want, atol=5e-4)
    assert (out.depth[10:20, 30:40] == 0).all() and out.depth[0, 0] == 0
    # The hub restamps the epoch and nothing else.
    again = live.decode_frame(live.restamp_epoch(msg, 12))
    assert again.epoch == 12 and again.seq == 9
    assert live.frame_setup(msg) == 77 and live.frame_time(msg) == 1234.5
    with pytest.raises(ValueError):
        live.decode_frame(msg[:-1])


def test_a_setup_round_trips_uvs_and_marks_vertices_outside_the_eye() -> None:
    uv = live.ideal_uv_map((32, 20))
    uv[0, 0] = np.nan
    uv[1, 1] = [1.2, 0.5]
    msg = live.encode_setup(42, "overhead", (30.0, 31.0, 15.5, 9.5), uv)
    assert live.message_kind(msg) == "setup"
    assert live.setup_id(msg) == 42 and live.setup_slot(msg) == "overhead"
    out = live.decode_setup(msg)
    assert (out.width, out.height, out.slot) == (32, 20, "overhead")
    assert out.K == pytest.approx((30.0, 31.0, 15.5, 9.5))
    assert np.isnan(out.uv[0, 0]).all() and np.isnan(out.uv[1, 1]).all()
    ok = np.isfinite(uv[..., 0]) & (uv[..., 0] <= 1)
    np.testing.assert_allclose(out.uv[ok], uv[ok], atol=1.0 / live.UV_SCALE)


def test_the_gradient_code_inverts_and_shrinks_a_depth_map() -> None:
    K = (122.5, 122.5, 159.5, 99.5)
    # A plane with smooth bumps of a few millimetres, like a neural depth map.
    rng = np.random.default_rng(1)
    noise = cv2.GaussianBlur(rng.normal(0.0, 0.03, (200, 320)), (0, 0), 3.0)
    depth = (_plane_depth(320, 200, K) + noise).astype(np.float32)
    mm = live.depth_to_mm(depth)
    np.testing.assert_array_equal(live.gradient_decode(live.gradient_encode(mm)), mm)
    plain = len(zlib.compress(mm.tobytes(), live.ZLIB_LEVEL))
    msg = live.encode_frame(1, 1, 1, 0.0, np.eye(4), depth)
    assert len(msg) - live.FRAME_HEADER < plain * 0.75


# -- geometry ----------------------------------------------------------------------


def test_the_grid_keeps_points_where_they_were() -> None:
    K = (367.5, 367.4, 473.5, 303.5)
    depth = _plane_depth(960, 600, K)
    grid, Kg = live.grid_depth(depth, K)
    assert grid.shape == (200, 320)
    frame = live.LiveFrame(1, 1, 1, 0.0, np.eye(4), grid)
    pts = _points(frame, Kg)
    # Every grid point lies on the plane the full map was rendered from.
    n = np.array([0.0, -0.6, -0.8])
    assert np.abs(pts @ n + 1.2).max() < 0.004
    # A map already small enough stays as it is.
    same, K2 = live.grid_depth(grid, Kg)
    assert same.shape == grid.shape and K2 == pytest.approx(Kg)


def _opencv_rectification(
    calib: Path, size: tuple[int, int]
) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """OpenCV's left rectification ``R1`` and rectified ``K`` at ``size``,
    from the recorder's own reading of the factory file (not the live view's).
    """
    from almond_axol.scene.zed_lens import read_zed_intrinsics

    left = read_zed_intrinsics(SERIAL, "HD1200", "left", calib)
    right = read_zed_intrinsics(SERIAL, "HD1200", "right", calib)
    pose = stereo_transform(load_calibration(SERIAL, calib), "HD1200")
    # The right eye's pose in the left; OpenCV wants left -> right.
    R_lr = pose[:3, :3].T
    T_lr = -R_lr @ pose[:3, 3]

    def cv_lens(lens: Any) -> tuple[np.ndarray, np.ndarray]:
        k = np.array([[lens.fx, 0, lens.cx], [0, lens.fy, lens.cy], [0, 0, 1.0]])
        return k, np.array(lens.dist, np.float64)

    r1, _r2, p1, *_ = cv2.stereoRectify(
        *cv_lens(left), *cv_lens(right), (1920, 1200), R_lr, T_lr,
        flags=cv2.CALIB_ZERO_DISPARITY, alpha=0,
    )  # fmt: skip
    s = size[0] / 1920
    K = (
        p1[0, 0] * s,
        p1[1, 1] * s,
        (p1[0, 2] + 0.5) * s - 0.5,
        (p1[1, 2] + 0.5) * s - 0.5,
    )
    return np.asarray(r1), K


def test_the_uv_map_matches_opencv_rectification(calib: Path) -> None:
    lens, R = live.rectification_rotation(SERIAL, "HD1200", calib)
    # The rotation is the one OpenCV rectifies the left eye with.
    R1, K = _opencv_rectification(calib, (320, 200))
    np.testing.assert_allclose(R, R1.T, atol=1e-9)
    # Grid pixels map where cv2.initUndistortRectifyMap sends them.
    uv = live.raw_uv_map(K, (320, 200), lens, R)
    k = np.array([[lens.fx, 0, lens.cx], [0, lens.fy, lens.cy], [0, 0, 1.0]])
    P = np.array([[K[0], 0, K[2]], [0, K[1], K[3]], [0, 0, 1.0]])
    mx, my = cv2.initUndistortRectifyMap(
        k, np.array(lens.dist), R.T, P, (320, 200), cv2.CV_32FC1
    )
    ok = np.isfinite(uv[..., 0])
    assert ok.mean() > 0.99
    np.testing.assert_allclose(uv[..., 0][ok] * lens.width - 0.5, mx[ok], atol=1e-3)
    np.testing.assert_allclose(uv[..., 1][ok] * lens.height - 0.5, my[ok], atol=1e-3)


@pytest.mark.parametrize("size", [(960, 600), (320, 200)])
def test_sampling_the_raw_eye_at_the_uvs_gives_the_rectified_image(
    calib: Path, size: tuple[int, int]
) -> None:
    """What the browser does: color each rectified pixel from the raw video.

    960 x 600 is the SDK map at HD1200; the grid the live view sends is a
    third of it. The video is the raw eye scaled to 960 x 600.
    """
    R1, K = _opencv_rectification(calib, size)
    rng = np.random.default_rng(0)
    raw = cv2.GaussianBlur(
        rng.integers(0, 255, (600, 960)).astype(np.uint8), (0, 0), 2.0
    ).astype(np.float32)
    lens, R = live.rectification_rotation(SERIAL, "HD1200", calib)
    s = 960 / lens.width
    k = np.array(
        [
            [lens.fx * s, 0, (lens.cx + 0.5) * s - 0.5],
            [0, lens.fy * s, (lens.cy + 0.5) * s - 0.5],
            [0, 0, 1.0],
        ]
    )
    P = np.array([[K[0], 0, K[2]], [0, K[1], K[3]], [0, 0, 1.0]])
    wx, wy = cv2.initUndistortRectifyMap(
        k, np.array(lens.dist), R1, P, size, cv2.CV_32FC1
    )
    want = cv2.remap(raw, wx, wy, cv2.INTER_LINEAR)
    uv = live.raw_uv_map(K, size, lens, R)
    # Fractions of the eye carry over to any video size.
    mx = (uv[..., 0] * 960 - 0.5).astype(np.float32)
    my = (uv[..., 1] * 600 - 0.5).astype(np.float32)
    got = cv2.remap(raw, mx, my, cv2.INTER_LINEAR)
    b = size[0] // 32
    inner = (slice(b, -b), slice(b, -b))
    assert np.abs(got[inner] - want[inner]).mean() < 0.5


def test_an_alignment_rotation_turns_the_uvs(calib: Path) -> None:
    lens, R = live.rectification_rotation(SERIAL, "HD1200", calib)
    _l, R2 = live.rectification_rotation(
        SERIAL, "HD1200", calib, align=(0.0, np.radians(0.17), 0.0)
    )
    K = (245.0, 245.0, 319.5, 199.5)
    a = live.raw_uv_map(K, (640, 400), lens, R)
    b = live.raw_uv_map(K, (640, 400), lens, R2)
    # 0.17 degrees of yaw moves the centre about 2 pixels at 1920.
    shift = (b[200, 320, 0] - a[200, 320, 0]) * lens.width
    assert 1.5 < abs(shift) < 3.0


# -- the worker side -----------------------------------------------------------------


def test_the_publisher_sends_a_setup_then_only_the_newest_frame(
    calib: Path,
) -> None:
    pub = live.LivePublisher(calib_dir=calib)
    K = (245.0, 245.0, 319.5, 199.5)
    depth = _plane_depth(640, 400, K)
    assert pub.publish(head_spec(), depth, K, np.eye(4), 1.0, 3)
    first = pub.take()
    assert [live.message_kind(m) for m in first] == ["setup", "frame"]
    setup = live.decode_setup(first[0])
    assert (setup.width, setup.height) == (320, 200)
    assert setup.K == pytest.approx((122.5, 122.5, 159.5, 99.5))
    assert np.isfinite(setup.uv).all(axis=2).mean() > 0.99
    frame = live.decode_frame(first[1])
    assert frame.setup == setup.setup and frame.epoch == 3
    # Two frames before a take: only the newer goes out, without a setup.
    pub.publish(head_spec(), depth, K, np.eye(4), 2.0, 3)
    pub.publish(head_spec(), depth, K, np.eye(4), 3.0, 3)
    later = pub.take()
    assert [live.decode_frame(m).t for m in later] == [3.0]
    # New intrinsics: a new setup.
    pub.publish(head_spec(), depth, (250.0, 250.0, 319.5, 199.5), np.eye(4), 4.0, 3)
    again = pub.take()
    assert live.message_kind(again[0]) == "setup"
    assert live.setup_id(again[0]) != setup.setup
    # Only the head camera has a live view.
    wrist = DepthSourceSpec("left_arm", SERIAL, "ZED X Nano", "depth-shm", {}, "HD1200")
    assert not pub.publish(wrist, depth, K, np.eye(4), 5.0, 3)


def test_no_calibration_file_means_no_live_view(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    pub = live.LivePublisher(calib_dir=tmp_path)
    K = (245.0, 245.0, 319.5, 199.5)
    depth = _plane_depth(640, 400, K)
    with caplog.at_level("WARNING"):
        assert not pub.publish(head_spec(), depth, K, np.eye(4), 1.0, 1)
        assert not pub.publish(head_spec(), depth, K, np.eye(4), 2.0, 1)
    assert pub.take() == []
    assert sum("no live view" in r.message for r in caplog.records) == 1


class _Rig:
    """A SceneEngine on a fake clock with a sim head camera at a fixed base."""

    def __init__(self, **options: Any) -> None:
        self.now = 100.0
        self.seq = 0
        self.engine = SceneEngine(
            RobotPoser.from_urdf(JELLY),
            EngineOptions(**options),
            clock=lambda: self.now,
        )
        self.engine.set_sources([sim_spec("overhead", world="tabletop")])
        self.live: list[bytes] = []

    def run(self, seconds: float) -> None:
        for _ in range(round(seconds / 0.1)):
            joints, base = [], []
            for k in range(10):
                t = self.now + k * 0.01
                self.seq += 1
                joints.append(JointSample(self.seq, t, np.zeros(8), np.zeros(8), 1.0))
                self.seq += 1
                base.append(BaseSample(self.seq, t, np.eye(4), "fixed", 0))
            self.now += 0.1
            self.engine.feed(FeedBatch(tuple(joints), tuple(base)))
            self.engine.step()
            self.engine.take_updates()
            self.live.extend(self.engine.take_live())


def test_live_frames_from_the_sim_land_on_the_fused_scene() -> None:
    rig = _Rig()
    rig.run(3.0)
    kinds = [live.message_kind(m) for m in rig.live]
    assert kinds[0] == "setup" and kinds.count("frame") >= 6
    setup = live.decode_setup(rig.live[0])
    frame = live.decode_frame(rig.live[-1])
    assert frame.setup == setup.setup and frame.epoch == rig.engine.scene.epoch
    pts = _points(frame, setup.K)
    assert len(pts) > 0.5 * setup.width * setup.height
    voxels = np.concatenate(
        [scn.chunk_points(scn.decode_chunk(m)) for m in rig.engine.snapshot(0)]
    )
    # Every live point within 3 m sits on a fused voxel (the same depth, pose
    # and robot mask).
    near = pts[np.linalg.norm(pts - frame.T_scene_cam[:3, 3], axis=1) < 3.0]
    keys = {tuple(k) for k in np.floor(voxels / scn.VOXEL).astype(int)}
    cells = np.floor(near / scn.VOXEL).astype(int)
    hit = [
        any(
            (c[0] + dx, c[1] + dy, c[2] + dz) in keys
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
            for dz in (-1, 0, 1)
        )
        for c in cells[:: max(1, len(cells) // 2000)]
    ]
    assert np.mean(hit) > 0.97
    # The table is in it.
    on_table = np.abs(pts[:, 2] - TABLE_HEIGHT) < 0.02
    assert on_table.sum() > 500


def test_the_live_view_can_be_turned_off() -> None:
    rig = _Rig(live=False)
    rig.run(1.0)
    assert rig.live == []


# -- the hub -------------------------------------------------------------------------

SPEC = DepthSourceSpec("overhead", SERIAL, "ZED X Mini", "sim", None, "HD1200")


class _LiveWorker:
    """A scene worker that only produces live view messages."""

    def __init__(self) -> None:
        self.live: list[bytes] = []

    def start(self, sources: Any) -> None:
        pass

    def stop(self) -> None:
        pass

    def feed(self, batch: Any) -> None:
        pass

    def take_updates(self) -> list[bytes]:
        return []

    def take_live(self) -> list[bytes]:
        out, self.live = self.live, []
        return out

    def snapshot(self) -> list[bytes]:
        return []

    def pick(self, origin: Any, direction: Any) -> None:
        return None

    def reset(self) -> None:
        pass

    def set_paused(self, paused: bool) -> None:
        pass

    def status(self) -> dict[str, Any]:
        return {"state": "live"}


SETUP = live.encode_setup(
    5, "overhead", (122.5, 122.5, 159.5, 99.5), live.ideal_uv_map((320, 200))
)


def _frame(seq: int, t: float | None = None) -> bytes:
    depth = _plane_depth(320, 200, (122.5, 122.5, 159.5, 99.5))
    t = time.perf_counter() if t is None else t
    return live.encode_frame(5, 0, seq, t, np.eye(4), depth)


@pytest.fixture
def depth_source():  # noqa: ANN201
    owner = object()
    feed.set_depth_sources(owner, [SPEC])
    yield owner
    feed.clear(owner)
    feed.clear_history()


def _hub(worker: _LiveWorker) -> SceneHub:
    hub = SceneHub(
        worker_factory=lambda: worker,
        lidar_present=lambda: False,
        torso_from_scene=lambda frame: np.eye(4),
    )
    hub._thread = SimpleNamespace(is_alive=lambda: True)  # type: ignore[assignment]
    return hub


def _live_msgs(hub: SceneHub, sub: Any) -> list[bytes]:
    out = []
    while (msg := hub.next_message(sub)) is not None:
        if isinstance(msg, bytes) and live.message_kind(msg):
            out.append(msg)
    return out


def test_only_viewers_that_ask_get_the_live_view(depth_source: Any) -> None:  # noqa: ARG001
    worker = _LiveWorker()

    async def main() -> None:
        hub = _hub(worker)
        plain = hub.subscribe("panel")
        watcher = hub.subscribe("panel", live=True)
        hub._step()
        worker.live = [SETUP, _frame(1)]
        hub._step()
        assert _live_msgs(hub, plain) == []
        got = _live_msgs(hub, watcher)
        assert [live.message_kind(m) for m in got] == ["setup", "frame"]
        # The hub stamps its epoch on frames.
        assert live.decode_frame(got[1]).epoch == hub.status()["epoch"]
        # A later frame comes without the setup.
        worker.live = [_frame(2)]
        hub._step()
        assert [live.decode_frame(m).seq for m in _live_msgs(hub, watcher)] == [2]
        # Turning it on later sends the setup first; off sends nothing.
        handle_scene_message(hub, plain, json.dumps({"type": "view", "live": True}))
        assert [live.message_kind(m) for m in _live_msgs(hub, plain)] == [
            "setup",
            "frame",
        ]
        handle_scene_message(hub, watcher, json.dumps({"type": "view", "live": False}))
        worker.live = [_frame(3)]
        hub._step()
        assert _live_msgs(hub, watcher) == []
        assert not handle_scene_message(
            hub, watcher, json.dumps({"type": "view", "live": "yes"})
        )

    asyncio.run(main())


def test_frames_go_on_between_pump_steps(depth_source: Any) -> None:  # noqa: ARG001
    """A frame reaches a watching viewer within LIVE_POLL_S, not at the next step."""
    worker = _LiveWorker()
    taken: list[float] = []
    take = worker.take_live

    def timed_take() -> list[bytes]:
        out = take()
        if out:
            taken.append(time.monotonic())
        return out

    worker.take_live = timed_take  # type: ignore[method-assign]

    async def main() -> None:
        hub = SceneHub(
            worker_factory=lambda: worker,
            lidar_present=lambda: False,
            torso_from_scene=lambda frame: np.eye(4),
            tick=0.5,
        )
        hub._thread = SimpleNamespace(is_alive=lambda: True)  # type: ignore[assignment]
        sub = hub.subscribe("panel", live=True)
        hub._step()
        pushed: list[float] = []

        def push() -> None:
            time.sleep(0.05)
            pushed.append(time.monotonic())
            worker.live = [SETUP, _frame(1)]

        # (Subscribing woke the pump; this test is the pump.)
        hub._wake.clear()
        pusher = threading.Thread(target=push)
        pusher.start()
        start = time.monotonic()
        hub._wait()
        pusher.join()
        # The wait ran its whole tick and took the frame shortly after it came.
        assert time.monotonic() - start >= 0.45
        assert taken and taken[0] - pushed[0] < 0.05
        assert [live.message_kind(m) for m in _live_msgs(hub, sub)] == [
            "setup",
            "frame",
        ]
        # Nobody watching: the pump doesn't ask the worker between steps.
        hub.unsubscribe(sub)
        worker.live = [_frame(2)]
        hub._wait()
        assert worker.live != []

    asyncio.run(main())


def test_frames_are_never_queued_and_stale_ones_are_dropped(depth_source: Any) -> None:  # noqa: ARG001
    worker = _LiveWorker()

    async def main() -> None:
        hub = _hub(worker)
        sub = hub.subscribe("panel", live=True)
        hub._step()
        # Three frames while the viewer was busy: it gets the newest only.
        worker.live = [SETUP, _frame(1), _frame(2), _frame(3)]
        hub._step()
        frames = [m for m in _live_msgs(hub, sub) if live.message_kind(m) == "frame"]
        assert [live.decode_frame(m).seq for m in frames] == [3]
        # A frame older than LIVE_STALE_S when its turn comes is dropped.
        worker.live = [_frame(4, time.perf_counter() - scene_link.LIVE_STALE_S - 0.1)]
        hub._step()
        assert _live_msgs(hub, sub) == [] and sub.live_dropped == 1
        # A new map epoch drops the waiting frame (posed in the old frame).
        worker.live = [_frame(5)]
        hub._step()
        hub._new_epoch()
        assert _live_msgs(hub, sub) == []

    asyncio.run(main())


def test_frames_keep_to_their_share_of_the_byte_rate(depth_source: Any) -> None:  # noqa: ARG001
    worker = _LiveWorker()

    async def main() -> None:
        hub = _hub(worker)
        vr = hub.subscribe("vr", live=True)
        hub._step()
        worker.live = [SETUP, _frame(1)]
        hub._step()
        assert len(_live_msgs(hub, vr)) == 2
        # A headset takes at most one frame every LIVE_INTERVAL_S.
        worker.live = [_frame(2)]
        hub._step()
        assert _live_msgs(hub, vr) == []
        vr.live_at -= scene_link.LIVE_INTERVAL_S["vr"]
        assert len(_live_msgs(hub, vr)) == 1
        # With its share spent, a frame waits (and is replaced), while chunks
        # still go.
        vr.live_at = -np.inf
        vr.live_tokens = -1e6
        vr.live_tokens_at = time.monotonic()
        idx = np.arange(10, dtype=np.uint16)
        hub._apply(
            [
                scn.encode_chunk(
                    0, (0, 0, 0), 0, 1, idx, np.zeros((10, 3), np.uint8), idx
                )
            ]
        )
        worker.live = [_frame(3)]
        hub._step()
        msgs = []
        while (m := hub.next_message(vr)) is not None:
            msgs.append(m)
        assert not any(isinstance(m, bytes) and live.message_kind(m) for m in msgs)
        assert any(isinstance(m, bytes) and scn.is_scene_chunk(m) for m in msgs)
        # Once the share refills, the newest frame goes.
        vr.live_tokens = 1.0
        worker.live = [_frame(4)]
        hub._step()
        assert [live.decode_frame(m).seq for m in _live_msgs(hub, vr)] == [4]
        assert vr.live_sent == 3

    asyncio.run(main())


# -- end to end ----------------------------------------------------------------------


def test_the_scene_socket_streams_the_live_view_in_the_sim() -> None:
    owner = object()
    stop = threading.Event()

    def publish() -> None:
        while not stop.is_set():
            feed.publish_joints(feed.now(), np.zeros(8), np.zeros(8), 1.0)
            time.sleep(0.01)

    feed.publish_base(feed.now(), np.eye(4), "fixed", 0)
    feed.set_depth_sources(owner, [sim_spec("overhead", world="tabletop")])
    publisher = threading.Thread(target=publish, daemon=True)
    publisher.start()
    hub = SceneHub(
        worker_factory=lambda: SceneWorkerHandle(urdf=JELLY, mode="thread"),
        lidar_present=lambda: False,
        torso_from_scene=lambda frame: np.eye(4),
        tick=0.02,
    )
    app = FastAPI()

    @app.websocket("/api/scene/ws")
    async def scene_route(ws: WebSocket) -> None:
        await scene_socket(ws, hub, dict(ws.query_params))

    try:
        with (
            TestClient(app) as client,
            client.websocket_connect("/api/scene/ws?live=1") as ws,
        ):
            setup = frame = None
            epoch = None
            deadline = time.monotonic() + 60.0
            while frame is None and time.monotonic() < deadline:
                msg = ws.receive()
                if msg.get("text"):
                    body = json.loads(msg["text"])
                    if body.get("type") == "status":
                        epoch = body["epoch"]
                    continue
                data = msg.get("bytes")
                if not data:
                    continue
                kind = live.message_kind(data)
                if kind == "setup":
                    setup = live.decode_setup(data)
                elif kind == "frame" and setup is not None:
                    frame = live.decode_frame(data)
            assert setup is not None and frame is not None
            assert frame.setup == setup.setup and setup.slot == "overhead"
            assert frame.epoch == hub.status()["epoch"] or frame.epoch == epoch
            pts = _points(frame, setup.K)
            assert (np.abs(pts[:, 2] - TABLE_HEIGHT) < 0.02).sum() > 500
    finally:
        hub.shutdown()
        stop.set()
        publisher.join(timeout=2.0)
        feed.clear(owner)
        feed.clear_history()


def test_steady_averages_a_still_camera_and_follows_motion_at_once() -> None:
    from almond_axol.scene.live import STEADY_DEPTH_M, LiveSteady

    rng = np.random.default_rng(1)
    steady = LiveSteady()
    base = np.eye(4)
    base[:3, 3] = (0.2, 0.0, 1.3)
    flat = np.full((20, 32), 1.0, np.float32)
    flat[0, 0] = 0.0
    for _ in range(40):
        T = base.copy()
        T[:3, 3] += rng.normal(0.0, 0.0005, 3)  # a steadied pose, parked
        noisy = np.where(flat > 0, flat + rng.normal(0, 0.005, flat.shape), 0.0)
        T_out, d_out = steady.update(T, noisy.astype(np.float32))
        # The pose is shown as it comes: the base pose is steadied upstream.
        np.testing.assert_allclose(T_out, T)
    # Depth noise is averaged down; a hole stays a hole.
    assert np.std(d_out[1:, 1:]) < 0.004
    assert d_out[0, 0] == 0.0

    # Turning slowly (0.3 degrees a frame) is motion: depth as it comes, so
    # nothing seen from the frame before is mixed in.
    turned = T_out.copy()
    c, s_ = np.cos(np.radians(0.3)), np.sin(np.radians(0.3))
    turned[:3, :3] = turned[:3, :3] @ np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]])
    near = flat + 2 * STEADY_DEPTH_M
    near[3, 3] = 0.0
    T_out, d_out = steady.update(turned, near)
    np.testing.assert_allclose(T_out, turned)
    np.testing.assert_allclose(d_out, near)

    # Something moving in front of a still camera replaces the held depth.
    hand = near.copy()
    hand[5:10, 5:10] = 0.6
    _T, d_out = steady.update(turned, hand)
    assert np.allclose(d_out[5:10, 5:10], 0.6)


def test_steady_holds_dropped_depth_briefly_but_never_where_the_robot_is() -> None:
    from almond_axol.scene.live import STEADY_HOLD_FRAMES, LiveSteady

    steady = LiveSteady()
    T = np.eye(4)
    flat = np.full((10, 10), 1.5, np.float32)
    steady.update(T, flat)
    gap = flat.copy()
    gap[2:4, 2:4] = 0.0  # the depth map's own gap
    gap[6:8, 6:8] = 0.0  # the arm, cut out
    cut = np.zeros(flat.shape, bool)
    cut[6:8, 6:8] = True
    for _ in range(STEADY_HOLD_FRAMES):
        _T, d = steady.update(T, gap, cut)
        assert np.allclose(d[2:4, 2:4], 1.5)
        assert np.all(d[6:8, 6:8] == 0.0)
    # A gap that stays is a gap after a while.
    _T, d = steady.update(T, gap, cut)
    assert np.all(d[2:4, 2:4] == 0.0)


def test_cracks_on_a_surface_fill_but_depth_steps_stay_open() -> None:
    from almond_axol.scene.live import fill_cracks

    g = np.full((12, 12), 2.0, np.float32)
    g[:, 6:] = 1.0  # a box edge: 1 m step
    g[3, :] = 0.0  # a hairline crack across both surfaces
    g[:, 5] = 0.0  # the edge itself has no depth
    out = fill_cracks(g)
    assert np.allclose(out[3, :4], 2.0)
    assert np.allclose(out[3, 8:], 1.0)
    # Across the step nothing is filled: the neighbours disagree.
    assert np.all(out[4:10, 5] == 0.0)
    keep = np.zeros(g.shape, bool)
    keep[3, 1] = True
    assert fill_cracks(g, keep)[3, 1] == 0.0


def _cracks_reference(grid: np.ndarray, keep_empty: np.ndarray | None) -> np.ndarray:
    """:func:`fill_cracks` cell by cell, as its docstring states it."""
    out = grid.astype(np.float32).copy()
    h, w = out.shape
    for _ in range(live.CRACK_PASSES):
        src = np.pad(out, 1)  # cells past the edge have no depth
        for y in range(h):
            for x in range(w):
                if out[y, x] > 0 or (keep_empty is not None and keep_empty[y, x]):
                    continue
                block = src[y : y + 3, x : x + 3].ravel()
                vals = np.sort(np.delete(block, 4)[np.delete(block, 4) > 0])
                if len(vals) < live.CRACK_NEIGHBOURS:
                    continue
                n = len(vals)
                a, b = vals[(n - 1) // 2], vals[n // 2]
                mid = a if a == b else (a + b) / np.float32(2.0)
                if vals[-1] - vals[0] <= np.float32(live.CRACK_REL) * mid:
                    out[y, x] = mid
    return out


def test_cracks_fill_like_a_median_of_each_gaps_neighbours() -> None:
    from almond_axol.scene.live import fill_cracks

    rng = np.random.default_rng(3)
    g = rng.uniform(1.0, 1.02, (40, 50)).astype(np.float32)
    g[:, 25:] += 0.8  # a depth step
    g[rng.random(g.shape) < 0.25] = 0.0
    keep = rng.random(g.shape) < 0.05
    for mask in (None, keep):
        np.testing.assert_array_equal(fill_cracks(g, mask), _cracks_reference(g, mask))


def test_a_camera_going_down_slowly_keeps_a_part_s_outline_clean() -> None:
    """A wrist camera comes down on a part at 1 to 3 mm a frame. Each frame by
    itself hardly moves, but the part grows in the image: its cells must not
    keep the desk's depth that was there before (it put a block 1.6 cm off)."""
    from almond_axol.scene.live import LiveSteady

    f, half = 300.0, 0.018
    v, u = np.mgrid[0:200, 0:320]
    across, down = np.abs(u - 160.0), np.abs(v - 100.0)

    def pose(height: float) -> np.ndarray:
        T = np.eye(4)
        T[2, 3] = height
        return T

    for step in (0.001, 0.0028):
        steady = LiveSteady()
        for height in np.arange(0.20, 0.10, -step):
            size = f * half / height
            block = (across <= size) & (down <= size)
            # The camera gives nothing on the outline itself.
            outline = (across <= size + 2) & (down <= size + 2)
            outline &= ~((across <= size - 2) & (down <= size - 2))
            grid = np.where(block, height, height + 0.04).astype(np.float32)
            grid[outline] = 0.0
            _T, shown = steady.update(pose(height), grid)
            inside = shown[block]
            off = np.abs(inside[inside > 0] - height)
            assert off.max() < 0.004, (step, height)


def test_a_camera_at_rest_still_holds_its_gaps() -> None:
    from almond_axol.scene.live import LiveSteady

    steady = LiveSteady()
    steady.update(np.eye(4), np.full((8, 8), 0.5, np.float32))
    gap = np.full((8, 8), 0.5, np.float32)
    gap[3, 3] = 0.0
    moved = np.eye(4)
    moved[0, 3] = 0.0002  # the encoders' own flicker
    _T, shown = steady.update(moved, gap)
    assert shown[3, 3] == 0.5
