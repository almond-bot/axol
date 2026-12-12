"""Live point clouds: the LPC2 coding, the publisher, the worker's clouds of
every depth camera, the hub's share and turn-taking, coloring from the
video, and the socket."""

from __future__ import annotations

import asyncio
import json
import time
import zlib
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest

from almond_axol.constants import AxolModel, urdf_path
from almond_axol.nav.sim import TABLE_HEIGHT
from almond_axol.scene import clouds, feed
from almond_axol.scene import protocol as scn
from almond_axol.scene.feed import BaseSample, FeedBatch, JointSample
from almond_axol.scene.posing import RobotPoser
from almond_axol.scene.sim import sim_spec
from almond_axol.scene.types import DepthSourceSpec
from almond_axol.scene.worker import EngineOptions, SceneEngine, SceneWorkerHandle
from almond_axol.serve import scene_link
from almond_axol.serve.scene_link import SceneHub
from almond_axol.serve.sockets import handle_scene_message
from tests.test_scene_live import CONF, SERIAL

JELLY = urdf_path(AxolModel.MOBILE)
K = (600.0, 600.0, 479.5, 299.5)


def _wall(z: float = 1.2, w: int = 960, h: int = 600) -> np.ndarray:
    depth = np.full((h, w), z, np.float32)
    depth[:, : w // 4] = 0.0
    return depth


def _rgb(w: int = 960, h: int = 600) -> np.ndarray:
    rgb = np.zeros((h, w, 3), np.uint8)
    rgb[..., 0] = np.linspace(0, 255, w, dtype=np.uint8)[None, :]
    rgb[..., 1] = np.linspace(0, 255, h, dtype=np.uint8)[:, None]
    return rgb


def _pose(x: float = 0.0) -> np.ndarray:
    T = np.eye(4)
    T[:3, 3] = (x, 0.1, 1.3)
    return T


# -- coding --------------------------------------------------------------------


def test_a_cloud_round_trips_depth_pose_time_and_image() -> None:
    depth = np.full((300, 480), 1.234, np.float32)
    depth[:10] = 0.0
    T = _pose(0.5)
    ok, jpeg = cv2.imencode(".jpg", _rgb())
    msg = clouds.encode_cloud(
        7, 3, 12.5, "left_arm", K, T, depth, bytes(jpeg), (960, 600)
    )
    assert clouds.is_cloud(msg) and clouds.cloud_slot(msg) == "left_arm"
    assert clouds.cloud_time(msg) == 12.5
    frame = clouds.decode_cloud(msg)
    assert (frame.epoch, frame.seq, frame.slot, frame.image_size) == (
        7,
        3,
        "left_arm",
        (960, 600),
    )
    assert frame.K == pytest.approx(K)
    np.testing.assert_allclose(frame.T_scene_cam, T, atol=1e-6)
    np.testing.assert_allclose(frame.depth, np.where(depth > 0, 1.234, 0), atol=1e-3)
    assert frame.jpeg == bytes(jpeg)
    # The hub restamps the epoch and nothing else.
    again = clouds.decode_cloud(clouds.restamp_epoch(msg, 9))
    assert again.epoch == 9 and again.seq == 3
    with pytest.raises(ValueError):
        clouds.decode_cloud(msg[:-1])


def test_the_publisher_keeps_each_cameras_newest_frame_at_its_rate() -> None:
    pub = clouds.CloudPublisher(max_hz=10.0)
    assert pub.publish("overhead", _wall(), _rgb(), K, _pose(), 1.00, 0)
    # Too soon after the last one.
    assert not pub.publish("overhead", _wall(), _rgb(), K, _pose(), 1.05, 0)
    assert pub.publish("overhead", _wall(1.0), _rgb(), K, _pose(), 1.10, 0)
    assert pub.publish("left_arm", _wall(0.4), _rgb(), K, _pose(), 1.06, 0)
    out = pub.take()
    assert sorted(clouds.cloud_slot(m) for m in out) == ["left_arm", "overhead"]
    head = next(clouds.decode_cloud(m) for m in out if b"overhead" in m)
    # The newest frame, on a grid at most GRID_WIDTH wide (the whole map
    # here), with the image at IMAGE_WIDTH.
    w = min(960, clouds.GRID_WIDTH)
    assert head.t == 1.10 and head.depth.shape == (w * 600 // 960, w)
    assert head.image_size == (960, 600)
    shown = head.depth[head.depth > 0]
    assert np.allclose(shown, 1.0, atol=0.01)
    # The left quarter had no depth and stays empty.
    assert not head.depth[:, :100].any()
    assert pub.take() == []
    pub.forget("overhead")
    assert pub.due("overhead", 1.11)


def test_cameras_share_the_frame_rate_the_hub_can_send() -> None:
    pub = clouds.CloudPublisher(max_hz=10.0, total_hz=18.0)
    slots = ("overhead", "left_arm", "right_arm")
    made = {s: 0 for s in slots}
    for i in range(300):  # 60 fps per camera for 5 s
        t = i / 60.0
        for slot in slots:
            if pub.due(slot, t):
                pub._last[slot] = t
                made[slot] += 1
    # Three cameras share 18 a second (6 each), not 10 each.
    for n in made.values():
        assert 25 <= n <= 36
    # One camera alone still gets MAX_HZ.
    solo = clouds.CloudPublisher(max_hz=10.0, total_hz=18.0)
    count = 0
    for i in range(300):
        t = i / 60.0
        if solo.due("overhead", t):
            solo._last["overhead"] = t
            count += 1
    assert 45 <= count <= 56


def test_the_image_lines_up_with_the_depth() -> None:
    pub = clouds.CloudPublisher()
    rgb = _rgb()
    pub.publish("overhead", _wall(), rgb, K, _pose(), 1.0, 0)
    frame = clouds.decode_cloud(pub.take()[0])
    img = cv2.imdecode(np.frombuffer(frame.jpeg, np.uint8), cv2.IMREAD_COLOR)
    # The JPEG is the image as given (BGR on disk, RGB in): the gradients
    # run the same way.
    assert img.shape == (600, 960, 3)
    assert img[300, 900, 2] > 200 and img[300, 60, 2] < 40
    assert img[580, 480, 1] > 200 and img[20, 480, 1] < 40


# -- the worker -------------------------------------------------------------------


class _Rig:
    """A SceneEngine on a fake clock with sim cameras at a fixed base."""

    def __init__(self, slots: tuple[str, ...] = ("overhead",), **options: Any) -> None:
        self.now = 100.0
        self.seq = 0
        self.engine = SceneEngine(
            RobotPoser.from_urdf(JELLY),
            EngineOptions(**options),
            clock=lambda: self.now,
        )
        self.engine.set_sources([sim_spec(s, world="tabletop") for s in slots])
        self.clouds: list[bytes] = []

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
            self.clouds.extend(self.engine.take_clouds())


def _points(frame: clouds.CloudFrame) -> np.ndarray:
    fx, fy, cx, cy = frame.K
    v, u = np.nonzero(frame.depth > 0)
    z = frame.depth[v, u].astype(np.float64)
    p = np.stack([(u - cx) / fx * z, (v - cy) / fy * z, z, np.ones_like(z)])
    return (frame.T_scene_cam @ p)[:3].T


def test_every_depth_camera_gets_a_cloud_that_lands_on_the_fused_scene() -> None:
    rig = _Rig(("overhead", "left_arm", "right_arm"))
    rig.run(3.0)
    frames = [clouds.decode_cloud(m) for m in rig.clouds]
    assert {f.slot for f in frames} == {"overhead", "left_arm", "right_arm"}
    head = [f for f in frames if f.slot == "overhead"][-1]
    assert head.epoch == rig.engine.scene.epoch
    pts = _points(head)
    assert len(pts) > 0.5 * head.depth.size
    voxels = np.concatenate(
        [scn.chunk_points(scn.decode_chunk(m)) for m in rig.engine.snapshot(0)]
    )
    keys = {tuple(k) for k in np.floor(voxels / scn.VOXEL).astype(int)}
    near = pts[np.linalg.norm(pts - head.T_scene_cam[:3, 3], axis=1) < 3.0]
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
    assert (np.abs(pts[:, 2] - TABLE_HEIGHT) < 0.02).sum() > 500
    assert rig.engine.status()["cloudMs"] > 0


def test_clouds_stop_when_nobody_watches_and_can_be_turned_off() -> None:
    rig = _Rig()
    rig.engine.set_outputs(live=True, clouds=False)
    rig.run(1.0)
    assert rig.clouds == []
    rig.engine.set_outputs(live=True, clouds=True)
    rig.run(1.0)
    assert rig.clouds
    off = _Rig(clouds=False)
    off.run(1.0)
    assert off.clouds == []


def test_the_handle_keeps_each_cameras_newest_cloud() -> None:
    handle = SceneWorkerHandle(urdf=JELLY, mode="thread")
    pub = clouds.CloudPublisher(max_hz=0)
    for t, slot in ((1.0, "overhead"), (1.1, "left_arm"), (1.2, "overhead")):
        pub.publish(slot, _wall(), _rgb(), K, _pose(), t, 0)
        handle._add_clouds(pub.take())
    got = {clouds.cloud_slot(m): clouds.cloud_time(m) for m in handle.take_clouds()}
    assert got == {"overhead": 1.2, "left_arm": 1.1}
    assert handle.take_clouds() == []
    # Remembered for a worker that starts later.
    handle.set_outputs(False, True)
    assert handle._outputs == (False, True)


# -- the hub ----------------------------------------------------------------------

SPEC = DepthSourceSpec("overhead", 51617969, "ZED X Mini", "sim", None, "HD1200")


class _CloudWorker:
    """A scene worker that only produces point clouds."""

    def __init__(self) -> None:
        self.clouds: list[bytes] = []
        self.outputs: list[tuple[bool, bool]] = []

    def start(self, sources: Any) -> None:
        pass

    def stop(self) -> None:
        pass

    def feed(self, batch: Any) -> None:
        pass

    def take_updates(self) -> list[bytes]:
        return []

    def take_clouds(self) -> list[bytes]:
        out, self.clouds = self.clouds, []
        return out

    def set_outputs(self, live: bool, clouds: bool) -> None:
        self.outputs.append((live, clouds))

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


_JPEG = bytes(cv2.imencode(".jpg", _rgb(96, 60))[1])


def _cloud(slot: str, seq: int, t: float | None = None) -> bytes:
    t = time.perf_counter() if t is None else t
    depth = np.full((30, 48), 1.0, np.float32)
    return clouds.encode_cloud(0, seq, t, slot, K, np.eye(4), depth, _JPEG, (96, 60))


@pytest.fixture
def depth_source():  # noqa: ANN201
    owner = object()
    feed.set_depth_sources(owner, [SPEC])
    yield owner
    feed.clear(owner)
    feed.clear_history()


def _hub(worker: _CloudWorker) -> SceneHub:
    hub = SceneHub(
        worker_factory=lambda: worker,
        lidar_present=lambda: False,
        torso_from_scene=lambda frame: np.eye(4),
    )
    hub._thread = SimpleNamespace(is_alive=lambda: True)  # type: ignore[assignment]
    return hub


def _cloud_msgs(hub: SceneHub, sub: Any) -> list[clouds.CloudFrame]:
    out = []
    while (msg := hub.next_message(sub)) is not None:
        if isinstance(msg, bytes) and clouds.is_cloud(msg):
            out.append(clouds.decode_cloud(msg))
    return out


def test_only_viewers_that_ask_get_clouds_and_the_worker_is_told(
    depth_source: Any,  # noqa: ARG001
) -> None:
    worker = _CloudWorker()

    async def main() -> None:
        hub = _hub(worker)
        plain = hub.subscribe("panel")
        hub._step()
        assert worker.outputs == [(False, False)]
        watcher = hub.subscribe("panel", clouds=True)
        hub._step()
        assert worker.outputs[-1] == (False, True)
        worker.clouds = [_cloud("overhead", 1)]
        hub._step()
        assert _cloud_msgs(hub, plain) == []
        got = _cloud_msgs(hub, watcher)
        assert [f.seq for f in got] == [1]
        assert got[0].epoch == hub.status()["epoch"]
        # Turned on later by a view message; a bad value is ignored.
        assert handle_scene_message(
            hub, plain, json.dumps({"type": "view", "clouds": True})
        )
        assert [f.seq for f in _cloud_msgs(hub, plain)] == [1]
        assert not handle_scene_message(
            hub, plain, json.dumps({"type": "view", "clouds": 1})
        )
        hub.unsubscribe(watcher)
        hub.unsubscribe(plain)
        hub._step()
        assert worker.outputs[-1] == (False, False)

    asyncio.run(main())


def test_cameras_take_turns_and_stale_frames_are_dropped(depth_source: Any) -> None:  # noqa: ARG001
    worker = _CloudWorker()

    async def main() -> None:
        hub = _hub(worker)
        sub = hub.subscribe("panel", clouds=True)
        hub._step()
        # Several frames from the head while the viewer was busy: the newest.
        worker.clouds = [_cloud("overhead", 1), _cloud("overhead", 2)]
        hub._step()
        assert [f.seq for f in _cloud_msgs(hub, sub)] == [2]
        # The head and a wrist both waiting: the wrist (never sent) goes
        # first, then the head.
        worker.clouds = [_cloud("overhead", 3), _cloud("left_arm", 4)]
        hub._step()
        assert [f.slot for f in _cloud_msgs(hub, sub)] == ["left_arm", "overhead"]
        # Next round: whichever went longest ago goes first.
        worker.clouds = [_cloud("left_arm", 5), _cloud("overhead", 6)]
        hub._step()
        assert [f.slot for f in _cloud_msgs(hub, sub)] == ["left_arm", "overhead"]
        # A frame older than CLOUD_STALE_S when its turn comes is dropped.
        old = time.perf_counter() - scene_link.CLOUD_STALE_S - 0.1
        worker.clouds = [_cloud("overhead", 7, old)]
        hub._step()
        assert _cloud_msgs(hub, sub) == [] and sub.cloud_dropped == 1
        # A new epoch drops the waiting frames (posed in the old frame).
        worker.clouds = [_cloud("overhead", 8)]
        hub._step()
        hub._new_epoch()
        assert _cloud_msgs(hub, sub) == []

    asyncio.run(main())


def test_clouds_keep_to_their_share_of_the_byte_rate(depth_source: Any) -> None:  # noqa: ARG001
    worker = _CloudWorker()

    async def main() -> None:
        hub = _hub(worker)
        sub = hub.subscribe("panel", clouds=True)
        hub._step()
        sub.cloud_tokens = -1e6
        sub.cloud_tokens_at = time.monotonic()
        idx = np.arange(10, dtype=np.uint16)
        hub._apply(
            [
                scn.encode_chunk(
                    0, (0, 0, 0), 0, 1, idx, np.zeros((10, 3), np.uint8), idx
                )
            ]
        )
        worker.clouds = [_cloud("overhead", 1)]
        hub._step()
        msgs = []
        while (m := hub.next_message(sub)) is not None:
            msgs.append(m)
        assert not any(isinstance(m, bytes) and clouds.is_cloud(m) for m in msgs)
        assert any(isinstance(m, bytes) and scn.is_scene_chunk(m) for m in msgs)
        sub.cloud_tokens = 1.0
        worker.clouds = [_cloud("overhead", 2)]
        hub._step()
        assert [f.seq for f in _cloud_msgs(hub, sub)] == [2]

    asyncio.run(main())


def test_a_viewer_that_acks_gets_clouds_as_fast_as_it_takes_them(
    depth_source: Any,  # noqa: ARG001
) -> None:
    worker = _CloudWorker()

    async def main() -> None:
        hub = _hub(worker)
        sub = hub.subscribe("panel", clouds=True)
        hub._step()
        # Out of byte allowance: a viewer that doesn't ack gets nothing.
        sub.cloud_tokens = -1e6
        sub.cloud_tokens_at = time.monotonic()
        worker.clouds = [_cloud("overhead", 1)]
        hub._step()
        assert _cloud_msgs(hub, sub) == []
        # Its first ack switches it to acked pacing: the waiting frame goes,
        # and its bytes don't count against the chunks' allowance.
        assert handle_scene_message(hub, sub, json.dumps({"type": "ack", "bytes": 0}))
        worker.clouds = [_cloud("overhead", 2)]
        hub._step()
        msg = hub.next_message(sub)
        assert isinstance(msg, bytes) and clouds.decode_cloud(msg).seq == 2
        assert hub.charge(sub, len(msg)) == 0.0
        assert sub.cloud_inflight == len(msg)
        # A full window: the next frame waits for an ack, even with chunks
        # held back.
        sub.cloud_inflight = scene_link.CLOUD_WINDOW
        worker.clouds = [_cloud("overhead", 3)]
        hub._step()
        assert hub.next_message(sub, chunks=False) is None
        handle_scene_message(
            hub, sub, json.dumps({"type": "ack", "bytes": scene_link.CLOUD_WINDOW})
        )
        msg = hub.next_message(sub, chunks=False)
        assert isinstance(msg, bytes) and clouds.decode_cloud(msg).seq == 3
        # Bad acks are ignored.
        assert not handle_scene_message(hub, sub, json.dumps({"type": "ack"}))
        assert not handle_scene_message(
            hub, sub, json.dumps({"type": "ack", "bytes": -1})
        )

    asyncio.run(main())


# -- the depth code -------------------------------------------------------------


def test_depth_keeps_millimetres_near_and_coarser_steps_far() -> None:
    z = np.concatenate([np.linspace(0.05, 1.0, 2000), np.linspace(1.0, 20.0, 2000)])
    back = clouds.dequantize_depth(clouds.quantize_depth(z))
    err = np.abs(back - z)
    near = z <= 1.0
    assert err[near].max() <= 0.0005 + 1e-6
    # About half a step, (z / NEAR)^2 mm, beyond it.
    step = (z[~near] * 1000 / clouds.NEAR_MM) ** 2 / 1000
    assert np.all(err[~near] <= 0.51 * step + 1e-5)
    assert err[~near].max() / z[~near].max() < 0.011
    # No depth stays no depth; NaN and negative count as none.
    q = clouds.quantize_depth(np.array([0.0, np.nan, -1.0, 1e-5, 1e6], np.float32))
    assert list(q[:3]) == [0, 0, 0] and q[3] == 1 and q[4] == 2 * clouds.NEAR_MM - 1


def test_the_depth_code_round_trips_and_beats_the_millimetre_code() -> None:
    from almond_axol.scene.live import depth_to_mm, gradient_encode

    rng = np.random.default_rng(3)
    h, w = 120, 200
    v, u = np.mgrid[0:h, 0:w]
    depth = (0.6 + 0.01 * u + 0.004 * v + rng.normal(0, 0.0008, (h, w))).astype(
        np.float32
    )
    depth[rng.random((h, w)) < 0.05] = 0.0
    depth[40:60, 50:90] = 0.45  # a box nearer than the wall
    data = clouds.encode_depth(depth)
    back = clouds.decode_depth(data, w, h)
    q = clouds.quantize_depth(depth)
    np.testing.assert_array_equal(clouds.quantize_depth(back), q)
    assert np.array_equal(back > 0, depth > 0)
    lpc1 = len(zlib.compress(gradient_encode(depth_to_mm(depth)).tobytes(), 1))
    assert len(data) < 0.9 * lpc1
    with pytest.raises(ValueError):
        clouds.decode_depth(data, w + 1, h)


def _lens(calib_dir: Any) -> clouds.VideoLens:
    from almond_axol.scene.live import rectification_rotation

    raw, R = rectification_rotation(SERIAL, "HD1200", calib_dir)
    return clouds.VideoLens.from_lens(raw, R)


@pytest.fixture
def calib(tmp_path: Any) -> Any:
    (tmp_path / f"SN{SERIAL}.conf").write_text(CONF)
    return tmp_path


def test_a_cloud_with_a_lens_round_trips_and_its_image_can_be_left_out(
    calib: Any,
) -> None:
    lens = _lens(calib)
    depth = np.full((30, 48), 1.5, np.float32)
    msg = clouds.encode_cloud(
        2, 5, 3.25, "overhead", K, _pose(), depth, _JPEG, (96, 60), lens=lens
    )
    assert clouds.has_lens(msg) and clouds.has_image(msg)
    frame = clouds.decode_cloud(msg)
    assert frame.lens is not None and frame.flags & clouds.FLAG_LENS
    assert (frame.lens.width, frame.lens.height) == (1920, 1200)
    assert frame.lens.fx == pytest.approx(lens.fx)
    assert frame.lens.dist == pytest.approx(lens.dist, rel=1e-5)
    assert frame.lens.R_lens_rect == pytest.approx(lens.R_lens_rect, abs=1e-7)
    assert frame.jpeg == _JPEG and frame.image_size == (96, 60)
    bare = clouds.strip_image(msg)
    assert len(bare) == len(msg) - len(_JPEG)
    assert clouds.has_lens(bare) and not clouds.has_image(bare)
    got = clouds.decode_cloud(bare)
    assert got.jpeg == b"" and got.image_size == (0, 0)
    np.testing.assert_array_equal(got.depth, frame.depth)
    assert (got.seq, got.t, got.slot) == (5, 3.25, "overhead")
    assert clouds.strip_image(bare) == bare
    # Without a lens there is no block.
    plain = clouds.encode_cloud(2, 5, 3.25, "x", K, _pose(), depth, _JPEG, (96, 60))
    assert not clouds.has_lens(plain) and clouds.decode_cloud(plain).lens is None
    with pytest.raises(ValueError):
        clouds.decode_cloud(msg[: clouds.HEADER + 10])


def test_video_uv_lands_where_the_live_view_maps_the_grid(calib: Any) -> None:
    from almond_axol.scene.live import raw_uv_map, rectification_rotation

    raw, R = rectification_rotation(SERIAL, "HD1200", calib)
    lens = clouds.VideoLens.from_lens(raw, R)
    Kg = (367.5, 367.4, 479.5, 299.5)  # a 960 x 600 rectified grid
    want = raw_uv_map(Kg, (960, 600), raw, R)
    v, u = np.mgrid[0:600, 0:960]
    got = clouds.video_uv(lens, Kg, np.stack([u, v], -1))
    ok = np.isfinite(want[..., 0])
    assert ok.mean() > 0.95
    np.testing.assert_array_equal(np.isfinite(got[..., 0]), ok)
    # Within a tenth of a pixel of the 1920 x 1200 eye.
    assert np.abs(got[ok] - want[ok]).max() * 1920 < 0.1


# -- images only where they are needed --------------------------------------------


def test_a_camera_colored_from_video_gets_an_image_only_now_and_then(
    calib: Any,
) -> None:
    lens = _lens(calib)
    pub = clouds.CloudPublisher(max_hz=0, total_hz=0)
    pub.set_video({"overhead"})

    def run(slot: str, t: float, lens: Any) -> bytes:
        assert pub.publish(slot, _wall(), _rgb(), K, _pose(), t, 0, lens=lens)
        (msg,) = pub.take()
        return msg

    seen = [clouds.has_image(run("overhead", 1 + i / 15, lens)) for i in range(17)]
    # The first, then every LOOK_IMAGE_S (15 frames a second).
    assert seen[0] and sum(seen) == 3
    assert all(clouds.has_lens(run("overhead", 3.0 + i / 15, lens)) for i in range(2))
    # Without a lens, or not colored from the video: always an image.
    assert all(clouds.has_image(run("overhead", 5 + i / 15, None)) for i in range(3))
    assert all(clouds.has_image(run("left_arm", 6 + i / 15, lens)) for i in range(3))
    # A frame with an image that a newer one without replaced before it was
    # taken still goes out, ahead of it.
    pub.set_video({"overhead", "left_arm"})
    pub.publish("left_arm", _wall(), _rgb(), K, _pose(), 10.0, 0, lens=lens)
    pub.publish("left_arm", _wall(), _rgb(), K, _pose(), 10.07, 0, lens=lens)
    out = pub.take()
    assert [clouds.has_image(m) for m in out] == [True, False]
    assert [clouds.cloud_time(m) for m in out] == [10.0, 10.07]


def test_the_handle_keeps_a_cameras_newest_image_for_the_agent(calib: Any) -> None:
    lens = _lens(calib)
    handle = SceneWorkerHandle(urdf=JELLY, mode="thread")
    pub = clouds.CloudPublisher(max_hz=0)
    pub.set_video({"overhead"})
    for t in (1.0, 1.1, 1.2):
        pub.publish("overhead", _wall(), _rgb(), K, _pose(), t, 0, lens=lens)
        handle._add_clouds(pub.take())
    out = handle.take_clouds()
    assert [(clouds.cloud_time(m), clouds.has_image(m)) for m in out] == [
        (1.0, True),
        (1.2, False),
    ]
    handle.set_cloud_video({"overhead"})
    assert handle._cloud_video == frozenset({"overhead"})


def test_the_worker_finds_a_cameras_lens_and_sim_cameras_have_none(
    calib: Any,
) -> None:
    from almond_axol.scene.worker import _Cam

    rig = _Rig(live_calib_dir=str(calib))
    cam = next(iter(rig.engine.cams.values()))
    assert isinstance(cam, _Cam) and rig.engine._lens_for(cam) is None
    real = SimpleNamespace(
        slot="overhead",
        spec=DepthSourceSpec(
            "overhead", SERIAL, "ZED X Mini", "depth-shm", {}, "HD1200"
        ),  # type: ignore[arg-type]
    )
    lens = rig.engine._lens_for(real)  # type: ignore[arg-type]
    assert lens is not None and lens.width == 1920
    # No calibration file: no lens, and the clouds keep their images.
    other = SimpleNamespace(
        slot="left_arm",
        spec=DepthSourceSpec("left_arm", 1234, "ZED X Nano", "depth-shm", {}, "HD1200"),  # type: ignore[arg-type]
    )
    assert rig.engine._lens_for(other) is None  # type: ignore[arg-type]


class _VideoWorker(_CloudWorker):
    def __init__(self) -> None:
        super().__init__()
        self.video: list[frozenset[str]] = []

    def set_cloud_video(self, slots: frozenset[str]) -> None:
        self.video.append(slots)


def test_viewers_with_the_video_get_clouds_without_images(
    depth_source: Any,  # noqa: ARG001
    calib: Any,
) -> None:
    lens = _lens(calib)
    worker = _VideoWorker()

    def cloud(seq: int, image: bool = True) -> bytes:
        depth = np.full((30, 48), 1.0, np.float32)
        return clouds.encode_cloud(
            0, seq, time.perf_counter(), "overhead", K, np.eye(4), depth,
            _JPEG if image else b"", (96, 60), lens=lens,
        )  # fmt: skip

    async def main() -> None:
        hub = _hub(worker)
        video = hub.subscribe("panel", clouds=True)
        jpeg = hub.subscribe("panel", clouds=True)
        assert handle_scene_message(
            hub, video, json.dumps({"type": "view", "video": ["overhead"]})
        )
        hub._step()
        # One viewer still needs the images: the worker makes them.
        assert worker.video in ([], [frozenset()])
        worker.clouds = [cloud(1)]
        hub._step()
        (a,) = _cloud_msgs(hub, video)
        (b,) = _cloud_msgs(hub, jpeg)
        assert a.jpeg == b"" and a.lens is not None and b.jpeg == _JPEG
        # A newer frame without its image: only the video viewer gets it,
        # the other keeps waiting for one with an image.
        worker.clouds = [cloud(2, image=False)]
        hub._step()
        assert [f.seq for f in _cloud_msgs(hub, video)] == [2]
        assert _cloud_msgs(hub, jpeg) == []
        worker.clouds = [cloud(3)]
        hub._step()
        assert [f.seq for f in _cloud_msgs(hub, jpeg)] == [3]
        # The agent always gets a frame with its image.
        worker.clouds = [cloud(4, image=False)]
        hub._step()
        held = hub.latest_cloud("overhead")
        assert held is not None and clouds.decode_cloud(held).seq == 3
        assert hub.cloud_slots() == ["overhead"]
        # Every viewer colors the head from its video: the worker is told.
        hub.unsubscribe(jpeg)
        hub._step()
        assert worker.video[-1] == frozenset({"overhead"})
        # Bad video lists are ignored.
        for bad in ("overhead", [1], ["x" * 17]):
            assert not handle_scene_message(
                hub, video, json.dumps({"type": "view", "video": bad})
            )
        assert video.video == frozenset({"overhead"})
        assert handle_scene_message(
            hub, video, json.dumps({"type": "view", "video": []})
        )
        hub._step()
        assert worker.video[-1] == frozenset()

    asyncio.run(main())
