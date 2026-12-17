"""Live point clouds: the LPC1 coding, the publisher, the worker's clouds of
every depth camera, the hub's share and turn-taking, and the socket."""

from __future__ import annotations

import asyncio
import json
import time
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest

from almond_axol.constants import AxolModel, urdf_path
from almond_axol.nav.sim import TABLE_HEIGHT
from almond_axol.scene import clouds, feed, live
from almond_axol.scene import protocol as scn
from almond_axol.scene.feed import BaseSample, FeedBatch, JointSample
from almond_axol.scene.posing import RobotPoser
from almond_axol.scene.sim import sim_spec
from almond_axol.scene.types import DepthSourceSpec
from almond_axol.scene.worker import EngineOptions, SceneEngine, SceneWorkerHandle
from almond_axol.serve import scene_link
from almond_axol.serve.scene_link import SceneHub
from almond_axol.serve.sockets import handle_scene_message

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


def test_cameras_publish_from_threads_of_their_own() -> None:
    """Each camera's thread encodes its cloud outside the publisher's lock;
    the newest frame of each camera is the one kept."""
    import threading

    pub = clouds.CloudPublisher(max_hz=1000.0, total_hz=1000.0)
    slots = ["overhead", "left_arm", "right_arm"]

    def run(slot: str) -> None:
        for i in range(20):
            pub.publish(slot, _wall(), _rgb(), K, _pose(), 1.0 + i * 0.01, 0)

    threads = [threading.Thread(target=run, args=(s,)) for s in slots]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    out = {clouds.cloud_slot(m): clouds.decode_cloud(m) for m in pub.take()}
    assert sorted(out) == sorted(slots)
    assert all(c.t == pytest.approx(1.19) for c in out.values())
    assert len({c.seq for c in out.values()}) == 3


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


def test_owed_chunks_get_half_the_bytes_however_fast_the_clouds_come(
    depth_source: Any,  # noqa: ARG001
) -> None:
    """Over a slow link a cloud is always due and the ack window always has
    room once the viewer acks. While the viewer is owed chunks, clouds and
    chunks take turns by bytes, so a fresh scene still reaches it; with no
    chunks owed, the clouds take every turn."""
    worker = _CloudWorker()

    async def main() -> None:
        hub = _hub(worker)
        sub = hub.subscribe("panel", clouds=True)
        hub._step()
        assert handle_scene_message(hub, sub, json.dumps({"type": "ack", "bytes": 0}))
        idx = np.arange(2000, dtype=np.uint16)
        hub._apply(
            [
                scn.encode_chunk(
                    0, (x, 0, 0), 0, 1, idx, np.zeros((2000, 3), np.uint8), idx
                )
                for x in range(60)
            ]
        )
        hub._step()
        assert sub.order
        sent = {"cloud": 0, "chunk": 0}
        seq = 0
        while sub.cursor < len(sub.order) or sub.pending:
            seq += 1
            assert seq < 5000
            worker.clouds = [_cloud("overhead", seq)]
            hub._step()
            msg = hub.next_message(sub)
            assert msg is not None
            if isinstance(msg, bytes) and clouds.is_cloud(msg):
                sent["cloud"] += len(msg)
                hub.charge(sub, len(msg))
                # The viewer takes it at once: the window never fills.
                hub.ack_cloud(sub, len(msg))
            elif isinstance(msg, bytes):
                sent["chunk"] += len(msg)
                hub.charge(sub, len(msg))
        # The clouds sent no more bytes than the chunks (and one cloud).
        assert sent["cloud"] <= sent["chunk"] + len(_cloud("overhead", 0)), sent
        assert sent["cloud"] > 0.5 * sent["chunk"], sent
        # Nothing owed: clouds go back to back.
        got = []
        for _ in range(3):
            seq += 1
            worker.clouds = [_cloud("overhead", seq)]
            hub._step()
            msg = hub.next_message(sub)
            got.append(isinstance(msg, bytes) and clouds.is_cloud(msg))
            if isinstance(msg, bytes):
                hub.charge(sub, len(msg))
                hub.ack_cloud(sub, len(msg))
        assert all(got)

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


def test_a_wrist_cloud_shows_the_table_as_it_comes_near() -> None:
    """A gripper that comes down at 1 cm/s moves 2 mm a frame. The head
    camera's jitter is steadied at that size; a wrist camera's depth must not
    trail behind where the table is."""
    pub = clouds.CloudPublisher(max_hz=0)
    rgb = np.zeros((60, 80, 3), np.uint8)
    last = {}
    for slot in ("overhead", "left_arm"):
        for k in range(10):
            T = np.eye(4)
            T[2, 3] = 0.2 - 0.002 * k
            depth = np.full((60, 80), 0.2 - 0.002 * k, np.float32)
            pub.publish(slot, depth, rgb, (60.0, 60.0, 39.5, 29.5), T, k * 0.2, 1)
        last[slot] = float(np.median(clouds.decode_cloud(pub.take()[0]).depth))
    assert last["left_arm"] == pytest.approx(0.182, abs=1e-4)
    # The head camera's is steadied, but trails no more than the move it
    # counts as standing still.
    assert last["overhead"] == pytest.approx(0.182, abs=live.STILL_M)


def test_a_wrist_cloud_keeps_the_table_right_by_the_fingers() -> None:
    """The fused scene cuts 6 cm round the robot out of a wrist camera's
    depth. Its own cloud keeps what is further than that from the fingers."""
    from types import SimpleNamespace

    from almond_axol.constants import AxolModel, urdf_path
    from almond_axol.scene.posing import SLOT_LINKS, RobotPoser
    from almond_axol.scene.worker import SceneEngine

    poser = RobotPoser.from_urdf(
        urdf_path(AxolModel.MOBILE, jelly="v2", wrist_camera="zed_x_nano")
    )
    q = np.zeros(8)
    joints = SimpleNamespace(q_left=q, q_right=q, lift_raised=0.5)
    link = SLOT_LINKS["left_arm"]
    T_cam = poser.base_from(link, q, q, 0.5)
    T_hand = poser.base_from("left_gripper", q, q, 0.5)
    # A table square to the fingers, 4.5 cm past their tips.
    K = (80.0, 80.0, 79.5, 49.5)
    v, u = np.mgrid[0:100, 0:160]
    ray = np.stack([(u - K[2]) / K[0], (v - K[3]) / K[1], np.ones(u.shape)], -1)
    to_hand = np.linalg.inv(T_hand) @ T_cam
    z = (-0.150 - 0.045 - to_hand[2, 3]) / (ray @ to_hand[:3, :3].T)[..., 2]
    depth = np.where((z > 0) & (z < 1.0), z, 0.0).astype(np.float32)
    frame = SimpleNamespace(depth=depth, K=K, w=160)
    wide = poser.robot_mask(depth, K, T_cam, q, q, 0.5)
    engine = SimpleNamespace(poser=poser)
    fused = np.where(wide, 0.0, depth)
    for slot, keeps in (("left_arm", True), ("overhead", False)):
        shown, cut = SceneEngine._cloud_cut(  # noqa: SLF001
            engine, SimpleNamespace(slot=slot), frame, fused,
            (depth > 0) & (fused <= 0), T_cam, joints, None,
        )  # fmt: skip
        more = int((shown > 0).sum()) - int((fused > 0).sum())
        assert (more > 500) is keeps, (slot, more)
        assert not (shown[cut] > 0).any()
