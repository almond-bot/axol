"""The simulated lidar, and the lidar hub feeding the 3D scene."""

from __future__ import annotations

import json
import math
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from almond_axol.lidar.config import LidarConfig, LidarMount
from almond_axol.lidar.stream import LidarFrame, StreamStats
from almond_axol.nav.geometry import Pose2D
from almond_axol.scene import feed
from almond_axol.serve import app as app_module
from almond_axol.serve import lidar_link
from almond_axol.serve.lidar_link import (
    SIM_MOUNT,
    SIM_ORIGIN,
    LidarHub,
    SimLidarStream,
    clear_sim_lidar,
    decode_frame,
    set_sim_lidar,
    sim_lidar,
)
from almond_axol.serve.lidar_map import LiveMap


@pytest.fixture(autouse=True)
def _clean():  # noqa: ANN202
    yield
    source = sim_lidar()
    if source is not None:
        clear_sim_lidar(source.owner)
    feed.clear_history()


def _wait(cond, timeout: float = 5.0) -> bool:  # noqa: ANN001
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if cond():
            return True
        time.sleep(0.01)
    return False


def _frame(seq: int = 0, stamp: float = 0.0) -> LidarFrame:
    xyz = np.array([[1.0, 0.0, 0.0], [0.0, 2.0, -0.5]], np.float32)
    return LidarFrame(
        stamp, 0, xyz, np.array([10, 200], np.uint8), np.zeros(2), np.zeros(2), 0.1, seq
    )


class _RealStream:
    """Stands in for the real lidar: frames ten times a second."""

    def __init__(self, config: LidarConfig, *, on_frame, **_: object) -> None:
        self.on_frame = on_frame
        self.shared = False
        self.error = None
        self._stop = threading.Event()
        self._last: float | None = None

    def start(self) -> _RealStream:
        def run() -> None:
            seq = 0
            while not self._stop.wait(0.05):
                self._last = time.monotonic()
                self.on_frame(_frame(seq, time.monotonic()))
                seq += 1

        threading.Thread(target=run, daemon=True).start()
        return self

    def stop(self) -> None:
        self._stop.set()

    def tap_readers(self) -> int:
        return 0

    def imu_between(self, t0: float, t1: float) -> list:
        return []

    def stats(self) -> StreamStats:
        age = None if self._last is None else time.monotonic() - self._last
        return StreamStats(2000, 40, 200, 10, 0, 0, age)


def _real_config() -> LidarConfig:
    return LidarConfig(lidar_ip="192.168.1.199", host_ip="192.168.1.5")


def _no_lidar() -> LidarConfig:
    return LidarConfig()


# -- registration ------------------------------------------------------------


def test_registering_a_sim_lidar_counts_as_configured(tmp_path: Path) -> None:
    owner, other = object(), object()
    set_sim_lidar(owner, lambda: (0.0, 0.0, 0.0))
    assert lidar_link.lidar_configured()
    # An explicit config file is still checked as is.
    assert not lidar_link.lidar_configured(tmp_path / "lidar.json")
    # Only the owner clears it.
    clear_sim_lidar(other)
    assert sim_lidar() is not None
    clear_sim_lidar(owner)
    assert sim_lidar() is None


def test_sim_pose_is_placed_in_the_room() -> None:
    set_sim_lidar(object(), lambda: (1.0, 0.0, math.pi / 2))
    pose = sim_lidar().world_pose()
    # Start origin (1.5, 3.5) facing +x; 1 m forward, then a quarter turn.
    assert (pose.x, pose.y) == pytest.approx((SIM_ORIGIN[0] + 1.0, SIM_ORIGIN[1]))
    assert pose.yaw == pytest.approx(math.pi / 2)
    # A Pose2D or a 4x4 work too.
    set_sim_lidar(object(), lambda: Pose2D(0.0, 1.0, 0.0))
    assert sim_lidar().world_pose().y == pytest.approx(SIM_ORIGIN[1] + 1.0)
    T = np.eye(4)
    T[0, 3] = -0.5
    set_sim_lidar(object(), lambda: T)
    assert sim_lidar().world_pose().x == pytest.approx(SIM_ORIGIN[0] - 0.5)


def test_sim_stream_scans_the_room_from_the_pose() -> None:
    set_sim_lidar(object(), lambda: (0.0, 0.0, 0.0))
    frames: list[LidarFrame] = []
    stream = SimLidarStream(
        LidarConfig(mount=SIM_MOUNT),
        on_frame=frames.append,
        source=sim_lidar(),
        period=0.02,
        points_per_frame=2000,
    )
    stream.start()
    try:
        assert _wait(lambda: len(frames) >= 3)
    finally:
        stream.stop()
    assert stream.error is None and stream.tap_readers() == 0 and not stream.shared
    frame = frames[-1]
    assert len(frame) > 1000
    # Host-monotonic stamps, like the real lidar.
    assert abs(frame.stamp - time.monotonic()) < 2.0
    stats = stream.stats()
    assert stats.last_packet_age is not None and stats.points_per_s > 0


def test_sim_stream_reports_a_broken_pose() -> None:
    def pose() -> Any:
        raise RuntimeError("no base")

    set_sim_lidar(object(), pose)
    stream = SimLidarStream(
        LidarConfig(), on_frame=lambda f: None, source=sim_lidar(), period=0.01
    )
    stream.start()
    assert _wait(lambda: stream.error is not None)
    assert "no base" in stream.error
    stream.stop()


# -- the hub with a sim lidar -------------------------------------------------


def test_hub_reads_the_sim_lidar_without_a_real_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    set_sim_lidar(object(), lambda: (0.0, 0.0, 0.0))
    monkeypatch.setattr(
        app_module,
        "LidarHub",
        lambda: LidarHub(load_config=_no_lidar, linger=0.1, retry=0.1),
    )
    app = app_module.create_app()
    with TestClient(app) as client:
        assert client.get("/api/lidar/status").json() == {"configured": True}
        # A client that still asks for colored scans gets plain ones.
        with client.websocket_connect("/api/lidar/ws?points=3000&color=1") as ws:
            ws.send_text(json.dumps({"type": "color", "on": True}))
            frame = None
            status = None
            for _ in range(200):
                msg = ws.receive()
                if msg.get("bytes"):
                    frame = msg["bytes"]
                elif msg.get("text"):
                    parsed = json.loads(msg["text"])
                    if parsed["type"] == "status":
                        status = parsed
                if frame is not None and status and status["state"] == "streaming":
                    break
            assert frame is not None and status["state"] == "streaming"
            assert status["mount"]["z"] == pytest.approx(SIM_MOUNT.z)
            assert "color" not in status and frame[:4] == b"LDR1"
            _, xyz, _ = decode_frame(frame)
            assert 100 < len(xyz) <= 3000


def test_hub_switches_between_real_and_sim_lidar() -> None:
    sims: list[Any] = []

    def sim_factory(config, *, on_frame, source):  # noqa: ANN001, ANN202
        stream = _RealStream(config, on_frame=on_frame)
        sims.append((stream, source))
        return stream

    hub = LidarHub(
        load_config=_real_config,
        stream_factory=_RealStream,
        sim_stream_factory=sim_factory,
        linger=0.1,
        retry=0.05,
    )
    sub = hub.subscribe_internal(map=False)
    try:
        assert _wait(lambda: hub._stream is not None and hub._state == "streaming")
        assert hub._stream_source is None
        owner = object()
        set_sim_lidar(owner, lambda: (0.0, 0.0, 0.0))
        assert _wait(lambda: hub._stream_source is sim_lidar() and sims)
        assert sims[-1][1] is sim_lidar()
        assert hub._mount_json["z"] == pytest.approx(SIM_MOUNT.z)
        clear_sim_lidar(owner)
        assert _wait(
            lambda: hub._stream is not None
            and hub._stream_source is None
            and hub._mount_json.get("z") == 0.0
        )
    finally:
        hub.unsubscribe(sub)
        hub.shutdown()


# -- the scene's internal subscriber ------------------------------------------


class _FakeLive:
    """A live map whose pose is good after the first frame."""

    def __init__(self) -> None:
        self.pose: np.ndarray | None = None
        self.shown_pose: np.ndarray | None = None
        self.stamp: float | None = None
        self.state = "starting"
        self.match = None
        self.nav = None
        self.frames = 0

    @property
    def pose_good(self) -> bool:
        return self.pose is not None and self.state == "mapping"

    def update(self, frame: LidarFrame, imu=None) -> None:  # noqa: ANN001
        self.frames += 1
        self.stamp = frame.stamp + frame.duration / 2
        self.pose = np.eye(4)
        self.pose[0, 3] = 0.01 * self.frames
        self.state = "mapping"

    def take_new(self) -> np.ndarray:
        return np.zeros((0, 3), np.float32)

    def all_points(self) -> np.ndarray:
        return np.zeros((0, 3), np.float32)

    def trail_message(self, epoch: int) -> dict:
        return {"type": "trail", "epoch": epoch, "points": []}

    def pose_message(self, epoch: int) -> dict | None:
        return LiveMap.pose_message(self, epoch)  # type: ignore[arg-type]

    def summary(self) -> dict:
        return {"state": self.state, "points": 0, "distance": 0.0, "full": False}

    can_save = False


def test_internal_subscriber_keeps_the_map_and_feeds_the_scene() -> None:
    hub = LidarHub(
        load_config=_real_config,
        stream_factory=_RealStream,
        map_factory=lambda mount, source, update=False, **_: _FakeLive(),
        linger=0.1,
        retry=0.05,
    )
    assert hub.map_epoch is None
    sub = hub.subscribe_internal()
    try:
        assert sub.internal and sub.map
        assert _wait(lambda: hub.map_epoch is not None)
        assert _wait(lambda: feed.latest_base() is not None)
        sample = feed.latest_base()
        assert sample.source == "lidar" and sample.epoch == hub.map_epoch
        assert sample.T_world_base[0, 3] > 0
        # The scan's time, moved onto the feed's clock: recent.
        assert abs(sample.t - feed.now()) < 1.0
        # An internal subscriber is never sent anything.
        hub._broadcast({"type": "status"})
        assert sub.queue is None or sub.queue.empty()
    finally:
        hub.unsubscribe(sub)
    # With nobody left, the map stops after its linger.
    assert _wait(lambda: hub.map_epoch is None)
    hub.shutdown()


def test_pose_message_carries_the_scan_time() -> None:
    live = _FakeLive()
    live.update(_frame(stamp=12.0))
    message = live.pose_message(4)
    assert message["t"] == pytest.approx(12.05)
    assert message["epoch"] == 4 and len(message["m"]) == 12


def test_live_map_pose_is_good_only_when_tracking() -> None:
    live = LiveMap.__new__(LiveMap)
    live.pose = None
    live.state = "mapping"
    assert not live.pose_good
    live.pose = np.eye(4)
    assert live.pose_good
    for state in ("initializing", "lost", "weak", "starting"):
        live.state = state
        assert not live.pose_good
    live.state = "ok"
    assert live.pose_good


def test_sim_mount_matches_the_nav_sim() -> None:
    from almond_axol.cli.nav import SIM_MOUNT as NAV_SIM_MOUNT

    assert SIM_MOUNT == LidarMount(*NAV_SIM_MOUNT)
