"""The Sensors page's live map (``serve/lidar_map.py`` and ``/api/lidar/ws?map=1``)."""

from __future__ import annotations

import json
import math
import threading
import time
import unittest
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from almond_axol.lidar.config import LidarConfig, LidarMount, pose_matrix
from almond_axol.lidar.stream import LidarFrame, StreamStats
from almond_axol.nav.geometry import Pose2D, planar_matrix, pose2d
from almond_axol.nav.mapping import OCCUPIED, Map, MapBuilder, list_maps
from almond_axol.nav.odometry import LidarOdometry
from almond_axol.nav.sim import SimLidar, office_route, office_world
from almond_axol.serve import app as app_module
from almond_axol.serve.lidar_link import LidarHub
from almond_axol.serve.lidar_map import LiveMap, decode_map_chunk, encode_map_chunk

MOUNT = pose_matrix(0.2, 0.0, 0.9, 0.0, 0.0, 0.0)
START = Pose2D(1.5, 3.5, 0.0)


def test_map_chunk_round_trip() -> None:
    pts = np.array([[1.234, -5.0, 0.5], [400.0, 0, 0], [-0.01, 2.0, 3.0]], np.float32)
    epoch, replace, out = decode_map_chunk(encode_map_chunk(7, pts, replace=True))
    assert (epoch, replace) == (7, True)
    # 400 m is out of range for int16 centimetres: dropped.
    np.testing.assert_allclose(out, [[1.23, -5.0, 0.5], [-0.01, 2.0, 3.0]], atol=6e-3)
    with pytest.raises(ValueError):
        decode_map_chunk(b"nope" + bytes(12))


def test_live_map_follows_a_drive_and_only_sends_new_voxels() -> None:
    lidar = SimLidar(office_world(), MOUNT, points_per_frame=4000, seed=2)
    live = LiveMap(MOUNT)
    poses = [Pose2D(1.5 + 0.05 * i, 3.5, 0.0) for i in range(50)]
    poses += [Pose2D(4.0, 3.5, i * math.pi / 40) for i in range(1, 11)]
    first = 0
    for k, p in enumerate(poses):
        live.update(lidar.scan(p, k * 0.1))
        if k == 0:
            first = len(live.take_new())
            assert first == live.size > 1000
    added = live.take_new()
    assert len(added) == live.size - first
    assert len(live.take_new()) == 0
    # Voxels are unique.
    assert len(np.unique(live.all_points(), axis=0)) == live.size

    est = pose2d(planar_matrix(START.x, START.y, START.yaw) @ live.pose)
    truth = poses[-1]
    assert math.hypot(est.x - truth.x, est.y - truth.y) < 0.08
    assert live.state == "mapping"
    assert live.distance == pytest.approx(2.5, abs=0.15)

    pose = live.pose_message(3)
    assert pose["epoch"] == 3 and len(pose["m"]) == 12
    trail = live.trail_message(3)
    assert len(trail["points"]) > 20
    assert live.summary()["points"] == live.size


def test_live_map_stops_growing_when_full() -> None:
    lidar = SimLidar(office_world(), MOUNT, points_per_frame=4000, seed=2)
    live = LiveMap(MOUNT, max_voxels=500)
    live.update(lidar.scan(START, 0.0))
    assert live.size == 500 and live.full
    assert live.summary()["full"]


def test_live_map_saves_a_map_nav_run_can_load(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:  # noqa: ANN001
    monkeypatch.setenv("ALMOND_HOME", str(tmp_path))
    lidar = SimLidar(office_world(), MOUNT, points_per_frame=4000, seed=3)
    live = LiveMap(MOUNT)
    assert not live.can_save
    for k in range(40):
        live.update(lidar.scan(Pose2D(1.5 + 0.05 * k, 3.5, 0.0), k * 0.1))
    assert live.can_save
    path = live.save("hall")
    assert path == tmp_path / "maps" / "hall"
    assert list_maps() == ["hall"]
    saved = Map.load("hall")
    assert saved.name == "hall" and len(saved.cloud) > 1000
    assert (saved.grid.data == OCCUPIED).any()
    # The map's origin is where the live map started.
    np.testing.assert_allclose(saved.trajectory[0][:2], [0.0, 0.0], atol=0.05)
    with pytest.raises(ValueError):
        live.save("../etc")


class _FakeLocalizer:
    """Lost after the first fix, found again by the next search."""

    config = SimpleNamespace(init_frames=1)
    scans = 0

    def __init__(self, nav_map, t_base_lidar) -> None:  # noqa: ANN001
        self.last = None
        self.state = "initializing"
        self.searches = 0

    def _fix(self, state: str, x: float):  # noqa: ANN202
        self.state = state
        self.last = SimpleNamespace(
            pose=planar_matrix(x, 0, 0), state=state, match_ratio=0.9
        )
        return self.last

    def initialize(self, frame, imu=None, guess=None):  # noqa: ANN001, ANN201
        self.searches += 1
        return self._fix("ok", 1.0)

    def update(self, frame, imu=None):  # noqa: ANN001, ANN201
        return self._fix("lost", self.last.pose[0, 3] + 0.05)


def test_saved_map_draws_the_map_and_searches_again_when_lost() -> None:
    cloud = np.array([[0, 0, 0], [0, 0, 0.01], [1, 2, 1]], np.float32)
    live = LiveMap(
        MOUNT,
        "office",
        load_map=lambda name: SimpleNamespace(name=name, cloud=cloud),
        localizer=_FakeLocalizer,
    )
    assert live.size == 2
    z = np.zeros(1, np.uint8)
    frame = LidarFrame(0.0, 0, np.zeros((1, 3), np.float32), z, z, z, 0.1, 0)
    live.update(frame)
    assert live.state == "ok"
    for _ in range(60):
        live.update(frame)
    assert live.state in ("ok", "lost")
    assert live._localizer.searches == 2
    # The saved map doesn't grow.
    assert live.size == 2


class _FoundAt:
    """A localizer that finds the robot where the test says it is."""

    config = SimpleNamespace(init_frames=1)
    scans = 0
    pose = np.eye(4)

    def __init__(self, nav_map, t_base_lidar) -> None:  # noqa: ANN001
        self.last = None
        self.state = "initializing"

    def initialize(self, frame, imu=None, guess=None):  # noqa: ANN001, ANN201
        self.state = "ok"
        self.last = SimpleNamespace(pose=self.pose, state="ok", match_ratio=0.9)
        return self.last

    update = initialize


def test_updating_a_saved_map_adds_what_the_robot_sees_now(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:  # noqa: ANN001
    import os

    from almond_axol.nav.waypoints import NavWaypoints

    monkeypatch.setenv("ALMOND_HOME", os.path.realpath(tmp_path))
    first = LiveMap(MOUNT)
    lidar = SimLidar(office_world(), MOUNT, points_per_frame=4000, seed=3)
    for k in range(40):
        first.update(lidar.scan(Pose2D(1.5 + 0.05 * k, 3.5, 0.0), k * 0.1))
    first.save("hall")
    wps = NavWaypoints.load("hall")
    wps.set("door", Pose2D(2.0, 0.0, 0.0))
    wps.save()
    before = Map.load("hall")

    # A cart nobody mapped, 1.5 m ahead of where the update starts.
    world = office_world()
    world.add_box(4.5, 3.5, 0.5, 0.5, 1.0)
    lidar = SimLidar(world, MOUNT, points_per_frame=4000, seed=4)
    start = Pose2D(2.5, 3.5, 0.0)
    found = type("Found", (_FoundAt,), {"pose": planar_matrix(1.0, 0.0, 0.0)})
    live = LiveMap(MOUNT, "hall", update=True, localizer=found)
    assert live.updating and live.nav is None and not live.can_save
    for k in range(30):
        live.update(lidar.scan(Pose2D(start.x + 0.03 * k, 3.5, 0.0), k * 0.1))
    assert live.state == "updating"
    assert live.summary()["updating"] is True
    # It maps on from where it was found, in the saved map's frame.
    np.testing.assert_allclose(live.pose[:2, 3], [1.0 + 0.03 * 29, 0.0], atol=0.08)
    assert live.can_save
    live.save("hall")
    after = Map.load("hall")
    cart = (3.0, 0.0)  # (4.5, 3.5) in the office, on the map
    assert before.grid.value_at(cart[0] - 0.24, 0.0) != OCCUPIED
    assert OCCUPIED in [
        after.grid.value_at(cart[0] - 0.24 + dx, dy)
        for dx in (-0.05, 0.0, 0.05)
        for dy in (-0.05, 0.0, 0.05)
    ]
    assert NavWaypoints.load("hall").names() == ["door"]
    # Saved under a new name, the waypoints come along.
    live.save("hall-2")
    assert NavWaypoints.load("hall-2").names() == ["door"]


class _FakeLive:
    can_save = True
    nav = None

    def __init__(self, source: str | None, update: bool) -> None:
        self.source, self.updating = source, update
        self.saved: list[str] = []

    def save(self, name: str) -> None:
        self.saved.append(name)

    def summary(self) -> dict:
        return {"state": "ok", "points": 0, "distance": 0.0, "full": False}


def test_hub_updates_a_saved_map_then_drives_on_it() -> None:
    calls: list[tuple[str | None, bool]] = []

    def factory(mount, source, update=False):  # noqa: ANN001, ANN202
        calls.append((source, update))
        return _FakeLive(source, update)

    hub = LidarHub(map_factory=factory)
    hub._broadcast = lambda *a, **k: None  # type: ignore[method-assign]
    hub._map_thread = SimpleNamespace(is_alive=lambda: True)  # type: ignore[assignment]
    hub._rebuild_map()
    # A live map has nothing to update.
    hub.command({"type": "update-map", "update": True})
    assert not hub._map_update and not hub._map_rebuild

    hub.command({"type": "map-source", "source": "office"})
    hub._rebuild_map()
    assert not hub._map_status()["canSave"]
    hub.command({"type": "save-map", "name": "office", "overwrite": True})
    assert hub._map_save_request is None  # a saved map can't be saved as is

    hub.command({"type": "update-map", "update": True})
    hub._rebuild_map()
    assert calls[-1] == ("office", True)
    status = hub._map_status()
    assert status["updating"] and status["canSave"]
    updating = hub._map
    hub.command({"type": "save-map", "name": "office", "overwrite": True})
    hub._do_save(updating)
    assert updating.saved == ["office"]
    # Saved: drive on the updated map, and keep saying it saved.
    assert hub._map_source == "office" and not hub._map_update and hub._map_rebuild
    hub._rebuild_map()
    assert calls[-1] == ("office", False)
    status = hub._map_status()
    assert status["save"]["state"] == "saved" and not status["updating"]

    # Picking another map, or stopping, ends an update without saving.
    hub.command({"type": "update-map", "update": True})
    hub._rebuild_map()
    hub.command({"type": "update-map", "update": False})
    assert not hub._map_update and hub._map_rebuild
    hub._rebuild_map()
    assert calls[-1] == ("office", False)
    assert hub._map_save is None
    hub.command({"type": "update-map", "update": True})
    hub.command({"type": "map-source", "source": None})
    assert not hub._map_update


# -- the hub and the websocket --------------------------------------------


class _FakeStream:
    """Sends the simulated office's scans along a short drive."""

    def __init__(self, config: LidarConfig, *, on_frame, **_: object) -> None:
        self.on_frame = on_frame
        self.shared = False
        self.error = None
        self._stop = threading.Event()
        self._last = None

    def start(self) -> _FakeStream:
        lidar = SimLidar(office_world(), MOUNT, points_per_frame=3000, seed=4)
        route = office_route(step=0.05)

        def run() -> None:
            k = 0
            while not self._stop.wait(0.03):
                frame = lidar.scan(route[min(k, len(route) - 1)], k * 0.1)
                self._last = time.monotonic()
                self.on_frame(frame)
                k += 1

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


def _config() -> LidarConfig:
    return LidarConfig(
        lidar_ip="192.168.1.199",
        host_ip="192.168.1.5",
        mount=LidarMount(x=0.2, z=0.9),
    )


def _next(ws, want):  # noqa: ANN001, ANN202
    """The next message matching ``want`` (bytes magic or JSON type)."""
    for _ in range(400):
        msg = ws.receive()
        data = msg.get("bytes")
        if data is not None and isinstance(want, bytes) and data[:4] == want:
            return data
        text = msg.get("text")
        if text is not None and isinstance(want, str):
            parsed = json.loads(text)
            if parsed.get("type") == want:
                return parsed
    raise AssertionError(f"no {want!r} message")


def test_websocket_streams_the_live_map(monkeypatch: pytest.MonkeyPatch) -> None:
    sources: list[str | None] = []

    def map_factory(mount: np.ndarray, source: str | None) -> LiveMap:
        sources.append(source)
        if source is not None:
            raise FileNotFoundError(source)
        return LiveMap(mount)

    monkeypatch.setattr(
        app_module,
        "LidarHub",
        lambda: LidarHub(
            load_config=_config,
            stream_factory=_FakeStream,
            linger=0.1,
            retry=0.1,
            map_factory=map_factory,
        ),
    )
    app = app_module.create_app()
    with TestClient(app) as client:
        with client.websocket_connect("/api/lidar/ws?map=1") as ws:
            epoch, replace, _ = decode_map_chunk(_next(ws, b"LDM1"))
            assert replace and epoch == 1
            assert _next(ws, "trail")["epoch"] == 1
            # Later chunks only add voxels.
            for _ in range(20):
                e, replace, pts = decode_map_chunk(_next(ws, b"LDM1"))
                if len(pts):
                    break
            assert (e, replace) == (1, False) and len(pts)
            pose = _next(ws, "pose")
            assert pose["state"] == "mapping" and len(pose["m"]) == 12

            ws.send_text(json.dumps({"type": "reset-map"}))
            for _ in range(20):
                epoch, replace, _ = decode_map_chunk(_next(ws, b"LDM1"))
                if epoch == 2:
                    break
            assert (epoch, replace) == (2, True)

            ws.send_text(json.dumps({"type": "map-source", "source": "office"}))
            for _ in range(40):
                status = _next(ws, "status")
                if (status["map"] or {}).get("error"):
                    break
            assert status["map"]["source"] == "office"
            assert "no saved map named office" in status["map"]["error"]
            # Names that aren't map names are ignored.
            ws.send_text(json.dumps({"type": "map-source", "source": "../etc"}))
            ws.send_text("not json")
            assert _next(ws, "status")["map"]["source"] == "office"
        # A viewer without map=1 gets scans only.
        with client.websocket_connect("/api/lidar/ws") as ws:
            for _ in range(15):
                msg = ws.receive()
                assert not (msg.get("bytes") or b"").startswith(b"LDM1")
    assert sources[:3] == [None, None, "office"]


def _save_status(ws, want: str) -> dict:  # noqa: ANN001
    for _ in range(200):
        save = (_next(ws, "status")["map"] or {}).get("save")
        if save and save["state"] == want:
            return save
    raise AssertionError(f"no save with state {want!r}")


def test_websocket_saves_the_live_map(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:  # noqa: ANN001
    monkeypatch.setenv("ALMOND_HOME", str(tmp_path))
    monkeypatch.setattr(
        app_module,
        "LidarHub",
        lambda: LidarHub(
            load_config=_config, stream_factory=_FakeStream, linger=0.1, retry=0.1
        ),
    )
    with TestClient(app_module.create_app()) as client:
        with client.websocket_connect("/api/lidar/ws?map=1") as ws:
            _next(ws, "pose")
            ws.send_text(json.dumps({"type": "save-map", "name": "bad name"}))
            assert "letters, digits" in _save_status(ws, "error")["error"]
            ws.send_text(json.dumps({"type": "save-map", "name": " lab "}))
            assert _save_status(ws, "saved")["name"] == "lab"
            ws.send_text(json.dumps({"type": "save-map", "name": "lab"}))
            assert _save_status(ws, "exists")["name"] == "lab"
            ws.send_text(
                json.dumps({"type": "save-map", "name": "lab", "overwrite": True})
            )
            assert _save_status(ws, "saved")["name"] == "lab"
            # A new map clears the result.
            ws.send_text(json.dumps({"type": "reset-map"}))
            for _ in range(100):
                status = _next(ws, "status")["map"]
                if status and status["epoch"] == 2:
                    break
            assert status["save"] is None
        assert client.get("/api/lidar/maps").json() == {"maps": ["lab"]}
    assert Map.load("lab").name == "lab"


def test_maps_endpoint_lists_saved_maps(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:  # noqa: ANN001
    monkeypatch.setenv("ALMOND_HOME", str(tmp_path))
    builder = MapBuilder()
    lidar = SimLidar(office_world(), MOUNT, points_per_frame=2000, seed=1)
    odo = LidarOdometry(MOUNT)
    for k in range(3):
        r = odo.update(lidar.scan(START, k * 0.1))
        builder.add(r.pose, r.points)
    builder.build("lab").save()
    with TestClient(app_module.create_app()) as client:
        assert client.get("/api/lidar/maps").json() == {"maps": ["lab"]}


# -- the camera-only Sensors operation ---------------------------------------


def test_sensors_operation_streams_cameras_until_stopped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from almond_axol.cli import camera_stream, sensors
    from almond_axol.serve.commands import COMMANDS, is_robot_free

    cmd = COMMANDS["sensors"]
    assert not cmd.uses_can_bus and cmd.streams_video
    assert cmd.camera_mode == "teleop"
    assert not is_robot_free(cmd, {})  # no sim: it streams real cameras

    with pytest.raises(SystemExit, match="Settings > Cameras"):
        sensors._run(sensors.SensorsCmdConfig())

    seen = {}

    async def fake_run_with_cameras(cfg, session, stop_event, name):  # noqa: ANN001
        seen["name"] = name
        seen["cameras"] = cfg.cameras
        await session.run(stop_event)

    monkeypatch.setattr(camera_stream, "run_with_cameras", fake_run_with_cameras)
    stop = threading.Event()
    timer = threading.Timer(0.3, stop.set)
    timer.start()
    started = time.monotonic()
    sensors._run(sensors.SensorsCmdConfig(cameras={"head": 123}), stop)
    assert time.monotonic() - started >= 0.25
    assert seen == {"name": "sensors", "cameras": {"head": 123}}


class SteadyPoseTest(unittest.TestCase):
    """The page and the scene get a pose held still while the robot is."""

    @staticmethod
    def _pose(x: float, y: float = 0.0, yaw_deg: float = 0.0) -> np.ndarray:
        c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
        out = np.eye(4)
        out[:2, :2] = [[c, -s], [s, c]]
        out[0, 3], out[1, 3] = x, y
        return out

    def test_a_parked_robot_s_jitter_is_held(self) -> None:
        from almond_axol.serve.lidar_map import SteadyPose

        rng = np.random.default_rng(3)
        steady = SteadyPose()
        shown = [
            steady.update(self._pose(1.0, 2.0 + rng.normal(0, 0.005)))
            for _ in range(200)
        ]
        # A spike of 2.5 cm (seen on the Thor) does not move it either.
        shown.append(steady.update(self._pose(1.0, 2.025)))
        held = np.array([p[1, 3] for p in shown[20:]])
        self.assertEqual(np.ptp(held), 0.0)
        self.assertAlmostEqual(held[0], 2.0, delta=0.004)

    def test_driving_is_followed_at_once(self) -> None:
        from almond_axol.serve.lidar_map import SteadyPose

        steady = SteadyPose()
        for _ in range(20):
            steady.update(self._pose(0.0))
        assert steady.held is not None
        # Driving away at 0.3 m/s (3 cm a scan): held for the first scan
        # (within 4 cm), then followed.
        shown = [steady.update(self._pose(0.03 * k)) for k in range(1, 20)]
        self.assertEqual(shown[0][0, 3], 0.0)
        for k, pose in enumerate(shown[1:], start=2):
            self.assertAlmostEqual(pose[0, 3], 0.03 * k)

    def test_a_turn_in_place_lets_go(self) -> None:
        from almond_axol.serve.lidar_map import SteadyPose

        steady = SteadyPose()
        for _ in range(20):
            steady.update(self._pose(0.0))
        shown = steady.update(self._pose(0.0, yaw_deg=2.0))
        self.assertAlmostEqual(math.degrees(math.atan2(shown[1, 0], shown[0, 0])), 2.0)

    def test_the_live_map_publishes_the_steady_pose(self) -> None:
        from almond_axol.serve.lidar_map import LiveMap

        live = LiveMap.__new__(LiveMap)
        from almond_axol.serve.lidar_map import SteadyPose

        live._steady = SteadyPose()
        live.shown_pose = None
        live.trail = []
        live.distance = 0.0
        live.state = "ok"
        live.match = 0.9
        live.stamp = None
        for k in range(30):
            live._track(self._pose(0.0, 0.004 * (k % 2)))
        message = live.pose_message(1)
        assert message is not None
        assert live.pose is not None and live.shown_pose is not None
        self.assertEqual(message["m"][7], round(float(live.shown_pose[1, 3]), 4))
        self.assertNotEqual(live.pose[1, 3], live.shown_pose[1, 3])
