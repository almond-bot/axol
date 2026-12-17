"""Finding the saved map the robot is on, and deleting saved maps.

``nav.localization.find_map``, the live map's scans for it
(``LiveMap.match_scans``), the lidar hub switching to a found map, and
``DELETE /api/lidar/maps/{name}``.
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from almond_axol.lidar.config import LidarConfig, LidarMount, pose_matrix
from almond_axol.lidar.stream import StreamStats
from almond_axol.nav.geometry import Pose2D, inverse, planar_matrix, pose2d
from almond_axol.nav.localization import MapMatch, find_map, maps_by_use
from almond_axol.nav.mapping import list_maps
from almond_axol.nav.sim import (
    SimLidar,
    Wall,
    office_route,
    office_world,
    tabletop_world,
)
from almond_axol.serve import app as app_module
from almond_axol.serve import lidar_link
from almond_axol.serve.lidar_link import LidarHub, MapInUseError
from almond_axol.serve.lidar_map import MATCH_SCANS, LiveMap

MOUNT = pose_matrix(0.2, 0.0, 0.9, 0.0, 0.0, 0.0)
# Where the saved office map starts (its origin) in the world.
ORIGIN = Pose2D(1.5, 3.5, 0.0)


def _office():  # noqa: ANN202
    """The sim office with a partition and a bench, so it isn't the same
    room turned 180 degrees (the plain one nearly is)."""
    w = office_world()
    w.walls.append(Wall(0.0, 1.6, 1.8, 1.6, 2.0))
    w.add_box(8.8, 6.2, 1.6, 0.8, 1.0)
    return w


def _save(world, name: str, poses: list[Pose2D], seed: int) -> None:  # noqa: ANN001
    lidar = SimLidar(world, MOUNT, points_per_frame=4000, seed=seed)
    live = LiveMap(MOUNT)
    for k, p in enumerate(poses):
        live.update(lidar.scan(p, k * 0.1))
    live.save(name)


def _maps(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: ANN001
    monkeypatch.setenv("ALMOND_HOME", os.path.realpath(tmp_path))
    _save(_office(), "office", office_route(step=0.08), 1)
    _save(
        tabletop_world(),
        "lab",
        [Pose2D(0.03 * k, 0.0, 0.03 * k) for k in range(40)],
        2,
    )


def _standing(world, where: Pose2D, seed: int = 7) -> LiveMap:  # noqa: ANN001
    lidar = SimLidar(world, MOUNT, points_per_frame=4000, seed=seed)
    live = LiveMap(MOUNT)
    for k in range(MATCH_SCANS):
        live.update(lidar.scan(where, 10 + k * 0.1))
    return live


def _on_office(where: Pose2D) -> Pose2D:
    """``where`` (world) on the saved office map."""
    origin = planar_matrix(ORIGIN.x, ORIGIN.y, ORIGIN.yaw)
    return pose2d(inverse(origin) @ planar_matrix(where.x, where.y, where.yaw))


def _close(a: Pose2D, b: Pose2D, metres: float = 0.05, degrees: float = 2.0) -> bool:
    turn = abs(math.remainder(a.yaw - b.yaw, 2 * math.pi))
    return math.hypot(a.x - b.x, a.y - b.y) < metres and turn < math.radians(degrees)


def test_find_map_finds_the_office_from_anywhere_in_it(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:  # noqa: ANN001
    _maps(tmp_path, monkeypatch)
    assert sorted(maps_by_use()) == ["lab", "office"]
    for where in (Pose2D(7.0, 5.5, 1.2), Pose2D(2.5, 2.0, -2.0)):
        live = _standing(_office(), where)
        points, level, _ = live.match_scans()
        match = find_map(points, level, MOUNT)
        assert match is not None and match.name == "office"
        assert match.match > 0.9
        assert _close(pose2d(match.pose), _on_office(where))


def test_find_map_takes_no_map_in_another_room(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:  # noqa: ANN001
    _maps(tmp_path, monkeypatch)
    live = _standing(tabletop_world(), Pose2D(0.5, -1.0, 0.7))
    points, level, _ = live.match_scans()
    assert find_map(points, level, MOUNT, ["office"]) is None
    # Nothing left to try once told to stop.
    assert find_map(points, level, MOUNT, stop=lambda: True) is None


def test_live_map_keeps_scans_for_a_match_and_a_saved_map_takes_a_guess() -> None:
    lidar = SimLidar(_office(), MOUNT, points_per_frame=2000, seed=3)
    live = LiveMap(MOUNT)
    for k in range(MATCH_SCANS - 1):
        live.update(lidar.scan(ORIGIN, k * 0.1))
        assert live.match_scans() is None
    live.update(lidar.scan(ORIGIN, 1.0))
    points, level, odom = live.match_scans()
    assert len(points) > 1000 and level[:3, 3].tolist() == [0, 0, 0]
    np.testing.assert_allclose(odom, live.odom_pose)

    guesses: list[object] = []

    class _Loc:
        def __init__(self, nav_map, mount) -> None:  # noqa: ANN001
            self.last = None
            self.state = "initializing"

        def look(self, guess=None, *, told=False) -> None:  # noqa: ANN001
            assert told
            guesses.append(guess)

        def update(self, frame, imu=None):  # noqa: ANN001, ANN201
            self.state = "ok"
            self.last = SimpleNamespace(pose=np.eye(4), state="ok", match_ratio=0.9)
            return self.last

    cloud = np.zeros((3, 3), np.float32)
    saved = LiveMap(
        MOUNT,
        "office",
        load_map=lambda name: SimpleNamespace(name=name, cloud=cloud),
        localizer=_Loc,
        guess=Pose2D(1.0, 2.0, 0.5),
    )
    saved.update(lidar.scan(ORIGIN, 2.0))
    saved.update(lidar.scan(ORIGIN, 2.1))
    # The guess starts the search once; a saved map has no scans to match.
    assert guesses == [Pose2D(1.0, 2.0, 0.5)]
    assert saved.match_scans() is None


class _Live:
    """A live map whose scans are ready, as the hub sees it."""

    source = None
    updating = False
    can_save = False
    nav = None
    distance = 0.0

    def __init__(self, source=None, update=False, guess=None) -> None:  # noqa: ANN001
        self.source, self.updating, self.guess = source, update, guess
        self.odom_pose = np.eye(4)

    def match_scans(self):  # noqa: ANN201
        return np.zeros((100, 3)), np.eye(4), np.eye(4)

    def summary(self) -> dict:
        return {"state": "mapping", "points": 0, "distance": 0.0, "full": False}


def _hub(monkeypatch: pytest.MonkeyPatch, answer: MapMatch | None):  # noqa: ANN202
    from almond_axol.nav import localization

    made: list[_Live] = []
    searched = threading.Event()
    # Tests that count searches read these off the hub (see below).
    searches: list[float] = []
    answers: list[MapMatch | None] = []
    tried: dict[str, float] = {}

    def factory(mount, source, update=False, guess=None):  # noqa: ANN001, ANN202
        made.append(_Live(source, update, guess))
        return made[-1]

    def fake_find(points, level, mount, names, scores=None, **_: object):  # noqa: ANN001, ANN202
        searched.set()
        searches.append(time.monotonic())
        if scores is not None:
            scores.update(tried)
        reply = answers.pop(0) if answers else answer
        return reply

    monkeypatch.setattr(localization, "find_map", fake_find)
    monkeypatch.setattr(localization, "maps_by_use", lambda: ["office"])
    hub = LidarHub(map_factory=factory)
    hub._broadcast = lambda *a, **k: None  # type: ignore[method-assign]
    hub._map_thread = SimpleNamespace(is_alive=lambda: True)  # type: ignore[assignment]
    hub._rebuild_map()
    hub.test_searches, hub.test_answers, hub.test_scores = searches, answers, tried  # type: ignore[attr-defined]
    return hub, made, searched


def _answer(hub: LidarHub) -> None:
    for _ in range(200):
        if hub._match_result is not None:
            return
        time.sleep(0.01)
    raise AssertionError("no answer from the search")


def test_hub_switches_to_the_found_map_from_where_the_robot_is_now(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    found = MapMatch("office", planar_matrix(2.0, 1.0, math.pi / 2), 0.93)
    hub, made, searched = _hub(monkeypatch, found)
    live = made[-1]
    hub._find_map(live)
    assert searched.wait(2.0)
    _answer(hub)
    # Searched once per map: the next frame doesn't search again.
    searched.clear()
    # The robot drove 1 m ahead while the search ran.
    live.odom_pose = planar_matrix(1.0, 0.0, 0.0)
    hub._find_map(live)
    assert hub._map_source == "office" and hub._map_rebuild
    hub._rebuild_map()
    assert made[-1].source == "office"
    # 1 m ahead of the match, turned 90 degrees: +y on the map.
    assert _close(made[-1].guess, Pose2D(2.0, 2.0, math.pi / 2), 1e-6, 1e-6)
    status = hub._map_status()
    assert status["found"] == {"name": "office", "match": 0.93}
    assert not searched.is_set()
    # Choosing the live map keeps it live, and the status stops naming it.
    hub.command({"type": "map-source", "source": None})
    hub._rebuild_map()
    assert hub._map_status()["found"] is None
    hub._find_map(made[-1])
    assert not searched.wait(0.1)


def _search(hub: LidarHub, live: _Live) -> None:
    """One search from start to its answer being taken."""
    before = len(hub.test_searches)  # type: ignore[attr-defined]
    # A frame that comes while the last search's thread is still ending starts
    # none (the next frame does): wait for it, so this one call counts.
    if hub._match_thread is not None:
        hub._match_thread.join(5.0)
    hub._find_map(live)
    for _ in range(1000):
        if len(hub.test_searches) > before:  # type: ignore[attr-defined]
            break
        time.sleep(0.01)
    else:
        raise AssertionError("no search started")
    _answer(hub)
    hub._find_map(live)


def test_hub_looks_again_after_a_search_that_found_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One second of scans just short of a match (someone by the robot) must
    not leave the operator to choose the map by hand."""
    found = MapMatch("office", planar_matrix(2.0, 1.0, 0.0), 0.84)
    hub, made, _ = _hub(monkeypatch, found)
    hub.test_answers.append(None)  # type: ignore[attr-defined]
    live = made[-1]
    _search(hub, live)
    assert hub._map_source is None and not hub._map_rebuild
    # It waits before the next search: frames in between start none.
    assert hub._match_after - time.monotonic() > lidar_link.MATCH_RETRY_S - 1.0
    hub._find_map(live)
    assert len(hub.test_searches) == 1  # type: ignore[attr-defined]
    # Once the wait is over the next search finds the map.
    hub._match_after = 0.0
    _search(hub, live)
    assert hub._map_source == "office" and hub._map_rebuild
    assert len(hub.test_searches) == 2  # type: ignore[attr-defined]


def test_hub_keeps_looking_while_the_robot_stays_and_says_how_close_it_came(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    hub, made, _ = _hub(monkeypatch, None)
    hub.test_scores.update({"office": 0.64, "lab": 0.2})  # type: ignore[attr-defined]
    live = made[-1]
    waits = []
    with caplog.at_level("WARNING", logger=lidar_link.__name__):
        for _ in range(lidar_link.MATCH_TRIES):
            assert not any("No saved map matched" in r.message for r in caplog.records)
            _search(hub, live)
            waits.append(hub._match_after - time.monotonic())
            hub._match_after = 0.0
    # Each wait is twice the one before, up to the longest.
    assert all(1.8 < b / a < 2.2 for a, b in zip(waits[:3], waits[1:4]))
    assert max(waits) <= lidar_link.MATCH_WAIT_MAX_S
    said = [r.getMessage() for r in caplog.records if "No saved map" in r.message]
    assert said == [
        "No saved map matched the lidar scans. The closest was office at 64%, "
        "and a match needs 80%. Choose the map on the map toolbar."
    ]
    # The robot hasn't gone anywhere: it goes on, and says so only once.
    _search(hub, live)
    assert hub._match_after - time.monotonic() <= lidar_link.MATCH_WAIT_MAX_S
    hub._match_after = 0.0
    tries = lidar_link.MATCH_TRIES + 1
    assert len(hub.test_searches) == tries  # type: ignore[attr-defined]
    # Driven away, it is making a map of its own: no more searches.
    live.distance = lidar_link.MATCH_STAY_M + 0.1
    hub._find_map(live)
    time.sleep(0.05)
    assert len(hub.test_searches) == tries  # type: ignore[attr-defined]
    assert hub._map_source is None and not hub._map_rebuild
    # A map started over is searched again.
    hub._auto_match = True
    hub._rebuild_map()
    _search(hub, made[-1])
    assert len(hub.test_searches) == tries + 1  # type: ignore[attr-defined]


def test_hub_starts_with_the_maps_the_last_search_had_no_time_for(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from almond_axol.nav import localization

    hub, made, _ = _hub(monkeypatch, None)
    asked: list[list[str]] = []

    def slow(points, level, mount, names, scores=None, **_: object) -> None:  # noqa: ANN001
        asked.append(list(names))
        hub.test_searches.append(0.0)  # type: ignore[attr-defined]
        scores[names[0]] = 0.3  # the time is up after one map

    monkeypatch.setattr(localization, "find_map", slow)
    monkeypatch.setattr(localization, "maps_by_use", lambda: ["a", "b", "c"])
    for _ in range(4):
        _search(hub, made[-1])
        hub._match_after = 0.0
    assert [names[0] for names in asked] == ["a", "b", "c", "a"]


def test_a_search_that_fails_is_not_started_again_on_the_next_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from almond_axol.nav import localization

    hub, made, _ = _hub(monkeypatch, None)
    started = []

    def broken(*args: object, **kwargs: object) -> None:
        started.append(1)
        raise RuntimeError("no map file")

    monkeypatch.setattr(localization, "find_map", broken)
    hub._find_map(made[-1])
    hub._match_thread.join(2.0)
    for _ in range(5):
        hub._find_map(made[-1])
    assert len(started) == 1
    assert hub._match_after > time.monotonic()


def test_hub_stays_live_without_a_match_or_once_someone_chooses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hub, made, searched = _hub(monkeypatch, None)
    hub._find_map(made[-1])
    assert searched.wait(2.0)
    _answer(hub)
    hub._find_map(made[-1])
    assert hub._map_source is None and not hub._map_rebuild

    # A match for a map that has since been reset is dropped, and a reset
    # map stays live.
    found = MapMatch("office", np.eye(4), 0.95)
    hub, made, searched = _hub(monkeypatch, found)
    hub._find_map(made[-1])
    assert searched.wait(2.0)
    _answer(hub)
    hub.command({"type": "reset-map"})
    hub._rebuild_map()
    hub._find_map(made[-1])
    assert hub._map_source is None
    searched.clear()
    hub._find_map(made[-1])
    assert not searched.wait(0.1)


def test_delete_map_refuses_the_map_in_use(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:  # noqa: ANN001
    monkeypatch.setenv("ALMOND_HOME", os.path.realpath(tmp_path))
    _save(_office(), "office", office_route(step=0.3), 1)
    _save(_office(), "hall", office_route(step=0.3), 2)
    hub = LidarHub(map_factory=lambda mount, source, **_: _Live(source))
    hub._broadcast = lambda *a, **k: None  # type: ignore[method-assign]
    hub._map_thread = SimpleNamespace(is_alive=lambda: True)  # type: ignore[assignment]
    hub.command({"type": "map-source", "source": "office"})
    with pytest.raises(MapInUseError, match="Choose Live map"):
        hub.delete_map("office")
    with pytest.raises(ValueError):
        hub.delete_map("../etc")
    with pytest.raises(FileNotFoundError):
        hub.delete_map("attic")
    hub.delete_map("hall")
    assert list_maps() == ["office"]
    # Once the map stops, it isn't in use.
    hub._map_thread = SimpleNamespace(is_alive=lambda: False)  # type: ignore[assignment]
    hub.delete_map("office")
    assert list_maps() == []


def test_delete_endpoint(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: ANN001
    monkeypatch.setenv("ALMOND_HOME", os.path.realpath(tmp_path))
    _save(_office(), "office", office_route(step=0.3), 1)
    _save(_office(), "hall", office_route(step=0.3), 2)
    with TestClient(app_module.create_app()) as client:
        assert client.delete("/api/lidar/maps/hall").json() == {"maps": ["office"]}
        missing = client.delete("/api/lidar/maps/hall")
        assert missing.status_code == 404
        assert missing.json()["error"] == "There is no saved map named hall."
        assert client.delete("/api/lidar/maps/.office").status_code == 400
        assert client.get("/api/lidar/maps").json() == {"maps": ["office"]}


# -- end to end: the hub finds the map on its own ----------------------------


class _StillStream:
    """Scans of the office from one spot."""

    where = Pose2D(7.0, 5.5, 1.2)

    def __init__(self, config: LidarConfig, *, on_frame, **_: object) -> None:
        self.on_frame = on_frame
        self.shared = False
        self.error = None
        self._stop = threading.Event()
        self._last = None

    def start(self) -> _StillStream:
        lidar = SimLidar(_office(), MOUNT, points_per_frame=3000, seed=4)

        def run() -> None:
            k = 0
            while not self._stop.wait(0.03):
                self._last = time.monotonic()
                self.on_frame(lidar.scan(self.where, k * 0.1))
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


def test_turning_the_map_on_finds_the_saved_map(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:  # noqa: ANN001
    _maps(tmp_path, monkeypatch)
    config = LidarConfig(
        lidar_ip="192.168.1.199", host_ip="192.168.1.5", mount=LidarMount(x=0.2, z=0.9)
    )
    monkeypatch.setattr(
        app_module,
        "LidarHub",
        lambda: LidarHub(
            load_config=lambda: config,
            stream_factory=_StillStream,
            linger=0.1,
            retry=0.1,
        ),
    )
    with TestClient(app_module.create_app()) as client:
        with client.websocket_connect("/api/lidar/ws?map=1") as ws:
            found = pose = None
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline:
                msg = ws.receive()
                text = msg.get("text")
                if text is None:
                    continue
                data = json.loads(text)
                if data.get("type") == "status":
                    found = (data.get("map") or {}).get("found") or found
                elif data.get("type") == "pose" and found and data["state"] == "ok":
                    pose = data
                    break
            assert found is not None and found["name"] == "office"
            assert pose is not None
            m = np.array(pose["m"] + [0, 0, 0, 1]).reshape(4, 4)
            assert _close(pose2d(m), _on_office(_StillStream.where))
