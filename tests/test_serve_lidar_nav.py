"""Driving to goals from the control panel's map: the lidar hub's nav commands."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from almond_axol.jog.session import JogError
from almond_axol.lidar.config import pose_matrix
from almond_axol.lidar.stream import LidarFrame
from almond_axol.nav.geometry import Pose2D, planar_matrix
from almond_axol.nav.waypoints import NavWaypoints
from almond_axol.serve import lidar_link, nav_api
from almond_axol.serve.lidar_link import LidarHub, _MapAutopilot
from almond_axol.serve.lidar_map import LiveMap, decode_map_chunk

MOUNT = pose_matrix(0.2, 0.0, 0.9, 0.0, 0.0, 0.0)


class FakeNav:
    def __init__(self, state: str = "idle", pose: Pose2D | None = Pose2D(1, 1, 0)):
        self.state = state
        self.pose = pose
        self.goals: list[Any] = []
        self.cancelled: list[str] = []
        self.path: list[tuple[float, float]] = []
        self.waypoints = NavWaypoints("office")
        self.waypoints.set("bench", Pose2D(3.0, 1.0, 0.0))
        self.waypoints.save = lambda: None  # type: ignore[method-assign]
        self.followed: list[Any] = []
        self.base_speed: tuple[float, float] | None = None

    def set_base_speed(self, linear: float, angular: float) -> None:
        self.base_speed = (linear, angular)

    @property
    def navigating(self) -> bool:
        return bool(self.goals)

    def status(self) -> Any:
        return SimpleNamespace(
            state=self.state,
            message="Ready.",
            pose=self.pose,
            goal=None,
            remaining=1.234,
            path=self.path,
        )

    def goto(self, targets: list[Any], loop: bool = False) -> None:
        self.goals = list(targets)

    def cancel(self, message: str = "Stopped.") -> None:
        self.goals = []
        self.cancelled.append(message)

    def add_waypoint(self, name: str) -> Pose2D:
        if self.pose is None:
            raise RuntimeError("The robot isn't localized, so there's no pose to save.")
        self.waypoints.set(name, self.pose)
        return self.pose

    def delete_waypoint(self, name: str) -> None:
        self.waypoints.remove(name)

    def drive_command(self, now: float) -> tuple[float, float, float] | None:
        return (0.1, 0.0, 0.0) if self.goals else None

    def follow(self, fix: Any, now: float | None = None) -> None:
        self.followed.append(fix)


class FakeSession:
    def __init__(self, blocker: str | None = None) -> None:
        self.blocker = blocker
        self.autopilot: Any = None
        self.cleared: list[Any] = []

    def base_speed(self) -> tuple[float, float] | None:
        return (1.8, 4.2)

    def navigation_blocker(self) -> str | None:
        return self.blocker

    def set_autopilot(self, autopilot: Any) -> None:
        if self.blocker:
            raise JogError(self.blocker)
        self.autopilot = autopilot

    def clear_autopilot(self, autopilot: Any) -> None:
        self.cleared.append(autopilot)


@pytest.fixture
def hub() -> LidarHub:
    hub = LidarHub()
    hub._broadcast = lambda *a, **k: None  # type: ignore[method-assign]
    return hub


def _with_nav(hub: LidarHub, nav: FakeNav) -> None:
    hub._map = SimpleNamespace(nav=nav)  # type: ignore[assignment]


def _session(monkeypatch: pytest.MonkeyPatch, session: Any) -> None:
    monkeypatch.setattr(lidar_link, "_jog_session", lambda: session)


def test_goals_need_a_saved_map_and_a_jog_session(
    hub: LidarHub, monkeypatch: pytest.MonkeyPatch
) -> None:
    hub.command({"type": "nav-goto", "x": 1.0, "y": 2.0})
    assert hub._nav.error == "Pick a saved map to drive to goals."

    nav = FakeNav()
    _with_nav(hub, nav)
    _session(monkeypatch, None)
    hub.command({"type": "nav-goto", "x": 1.0, "y": 2.0})
    assert hub._nav.error == "Turn on Motors to drive to a goal."
    assert nav.goals == []

    _session(monkeypatch, FakeSession("Navigation drives the real robot."))
    hub.command({"type": "nav-goto", "x": 1.0, "y": 2.0})
    assert hub._nav.error == "Navigation drives the real robot."
    assert nav.goals == []


def test_goals_wait_for_the_robot_to_be_on_the_map(
    hub: LidarHub, monkeypatch: pytest.MonkeyPatch
) -> None:
    nav = FakeNav(state="not localized")
    _with_nav(hub, nav)
    _session(monkeypatch, FakeSession())
    hub.command({"type": "nav-goto", "x": 1.0, "y": 2.0})
    assert "isn't on the map" in hub._nav.error
    assert nav.goals == []


def test_a_clicked_point_drives_there_facing_the_way_it_travels(
    hub: LidarHub, monkeypatch: pytest.MonkeyPatch
) -> None:
    nav = FakeNav(pose=Pose2D(1.0, 1.0, 0.0))
    _with_nav(hub, nav)
    session = FakeSession()
    _session(monkeypatch, session)
    hub.command({"type": "nav-goto", "x": 1.0, "y": 3.0})
    assert hub._nav.error is None
    (goal,) = nav.goals
    assert (goal.x, goal.y) == (1.0, 3.0)
    assert goal.yaw == pytest.approx(math.pi / 2)
    assert isinstance(session.autopilot, _MapAutopilot)
    assert session.autopilot.nav is nav
    # Commands are scaled to the Jelly that Jog drives.
    assert nav.base_speed == (1.8, 4.2)

    # Bad coordinates don't drive, and say why.
    hub.command({"type": "nav-goto", "x": float("nan"), "y": 0.0})
    assert "isn't on the map" in hub._nav.error
    hub.command({"type": "nav-goto", "x": True, "y": 0.0})
    assert len(nav.goals) == 1


def test_waypoints_go_save_and_delete(
    hub: LidarHub, monkeypatch: pytest.MonkeyPatch
) -> None:
    nav = FakeNav()
    _with_nav(hub, nav)
    _session(monkeypatch, FakeSession())
    hub.command({"type": "nav-goto", "waypoint": "bench"})
    assert nav.goals == ["bench"]
    hub.command({"type": "nav-goto", "waypoint": "nowhere"})
    assert "nowhere" in hub._nav.error

    hub.command({"type": "nav-save-waypoint", "name": "  dock "})
    assert hub._nav.error is None
    assert nav.waypoints.names() == ["bench", "dock"]
    hub.command({"type": "nav-save-waypoint", "name": ""})
    assert hub._nav.error == "Name the waypoint first."

    hub.command({"type": "nav-delete-waypoint", "name": "bench"})
    assert nav.waypoints.names() == ["dock"]
    hub.command({"type": "nav-delete-waypoint", "name": "bench"})
    assert "bench" in hub._nav.error

    hub.command({"type": "nav-stop"})
    assert nav.cancelled == ["Stopped."]
    assert hub._nav.error is None


def test_status_carries_the_drive_and_a_thinned_path(
    hub: LidarHub, monkeypatch: pytest.MonkeyPatch
) -> None:
    nav = FakeNav()
    nav.path = [(i * 0.1, 0.0) for i in range(1001)]
    _session(monkeypatch, None)
    info = hub._nav_status(SimpleNamespace(nav=nav))  # type: ignore[arg-type]
    assert info is not None
    assert info["state"] == "idle"
    assert info["remaining"] == 1.23
    assert info["driveBlocker"] == "Turn on Motors to drive to a goal."
    assert info["waypoints"] == [{"name": "bench", "x": 3.0, "y": 1.0, "yaw": 0.0}]
    assert len(info["path"]) <= nav_api.PATH_POINTS + 1
    assert info["path"][0] == [0.0, 0.0]
    assert info["path"][-1] == [100.0, 0.0]
    assert hub._nav_status(SimpleNamespace(nav=None)) is None  # type: ignore[arg-type]

    live = SimpleNamespace(nav=nav)
    assert hub._nav_changed(live)  # type: ignore[arg-type]
    assert not hub._nav_changed(live)  # type: ignore[arg-type]
    nav.state = "driving"
    assert hub._nav_changed(live)  # type: ignore[arg-type]


def test_losing_the_map_stops_the_drive_and_frees_jog(
    hub: LidarHub, monkeypatch: pytest.MonkeyPatch
) -> None:
    nav = FakeNav()
    _with_nav(hub, nav)
    session = FakeSession()
    _session(monkeypatch, session)
    hub.command({"type": "nav-goto", "waypoint": "bench"})
    autopilot = session.autopilot
    hub._drop_autopilot("Stopped: the map changed.")
    assert nav.cancelled == ["Stopped: the map changed."]
    assert session.cleared == [autopilot]
    assert hub._nav.autopilot is None


def test_autopilot_relays_commands_and_only_cancels_a_drive() -> None:
    nav = FakeNav()
    pilot = _MapAutopilot(nav)
    assert pilot.base_command(0.0) is None
    pilot.take_over("Stopped: you took over the controls.")
    assert nav.cancelled == []
    nav.goto(["bench"])
    assert pilot.base_command(0.0) == (0.1, 0.0, 0.0)
    pilot.take_over("Stopped: you took over the controls.")
    assert nav.cancelled == ["Stopped: you took over the controls."]


class _FakeLocalizer:
    config = SimpleNamespace(init_frames=1)
    scans = 0

    def __init__(self, nav_map: Any, t_base_lidar: Any) -> None:
        self.last = None
        self.state = "initializing"

    def initialize(self, frame: Any, imu: Any = None, guess: Any = None) -> Any:
        self.last = SimpleNamespace(
            pose=planar_matrix(1.0, 0.0, 0.0), state="ok", match_ratio=0.9
        )
        self.state = "ok"
        return self.last

    def update(self, frame: Any, imu: Any = None) -> Any:
        return self.initialize(frame)


def test_saved_map_hands_each_fix_to_navigation() -> None:
    cloud = np.array([[0, 0, 0], [1, 2, 1]], np.float32)
    nav = FakeNav()
    built: list[Any] = []

    def navigator(nav_map: Any, mount: Any, localizer: Any) -> FakeNav:
        built.append((nav_map.name, localizer))
        return nav

    live = LiveMap(
        MOUNT,
        "office",
        load_map=lambda name: SimpleNamespace(name=name, cloud=cloud),
        localizer=_FakeLocalizer,
        navigator=navigator,
    )
    assert live.nav is nav
    assert built[0][0] == "office" and built[0][1] is live._localizer
    z = np.zeros(1, np.uint8)
    frame = LidarFrame(0.0, 0, np.zeros((1, 3), np.float32), z, z, z, 0.1, 0)
    live.update(frame)
    live.update(frame)
    assert len(nav.followed) == 2
    assert nav.followed[-1].state == "ok"

    # A navigation step that fails stops the drive and keeps the map going.
    def broken(fix: Any, now: float | None = None) -> None:
        raise ValueError("bad path")

    nav.follow = broken  # type: ignore[method-assign]
    nav.goto(["bench"])
    live.update(frame)
    assert live.state == "ok"
    assert nav.cancelled == ["Navigation stopped: bad path"]

    # Fakes for the map or localizer leave navigation off by default.
    plain = LiveMap(
        MOUNT,
        "office",
        load_map=lambda name: SimpleNamespace(name=name, cloud=cloud),
        localizer=_FakeLocalizer,
    )
    assert plain.nav is None


def test_remembered_obstacles_reach_viewers_when_they_change() -> None:
    cloud = np.array([[0, 0, 0], [1, 2, 1]], np.float32)
    nav = FakeNav()
    nav.obstacle_version = 0  # type: ignore[attr-defined]
    cells = np.zeros((0, 2))
    nav.obstacle_cells = lambda: cells  # type: ignore[attr-defined]
    live = LiveMap(
        MOUNT,
        "office",
        load_map=lambda name: SimpleNamespace(name=name, cloud=cloud),
        localizer=_FakeLocalizer,
        navigator=lambda *a: nav,
    )
    hub = LidarHub()
    sent: list[tuple[Any, Any]] = []
    hub._broadcast = lambda message, subs=None, droppable=True: sent.append(  # type: ignore[method-assign]
        (message, subs)
    )
    viewer = SimpleNamespace(map=True, fresh=True, max_points=1000)
    hub._subs = [viewer]  # type: ignore[list-item]

    def obstacles() -> list[dict[str, Any]]:
        out = [
            m for m, _ in sent if isinstance(m, dict) and m.get("type") == "obstacles"
        ]
        sent.clear()
        return out

    # A new viewer gets them with the whole map, even when there are none.
    hub._send_map(live)
    assert [m["cells"] for m in obstacles()] == [[]]
    # Nothing changed: nothing sent.
    hub._send_map(live)
    assert obstacles() == []
    cells = np.array([[1.05, -0.2], [3.15, 0.4]])
    nav.obstacle_version = 1  # type: ignore[attr-defined]
    hub._send_map(live)
    (message,) = obstacles()
    assert message["cells"] == [105, -20, 315, 40]
    assert message["size"] == 0.1
    assert hub._nav_status(live)["obstacles"] == 0  # the fake has no layer


def test_an_updated_map_is_drawn_again_and_finished_when_dropped() -> None:
    # Navigation switched to a kept-up-to-date version of the saved map:
    # every viewer gets the whole new map, and dropping the map lets the
    # session save what it confirmed.
    cloud = np.array([[0, 0, 0], [1, 2, 1]], np.float32)
    nav = FakeNav()
    nav.map_version = 0  # type: ignore[attr-defined]
    finished: list[bool] = []
    nav.finish_map_upkeep = lambda wait=True: finished.append(wait)  # type: ignore[attr-defined]
    live = LiveMap(
        MOUNT,
        "office",
        load_map=lambda name: SimpleNamespace(name=name, cloud=cloud),
        localizer=_FakeLocalizer,
        navigator=lambda *a: nav,
    )
    hub = LidarHub()
    sent: list[tuple[Any, Any]] = []
    hub._broadcast = lambda message, subs=None, droppable=True: sent.append(  # type: ignore[method-assign]
        (message, subs)
    )
    viewer = SimpleNamespace(map=True, fresh=False, max_points=1000)
    hub._subs = [viewer]  # type: ignore[list-item]
    z = np.zeros(1, np.uint8)
    frame = LidarFrame(0.0, 0, np.zeros((1, 3), np.float32), z, z, z, 0.1, 0)
    live.update(frame)
    hub._send_map(live)
    assert not live.take_redraw()
    sent.clear()

    nav.map = SimpleNamespace(cloud=np.array([[3, 1, 0.5]], np.float32))  # type: ignore[attr-defined]
    nav.map_version = 1  # type: ignore[attr-defined]
    live.update(frame)
    assert live.size == 1
    hub._send_map(live)
    whole = [m for m, _ in sent if isinstance(m, bytes) and m.startswith(b"LDM1")]
    assert len(whole) == 1
    _, replace, pts = decode_map_chunk(whole[0])
    assert replace and len(pts) == 1
    np.testing.assert_allclose(pts[0], [3.0, 1.0, 0.5], atol=0.04)

    hub._map = live
    hub._close_map()
    assert hub._map is None and finished == [False]


def test_status_reports_map_changes_and_undoes_them(hub: LidarHub) -> None:
    nav = FakeNav()
    last = {"time": 5.0, "kind": "update", "added": 40, "removed": 36}
    upkeep = {
        "recording": True,
        "pending": {"added": 2, "removed": 0},
        "last": {**last, "backup": "x", "canUndo": True},
        "busy": False,
        "error": None,
    }
    base = nav.status

    def status() -> Any:
        st = base()
        st.map_upkeep = upkeep
        return st

    nav.status = status  # type: ignore[method-assign]
    undone: list[bool] = []

    def undo() -> None:
        if undone:
            raise RuntimeError("There is no map change to undo.")
        undone.append(True)

    nav.undo_map_change = undo  # type: ignore[attr-defined]
    _with_nav(hub, nav)
    assert hub._nav_status(hub._map)["mapUpkeep"] == {
        "recording": True,
        "pending": {"added": 2, "removed": 0},
        "last": {**last, "canUndo": True},
        "busy": False,
        "error": None,
    }
    replies: list[dict[str, Any]] = []
    message = {"type": "nav-undo-map-change"}
    assert hub._nav.handle(hub._map, message, replies.append)
    assert undone == [True] and replies == []
    hub._nav.handle(hub._map, message, replies.append)
    assert replies[-1]["message"] == "There is no map change to undo."
    # Off: no map upkeep in the status.
    nav.status = base  # type: ignore[method-assign]
    assert hub._nav_status(hub._map)["mapUpkeep"] is None
