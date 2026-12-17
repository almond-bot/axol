"""Navigation requests from the control panel and the headset (serve/nav_api.py)."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import pytest

from almond_axol.jog.session import JogError
from almond_axol.nav.geometry import Pose2D
from almond_axol.nav.session import Preview, RouteStop
from almond_axol.nav.waypoints import NavWaypoints
from almond_axol.serve import lidar_link, nav_api
from almond_axol.serve.lidar_link import LidarHub
from almond_axol.serve.nav_api import (
    ARMS_MOVED,
    ARMS_MOVING,
    MAX_TARGETS,
    NO_MAP,
    NO_SESSION,
    NavApi,
    _MapAutopilot,
    localization,
    parse_target,
    parse_targets,
)


class FakeNav:
    """The parts of NavSession the API uses."""

    def __init__(self, state: str = "idle", pose: Pose2D | None = Pose2D(1, 1, 0)):
        self.state = state
        self.pose = pose
        self.localization = "ok"
        self.match_ratio = 0.874
        self.goals: list[Any] = []
        self.loop = False
        self.cancelled: list[str] = []
        self.path: list[tuple[float, float]] = []
        self.route: list[RouteStop] = []
        self.stop = 0
        self.eta: float | None = None
        self.blocked_at: tuple[float, float] | None = None
        self.waited: float | None = None
        self.waypoints = NavWaypoints("office")
        self.waypoints.set("bench", Pose2D(3.0, 1.0, 0.5))
        self.waypoints.set("dock", Pose2D(0.0, 0.0, 0.0))
        self.waypoints.save = lambda: None  # type: ignore[method-assign]
        self.poses: list[Pose2D] = []
        self.previews: list[tuple[Any, Any]] = []
        self.preview_result = Preview(True, [(1.0, 1.0), (2.0, 1.0)], 1.0, 4.04, None)
        self.cleared = 0
        self.retried = 0
        self.can_retry = True
        self.base_speed: tuple[float, float] | None = None
        self.obstacles: list[Any] = []
        self.obstacle_version = 0

    @property
    def navigating(self) -> bool:
        return bool(self.goals)

    def set_base_speed(self, linear: float, angular: float) -> None:
        self.base_speed = (linear, angular)

    def status(self) -> Any:
        return SimpleNamespace(
            state=self.state,
            message="Ready.",
            pose=self.pose,
            localization=self.localization,
            match_ratio=self.match_ratio,
            goal=None,
            remaining=1.234,
            path=self.path,
            route=self.route,
            stop=self.stop,
            loop=self.loop,
            eta=self.eta,
            blocked_at=self.blocked_at,
            waited=self.waited,
        )

    def goto(
        self, targets: list[Any], loop: bool = False, tolerance: float | None = None
    ) -> None:
        self.goals = list(targets)
        self.loop = loop
        self.tolerance = tolerance

    def cancel(self, message: str = "Stopped.") -> None:
        self.goals = []
        self.cancelled.append(message)

    def retry(self) -> bool:
        self.retried += 1
        return self.can_retry

    def add_waypoint(self, name: str, pose: Pose2D | None = None) -> Pose2D:
        if pose is None:
            if self.pose is None:
                raise RuntimeError("The robot isn't on the map.")
            pose = self.pose
        elif pose.x > 50:
            raise ValueError("That spot is outside the map.")
        self.waypoints.set(name, pose)
        return pose

    def update_waypoint(
        self, name: str, new_name: str | None = None, pose: Pose2D | None = None
    ) -> Pose2D:
        if pose is not None and pose.x > 50:
            raise ValueError("That spot is outside the map.")
        return self.waypoints.update(name, new_name=new_name, pose=pose).pose

    def delete_waypoint(self, name: str) -> None:
        self.waypoints.remove(name)

    def set_pose(self, pose: Pose2D) -> None:
        self.poses.append(pose)

    def clear_obstacles(self) -> None:
        self.cleared += 1

    def preview(self, target: Any, start: Any = None) -> Preview:
        if target == "boom":
            raise RuntimeError("planner broke")
        if isinstance(target, str):
            self.waypoints.get(target)
        self.previews.append((target, start))
        return self.preview_result

    def drive_command(self, now: float) -> tuple[float, float, float] | None:
        return (0.1, 0.0, 0.0) if self.goals else None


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


class Harness:
    def __init__(self, nav: FakeNav | None = None, session: Any = None) -> None:
        self.nav = nav
        self.session = session
        self.api = NavApi(lambda: self.session, run_preview=lambda work: work())
        self.replies: list[dict[str, Any]] = []

    @property
    def live(self) -> Any:
        return SimpleNamespace(nav=self.nav)

    def send(self, message: dict[str, Any]) -> bool:
        return self.api.handle(self.live, message, self.replies.append)

    def errors(self) -> list[str]:
        out = [r["message"] for r in self.replies if r["type"] == "nav-error"]
        self.replies.clear()
        return out


@pytest.fixture
def h() -> Harness:
    return Harness(FakeNav(), FakeSession())


# -- parsing -----------------------------------------------------------------


def test_targets_parse_new_and_older_forms() -> None:
    assert parse_target({"waypoint": "bench"}).waypoint == "bench"
    t = parse_target({"x": 1, "y": 2.5})
    assert (t.waypoint, t.x, t.y, t.yaw) == (None, 1.0, 2.5, None)
    assert parse_target({"x": 1, "y": 2, "yaw": 0.5}).yaw == 0.5
    # Older forms: on the message itself.
    assert [t.waypoint for t in parse_targets({"waypoint": "dock"})] == ["dock"]
    assert parse_targets({"x": 3, "y": 4})[0].x == 3.0
    assert len(parse_targets({"targets": [{"waypoint": "a"}, {"x": 0, "y": 0}]})) == 2
    for bad in (
        None,
        [],
        {"waypoint": ""},
        {"waypoint": 3},
        {"x": "1", "y": 0},
        {"x": True, "y": 0},
        {"x": float("nan"), "y": 0},
        {"x": 0, "y": 0, "yaw": "north"},
    ):
        with pytest.raises(ValueError):
            parse_target(bad)
    with pytest.raises(ValueError, match="at least one"):
        parse_targets({"targets": []})
    with pytest.raises(ValueError, match="up to"):
        parse_targets({"targets": [{"x": 0, "y": 0}] * (MAX_TARGETS + 1)})


# -- going places --------------------------------------------------------------


def test_goto_needs_a_map_a_session_and_a_fix() -> None:
    h = Harness(None, FakeSession())
    assert h.send({"type": "nav-goto", "x": 1.0, "y": 2.0}) is True
    assert h.api.error == NO_MAP
    assert h.errors() == [NO_MAP]

    h.nav = FakeNav()
    h.session = None
    h.send({"type": "nav-goto", "x": 1.0, "y": 2.0})
    assert h.errors() == [NO_SESSION]

    h.session = FakeSession("Navigation drives the real robot.")
    h.send({"type": "nav-goto", "waypoint": "bench"})
    assert h.errors() == ["Navigation drives the real robot."]
    assert h.nav.goals == []

    h.session = FakeSession()
    for state in ("localizing", "not localized"):
        h.nav.state = state
        h.send({"type": "nav-goto", "waypoint": "bench"})
        assert "isn't on the map" in h.errors()[0]
    assert h.nav.goals == []


def test_a_short_exact_move_says_how_near_counts_as_there(h: Harness) -> None:
    h.send(
        {"type": "nav-goto", "targets": [{"x": 1.0, "y": 0.0}], "tolerance_m": 0.025}
    )
    assert h.nav.tolerance == pytest.approx(0.025)
    # Without one, the drive's own tolerance holds.
    h.send({"type": "nav-goto", "targets": [{"x": 1.0, "y": 0.0}]})
    assert h.nav.tolerance is None
    for bad in (0.0, 0.5, "near", True):
        h.nav.goals = []
        h.send(
            {"type": "nav-goto", "targets": [{"x": 1.0, "y": 0.0}], "tolerance_m": bad}
        )
        assert "tolerance_m" in h.errors()[-1]
        assert h.nav.goals == []


def test_goto_older_forms_still_drive(h: Harness) -> None:
    h.send({"type": "nav-goto", "x": 1.0, "y": 3.0})
    (goal,) = h.nav.goals
    assert (goal.x, goal.y) == (1.0, 3.0)
    # Faces the way it travels from where the robot is.
    assert goal.yaw == pytest.approx(math.pi / 2)
    assert h.api.error is None and h.errors() == []
    assert isinstance(h.session.autopilot, _MapAutopilot)
    assert h.nav.base_speed == (1.8, 4.2)

    h.send({"type": "nav-goto", "waypoint": "bench"})
    assert h.nav.goals == ["bench"] and h.nav.loop is False
    h.send({"type": "nav-goto", "waypoint": "nowhere"})
    assert "nowhere" in h.errors()[0]
    assert h.nav.goals == ["bench"]


def test_goto_a_route_with_headings_and_loop(h: Harness) -> None:
    h.send(
        {
            "type": "nav-goto",
            "targets": [
                {"waypoint": "bench"},
                {"x": 3.0, "y": 4.0},
                {"x": 0.0, "y": 4.0, "yaw": 0.25},
            ],
            "loop": True,
        }
    )
    assert h.errors() == []
    first, second, third = h.nav.goals
    assert first == "bench"
    # A point without a heading faces the way from the stop before it.
    assert (second.x, second.y) == (3.0, 4.0)
    assert second.yaw == pytest.approx(math.pi / 2)
    assert third.yaw == 0.25
    assert h.nav.loop is True

    h.send({"type": "nav-goto", "targets": [{"x": 0, "y": 0}], "loop": "yes"})
    assert h.nav.loop is False
    h.send({"type": "nav-goto", "targets": "bench"})
    assert "at least one" in h.errors()[0]


def test_stop_and_retry(h: Harness) -> None:
    h.send({"type": "nav-goto", "waypoint": "bench"})
    h.send({"type": "nav-stop"})
    assert h.nav.cancelled == ["Stopped."]
    assert h.errors() == []

    h.send({"type": "nav-retry"})
    assert h.nav.retried == 1 and h.errors() == []
    assert h.session.autopilot.nav is h.nav

    h.nav.can_retry = False
    h.send({"type": "nav-retry"})
    assert "no drive to retry" in h.errors()[0]

    h.session = None
    h.send({"type": "nav-retry"})
    assert h.errors() == [NO_SESSION]
    h.session = FakeSession()
    h.nav.state = "not localized"
    h.send({"type": "nav-retry"})
    assert "isn't on the map" in h.errors()[0]


# -- previews ----------------------------------------------------------------


def test_preview_replies_only_to_the_asker_and_never_drives(h: Harness) -> None:
    h.api.error = "an older problem"
    assert h.send(
        {"type": "nav-preview", "seq": 7, "target": {"waypoint": "bench"}}
    ) is (False)
    (reply,) = h.replies
    assert reply == {
        "type": "nav-preview",
        "seq": 7,
        "ok": True,
        "path": [[1.0, 1.0], [2.0, 1.0]],
        "length": 1.0,
        "eta": 4.0,
        "message": None,
    }
    assert h.nav.goals == []
    # A preview leaves the shared status alone.
    assert h.api.error == "an older problem"

    h.replies.clear()
    h.send({"type": "nav-preview", "seq": 8, "target": {"x": 1.0, "y": 3.0}})
    target, start = h.nav.previews[-1]
    assert (target.x, target.y) == (1.0, 3.0)
    assert target.yaw == pytest.approx(math.pi / 2)
    assert start is None

    h.send(
        {
            "type": "nav-preview",
            "seq": 9,
            "target": {"waypoint": "dock"},
            "from": {"waypoint": "bench"},
        }
    )
    assert h.nav.previews[-1] == ("dock", "bench")


def test_preview_thins_long_paths_and_says_why_it_cant(h: Harness) -> None:
    path = [(i * 0.01, 0.0) for i in range(2001)]
    h.nav.preview_result = Preview(True, path, 20.0, 80.0, "Remembered obstacles.")
    h.send({"type": "nav-preview", "seq": "a", "target": {"waypoint": "bench"}})
    reply = h.replies.pop()
    assert len(reply["path"]) <= nav_api.PATH_POINTS + 1
    assert reply["path"][-1] == [20.0, 0.0]
    assert reply["message"] == "Remembered obstacles."

    h.nav.preview_result = Preview(False, [], 0.0, None, "Can't reach bench: blocked.")
    h.send({"type": "nav-preview", "seq": 1, "target": {"waypoint": "bench"}})
    assert h.replies.pop() == {
        "type": "nav-preview",
        "seq": 1,
        "ok": False,
        "path": [],
        "length": 0.0,
        "eta": None,
        "message": "Can't reach bench: blocked.",
    }

    for target, expect in (
        ({"waypoint": "nowhere"}, "nowhere"),
        ({"x": "no"}, "isn't on the map"),
        ({"waypoint": "boom"}, "Couldn't plan a path"),
    ):
        h.send({"type": "nav-preview", "seq": 2, "target": target})
        reply = h.replies.pop()
        assert reply["ok"] is False and expect in reply["message"]

    # A bad seq comes back as None.
    h.send({"type": "nav-preview", "seq": {"x": 1}, "target": {"waypoint": "bench"}})
    assert h.replies.pop()["seq"] is None

    h.nav = None
    h.send({"type": "nav-preview", "seq": 3, "target": {"waypoint": "bench"}})
    assert h.replies.pop()["message"] == NO_MAP
    # Nobody to answer: nothing happens.
    assert h.api.handle(h.live, {"type": "nav-preview", "seq": 4}, None) is False


def test_preview_runs_off_the_callers_thread() -> None:
    queued: list[Any] = []
    api = NavApi(lambda: None, run_preview=queued.append)
    replies: list[dict[str, Any]] = []
    nav = FakeNav()
    api.handle(
        SimpleNamespace(nav=nav),
        {"type": "nav-preview", "seq": 1, "target": {"waypoint": "bench"}},
        replies.append,
    )
    assert replies == [] and len(queued) == 1
    queued[0]()
    assert replies[0]["ok"] is True


# -- waypoints -----------------------------------------------------------------


def test_save_waypoint_here_or_at_a_pose(h: Harness) -> None:
    h.send({"type": "nav-save-waypoint", "name": "  here "})
    assert h.nav.waypoints.get("here").pose == Pose2D(1, 1, 0)
    h.send({"type": "nav-save-waypoint", "name": "Waypoint 1", "x": 2.0, "y": 3.0})
    assert h.nav.waypoints.get("Waypoint 1").pose == Pose2D(2.0, 3.0, 0.0)
    h.send({"type": "nav-save-waypoint", "name": "door", "x": 2, "y": 3, "yaw": 1.5})
    assert h.nav.waypoints.get("door").yaw == 1.5
    assert h.errors() == []

    for message, expect in (
        ({"name": ""}, "Name the waypoint first."),
        ({"name": "a", "x": 1.0}, "isn't on the map"),
        ({"name": "a", "x": 1.0, "y": 2.0, "yaw": None}, "heading"),
        ({"name": "a", "x": 99.0, "y": 0.0}, "outside the map"),
        ({"name": " bad/name", "x": 1.0, "y": 0.0}, "can't be empty"),
    ):
        h.send({"type": "nav-save-waypoint", **message})
        assert expect in h.errors()[0]
    h.nav.pose = None
    h.send({"type": "nav-save-waypoint", "name": "lost"})
    assert "isn't on the map" in h.errors()[0]


def test_update_waypoint_renames_and_moves(h: Harness) -> None:
    h.send({"type": "nav-update-waypoint", "name": "bench", "newName": "workbench"})
    assert h.nav.waypoints.names() == ["workbench", "dock"]
    h.send({"type": "nav-update-waypoint", "name": "workbench", "x": 4.0})
    # Fields not sent keep their values.
    assert h.nav.waypoints.get("workbench").pose == Pose2D(4.0, 1.0, 0.5)
    h.send({"type": "nav-update-waypoint", "name": "workbench", "yaw": -1.0})
    assert h.nav.waypoints.get("workbench").yaw == -1.0
    # Nothing to change.
    h.send({"type": "nav-update-waypoint", "name": "workbench"})
    assert h.errors() == []

    for message, expect in (
        ({"name": ""}, "Pick a waypoint first."),
        ({"name": "workbench", "newName": "  "}, "Name the waypoint first."),
        ({"name": "nowhere", "newName": "x"}, "nowhere"),
        ({"name": "workbench", "newName": "dock"}, "already a waypoint named dock"),
        ({"name": "workbench", "x": "far"}, "isn't on the map"),
        ({"name": "workbench", "x": 99.0}, "outside the map"),
    ):
        h.send({"type": "nav-update-waypoint", **message})
        assert expect in h.errors()[0]


def test_delete_waypoint_and_undo_by_saving_again(h: Harness) -> None:
    old = h.nav.waypoints.get("bench").to_json()
    h.send({"type": "nav-delete-waypoint", "name": "bench"})
    assert h.nav.waypoints.names() == ["dock"]
    h.send({"type": "nav-delete-waypoint", "name": "bench"})
    assert "bench" in h.errors()[0]
    h.send({"type": "nav-save-waypoint", **old})
    assert h.nav.waypoints.get("bench").pose == Pose2D(3.0, 1.0, 0.5)


# -- finding the robot, obstacles ------------------------------------------


def test_set_pose(h: Harness) -> None:
    h.send({"type": "nav-set-pose", "x": 2.0, "y": 1.0, "yaw": 0.5})
    assert h.nav.poses == [Pose2D(2.0, 1.0, 0.5)]
    assert h.errors() == []
    h.send({"type": "nav-set-pose", "x": 2.0, "y": 1.0})
    assert "drag the way it faces" in h.errors()[0]
    h.send({"type": "nav-goto", "waypoint": "bench"})
    h.send({"type": "nav-set-pose", "x": 2.0, "y": 1.0, "yaw": 0.5})
    assert h.errors() == ["Stop the robot first, then set its position."]
    assert len(h.nav.poses) == 1


def test_clear_obstacles(h: Harness) -> None:
    assert h.send({"type": "nav-clear-obstacles"}) is True
    assert h.nav.cleared == 1 and h.errors() == []


def test_find_arms_the_drive_only_while_the_robot_is_off_the_map() -> None:
    nav = FakeNav("not localized", None)
    found: list[int] = []
    nav.find = lambda: found.append(1)  # type: ignore[attr-defined]
    nav.finding = False  # type: ignore[attr-defined]
    h = Harness(nav, FakeSession())
    assert h.send({"type": "nav-find"}) is True
    assert h.errors() == []
    assert found == [1]
    # It turns through the drive session, which the operator can take back.
    pilot = h.session.autopilot
    assert pilot is not None and pilot.nav is nav
    nav.finding = True  # type: ignore[attr-defined]
    pilot.take_over("Stopped: you took over the controls.")
    assert nav.cancelled == ["Stopped: you took over the controls."]
    # Without a drive session it can't turn.
    h.session = None
    h.send({"type": "nav-find"})
    assert h.errors() == [NO_SESSION]
    # On the map already: nothing to do.
    on_map = Harness(FakeNav(), FakeSession())
    on_map.nav.find = lambda: found.append(2)  # type: ignore[attr-defined]
    on_map.send({"type": "nav-find"})
    assert found == [1] and on_map.session.autopilot is None


def test_finding_the_robot_keeps_off_while_the_arms_move() -> None:
    nav = FakeNav("not localized", None)
    found: list[int] = []
    nav.find = lambda: found.append(1)  # type: ignore[attr-defined]
    nav.finding = False  # type: ignore[attr-defined]
    session = FakeSession()
    moving = [True]
    session.arms_moving = lambda: moving[0]  # type: ignore[attr-defined]
    h = Harness(nav, session)
    # It doesn't start while an arm move runs.
    h.send({"type": "nav-find"})
    assert h.errors() == [ARMS_MOVING]
    assert found == [] and session.autopilot is None
    moving[0] = False
    h.send({"type": "nav-find"})
    assert found == [1]
    pilot = session.autopilot
    nav.finding = True  # type: ignore[attr-defined]
    nav.goals = [1]
    assert pilot.base_command(0.0) == (0.1, 0.0, 0.0)
    # An arm move starts: it stops at once.
    moving[0] = True
    assert pilot.base_command(0.1) is None
    assert nav.cancelled == [ARMS_MOVED]


def test_unknown_requests_get_an_error_but_leave_the_status() -> None:
    h = Harness(FakeNav(), FakeSession())
    h.api.error = "kept"
    assert h.send({"type": "nav-fly"}) is False
    assert h.replies == [
        {
            "type": "nav-error",
            "request": "nav-fly",
            "message": "The robot can't do that. Update Axol on the robot.",
        }
    ]
    assert h.api.error == "kept"
    # Without anyone to reply to, errors still reach the shared status.
    assert h.api.handle(h.live, {"type": "nav-goto", "waypoint": "x"}, None) is True
    assert "x" in h.api.error


# -- status ------------------------------------------------------------------


def test_status_carries_route_progress_and_blocking(h: Harness) -> None:
    nav = h.nav
    nav.route = [
        RouteStop("bench", Pose2D(3.0, 1.0, 0.5)),
        RouteStop(None, Pose2D(1.23456, -2.0, 0.0)),
    ]
    nav.stop, nav.loop, nav.eta = 1, True, 12.34
    nav.blocked_at, nav.waited = (2.12345, 1.0), 4.56
    nav.obstacles = [1, 2, 3]
    info = h.api.status(h.live)
    assert info is not None
    assert info["queue"] == [
        {"name": "bench", "x": 3.0, "y": 1.0},
        {"name": None, "x": 1.235, "y": -2.0},
    ]
    assert (info["stop"], info["loop"], info["eta"]) == (1, True, 12.3)
    assert info["blockedAt"] == [2.123, 1.0]
    assert info["waited"] == 4.6
    assert info["localization"] == {"state": "ok", "match": 0.874}
    assert info["obstacles"] == 3
    assert info["driveBlocker"] is None
    assert info["waypoints"][0] == {"name": "bench", "x": 3.0, "y": 1.0, "yaw": 0.5}
    assert info["remaining"] == 1.23
    assert info["error"] is None

    nav.route, nav.blocked_at, nav.waited, nav.eta = [], None, None, None
    info = h.api.status(h.live)
    assert (info["queue"], info["blockedAt"], info["waited"], info["eta"]) == (
        [],
        None,
        None,
        None,
    )
    h.session = None
    assert h.api.status(h.live)["driveBlocker"] == NO_SESSION
    assert h.api.status(SimpleNamespace(nav=None)) is None


@pytest.mark.parametrize(
    ("state", "loc", "expect"),
    [
        ("idle", "ok", "ok"),
        ("driving", "weak", "ok"),
        ("localizing", "localizing", "searching"),
        ("not localized", "weak", "searching"),
        ("not localized", "lost", "lost"),
        ("idle", "lost", "lost"),
    ],
)
def test_localization_in_plain_states(state: str, loc: str, expect: str) -> None:
    st = SimpleNamespace(state=state, localization=loc, match_ratio=0.9)
    # How well it matches shows only for a robot found on the map.
    match = 0.9 if expect == "ok" else None
    assert localization(st) == {"state": expect, "match": match}
    # Under the bar for a match there is no number to show.
    st.match_ratio = 0.79
    assert localization(st) == {"state": expect, "match": None}


def test_changed_notices_stops_and_blocking(h: Harness) -> None:
    live = h.live
    assert h.api.changed(live)
    assert not h.api.changed(live)
    h.nav.stop = 1
    assert h.api.changed(live)
    h.nav.blocked_at = (1.0, 1.0)
    assert h.api.changed(live)
    assert not h.api.changed(live)
    h.nav.localization = "lost"
    assert h.api.changed(live)
    assert not h.api.changed(SimpleNamespace(nav=None))


def test_drop_lets_go_of_the_session(h: Harness) -> None:
    h.send({"type": "nav-goto", "waypoint": "bench"})
    autopilot = h.session.autopilot
    h.api.error = "something"
    h.api.drop("Stopped: the map changed.")
    assert h.nav.cancelled == ["Stopped: the map changed."]
    assert h.session.cleared == [autopilot]
    assert h.api.autopilot is None and h.api.error is None
    h.api.drop("again")  # nothing to drop


# -- through the lidar hub -----------------------------------------------------


def test_hub_sends_replies_only_to_the_viewer_that_asked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hub = LidarHub()
    hub._nav._run_preview = lambda work: work()  # type: ignore[method-assign]
    sent: list[tuple[Any, Any]] = []
    hub._broadcast = lambda message, subs=None, droppable=True: sent.append(  # type: ignore[method-assign]
        (message, subs)
    )
    nav = FakeNav()
    hub._map = SimpleNamespace(nav=nav)  # type: ignore[assignment]
    monkeypatch.setattr(lidar_link, "_jog_session", lambda: FakeSession())
    asker = SimpleNamespace(name="asker")

    hub.command(
        {"type": "nav-preview", "seq": 5, "target": {"waypoint": "bench"}}, asker
    )  # type: ignore[arg-type]
    ((reply, subs),) = sent
    assert reply["type"] == "nav-preview" and reply["seq"] == 5
    assert subs == [asker]

    sent.clear()
    hub.command({"type": "nav-goto", "waypoint": "nowhere"}, asker)  # type: ignore[arg-type]
    (error, to), (status, everyone) = sent
    assert error["type"] == "nav-error" and to == [asker]
    assert status["type"] == "status" and everyone is None

    sent.clear()
    hub.command({"type": "nav-goto", "waypoint": "bench"})
    ((status, everyone),) = sent
    assert status["type"] == "status"
    assert nav.goals == ["bench"]
