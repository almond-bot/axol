"""Update map with a tour: the lidar hub starts it, reports it and stops it."""

from __future__ import annotations

import os
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from almond_axol.nav.geometry import Pose2D
from almond_axol.nav.mapping import FREE, OCCUPIED, Map
from almond_axol.nav.sim import SimBase, SimLidar, office_world
from almond_axol.nav.tour import MapTour, TourConfig
from almond_axol.serve import lidar_link, nav_api
from almond_axol.serve.lidar_link import LidarHub
from almond_axol.serve.lidar_map import LiveMap
from almond_axol.serve.nav_api import NavApi
from tests.test_nav import MOUNT, _truth_fix, _truth_session
from tests.test_serve_lidar_nav import FakeNav, FakeSession

START = Pose2D(1.5, 3.5, 0.0)


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: ANN001
    # Resolved: the map files' safe writes refuse a symlinked temp folder.
    monkeypatch.setenv("ALMOND_HOME", os.path.realpath(tmp_path))


class _Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


def _in_place(work):  # noqa: ANN001, ANN202
    work()


class _Updating:
    """Stands in for the live map while it updates a saved map."""

    def __init__(self, nav: Any, updating: bool = True) -> None:
        self.nav = nav
        self.updating = updating
        self.tour: Any = None
        self.can_save = True
        self.saved: list[str] = []

    def summary(self) -> dict:
        return {"state": "updating", "points": 0, "distance": 0.0, "full": False}

    def save(self, name: str) -> None:
        self.saved.append(name)


def _hub(
    monkeypatch: pytest.MonkeyPatch, session: Any, clock: _Clock | None = None
) -> LidarHub:
    hub = LidarHub()
    hub._broadcast = lambda *a, **k: None  # type: ignore[method-assign]
    hub._map_thread = SimpleNamespace(is_alive=lambda: True)  # type: ignore[assignment]
    monkeypatch.setattr(lidar_link, "_jog_session", lambda: session)
    hub._nav = NavApi(
        lambda: lidar_link._jog_session(),
        make_tour=lambda nav: MapTour(nav, run=_in_place),
        clock=clock or _Clock(),
    )
    hub._map_source = "office"
    # Driving on the saved map, on it.
    hub._map = _Updating(FakeNav(), updating=False)  # type: ignore[assignment]
    return hub


def _tour(hub: LidarHub) -> dict | None:
    status = hub._map_status()
    assert status is not None
    return status["nav"]["tour"]


@pytest.mark.parametrize(
    ("session", "pose", "why"),
    [
        (None, Pose2D(1, 1, 0), nav_api.TOUR_NO_SESSION),
        (
            FakeSession("Jelly's wheels aren't connected, so the robot can't drive."),
            Pose2D(1, 1, 0),
            "Jelly's wheels aren't connected, so the robot can't drive.",
        ),
        (FakeSession(), None, nav_api.TOUR_NOT_ON_MAP),
    ],
)
def test_update_opens_for_driving_by_hand_when_the_tour_cant_start(
    monkeypatch: pytest.MonkeyPatch, session: Any, pose: Any, why: str
) -> None:
    hub = _hub(monkeypatch, session)
    hub._map.nav.pose = pose  # type: ignore[union-attr]
    hub.command({"type": "update-map", "update": True, "tour": True})
    # The update opens anyway.
    assert hub._map_update and hub._map_rebuild
    session_nav, _ = _truth_session()
    hub._map = _Updating(session_nav)  # type: ignore[assignment]
    assert hub._nav.step_tour(hub._map) is False
    tour = _tour(hub)
    assert tour["state"] == "unavailable" and tour["message"] == why
    assert hub._map_status()["canSave"]
    # Cancelling the update forgets it.
    hub.command({"type": "update-map", "update": False})
    hub._map = _Updating(FakeNav(), updating=False)  # type: ignore[assignment]
    assert _tour(hub) is None


def test_update_without_a_tour_shows_none(monkeypatch: pytest.MonkeyPatch) -> None:
    hub = _hub(monkeypatch, FakeSession())
    hub.command({"type": "update-map", "update": True})
    nav, _ = _truth_session()
    hub._map = _Updating(nav)  # type: ignore[assignment]
    assert hub._nav.step_tour(hub._map) is False
    assert _tour(hub) is None
    assert hub._map.tour is None


def test_tour_waits_for_the_update_to_find_the_robot_then_gives_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _Clock()
    hub = _hub(monkeypatch, FakeSession(), clock)
    hub.command({"type": "update-map", "update": True, "tour": True})
    nav, _ = _truth_session()  # not on the map yet
    hub._map = _Updating(nav)  # type: ignore[assignment]
    assert hub._nav.step_tour(hub._map) is False
    assert _tour(hub)["state"] == "waiting"
    clock.t = nav_api.TOUR_FIND_S + 1.0
    assert hub._nav.step_tour(hub._map) is True
    tour = _tour(hub)
    assert tour["state"] == "unavailable"
    assert tour["message"] == nav_api.TOUR_NOT_FOUND
    assert hub._map.tour is None


def test_tour_starts_once_found_and_stop_leaves_the_update_open(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = FakeSession()
    hub = _hub(monkeypatch, session)
    hub.command({"type": "update-map", "update": True, "tour": True})
    nav, _ = _truth_session()
    lidar = SimLidar(office_world(), MOUNT, points_per_frame=3000, seed=41)
    live = _Updating(nav)
    hub._map = live  # type: ignore[assignment]
    nav.follow(_truth_fix(lidar, START, 0.0), now=0.0)
    assert hub._nav.step_tour(live) is True
    tour = live.tour
    assert tour is not None and tour.state == "planning"
    # The map's navigation now steers the base, and taking over ends the tour.
    assert session.autopilot is hub._nav.autopilot
    assert session.autopilot.tour is tour
    assert hub._nav.changed(live)
    tour.step()
    assert tour.state == "driving" and nav.navigating
    status = _tour(hub)
    assert status["state"] == "driving" and status["total"] >= 2
    assert status["next"] == 0 and len(status["viewpoints"]) == status["total"]

    # Stop tour: the robot stops, the update stays open to drive by hand.
    hub.command({"type": "nav-tour-stop"})
    assert tour.state == "stopped" and not nav.navigating
    assert hub._map_update
    assert hub._map_status()["canSave"]
    assert _tour(hub)["state"] == "stopped"
    assert _tour(hub)["message"] == "Tour stopped."
    assert _tour(hub)["onRoute"] is True
    # Still at the start: nothing to drive back to.
    assert _tour(hub)["canReturn"] is False
    hub.command({"type": "nav-tour-return"})
    assert hub._nav.error == nav_api.TOUR_NO_RETURN
    # Away from it: Return to start drives back, and the operator can stop it.
    nav.follow(_truth_fix(lidar, Pose2D(3.0, 3.5, 0.0), 1.0), now=1.0)
    assert _tour(hub)["canReturn"] is True
    hub.command({"type": "nav-tour-return"})
    assert hub._nav.error is None
    assert tour.state == "returning" and nav.navigating
    assert _tour(hub)["state"] == "returning"
    assert session.autopilot.tour is tour
    session.autopilot.take_over("Stopped: you took over the controls.")
    assert tour.state == "stopped" and not nav.navigating
    nav.follow(_truth_fix(lidar, START, 2.0), now=2.0)

    # Start tour again, then the operator drives: the tour yields.
    hub.command({"type": "nav-tour-start"})
    assert hub._nav.error is None
    again = live.tour
    assert again is not tour and again.active
    again.step()
    assert nav.navigating
    session.autopilot.take_over("Stopped: you took over the controls.")
    assert again.state == "stopped"
    assert _tour(hub)["message"] == "Stopped: you took over the controls."
    assert not nav.navigating

    # Stop on the Navigate tab ends a tour too, and so does a picked goal.
    hub.command({"type": "nav-tour-start"})
    live.tour.step()
    hub.command({"type": "nav-stop"})
    assert live.tour.state == "stopped" and not nav.navigating
    hub.command({"type": "nav-tour-start"})
    hub.command({"type": "nav-goto", "x": 2.5, "y": 3.5})
    assert live.tour.state == "stopped"
    assert live.tour.message == "Tour stopped: you picked a place to go."
    assert nav.navigating  # to the picked goal

    # Setting the position doesn't apply while updating.
    hub.command({"type": "nav-set-pose", "x": 1.0, "y": 1.0, "yaw": 0.0})
    assert "Cancel the update" in hub._nav.error

    # Saving ends the update and the tour's status.
    hub.command({"type": "save-map", "name": "office", "overwrite": True})
    hub._do_save(live)  # type: ignore[arg-type]
    assert live.saved == ["office"] and not hub._map_update


def test_tour_start_needs_an_update(monkeypatch: pytest.MonkeyPatch) -> None:
    hub = _hub(monkeypatch, FakeSession())
    hub.command({"type": "nav-tour-start"})
    assert hub._nav.error == nav_api.TOUR_NOT_UPDATING


def test_take_over_while_waiting_for_the_update(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hub = _hub(monkeypatch, FakeSession())
    hub.command({"type": "update-map", "update": True, "tour": True})
    nav, _ = _truth_session()
    hub._map = _Updating(nav)  # type: ignore[assignment]
    hub.command({"type": "nav-tour-stop"})
    tour = _tour(hub)
    assert tour["state"] == "stopped"
    # Found later: no tour starts.
    lidar = SimLidar(office_world(), MOUNT, points_per_frame=2000, seed=42)
    nav.follow(_truth_fix(lidar, START, 0.0), now=0.0)
    assert hub._nav.step_tour(hub._map) is False
    assert hub._map.tour is None


# -- the whole loop, in the simulated office -------------------------------


def _known(m: Map) -> int:
    return int(np.isin(m.grid.data, (FREE, OCCUPIED)).sum())


def _hall(world_seed: int = 3) -> Map:
    """A map of the first room's middle, driven by hand from START 2 m
    along +x. The map frame is the office's."""
    first = LiveMap(MOUNT, start=START.matrix())
    lidar = SimLidar(office_world(), MOUNT, points_per_frame=4000, seed=world_seed)
    for k in range(40):
        first.update(lidar.scan(Pose2D(START.x + 0.05 * k, START.y, 0.0), k * 0.1))
    first.save("hall")
    return Map.load("hall")


def _run_update(
    monkeypatch: pytest.MonkeyPatch,
    world,  # noqa: ANN001
    here: Pose2D = Pose2D(START.x + 0.5, START.y, 0.0),
    steps: int = 4000,
):  # noqa: ANN202
    """Press Update map on "hall" with a tour from ``here``, and drive the
    sim base with what the live map's navigation commands until the tour
    ends. Returns the live map, the nav API, the base, the trail it drove
    and the tour states the control panel saw."""
    from almond_axol.nav import session as nav_session

    clock = _Clock()
    monkeypatch.setattr(nav_session, "time", SimpleNamespace(monotonic=clock))
    session = FakeSession()
    # The sim base's top speeds, so commands come out at the speeds asked for.
    session.base_speed = lambda: (0.7, 1.5)  # type: ignore[method-assign]
    api = NavApi(
        lambda: session,
        make_tour=lambda nav: MapTour(nav, TourConfig(sight_range=4.0), run=_in_place),
        clock=clock,
    )
    # Update map, pressed while the robot drives on the saved map.
    api.request_tour(_Updating(FakeNav(), updating=False))
    live = LiveMap(MOUNT, "hall", update=True, guess=here)
    assert live.nav is not None and live.nav.upkeep is None
    base = SimBase(here)
    lidar = SimLidar(world, MOUNT, points_per_frame=4000, seed=5)
    trail = []
    states = set()
    for k in range(steps):
        clock.t = k * 0.1
        live.update(lidar.scan(base.pose, clock.t))
        api.step_tour(live)
        if live.tour is not None:
            states.add(api.status(live)["tour"]["state"])
            if not live.tour.active:
                break
        cmd = live.nav.drive_command(clock.t) or (0.0, 0.0, 0.0)
        base.set_command(*cmd)
        for _ in range(4):
            base.step(0.025)
        trail.append((base.pose.x, base.pose.y))
    tour = live.tour
    assert tour is not None, api.status(live)["tour"]
    return live, api, base, np.array(trail), states


def test_tour_keeps_to_the_route_the_map_was_driven_on_and_comes_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("small_gicp")
    from almond_axol.nav.mapping import BY_HAND, BY_ROBOT

    before = _hall()
    route = before.route()
    assert len(route) >= 30
    assert (before.sources() == BY_HAND).all()
    # The room beyond the doorway is off the route: a tour of the whole map
    # goes there (see the next test), this one mustn't.
    here = Pose2D(START.x, START.y, 0.0)
    live, api, base, trail, states = _run_update(monkeypatch, office_world(), here)
    tour = live.tour
    assert tour.state == "done", tour.message
    assert tour.on_route
    st = tour.status()
    assert st["total"] >= 1 and st["done"] >= 1
    assert "returning" in states
    assert tour.message.endswith("Back at the start.")
    # Back where it started.
    assert np.hypot(base.pose.x - here.x, base.pose.y - here.y) < 0.4
    # Every viewpoint and every place it drove is near the route.
    for x, y in tour.viewpoints:
        assert np.min(np.hypot(route[:, 0] - x, route[:, 1] - y)) < 0.35
    gap = [np.min(np.hypot(route[:, 0] - x, route[:, 1] - y)) for x, y in trail]
    assert max(gap) < tour.config.route_width + 0.15
    # It never went through the doorway, as a tour of the whole map does.
    assert max(trail[:, 0]) < 5.0
    # The planner can use all the floor again.
    assert live.nav.planner.allowed is None
    # The saved map keeps the route: the tour's drive counts as the robot's.
    assert live.state == "updating"
    live.save("hall")
    after = Map.load("hall")
    assert len(after.trajectory) > len(before.trajectory)
    src = after.sources()
    assert (src[: len(before.trajectory)] == BY_HAND).all()
    assert (src[len(before.trajectory) :] == BY_ROBOT).any()
    assert len(after.route()) < len(after.trajectory)


def test_a_map_without_a_route_tours_all_its_floor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("small_gicp")
    before = _hall()
    # As saved by a version that didn't keep where the map was driven.
    before.trajectory = np.zeros((0, 3), np.float32)
    before.trajectory_source = None
    before.save()
    before = Map.load("hall")
    assert len(before.route()) == 0
    # A cart nobody mapped, in the other room.
    world = office_world()
    cart = (7.5, 3.5)
    world.add_box(*cart, 0.5, 0.5, 1.0)
    live, api, base, trail, _ = _run_update(monkeypatch, world)
    tour = live.tour
    assert tour.state == "done", tour.message
    assert not tour.on_route
    assert api.status(live)["tour"]["onRoute"] is False
    st = tour.status()
    assert st["total"] >= 2 and st["done"] >= st["total"] - 1
    # It drove through the doorway into the second room (the inner wall is
    # at x = 5). It needn't go further: the lidar sees that room from there.
    assert max(x for x, _ in trail) > 5.3
    assert live.state == "updating"
    live.save("hall")
    after = Map.load("hall")
    assert _known(after) > _known(before) * 1.2
    near_cart = [
        after.grid.value_at(cart[0] - 0.24 + dx, cart[1] + dy)
        for dx in (-0.05, 0.0, 0.05)
        for dy in (-0.05, 0.0, 0.05)
    ]
    assert OCCUPIED in near_cart
