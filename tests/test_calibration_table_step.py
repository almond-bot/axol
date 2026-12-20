"""The camera calibration's table step: the board placement checked before
the arms move, tours planned with spare views, and each wrist camera's views
counted as they come so a recording never ends short of the checks."""

from __future__ import annotations

import asyncio
import unittest
from types import SimpleNamespace
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from almond_axol.camera_calibration import robot as robot_mod
from almond_axol.camera_calibration.board import Board
from almond_axol.camera_calibration.checks import ProcedureLimits
from almond_axol.camera_calibration.optics import Lens
from almond_axol.camera_calibration.poses import (
    Coverage,
    WristPose,
    _select,
    distinct,
    tilt,
    tilted_views,
)

_SIZE = (0.24, 0.18)
_FLAT = np.diag([1.0, -1.0, -1.0])  # board +z down into the table


def _board(x: float = 0.45, y: float = 0.0, z: float = -0.3, yaw: float = 0.0):
    """A board lying on the table, its centre at (x, y), turned ``yaw``."""
    out = np.eye(4)
    out[:3, :3] = Rotation.from_euler("z", yaw, degrees=True).as_matrix() @ _FLAT
    w, h = _SIZE
    out[:3, 3] = [x, y, z]
    out[:3, 3] -= out[:3, :3] @ np.array([w / 2, h / 2, 0.0])
    return out


def _checks(board, **kw) -> dict[str, bool]:
    return {
        c.label: c.ok
        for c in robot_mod.placement_checks(board, size_m=_SIZE, table_z=-0.3, **kw)
    }


class PlacementChecksTest(unittest.TestCase):
    def test_a_board_not_seen_needs_only_to_be_seen(self) -> None:
        self.assertEqual(_checks(None), {"Board seen": False})

    def test_a_flat_board_on_the_table_passes(self) -> None:
        self.assertEqual(
            _checks(_board()), {"Board seen": True, "Flat on the table": True}
        )

    def test_a_tilted_or_raised_board_is_not_flat(self) -> None:
        tilted = _board()
        tilted[:3, :3] = Rotation.from_euler("x", 15, degrees=True).as_matrix() @ _FLAT
        self.assertFalse(_checks(tilted)["Flat on the table"])
        self.assertFalse(_checks(_board(z=-0.25))["Flat on the table"])

    def test_the_next_place_moves_or_turns_the_board(self) -> None:
        last = _board()
        self.assertFalse(
            _checks(_board(x=0.47), previous=last)["Moved from the last place"]
        )
        self.assertTrue(
            _checks(_board(x=0.51), previous=last)["Moved from the last place"]
        )
        self.assertTrue(
            _checks(_board(yaw=20), previous=last)["Moved from the last place"]
        )

    def test_the_board_stays_near_its_first_place(self) -> None:
        first = _board()
        self.assertTrue(_checks(_board(y=0.12), first=first)["Near the first place"])
        self.assertFalse(_checks(_board(y=0.2), first=first)["Near the first place"])
        self.assertFalse(_checks(_board(yaw=60), first=first)["Near the first place"])


class TableGuideTest(unittest.TestCase):
    def test_the_guide_draws_earlier_places_and_the_area_near_the_first(self) -> None:
        lens = Lens(
            width=1920,
            height=1200,
            k=np.array([[900.0, 0, 960], [0, 900.0, 600], [0, 0, 1]]),
            d=np.zeros(5),
            fisheye=False,
        )
        # The head camera 0.6 m above the board's place, looking straight down.
        head = np.eye(4)
        head[:3, :3] = _FLAT
        head[:3, 3] = [0.45, 0.0, 0.3]
        checks = robot_mod.placement_checks(
            _board(x=0.52),
            size_m=_SIZE,
            table_z=-0.3,
            previous=_board(),
            first=_board(),
        )
        guide = robot_mod.table_guide(
            lens,
            head,
            size_m=_SIZE,
            board=[[0.4, 0.4], [0.6, 0.4], [0.6, 0.6]],
            checks=checks,
            previous=[_board()],
            first=_board(),
        )
        self.assertEqual(guide["kind"], "table")
        self.assertTrue(guide["ready"])
        self.assertEqual(len(guide["previous"]), 1)
        self.assertEqual(len(guide["previous"][0]), 4)
        self.assertEqual(len(guide["zone"]), 24)
        for u, v in guide["previous"][0]:
            self.assertTrue(0 < u < 1 and 0 < v < 1)
        self.assertEqual(
            [c["label"] for c in guide["checks"]],
            [
                "Board seen",
                "Flat on the table",
                "Moved from the last place",
                "Near the first place",
            ],
        )


def _view(i: int, tilt_deg: float = 20.0, x: float = 0.0) -> np.ndarray:
    out = np.eye(4)
    out[:3, :3] = Rotation.from_euler(
        "ZX", [45 * i, tilt_deg], degrees=True
    ).as_matrix()
    out[:3, 3] = [x + 0.1 * i, 0.0, 0.3]
    return out


class WristShortTest(unittest.TestCase):
    def test_says_what_a_camera_lacks(self) -> None:
        cov = Coverage(1920, 1200)
        cov.add(np.array([[100.0, 100.0], [1800.0, 1100.0]]))
        want = robot_mod.ViewTargets(views=5, tilted=2, cells=12)
        seen = [_view(0), _view(0), _view(1, tilt_deg=0.0)]
        short = robot_mod.wrist_short(seen, cov, want)
        self.assertEqual(short, {"views": (2, 5), "tilted": (1, 2), "cells": (2, 12)})
        self.assertEqual(
            robot_mod.short_text(short),
            "2 of 5 different views, 1 of 2 tilted views, 2 of 12 image cells",
        )

    def test_nothing_lacking_is_empty(self) -> None:
        cov = Coverage(1920, 1200)
        cov.add(
            np.array(
                [
                    [x, y]
                    for x in np.linspace(10, 1900, 8)
                    for y in np.linspace(10, 1190, 8)
                ]
            )
        )
        seen = [_view(i) for i in range(6)]
        self.assertEqual(
            robot_mod.wrist_short(seen, cov, robot_mod.ViewTargets(5, 2, 16)), {}
        )


class SelectAgainstSeenTest(unittest.TestCase):
    """Views planned to add to what a camera has: distinct from its views,
    tilted toward sides it lacks."""

    def _candidates(self) -> list[WristPose]:
        pixels = np.array([[960.0, 600.0]])
        return [
            WristPose(
                {"j": float(i)}, np.eye(4), _view(i % 8, x=0.9 * (i // 8)), pixels
            )
            for i in range(16)
        ]

    def test_new_views_are_distinct_from_the_seen_ones(self) -> None:
        candidates = self._candidates()
        seen = [c.camera_in_board for c in candidates[:8]]
        lens = SimpleNamespace(width=1920, height=1200)
        chosen = _select(candidates, 8, lens, seen=seen, tilted=0)
        self.assertEqual(len(chosen), 8)
        both = [*seen, *(c.camera_in_board for c in chosen)]
        self.assertEqual(len(distinct(both)), 16)

    def test_tilted_views_come_from_sides_not_seen(self) -> None:
        candidates = self._candidates()
        seen = [_view(0)]  # one side tilted already
        lens = SimpleNamespace(width=1920, height=1200)
        chosen = _select(candidates, 0, lens, seen=seen, tilted=3)
        self.assertEqual(len(chosen), 3)
        seen_dir = tilt(seen[0])[2]
        for c in chosen:
            d = tilt(c.camera_in_board)[2]
            self.assertGreaterEqual(abs((d - seen_dir + 180) % 360 - 180), 40)
        self.assertEqual(tilted_views([*seen, *(c.camera_in_board for c in chosen)]), 4)


def _table_session(
    reach: dict[str, list[int]],
    *,
    seen_per_view: bool = True,
    limits: ProcedureLimits | None = None,
) -> tuple[Any, list[str], list[str], list[dict]]:
    """A session with stand-ins for the head camera, the arms and planning.
    ``reach[side]``: routes each planning call finds."""
    session = object.__new__(robot_mod.RobotSession)
    asked: list[str] = []
    said: list[str] = []
    planned: list[dict] = []
    views = {"left": 0, "right": 0}

    async def ask(text: str, button: str = "Continue") -> None:
        asked.append(text)

    async def locate():
        return _board(x=0.45 + 0.06 * len(asked))

    async def plan_wrist(side, board, q_now, **kw):
        planned.append({"side": side, **kw})
        return [None] * kw["count"]

    def plan_tour(side, found, current):
        n = reach[side].pop(0) if reach[side] else len(found)
        return [[np.zeros(7)] for _ in range(min(n, len(found)))], 0

    async def follow(side, steps):
        return None

    async def go_raised(side, hold=None):
        return None

    class Wrist:
        def __init__(self, side: str) -> None:
            self.side = side

        def view(self):
            views[self.side] += 1
            n = views[self.side]
            pixels = np.array([[100.0 + 450 * (n % 4), 100.0 + 300 * (n // 4 % 4)]])
            return (pixels, _view(n)) if seen_per_view else None

    session.ask = ask
    session.say = said.append
    session._locate = locate
    session._sides = lambda: ["left", "right"]
    session.arms = SimpleNamespace(
        current=lambda: np.zeros(14), side_q=lambda q, side: np.zeros(7)
    )
    session._plan_wrist = plan_wrist
    session._plan_tour = plan_tour
    session._commanded = lambda side: np.zeros(7)
    session._follow = follow
    session._go_raised = go_raised
    session._check_recording = lambda: None
    session.raised = {"left": np.zeros(7), "right": np.zeros(7)}
    session.plan = robot_mod.RobotPlan()
    session.limits = limits or ProcedureLimits()
    session.board = Board()
    session.web_prompts = False
    session.table_z = None
    session.first_place = None
    session.places = []
    session.wrist = {"left": Wrist("left"), "right": Wrist("right")}
    session.wrist_cov = {s: Coverage(1920, 1200) for s in ("left", "right")}
    session.wrist_seen = {"left": [], "right": []}
    session.wrist_want = robot_mod.ViewTargets(6, 1, 0)
    session.wrist_floor = robot_mod.ViewTargets(4, 0, 0)
    return session, asked, said, planned


class TableStepTest(unittest.TestCase):
    def test_spare_views_stand_in_for_views_left_out(self) -> None:
        # The left arm finds a route to 9 of the 12 views planned for 8.
        session, _asked, said, planned = _table_session({"left": [9], "right": []})
        session.wrist_want = robot_mod.ViewTargets(0, 0, 0)
        phases: list = []
        asyncio.run(session._table_phase(1, 8, phases, last=False))
        self.assertEqual([p["count"] for p in planned], [12, 12])
        self.assertEqual(
            {s: len(v) for s, v in session.wrist_seen.items()}, {"left": 8, "right": 8}
        )
        self.assertFalse(any("Left out" in m for m in said))

    def test_the_last_place_adds_views_until_the_camera_has_enough(self) -> None:
        session, _asked, said, planned = _table_session({"left": [], "right": []})
        phases: list = []
        asyncio.run(session._table_phase(1, 3, phases, last=True))
        # 3 views, then views for the 3 more wanted (with spares).
        self.assertEqual(
            {s: len(v) for s, v in session.wrist_seen.items()}, {"left": 6, "right": 6}
        )
        fills = [p for p in planned if p["seen"]]
        self.assertEqual([p["count"] for p in fills], [5, 5])
        self.assertIn("  left wrist camera: has the views it needs", said)

    def test_a_board_not_moved_is_asked_for_again(self) -> None:
        session, asked, _said, _planned = _table_session({"left": [], "right": []})
        boards = iter([_board(), _board(x=0.46), _board(x=0.52)])

        async def locate():
            return next(boards)

        session._locate = locate
        first = asyncio.run(session._place_board("Lay the board down.", None))
        session.first_place = first
        again = asyncio.run(session._place_board("Move the board.", first))
        np.testing.assert_allclose(again, _board(x=0.52))
        self.assertEqual(len(asked), 3)
        self.assertIn("Move the board at least 5 cm", asked[2])


if __name__ == "__main__":
    unittest.main()


class _HandCamera:
    """A wrist camera the operator moves by hand: each view in ``views`` is
    seen for ``frames`` reads in a row (the arm left still), then the next.
    ``None`` in ``views``: the board isn't seen."""

    def __init__(self, views: list[np.ndarray | None], frames: int = 3) -> None:
        self.script = [v for v in views for _ in range(frames)]

    def view(self):
        pose = self.script.pop(0) if self.script else None
        if pose is None:
            return None
        n = int(round(pose[0, 3] * 10))
        pixels = np.array([[100.0 + 450 * (n % 4), 100.0 + 300 * (n // 4 % 4)]] * 4)
        return pixels, pose


def _hand_session(left_views, *, seen_left: int = 2, timeout_s: float = 10.0):
    session, asked, said, _planned = _table_session({"left": [], "right": []})
    session.wrist_seen = {
        "left": [_view(i) for i in range(seen_left)],
        "right": [_view(i) for i in range(6)],
    }
    session.wrist["left"] = _HandCamera(left_views)
    session.wrist_lens = {"left": SimpleNamespace(width=1920, height=1200)}
    session.plan = robot_mod.RobotPlan(hand_timeout_s=timeout_s)
    guides: list = []
    lifted: list[str] = []
    floated: list[bool] = []

    async def gravity(done):
        floated.append(True)
        await done.wait()

    async def float_arms(text, button, then_hold=True):
        lifted.append(text)

    session._gravity = gravity
    session.float_arms = float_arms
    session._show_guide = guides.append
    session._clear = lambda side, q: True
    session._raise = lambda side, q: q
    return session, asked, said, guides, lifted, floated


class GuideByHandTest(unittest.TestCase):
    def setUp(self) -> None:
        # A view counts after a short hold here, not 0.8 s.
        self._hold = robot_mod._HAND_HOLD_S
        robot_mod._HAND_HOLD_S = 0.05

    def tearDown(self) -> None:
        robot_mod._HAND_HOLD_S = self._hold

    def test_a_short_camera_is_guided_until_it_has_what_the_recording_wants(
        self,
    ) -> None:
        # Holding view 2 again adds nothing; views 3 to 5 are new.
        views = [_view(i) for i in (2, 2, 3, 4, 5, 6, 7)]
        session, asked, said, guides, lifted, floated = _hand_session(views)
        phases: list = []
        asyncio.run(session._guide_short("A", 2, phases))
        self.assertEqual(len(asked), 1)
        self.assertIn("The left arm can't reach enough views", asked[0])
        self.assertEqual(floated, [True])
        self.assertEqual(len(distinct(session.wrist_seen["left"])), 6)
        self.assertIn("  left wrist camera: has the views it needs", said)
        # The views go into the recording as the last placement, left arm.
        self.assertEqual(
            [(p.kind, p.placement, p.arm) for p in phases], [("table", 2, "left")]
        )
        self.assertEqual(len(lifted), 1)
        self.assertIn("Lift the left arm", lifted[0])
        shown = [g for g in guides if g]
        self.assertTrue(
            all(g["kind"] == "wrist" and g["side"] == "left" for g in shown)
        )
        self.assertIn("captured", {g["hold"]["state"] for g in shown})
        self.assertEqual(shown[0]["spots"], [2, 6])
        self.assertIsNone(guides[-1])

    def test_time_up_under_the_limits_stops_the_run(self) -> None:
        session, _asked, _said, guides, lifted, _floated = _hand_session(
            [None] * 20, timeout_s=0.3
        )
        with self.assertRaises(robot_mod.TooFewViews) as stop:
            asyncio.run(session._guide_short("B", 1, []))
        self.assertIn("2 of 4 different views", str(stop.exception))
        self.assertEqual(lifted, [])
        self.assertIsNone(guides[-1])

    def test_time_up_over_the_limits_carries_on(self) -> None:
        # The floor is 4, the recording wants 6: two views are enough here.
        views = [_view(i) for i in (2, 3)] + [None] * 20
        session, _asked, said, _guides, lifted, _floated = _hand_session(
            views, timeout_s=1.0
        )
        asyncio.run(session._guide_short("A", 2, []))
        self.assertIn("  Time is up for the left wrist camera's views.", said)
        self.assertEqual(len(lifted), 1)

    def test_a_camera_over_the_limits_is_not_guided(self) -> None:
        session, asked, _said, _guides, lifted, _floated = _hand_session(
            [], seen_left=4
        )
        asyncio.run(session._guide_short("B", 1, []))
        self.assertEqual(asked, [])
        self.assertEqual(lifted, [])


class WristGuideTest(unittest.TestCase):
    def test_reports_the_camera_like_the_head_guide(self) -> None:
        cov = Coverage(1920, 1200)
        cov.add(np.array([[100.0, 100.0]]))
        want = robot_mod.ViewTargets(6, 2, 12)
        seen = [_view(0, tilt_deg=0.0), _view(1, tilt_deg=0.0)]
        guide = robot_mod.wrist_guide(
            "right",
            seen,
            cov,
            want,
            [[0.1, 0.1], [0.2, 0.1], [0.2, 0.2]],
            current=_view(2),
            hold="holding",
            hold_progress=0.5,
            time_left_s=42.4,
        )
        self.assertEqual(guide["kind"], "wrist")
        self.assertEqual(guide["side"], "right")
        self.assertEqual(guide["eyes"], 1)
        self.assertEqual(guide["spots"], [2, 6])
        self.assertEqual(guide["tilts"], [0, 2])
        self.assertEqual(guide["areas"], [1, 12])
        self.assertEqual(guide["needs"], ["spots", "tilts", "areas"])
        self.assertEqual(guide["cells"][0][0], 1)
        self.assertEqual(len(guide["targets"]), 2)
        self.assertTrue(guide["tilt"]["new"])
        self.assertEqual(guide["hold"], {"state": "holding", "progress": 0.5})
        self.assertEqual(guide["time_left"], 42)
