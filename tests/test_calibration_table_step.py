"""The camera calibration's table step: the board placement checked before
the arms move, tours planned with spare views, and each wrist camera's views
counted as they come so a recording never ends short of the checks."""

from __future__ import annotations

import asyncio
import time
import unittest
from types import SimpleNamespace
from typing import Any
from unittest import mock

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
    session.height_kept = True
    session.saved = set()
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


class _HandCamera:
    """A wrist camera the operator moves by hand: each view in ``views`` is
    seen for ``frames`` reads in a row (the arm left still), then the next.
    ``None`` in ``views``: the board isn't seen."""

    def __init__(self, views: list[np.ndarray | None], frames: int = 5) -> None:
        self.script = [v for v in views for _ in range(frames)]

    def view(self):
        pose = self.script.pop(0) if self.script else None
        if pose is None:
            return None
        n = int(round(pose[0, 3] * 10))
        pixels = np.array([[100.0 + 450 * (n % 4), 100.0 + 300 * (n // 4 % 4)]] * 4)
        return pixels, pose


class _HandRobot:
    """Counts float cycles and notes when the motors held the arms."""

    def __init__(self) -> None:
        self.floated = 0
        self.holds: list[tuple[int, int | None]] = []  # held (from, to), ns

    @property
    def held(self) -> bool:
        return bool(self.holds) and self.holds[-1][1] is None

    async def gravity_compensate(self, kd: float) -> None:
        self.floated += 1
        if self.held:
            self.holds[-1] = (self.holds[-1][0], time.time_ns())

    async def hold_here(self) -> None:
        self.holds.append((time.time_ns(), None))

    async def hold_still(self) -> None:
        assert self.held


def _hand_session(left_views, *, seen_left: int = 2):
    session, asked, said, _planned = _table_session({"left": [], "right": []})
    session.wrist_seen = {
        "left": [_view(i) for i in range(seen_left)],
        "right": [_view(i) for i in range(6)],
    }
    session.wrist["left"] = _HandCamera(left_views)
    session.wrist_lens = {"left": SimpleNamespace(width=1920, height=1200)}
    guides: list = []
    lifted: list[str] = []
    robot = _HandRobot()

    async def float_arms(text, button, then_hold=True):
        lifted.append(text)

    session.robot = robot
    session.arms.hold_here = robot.hold_here
    session.arms.hold_still = robot.hold_still
    session.float_arms = float_arms
    session._show_guide = guides.append
    session._clear = lambda side, q: True
    session._raise = lambda side, q: q
    return session, asked, said, guides, lifted, robot


class GuideByHandTest(unittest.TestCase):
    def setUp(self) -> None:
        # A view counts within a few camera reads here, not in seconds.
        for name, value in (
            ("_HAND_HOLD_S", 0.05),
            ("_HAND_SETTLE_S", 0.15),
            ("_HAND_VIEW_S", 0.05),
        ):
            patcher = mock.patch.object(robot_mod, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_a_short_camera_is_guided_until_it_has_what_the_recording_wants(
        self,
    ) -> None:
        # Holding view 2 again adds nothing; views 3 to 5 are new.
        views = [_view(i) for i in (2, 2, 3, 4, 5, 6, 7)]
        session, asked, said, guides, lifted, robot = _hand_session(views)
        phases: list = []
        asyncio.run(session._guide_short(2, phases))
        self.assertEqual(len(asked), 1)
        self.assertIn("The left arm can't reach enough views", asked[0])
        self.assertGreater(robot.floated, 0)
        self.assertEqual(len(distinct(session.wrist_seen["left"])), 6)
        self.assertIn("  left wrist camera: has the views it needs", said)
        # Each new view goes into the recording as its own phase, and only
        # while the motors held the arm.
        self.assertEqual(
            [(p.kind, p.placement, p.arm) for p in phases], [("table", 2, "left")] * 4
        )
        for p in phases:
            self.assertAlmostEqual((p.end_ns - p.start_ns) / 1e9, 0.05, places=3)
            self.assertTrue(
                any(
                    a <= p.start_ns and (b or p.end_ns) >= p.end_ns
                    for a, b in robot.holds
                )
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

    def test_it_waits_for_the_views_however_long_it_takes(self) -> None:
        # The camera loses the board for a while, then finds new views.
        views = [None] * 10 + [_view(i) for i in (2, 3, 4, 5)]
        session, _asked, said, guides, lifted, _robot = _hand_session(views)
        asyncio.run(session._guide_short(1, []))
        self.assertIn("  left wrist camera: has the views it needs", said)
        self.assertEqual(len(lifted), 1)

    def test_a_camera_over_the_limits_is_not_guided(self) -> None:
        session, asked, _said, _guides, lifted, _robot = _hand_session([], seen_left=4)
        asyncio.run(session._guide_short(1, []))
        self.assertEqual(asked, [])
        self.assertEqual(lifted, [])

    def _until(self, session, robot, phases, stop) -> None:
        """Guide the left arm until ``stop()``, then press Stop."""

        async def countdown() -> None:
            self.assertFalse(session_guided[0].hold)

        session_guided: list = []
        make = robot_mod._HandGuided

        def guided(*args):
            session_guided.append(make(*args))
            return session_guided[0]

        session._countdown = countdown

        async def go() -> None:
            run = asyncio.create_task(session._guide_by_hand("left", 1, phases))
            for _ in range(300):
                await asyncio.sleep(0.01)
                if stop() or run.done():
                    break
            else:
                self.fail("it never got there")
            run.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await run

        with mock.patch.object(robot_mod, "_HandGuided", guided):
            asyncio.run(go())

    def test_a_view_waits_for_the_hand_to_let_go(self) -> None:
        # The arm springs back 5 mm as the hand lets go of it, after the
        # motors hold it: the settle time starts again from there.
        bent, free = _view(2), _view(2)
        free[2, 3] += 0.005
        session, _asked, _said, _guides, _lifted, robot = _hand_session([])
        camera = _HandCamera([bent] * 4 + [free] * 100, frames=1)
        let_go: list[int] = []
        view = camera.view

        def seen():
            out = view()
            if out[1] is free and not let_go:
                self.assertTrue(robot.held)
                let_go.append(time.time_ns())
            return out

        camera.view = seen
        session.wrist["left"] = camera
        phases: list = []
        with mock.patch.object(robot_mod, "_HAND_SETTLE_S", 0.5):
            self._until(session, robot, phases, lambda: bool(phases))
        self.assertEqual(len(phases), 1)
        self.assertGreaterEqual(phases[0].start_ns - let_go[0], 0.4e9)

    def test_an_arm_that_does_not_settle_floats_again(self) -> None:
        a, b = _view(2), _view(2)
        b[2, 3] += 0.003
        session, _asked, _said, _guides, _lifted, robot = _hand_session([])
        session.wrist["left"] = _HandCamera([a, b] * 100, frames=1)
        phases: list = []
        with mock.patch.object(robot_mod, "_HAND_GIVE_UP_S", 0.3):
            self._until(session, robot, phases, lambda: len(robot.holds) >= 2)
        self.assertIsNotNone(robot.holds[0][1])
        self.assertEqual(phases, [])

    def test_a_camera_that_still_sways_does_not_count(self) -> None:
        # 3 mm between reads: still enough to hold, not to take a view.
        a, b = _view(2), _view(2)
        b[2, 3] += 0.003
        session, _asked, _said, _guides, _lifted, robot = _hand_session([])
        session.wrist["left"] = _HandCamera([a, b] * 100, frames=1)
        phases: list = []
        self._until(
            session,
            robot,
            phases,
            lambda: robot.held and time.time_ns() - robot.holds[-1][0] > 6e8,
        )
        self.assertEqual(phases, [])

    def test_the_reader_takes_one_view_from_each(self) -> None:
        from almond_axol.camera_calibration.recording import _still_windows

        mock.patch.stopall()
        times = (np.arange(0, robot_mod._HAND_VIEW_S, 1 / 240) * 1e9).astype(np.int64)
        still = np.zeros((len(times), 7))
        self.assertEqual(len(_still_windows(times, still)), 1)
        # A twitch anywhere in it never makes it two.
        for i in range(2, len(times) - 2):
            twitch = still.copy()
            twitch[i:] = 0.01
            self.assertLessEqual(len(_still_windows(times, twitch)), 1)


class HeightTest(unittest.TestCase):
    """An arm that reaches too few views wherever the board lies: the
    operator is offered a change of height before guiding it by hand."""

    def _run(self, reach, *, kept=False, saved=(), table_z=None, web=False):
        session, asked, said, planned = _table_session(reach)
        session.wrist_want = robot_mod.ViewTargets(0, 0, 0)
        session.height_kept = kept
        session.saved = set(saved)
        session.resume_within_h = 24.0
        session.web_prompts = False
        offered: list[tuple[str, str]] = []
        raised: list[str] = []

        async def lift_clear(text, button="Continue"):
            offered.append((text, button))

        async def go_raised(side, hold=None):
            raised.append(side)

        session._lift_clear = lift_clear
        session._go_raised = go_raised
        session.table_z = table_z
        # The stand-in boards lie where the table is.
        locate = session._locate

        async def on_table():
            board = await locate()
            if table_z is not None:
                board[2, 3] = table_z
            return board

        session._locate = on_table
        asyncio.run(session._table_phase(1, 8, [], last=False))
        return session, asked, offered, raised, said

    def test_it_is_offered_after_the_board_was_moved(self) -> None:
        # The right arm reaches 3, 2 and 0 of 8; at the same height, 1.
        session, asked, offered, raised, said = self._run(
            {"left": [], "right": [3, 2, 0, 1]}
        )
        self.assertEqual(len(asked), 3)
        self.assertEqual(len(offered), 1)
        text, button = offered[0]
        self.assertEqual(button, "Go on")
        self.assertIn("The right arm still reaches only 0 of the 8 views", text)
        self.assertIn("press Ctrl+C", text)
        self.assertNotIn("Recording A is saved", text)
        # Both arms go back to their raised poses before the tours.
        self.assertEqual(raised[:2], ["left", "right"])
        # The tours are planned again: the arms floated meanwhile.
        self.assertTrue(any("The right arm reaches only 1 of 8" in m for m in said))
        self.assertTrue(session.height_kept)

    def test_it_is_offered_once_per_recording(self) -> None:
        _s, _asked, offered, _raised, _said = self._run(
            {"left": [], "right": [3, 2, 0]}, kept=True
        )
        self.assertEqual(offered, [])

    def test_arms_that_reach_are_not_asked(self) -> None:
        _s, _asked, offered, _raised, _said = self._run({"left": [], "right": [3]})
        self.assertEqual(offered, [])

    def test_it_says_which_way_and_how_to_continue(self) -> None:
        reach = {"right": 2}
        text = robot_mod._height_text(reach, 16, 0.55, True, "")
        self.assertIn("too high for the arms", text)
        self.assertIn("raise Axol with the lift or the Ox Cart", text)
        self.assertIn("press Stop", text)
        text = robot_mod._height_text(reach, 16, 0.05, True, "")
        self.assertIn("too low for the arms", text)
        self.assertIn("lower Axol with the lift or the Ox Cart", text)
        _s, _asked, offered, _raised, _said = self._run(
            {"left": [], "right": [3, 2, 0]}, saved=("A",)
        )
        self.assertIn("Recording A is saved", offered[0][0])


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


if __name__ == "__main__":
    unittest.main()
