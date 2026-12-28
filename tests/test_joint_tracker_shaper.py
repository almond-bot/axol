"""Tests for JointTrackerShaper against a fake reforge-core.

The real package needs a license and a native build, so each test injects
stand-ins for the names the shaper imports from `reforge_core`.
"""

from __future__ import annotations

import asyncio
import os
import sys
import threading
import time
import types
import unittest
from collections.abc import Callable
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from almond_axol.robot.joint_tracker import JointTrackerShaper

MODEL_DIR = "/models/left"
SAMPLE_TIME_S = 1.0 / 30.0
# Tick interval of the grid tests [s]. The timing checks allow a fraction of it for
# scheduler jitter, so it is longer than the other tests use.
GRID_SAMPLE_TIME_S = 0.1
# The fake stream adds this to every arm joint, so a test can see the compensation.
COMPENSATION_RAD = 0.1
TIMEOUT_S = 5.0
LOG_NAME = "almond_axol.robot.joint_tracker"


def _record(**fields: object) -> SimpleNamespace:
    """Return a record whose attributes are the keyword fields."""
    return SimpleNamespace(**fields)


def raise_once(error: Exception) -> Callable[[], None]:
    """Return a hook that raises `error` on its first call and does nothing after.

    Args:
        error: Exception to raise on the first call.
    Returns:
        Zero-argument hook.
    """
    pending = [error]

    def hook() -> None:
        """Raise the pending error if it has not been raised yet."""
        if pending:
            raise pending.pop()

    return hook


class FakeStream:
    """Stands in for reforge-core's appendable stream.

    References queue in arrival order, as in the native stream. Each solve turns the
    oldest unread reference into one compensated point, which adds COMPENSATION_RAD
    to the arm joints. A solve that raises leaves its reference unread. Every
    appended reference is kept in `rows`.
    """

    def __init__(self, tracker: FakeTracker) -> None:
        """Start an empty stream owned by `tracker`."""
        self._tracker = tracker
        self.rows: list[np.ndarray] = []
        self.closed = False
        self._unread: list[np.ndarray] = []
        self._ready: SimpleNamespace | None = None

    def append_reference(self, command: np.ndarray) -> None:
        """Queue one arm reference, shape `(7,)`, behind the unread ones."""
        reference = np.array(command, dtype=float)
        self._unread.append(reference)
        self.rows.append(reference)

    def prefill(self, count: int) -> int:
        """Solve the oldest unread reference and queue its compensated point."""
        self._tracker.on_solve()  # runs in the solve thread, as the native solve does
        if not self._unread:
            return 0
        reference = self._unread.pop(0)
        point = np.stack([reference]) + COMPENSATION_RAD
        self._ready = SimpleNamespace(positions=point)
        return 1

    def pop_nowait(self) -> SimpleNamespace | None:
        """Return the queued point, or None when none is queued."""
        ready, self._ready = self._ready, None
        return ready

    def close(self) -> None:
        """Record that the stream was closed."""
        self.closed = True


class FakeTracker:
    """Stands in for JointTrackerInterface and hands out streams."""

    def __init__(self, config: SimpleNamespace) -> None:
        """Keep the config the shaper built."""
        self.config = config
        self.streams: list[FakeStream] = []
        # Tests replace this hook to inject behavior into each solve.
        self.on_solve: Callable[[], None] = lambda: None

    def process_trajectory_stream_mode(self) -> FakeStream:
        """Start a new empty stream and record it in `streams`."""
        stream = FakeStream(self)
        self.streams.append(stream)
        return stream


def fake_reforge_core(trackers: list[FakeTracker]) -> dict[str, types.ModuleType]:
    """Return fake `reforge_core` modules that build one FakeTracker per shaper.

    Args:
        trackers: List that each new FakeTracker is appended to.
    Returns:
        Module map for `patch.dict(sys.modules, ...)`.
    """

    def new_tracker(config: SimpleNamespace) -> FakeTracker:
        """Build a fake tracker for one shaper and record it."""
        tracker = FakeTracker(config)
        trackers.append(tracker)
        return tracker

    joint_tracker = types.ModuleType("reforge_core.control.joint_tracker")
    joint_tracker.JointTrackerConfig = _record
    joint_tracker.JointTrackerOptimizerOptions = _record
    joint_tracker.JointTrackerInterface = new_tracker
    control = types.ModuleType("reforge_core.control")
    control.joint_tracker = joint_tracker
    core = types.ModuleType("reforge_core")
    core.control = control
    return {
        "reforge_core": core,
        "reforge_core.control": control,
        "reforge_core.control.joint_tracker": joint_tracker,
    }


class JointTrackerShaperTest(unittest.IsolatedAsyncioTestCase):
    """Covers the config, the worker, errors, reset, aclose and loop changes."""

    def setUp(self) -> None:
        """Inject fake reforge-core modules and collect the trackers they build."""
        self.trackers: list[FakeTracker] = []
        self.send_hook: Callable[[], None] = lambda: None
        self.outbox: asyncio.Queue[np.ndarray] = asyncio.Queue()
        self.enterContext(patch.dict(sys.modules, fake_reforge_core(self.trackers)))

    @property
    def tracker(self) -> FakeTracker:
        """Return the most recently built fake tracker."""
        return self.trackers[-1]

    async def send(self, target: np.ndarray) -> None:
        """Run the send hook, then queue the sent target for the test."""
        self.send_hook()
        await self.outbox.put(target)

    def make_shaper(
        self, sample_time_s: float = SAMPLE_TIME_S, model_dir: str = MODEL_DIR
    ) -> JointTrackerShaper:
        """Build a left-arm shaper that sends through `send`, closed at teardown."""
        shaper = JointTrackerShaper(model_dir, sample_time_s, self.send, label="left")
        self.addAsyncCleanup(shaper.aclose)
        return shaper

    async def next_output(self) -> np.ndarray:
        """Return the next sent target, failing the test if none arrives in time."""
        return await asyncio.wait_for(self.outbox.get(), TIMEOUT_S)

    def test_reforge_core_gets_the_arm_joints_model_and_sample_period(self) -> None:
        """Passes joints, model folder, sample period and basis to reforge-core."""
        self.make_shaper()
        config = self.tracker.config
        self.assertEqual(config.num_joints, 7)
        self.assertEqual(config.modeled_axis_indices, list(range(7)))
        self.assertEqual(config.model_directory, MODEL_DIR)
        self.assertEqual(config.sample_time_s, SAMPLE_TIME_S)
        # Joint Tracker applies one sample per solve for scales below about 4e-4.
        self.assertLess(config.optimizer_options.n_apply_scale, 4e-4)
        self.assertEqual(config.optimizer_options.basis_mode, "b_spline")

    def test_a_home_relative_model_dir_is_expanded(self) -> None:
        """Expands a leading ~ in the model folder before reforge-core loads it."""
        with patch.dict(os.environ, {"HOME": "/home/tester"}):
            self.make_shaper(model_dir="~/models/left")
        self.assertEqual(
            self.tracker.config.model_directory, "/home/tester/models/left"
        )

    def test_missing_reforge_core_raises_install_hint(self) -> None:
        """Raises a RuntimeError naming the extra, chained to the ImportError."""
        with patch.dict(sys.modules, {"reforge_core.control.joint_tracker": None}):
            with self.assertRaisesRegex(
                RuntimeError, r"almond-axol\[joint-tracker\]"
            ) as raised:
                self.make_shaper()
        self.assertIsInstance(raised.exception.__cause__, ImportError)

    async def test_trace_records_targets_in_and_points_out(self) -> None:
        """With the trace folder set, writes each submit and each send, timed."""
        import csv
        import tempfile

        folder = self.enterContext(tempfile.TemporaryDirectory())
        with patch.dict(os.environ, {"AXOL_JOINT_TRACKER_TRACE_DIR": folder}):
            shaper = self.make_shaper()
        target = np.full(8, 0.25)
        shaper.submit(target)
        await self.next_output()
        await shaper.aclose()
        (path,) = [os.path.join(folder, name) for name in os.listdir(folder)]
        self.assertIn("joint_tracker-left-", path)
        with open(path) as f:
            rows = list(csv.reader(f))
        self.assertEqual(
            rows[0], ["wall_time_s", "event"] + [f"q{i}" for i in range(8)]
        )
        events = [row[1] for row in rows[1:]]
        self.assertEqual(events[0], "in")
        self.assertIn("out", events)
        out = next(row for row in rows[1:] if row[1] == "out")
        self.assertAlmostEqual(float(out[2]), 0.25 + COMPENSATION_RAD)
        times = [float(row[0]) for row in rows[1:]]
        self.assertEqual(times, sorted(times))

    async def test_no_trace_without_the_folder(self) -> None:
        """Leaves tracing off when the trace folder is not set."""
        with patch.dict(os.environ, {"AXOL_JOINT_TRACKER_TRACE_DIR": ""}):
            shaper = self.make_shaper()
        self.assertIsNone(shaper._trace)

    async def test_only_the_newest_unread_target_is_solved(self) -> None:
        """Replaces unread targets, so older ones are never solved or sent."""
        shaper = self.make_shaper()
        targets = [np.full(8, float(value)) for value in range(1, 21)]
        for target in targets:
            shaper.submit(target)  # no await in between, so the worker cannot run
        out = await self.next_output()
        np.testing.assert_allclose(out[:7], targets[-1][:7] + COMPENSATION_RAD)
        # Later intervals repeat the newest target, so no older one is ever solved.
        rows = self.tracker.streams[0].rows
        self.assertTrue(rows)
        for row in rows:
            np.testing.assert_array_equal(row, targets[-1][:7])

    async def test_gripper_passes_through_and_the_target_is_copied(self) -> None:
        """Passes the gripper through, and copies the target at submit."""
        shaper = self.make_shaper()
        target = np.array([0.1, -0.2, 0.3, 0.0, 0.5, -0.6, 0.7, 0.42])
        expected = target.copy()
        shaper.submit(target)
        target[:] = 9.0  # the caller reuses its buffer, so submit must have copied
        out = await self.next_output()
        self.assertEqual(out.shape, (8,))
        np.testing.assert_allclose(out[:7], expected[:7] + COMPENSATION_RAD)
        self.assertEqual(out[7], 0.42)

    async def test_submit_returns_before_the_solve_runs_off_the_loop(self) -> None:
        """Returns from submit before solving, and solves in a worker thread."""
        shaper = self.make_shaper()
        solve_threads: list[int] = []
        self.tracker.on_solve = lambda: solve_threads.append(threading.get_ident())
        shaper.submit(np.zeros(8))
        self.assertFalse(self.tracker.streams[0].rows)  # nothing was solved inline
        await self.next_output()
        self.assertTrue(solve_threads)
        self.assertNotIn(threading.get_ident(), solve_threads)

    async def test_only_the_newest_point_that_arrives_in_one_interval_is_solved(
        self,
    ) -> None:
        """Solves only the newest point that arrives in one interval, at its tick."""
        shaper = self.make_shaper(GRID_SAMPLE_TIME_S)
        loop = asyncio.get_running_loop()
        sent_at_s: list[float] = []
        self.send_hook = lambda: sent_at_s.append(loop.time())
        shaper.submit(np.full(8, 1.0))
        await self.next_output()  # interval 0: the first point is solved at once
        for value in (2.0, 3.0, 4.0):  # all arrive in interval 1, before its tick
            shaper.submit(np.full(8, value))
        self.assertEqual(len(self.tracker.streams[0].rows), 1)  # none solved yet
        out = await self.next_output()
        np.testing.assert_allclose(out[:7], 4.0 + COMPENSATION_RAD)
        # The newest point went out at the tick, not on arrival, so it came about
        # one interval after the first one.
        self.assertGreaterEqual(sent_at_s[1] - sent_at_s[0], GRID_SAMPLE_TIME_S / 2)
        # Only the newest was solved: no row after the first holds 2.0 or 3.0.
        for row in self.tracker.streams[0].rows[1:]:
            np.testing.assert_array_equal(row, np.full(7, 4.0))

    async def test_the_held_point_is_solved_again_each_interval_until_a_reset(
        self,
    ) -> None:
        """Re-solves the held point once per interval until a reset."""
        shaper = self.make_shaper(GRID_SAMPLE_TIME_S)
        loop = asyncio.get_running_loop()
        sent_at_s: list[float] = []
        self.send_hook = lambda: sent_at_s.append(loop.time())
        target = np.full(8, 0.5)
        shaper.submit(target)
        for _ in range(4):  # the point, then three fillers
            out = await self.next_output()
        np.testing.assert_allclose(out[:7], target[:7] + COMPENSATION_RAD)
        # The sends span four intervals, neither back to back nor every other one.
        elapsed_s = sent_at_s[3] - sent_at_s[0]
        self.assertGreaterEqual(elapsed_s, 3 * GRID_SAMPLE_TIME_S)
        self.assertLess(elapsed_s, 5 * GRID_SAMPLE_TIME_S)
        for row in self.tracker.streams[0].rows:
            np.testing.assert_array_equal(row, target[:7])
        # The reset ends the grid, so no filler goes out after it.
        shaper.reset()
        while not self.outbox.empty():
            self.outbox.get_nowait()
        await asyncio.sleep(3 * GRID_SAMPLE_TIME_S)
        self.assertTrue(self.outbox.empty())

    async def test_a_point_arriving_after_an_empty_tick_is_solved_on_arrival(
        self,
    ) -> None:
        """Solves a point on arrival when its interval's tick found no point."""
        shaper = self.make_shaper(GRID_SAMPLE_TIME_S)
        loop = asyncio.get_running_loop()
        sent_at_s: list[float] = []
        self.send_hook = lambda: sent_at_s.append(loop.time())
        shaper.submit(np.full(8, 1.0))
        await self.next_output()  # interval 0: the first point is solved at once
        # Tick 1 finds nothing waiting, so the worker waits for a point until tick 2.
        # Submit halfway through interval 1, measured from the first send.
        await asyncio.sleep(sent_at_s[0] + 1.5 * GRID_SAMPLE_TIME_S - loop.time())
        self.assertEqual(len(self.tracker.streams[0].rows), 1)  # tick 1 solved nothing
        submitted_at_s = loop.time()
        shaper.submit(np.full(8, 2.0))
        out = await self.next_output()
        np.testing.assert_allclose(out[:7], 2.0 + COMPENSATION_RAD)
        # Tick 2 is half an interval away, so the send came on arrival.
        self.assertLess(sent_at_s[1] - submitted_at_s, GRID_SAMPLE_TIME_S / 4)

    def seed_submit_rate(
        self, shaper: JointTrackerShaper, intervals: float = 1.0, count: int = 32
    ) -> None:
        """Make the shaper see `count` past submits, `intervals` samples apart."""
        now_s = time.monotonic()
        step_s = intervals * shaper._sample_time_s
        shaper._submit_times.clear()
        shaper._submit_times.extend(now_s - (count - i) * step_s for i in range(count))

    def test_the_submit_rate_picks_the_mode(self) -> None:
        """Only a caller at the sample rate counts, and a stall does not end that."""
        shaper = JointTrackerShaper(MODEL_DIR, SAMPLE_TIME_S, self.send, label="left")
        self.assertFalse(shaper._submits_at_sample_rate())  # no submits yet
        for intervals, expected in (
            (1.0, True),
            (1.05, True),
            (0.5, False),
            (2, False),
        ):
            with self.subTest(intervals=intervals):
                self.seed_submit_rate(shaper, intervals)
                self.assertEqual(shaper._submits_at_sample_rate(), expected)
        self.seed_submit_rate(shaper, count=5)
        self.assertFalse(shaper._submits_at_sample_rate())  # too few to tell
        self.seed_submit_rate(shaper)
        late_s = shaper._submit_times[-1] + 10 * SAMPLE_TIME_S
        shaper._submit_times.extend([late_s] * 10)  # a stall, then its burst
        self.assertTrue(shaper._submits_at_sample_rate())

    async def test_at_the_sample_rate_every_target_is_solved_in_order(self) -> None:
        """A burst after a delay is solved in full, and only its last point is sent."""
        shaper = self.make_shaper(GRID_SAMPLE_TIME_S)
        self.seed_submit_rate(shaper)
        for value in (1.0, 2.0, 3.0, 4.0):  # all waiting when the worker first runs
            shaper.submit(np.full(8, value))
        out = await self.next_output()
        np.testing.assert_allclose(out[:7], 4.0 + COMPENSATION_RAD)
        shaper.submit(np.full(8, 5.0))  # solved on arrival
        out = await asyncio.wait_for(self.outbox.get(), GRID_SAMPLE_TIME_S)
        np.testing.assert_allclose(out[:7], 5.0 + COMPENSATION_RAD)
        rows = [row[0] for row in self.tracker.streams[0].rows]
        self.assertEqual(rows, [1.0, 2.0, 3.0, 4.0, 5.0])
        self.assertTrue(self.outbox.empty())

    async def test_at_the_sample_rate_the_last_target_is_held_until_a_reset(
        self,
    ) -> None:
        """One late target adds no repeat. A longer gap repeats the last target."""
        shaper = self.make_shaper(GRID_SAMPLE_TIME_S)
        self.seed_submit_rate(shaper)
        shaper.submit(np.full(8, 1.0))
        await self.next_output()
        await asyncio.sleep(1.5 * GRID_SAMPLE_TIME_S)
        self.assertEqual(len(self.tracker.streams[0].rows), 1)
        for _ in range(2):
            out = await self.next_output()
            np.testing.assert_allclose(out[:7], 1.0 + COMPENSATION_RAD)
        shaper.reset()
        while not self.outbox.empty():
            self.outbox.get_nowait()
        await asyncio.sleep(3 * GRID_SAMPLE_TIME_S)
        self.assertTrue(self.outbox.empty())

    async def test_at_the_sample_rate_a_long_backlog_keeps_only_the_newest(
        self,
    ) -> None:
        """Past the in-order limit the worker drops to the newest target and warns."""
        shaper = self.make_shaper(GRID_SAMPLE_TIME_S)
        self.seed_submit_rate(shaper)
        with (
            patch.object(shaper, "_submits_at_sample_rate", return_value=True),
            self.assertLogs(LOG_NAME, "WARNING") as logs,
        ):
            for value in range(40):
                shaper.submit(np.full(8, float(value)))
            out = await self.next_output()
        np.testing.assert_allclose(out[:7], 39.0 + COMPENSATION_RAD)
        self.assertEqual(len(self.tracker.streams[0].rows), 1)
        self.assertIn("fell behind", logs.output[0])

    async def test_at_the_sample_rate_an_error_is_raised_by_the_next_submit(
        self,
    ) -> None:
        """A failed in-order solve stops the worker and reaches the caller once."""
        shaper = self.make_shaper(GRID_SAMPLE_TIME_S)
        self.seed_submit_rate(shaper)
        self.tracker.on_solve = raise_once(RuntimeError("boom"))
        with self.assertLogs(LOG_NAME, "ERROR"):
            shaper.submit(np.full(8, 1.0))
            assert shaper._worker is not None
            await asyncio.wait_for(shaper._worker, TIMEOUT_S)
        with self.assertRaisesRegex(RuntimeError, "boom"):
            shaper.submit(np.full(8, 2.0))
        shaper.submit(np.full(8, 3.0))
        out = await self.next_output()
        np.testing.assert_allclose(out[:7], 3.0 + COMPENSATION_RAD)

    async def test_worker_error_is_raised_once_then_the_worker_restarts(self) -> None:
        """Raises a solve or send error once, then restarts the worker on submit."""
        for stage in ("solve", "send"):
            with self.subTest(stage=stage):
                error = RuntimeError(f"{stage} failed")
                shaper = self.make_shaper()
                if stage == "solve":
                    self.tracker.on_solve = raise_once(error)
                else:
                    self.send_hook = raise_once(error)
                with self.assertLogs(LOG_NAME, level="ERROR") as logs:
                    shaper.submit(np.zeros(8))
                    await asyncio.wait({shaper._worker}, timeout=TIMEOUT_S)
                self.assertIn("Joint Tracker stopped on the left arm", logs.output[0])
                with self.assertRaises(RuntimeError) as raised:
                    shaper.submit(np.zeros(8))
                self.assertIs(raised.exception, error)
                shaper.submit(np.ones(8))  # the submit after the raised one restarts
                out = await self.next_output()
                # The newest target comes out first. A failed solve's zeros reference
                # must not be solved ahead of it.
                np.testing.assert_allclose(out[:7], 1.0 + COMPENSATION_RAD)
                await shaper.aclose()

    async def test_reset_discards_an_unread_target(self) -> None:
        """Drops a target the worker has not taken, so it is never solved."""
        shaper = self.make_shaper()
        shaper.submit(np.full(8, 1.0))
        shaper.reset()  # the worker has not run yet
        shaper.submit(np.full(8, 2.0))
        out = await self.next_output()
        np.testing.assert_allclose(out[:7], 2.0 + COMPENSATION_RAD)
        for row in self.tracker.streams[0].rows:
            np.testing.assert_array_equal(row, np.full(7, 2.0))

    async def test_reset_drops_a_solve_that_was_in_flight(self) -> None:
        """Never sends the result of a solve that was running when reset ran."""
        shaper = self.make_shaper()
        solving = threading.Event()

        def slow_solve() -> None:
            """Hold the solve open, so reset() runs while it is in flight."""
            solving.set()
            time.sleep(0.05)

        self.tracker.on_solve = slow_solve
        shaper.submit(np.full(8, 1.0))
        self.assertTrue(await asyncio.to_thread(solving.wait, TIMEOUT_S))
        shaper.reset()  # waits for the solve, whose result is now stale
        shaper.submit(np.full(8, 2.0))
        out = await self.next_output()
        np.testing.assert_allclose(out[:7], 2.0 + COMPENSATION_RAD)
        for row in self.tracker.streams[-1].rows:
            np.testing.assert_array_equal(row, np.full(7, 2.0))

    async def test_reset_between_the_take_and_the_solve_drops_the_target(self) -> None:
        """Never sends a target that reset() dropped before its solve ran."""
        shaper = self.make_shaper()
        solve = shaper._solve
        reset_ran = threading.Event()

        def reset_then_solve(generation: int, target: np.ndarray) -> np.ndarray | None:
            """Reset from the solve thread, as a rollout thread would, then solve."""
            shaper.reset()
            reset_ran.set()
            return solve(generation, target)

        shaper._solve = reset_then_solve
        shaper.submit(np.full(8, 1.0))
        self.assertTrue(await asyncio.to_thread(reset_ran.wait, TIMEOUT_S))
        shaper._solve = solve  # only the first solve runs the reset
        shaper.submit(np.full(8, 2.0))
        out = await self.next_output()
        np.testing.assert_allclose(out[:7], 2.0 + COMPENSATION_RAD)
        self.assertIsNone(shaper._error)
        for row in self.tracker.streams[0].rows:
            np.testing.assert_array_equal(row, np.full(7, 2.0))

    async def test_reset_replaces_the_stream_only_after_a_solve(self) -> None:
        """Builds no stream when nothing was solved, and replaces a used one."""
        shaper = self.make_shaper()
        shaper.reset()
        self.assertEqual(len(self.tracker.streams), 1)
        shaper.submit(np.zeros(8))
        await self.next_output()
        used = self.tracker.streams[0]
        shaper.reset()
        self.assertTrue(used.closed)
        self.assertEqual(len(self.tracker.streams), 2)

    async def test_aclose_cancels_the_worker_and_is_idempotent(self) -> None:
        """Cancels the worker and closes the stream, and a second close is safe."""
        shaper = self.make_shaper()
        shaper.submit(np.zeros(8))
        await self.next_output()
        worker = shaper._worker
        await shaper.aclose()
        await shaper.aclose()
        self.assertTrue(worker.cancelled())
        self.assertTrue(self.tracker.streams[0].closed)

    async def test_aclose_refuses_submit_and_later_solves(self) -> None:
        """Refuses a submit once aclose starts, and builds no stream or solve after."""
        shaper = self.make_shaper()
        shaper.submit(np.zeros(8))
        await self.next_output()
        closing = asyncio.create_task(shaper.aclose())
        await asyncio.sleep(0)  # aclose has set its flag and waits for the worker
        self.assertFalse(closing.done())
        with self.assertRaisesRegex(RuntimeError, "closed"):
            shaper.submit(np.ones(8))
        shaper.reset()
        await closing
        self.assertEqual(len(self.tracker.streams), 1)  # reset built no new stream
        rows = self.tracker.streams[0].rows
        rows_at_close = len(rows)  # the worker may have solved before the close
        self.assertIsNone(shaper._solve(shaper._generation, np.ones(8)))
        self.assertEqual(len(rows), rows_at_close)  # nothing appended after close

    def test_a_later_event_loop_restarts_the_worker(self) -> None:
        """Keeps sending on a second asyncio.run after the first loop has closed."""
        sent: list[np.ndarray] = []

        async def collect(target: np.ndarray) -> None:
            sent.append(target)

        shaper = JointTrackerShaper(MODEL_DIR, SAMPLE_TIME_S, collect, label="left")

        async def submit_and_wait_for_a_send(value: float) -> np.ndarray:
            """Submit one target and return the first send that follows it."""
            count = len(sent)
            shaper.submit(np.full(8, value))
            async with asyncio.timeout(TIMEOUT_S):
                while len(sent) == count:
                    await asyncio.sleep(0.001)
            return sent[-1]

        first = asyncio.run(submit_and_wait_for_a_send(1.0))
        second = asyncio.run(submit_and_wait_for_a_send(2.0))
        np.testing.assert_allclose(first[:7], 1.0 + COMPENSATION_RAD)
        np.testing.assert_allclose(second[:7], 2.0 + COMPENSATION_RAD)
