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
# Far longer than any test waits. A worker paced by it could not send five times in
# time, so the tests that use it show that the worker is not paced.
LONG_SAMPLE_TIME_S = 5.0
# The fake stream adds this to every arm joint, so a test can see the compensation.
COMPENSATION_RAD = 0.1
TIMEOUT_S = 5.0
LOG_NAME = "almond_axol.robot.joint_tracker"
# Sample time of the batch tests. The timing checks use slots of this length.
BATCH_SAMPLE_TIME_S = 0.02
# How far a sent point may land before or after its slot in a batch [s].
EARLY_SLACK_S = 0.005
LATE_SLACK_S = 0.1
# Impulse horizon of the fake model [samples]. At scale 1.0 a window is this long.
FAKE_HORIZON_SAMPLES = 8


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

    References queue in arrival order, as in the native stream. `prefill` solves
    the oldest unread references into one window. The window holds as many points
    as the scale the shaper passed allows. A short window repeats its last
    reference, as the native hold does. Each window point adds COMPENSATION_RAD to
    the arm joints. A solve that raises leaves its references unread. Every
    appended reference is kept in `rows`, and each window's length in `window_rows`.
    """

    def __init__(self, tracker: FakeTracker) -> None:
        """Start an empty stream owned by `tracker`."""
        self._tracker = tracker
        self.rows: list[np.ndarray] = []
        self.window_rows: list[int] = []
        self.closed = False
        self._unread: list[np.ndarray] = []
        self._ready: SimpleNamespace | None = None

    def append_reference(self, command: np.ndarray) -> None:
        """Queue each row of `command`, shape `(7,)` or `(N, 7)`, behind the unread."""
        references = np.atleast_2d(np.array(command, dtype=float))
        self._unread.extend(references)
        self.rows.extend(references)

    def prefill(self, count: int) -> int:
        """Solve the oldest unread references and queue their window."""
        self._tracker.on_solve()  # runs in the solve thread, as the native solve does
        if not self._unread:
            return 0
        scale = self._tracker.config.optimizer_options.n_apply_scale
        n_apply = max(1, int(FAKE_HORIZON_SAMPLES * scale))
        taken = min(n_apply, len(self._unread))
        references = [self._unread.pop(0) for _ in range(taken)]
        references += [references[-1]] * (n_apply - taken)
        self.window_rows.append(n_apply)
        self._ready = SimpleNamespace(
            positions=np.stack(references)
            + COMPENSATION_RAD
            + self._tracker.extra_compensation,
            metadata={"n_apply": n_apply},
        )
        return 1

    def pop_nowait(self) -> SimpleNamespace | None:
        """Return the queued window, or None when none is queued."""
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
        # Added to every arm joint on top of COMPENSATION_RAD, for a test to move
        # the correction.
        self.extra_compensation = 0.0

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


class _ShaperCase(unittest.IsolatedAsyncioTestCase):
    """Fake reforge-core, a recording send and a shaper factory for the tests."""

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
        self,
        sample_time_s: float = SAMPLE_TIME_S,
        model_dir: str = MODEL_DIR,
        batch_size: int = 1,
        send_now: Callable[[np.ndarray], bool] | None = None,
    ) -> JointTrackerShaper:
        """Build a left-arm shaper that sends through `send`, closed at teardown."""
        shaper = JointTrackerShaper(
            model_dir,
            sample_time_s,
            self.send,
            label="left",
            batch_size=batch_size,
            send_now=send_now,
        )
        self.addAsyncCleanup(shaper.aclose)
        return shaper

    async def next_output(self) -> np.ndarray:
        """Return the next sent target, failing the test if none arrives in time."""
        return await asyncio.wait_for(self.outbox.get(), TIMEOUT_S)


class JointTrackerShaperTest(_ShaperCase):
    """Covers the config, the worker, errors, reset, aclose and loop changes."""

    def test_reforge_core_gets_the_arm_joints_model_and_sample_period(self) -> None:
        """Passes the arm joints, model folder and sample period to reforge-core."""
        self.make_shaper()
        config = self.tracker.config
        self.assertEqual(config.num_joints, 7)
        self.assertEqual(config.modeled_axis_indices, list(range(7)))
        self.assertEqual(config.model_directory, MODEL_DIR)
        self.assertEqual(config.sample_time_s, SAMPLE_TIME_S)
        # Joint Tracker applies one sample per solve for scales below about 4e-4.
        self.assertLess(config.optimizer_options.n_apply_scale, 4e-4)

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
        # Later cycles repeat the newest target, so no older one is ever solved.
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

    async def test_with_no_new_target_the_worker_waits(self) -> None:
        """Solves each new target once, sends nothing between submits."""
        shaper = self.make_shaper(BATCH_SAMPLE_TIME_S)
        first = np.full(8, 0.5)
        shaper.submit(first)
        out = await self.next_output()
        np.testing.assert_allclose(out[:7], first[:7] + COMPENSATION_RAD)
        await asyncio.sleep(0.1)
        self.assertTrue(self.outbox.empty())
        rows = self.tracker.streams[0].rows
        self.assertEqual(len(rows), 1)
        second = np.full(8, 0.6)
        shaper.submit(second)
        out = await self.next_output()
        np.testing.assert_allclose(out[:7], second[:7] + COMPENSATION_RAD)
        self.assertEqual(len(rows), 2)
        # After reset, the worker waits for a submit, so nothing more is sent.
        shaper.reset()
        await asyncio.sleep(0.05)
        self.assertTrue(self.outbox.empty())

    async def test_solves_at_most_once_per_sample_period_on_the_newest(
        self,
    ) -> None:
        """Paces solves to the sample period and skips to the newest target."""
        shaper = self.make_shaper(BATCH_SAMPLE_TIME_S)
        loop = asyncio.get_running_loop()
        sent_at_s: list[float] = []
        self.send_hook = lambda: sent_at_s.append(loop.time())
        stop = asyncio.Event()
        submitted: list[float] = []

        async def feed() -> None:
            """Submit a new target every millisecond, far above the solve rate."""
            value = 0.0
            while not stop.is_set():
                value += 0.001
                submitted.append(value)
                shaper.submit(np.full(8, value))
                await asyncio.sleep(0.001)

        feeder = asyncio.create_task(feed())
        outs = [await self.next_output() for _ in range(5)]
        stop.set()
        await feeder
        gaps = np.diff(sent_at_s[:5])
        self.assertTrue(all(gap >= BATCH_SAMPLE_TIME_S - EARLY_SLACK_S for gap in gaps))
        # Far fewer solves than submits: the older targets were skipped.
        self.assertLess(len(self.tracker.streams[0].rows), len(submitted) / 3)
        # Each solve took the newest target at its slot, so outputs rise.
        values = [out[0] for out in outs]
        self.assertEqual(values, sorted(values))

    async def test_other_tasks_run_between_back_to_back_cycles(self) -> None:
        """Lets another task run between every two cycles of a busy stream."""
        shaper = self.make_shaper(BATCH_SAMPLE_TIME_S)
        ticks = 0
        ticks_at_send: list[int] = []

        async def tick() -> None:
            """Submit a new target on every turn of the event loop, and count them."""
            nonlocal ticks
            while True:
                ticks += 1
                shaper.submit(np.full(8, 0.5 + ticks * 1e-6))
                await asyncio.sleep(0)

        def record_send() -> None:
            """Record the ticker's count at this send."""
            ticks_at_send.append(ticks)
            # A worker that never yields would starve this test, so stop it instead.
            if len(ticks_at_send) >= 100 and ticks_at_send[-100] == ticks:
                raise RuntimeError("the worker never yielded to the event loop")

        ticker = asyncio.create_task(tick())
        self.send_hook = record_send
        for _ in range(10):
            await self.next_output()
        ticker.cancel()
        self.send_hook = lambda: None  # the ticker is gone, so stop the guard
        # The ticker ran between each pair of the first ten sends.
        pairs = zip(ticks_at_send[:10], ticks_at_send[1:10])
        self.assertTrue(all(later > earlier for earlier, later in pairs))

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

    async def test_a_batch_waits_for_its_size_then_sends_a_sample_period_apart(
        self,
    ) -> None:
        """Sends nothing until the batch is full, then one point per sample period."""
        shaper = self.make_shaper(BATCH_SAMPLE_TIME_S, batch_size=3)
        loop = asyncio.get_running_loop()
        sent_at_s: list[float] = []
        self.send_hook = lambda: sent_at_s.append(loop.time())
        # Each gripper differs from its arm joints, so a swapped column shows.
        targets = [np.r_[np.full(7, value), -value] for value in (0.1, 0.2, 0.3)]
        shaper.submit(targets[0])
        shaper.submit(targets[1])
        await asyncio.sleep(3 * BATCH_SAMPLE_TIME_S)  # the batch is not full yet
        self.assertTrue(self.outbox.empty())
        self.assertFalse(self.tracker.streams[0].rows)  # so nothing was solved
        shaper.submit(targets[2])
        submitted_at_s = loop.time()
        outputs = [await self.next_output() for _ in targets]
        for out, target in zip(outputs, targets):
            np.testing.assert_allclose(out[:7], target[:7] + COMPENSATION_RAD)
            self.assertEqual(out[7], target[7])
        # Point i is due i sample periods after the batch starts, and the batch
        # starts after the third submit. A point may come late, but not early.
        for index, sent_s in enumerate(sent_at_s):
            offset_s = sent_s - submitted_at_s
            self.assertGreaterEqual(
                offset_s, index * BATCH_SAMPLE_TIME_S - EARLY_SLACK_S
            )
            self.assertLess(offset_s, index * BATCH_SAMPLE_TIME_S + LATE_SLACK_S)
        self.assertEqual(self.tracker.streams[0].window_rows, [3])

    async def test_a_full_batch_solves_only_the_newest_targets(self) -> None:
        """Solves only the newest batch-size targets when more pile up first."""
        shaper = self.make_shaper(batch_size=3)
        targets = [np.full(8, float(value)) for value in range(1, 6)]
        for target in targets:
            shaper.submit(target)  # no await in between, so the worker cannot run
        outputs = [await self.next_output() for _ in range(3)]
        for out, target in zip(outputs, targets[-3:]):
            np.testing.assert_allclose(out[:7], target[:7] + COMPENSATION_RAD)
        # Targets 1 and 2 were dropped before the solve, so no solve saw them.
        np.testing.assert_array_equal(
            self.tracker.streams[0].rows, [target[:7] for target in targets[-3:]]
        )

    async def test_reset_during_playout_drops_the_rest_of_the_batch(self) -> None:
        """Sends nothing after a reset that lands between two points of a batch."""
        shaper = self.make_shaper(BATCH_SAMPLE_TIME_S, batch_size=3)
        # The reset runs inside the first point's send, while two points are due.
        self.send_hook = shaper.reset
        for value in (1.0, 2.0, 3.0):
            shaper.submit(np.full(8, value))
        await self.next_output()  # only the first point goes out
        await asyncio.sleep(3 * BATCH_SAMPLE_TIME_S)  # both due points would be out
        self.assertTrue(self.outbox.empty())


class EvenOutputTest(_ShaperCase):
    """Batch 1's thread sends an even motion on time, however busy the loop is."""

    # Ramp speed of the fed motion [rad/s].
    SPEED = 0.5

    def setUp(self) -> None:
        super().setUp()
        # Each send from the worker thread: (time.monotonic, first joint with the
        # compensation removed).
        self.sends: list[tuple[float, float]] = []
        self.sends_lock = threading.Lock()

    def send_now(self, target: np.ndarray) -> bool:
        """Record a send from the worker thread, as the realtime core takes it."""
        with self.sends_lock:
            self.sends.append((time.monotonic(), float(target[0]) - COMPENSATION_RAD))
        return True

    def thread_shaper(self, sample_time_s: float = BATCH_SAMPLE_TIME_S):
        """A shaper whose worker thread sends through `send_now`."""
        return self.make_shaper(sample_time_s, send_now=self.send_now)

    def sent(self) -> np.ndarray:
        """The sends so far, shape (n, 2)."""
        with self.sends_lock:
            return np.array(self.sends)

    async def feed_ramp(
        self,
        shaper: JointTrackerShaper,
        duration_s: float,
        start: float = 0.0,
        stall_at_s: float | None = None,
        busy: bool = False,
    ) -> float:
        """Submit a ramp at ~120 Hz with uneven gaps, as the arm's caller does.

        Each target's value is the ramp at the time of its submit, so a point
        interpolated at any time lies on the same line.

        Args:
            shaper: The shaper under test.
            duration_s: How long to feed.
            start: Ramp value at the first submit.
            stall_at_s: Block the event loop for 0.1 s this long into the feed.
            busy: Also block the loop for 20-40 ms every 5-30 ms, as serve's loop
                is held up by the agent, the scene, the cameras and the web.
        Returns:
            The last value submitted.
        """
        rng = np.random.default_rng(7)
        t0 = time.monotonic()
        value = start
        hog = asyncio.create_task(self.hog_loop(rng)) if busy else None
        try:
            while (elapsed := time.monotonic() - t0) < duration_s:
                value = start + self.SPEED * elapsed
                shaper.submit(np.full(8, value))
                if stall_at_s is not None and elapsed >= stall_at_s:
                    stall_at_s = None
                    time.sleep(0.1)  # the loop is held up, as by a slow callback
                gap_s = 0.026 if rng.random() < 0.05 else rng.uniform(0.004, 0.013)
                await asyncio.sleep(gap_s)
        finally:
            if hog is not None:
                hog.cancel()
        return value

    @staticmethod
    async def hog_loop(rng: np.random.Generator) -> None:
        """Hold the event loop up for 20-40 ms at a time, often."""
        while True:
            time.sleep(rng.uniform(0.02, 0.04))
            await asyncio.sleep(rng.uniform(0.005, 0.03))

    def steps(self, sends: np.ndarray, period_s: float) -> np.ndarray:
        """Each point's move along the ramp, in sample periods of the ramp."""
        return np.diff(sends[:, 1]) / (self.SPEED * period_s)

    async def test_uneven_targets_come_out_one_period_of_motion_apart(self) -> None:
        """Each point moves the reference one sample period of the ramp on."""
        shaper = self.thread_shaper()
        await self.feed_ramp(shaper, 1.0)
        sends = self.sent()
        # The first point goes out at once, ahead of the reference's delay; the
        # next ones ease into it (steps of 0.85 period rising to 1). After that:
        steps = self.steps(sends[len(sends) // 2 : -3], BATCH_SAMPLE_TIME_S)
        self.assertGreater(len(steps), 15)
        # Taking the newest raw target at each slot put a third of the steps
        # more than 20% off; now nine in ten are within 5% of one period.
        self.assertLess(float(np.percentile(np.abs(steps - 1.0), 90)), 0.05)

    async def test_a_busy_event_loop_does_not_delay_the_points(self) -> None:
        """The thread keeps the schedule while the loop is held up 20-40 ms often."""
        shaper = self.thread_shaper()
        await self.feed_ramp(shaper, 1.5, busy=True)
        sends = self.sent()[3:]
        gaps = np.diff(sends[:, 0])
        late = np.abs(gaps - BATCH_SAMPLE_TIME_S)
        self.assertGreater(len(gaps), 50)
        # Paced on the loop, these spread over 20-50 ms. On a thread of its own,
        # nine in ten sends are within 3 ms of the period, and none bunch.
        self.assertLess(float(np.percentile(late, 90)), 0.003)
        # A send the OS wakes late shortens the next gap by as much; a busy
        # CI runner does that now and then. Bunching is a gap near zero.
        self.assertGreater(float(gaps.min()), BATCH_SAMPLE_TIME_S / 2)
        # Targets reach the shaper in bursts, yet the reference still moves
        # steadily: most points are one period on, and none jumps.
        steps = self.steps(sends, BATCH_SAMPLE_TIME_S)
        # A shared CI runner wakes the thread a little late now and then, which
        # spreads the steps; bursts would put them near 0 or 1.5.
        self.assertLess(float(np.median(np.abs(steps - 1.0))), 0.1)
        self.assertLessEqual(float(steps.max()), 1.5 + 1e-6)  # MAX_STEP_SAMPLES

    async def test_slots_never_bunch_after_a_stall(self) -> None:
        """A stalled loop leaves the schedule alone: no burst follows it."""
        shaper = self.thread_shaper()
        await self.feed_ramp(shaper, 0.6, stall_at_s=0.25)
        sends = self.sent()
        gaps = np.diff(sends[:, 0])
        self.assertGreaterEqual(float(gaps.min()), BATCH_SAMPLE_TIME_S - EARLY_SLACK_S)
        values = list(sends[:, 1])
        self.assertEqual(values, sorted(values))

    async def test_the_end_of_a_stream_is_reached_and_held(self) -> None:
        """Reaches the last target, never goes past it, then sends nothing."""
        shaper = self.thread_shaper()
        last = await self.feed_ramp(shaper, 0.3)
        await asyncio.sleep(0.3)
        sends = self.sent()
        self.assertAlmostEqual(float(sends[-1, 1]), last, places=9)
        self.assertLessEqual(float(sends[:, 1].max()), last + 1e-9)
        await asyncio.sleep(0.1)
        self.assertEqual(len(self.sent()), len(sends))

    async def test_after_a_pause_the_next_target_goes_out_at_once(self) -> None:
        """A target after a gap in the stream is sent as is, not reached by steps."""
        shaper = self.thread_shaper()
        await self.feed_ramp(shaper, 0.2)
        await asyncio.sleep(0.15)  # longer than PAUSE_SAMPLES sample periods
        count = len(self.sent())
        shaper.submit(np.full(8, 5.0))
        await self.wait_for_sends(count + 1)
        self.assertAlmostEqual(float(self.sent()[count, 1]), 5.0, places=9)

    async def test_reset_drops_the_stream_being_played(self) -> None:
        """Sends nothing more of a stream after reset, and the next target at once."""
        shaper = self.thread_shaper()
        await self.feed_ramp(shaper, 0.2)  # the reference trails the targets
        shaper.reset()
        count = len(self.sent())
        await asyncio.sleep(0.1)
        self.assertEqual(len(self.sent()), count)
        shaper.submit(np.full(8, 3.0))
        await self.wait_for_sends(count + 1)
        self.assertAlmostEqual(float(self.sent()[count, 1]), 3.0, places=9)

    async def test_a_kick_in_the_correction_is_bounded_per_point(self) -> None:
        """A correction moves at most CORRECTION_STEP_RAD per point; the first
        after a reset is taken as it is."""
        from almond_axol.robot.joint_tracker import CORRECTION_STEP_RAD

        corrections: list[float] = []

        def record(target: np.ndarray) -> bool:
            corrections.append(float(target[0]) - 0.5)  # the held target is 0.5
            return True

        shaper = self.make_shaper(BATCH_SAMPLE_TIME_S, send_now=record)
        solves = 0

        def kick_once() -> None:
            nonlocal solves
            solves += 1
            # The fifth solve's correction jumps by 0.15 rad, then drops back.
            self.tracker.extra_compensation = 0.15 if solves == 5 else 0.0

        self.tracker.on_solve = kick_once
        t0 = time.monotonic()
        while time.monotonic() - t0 < 0.4:  # hold 0.5 rad, streaming
            shaper.submit(np.full(8, 0.5))
            await asyncio.sleep(0.008)
        self.assertGreater(len(corrections), 8)
        self.assertAlmostEqual(corrections[0], COMPENSATION_RAD)  # as is
        changes = np.abs(np.diff(corrections))
        self.assertLessEqual(float(changes.max()), CORRECTION_STEP_RAD + 1e-9)
        self.assertGreater(max(corrections), COMPENSATION_RAD + 1e-6)  # it moved
        self.assertAlmostEqual(corrections[-1], COMPENSATION_RAD)  # and came back

    async def test_aclose_stops_the_worker_thread(self) -> None:
        """Leaves no worker thread running after aclose."""
        shaper = self.thread_shaper()
        shaper.submit(np.zeros(8))
        await self.wait_for_sends(1)
        thread = shaper._thread
        self.assertIsNotNone(thread)
        await shaper.aclose()
        self.assertFalse(thread.is_alive())

    async def wait_for_sends(self, count: int) -> None:
        """Wait until the worker thread has sent `count` points."""
        async with asyncio.timeout(TIMEOUT_S):
            while len(self.sent()) < count:
                await asyncio.sleep(0.001)
