"""Joint Tracker shaping of one arm's position targets."""

from __future__ import annotations

import asyncio
import logging
import math
import os
import threading
import time
from collections import deque
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import numpy as np

from ..constants import ARM_JOINTS

_logger = logging.getLogger(__name__)

# Joint Tracker compensates the arm joints. The eighth value of a target, index 7,
# is the gripper, which passes through unchanged.
_N_ARM_JOINTS = len(ARM_JOINTS)
# A near-zero scale keeps the native apply stride at its floor of one sample, so
# each solve returns the compensated point for the target it appended.
_N_APPLY_SCALE = 1.0e-9
# A folder to trace each arm's Joint Tracker into, for comparing what goes in with
# what comes out. Unset, nothing is traced.
TRACE_DIR_ENV = "AXOL_JOINT_TRACKER_TRACE_DIR"
# Batch 1 solves the incoming motion as it was this many sample periods ago, so a
# target that arrives a little late is still there to interpolate. The caller
# streams at about 120 Hz with gaps up to ~25 ms; at 60 Hz this is 25 ms.
DELAY_SAMPLES = 1.5
# A target that comes this many sample periods (and at least PAUSE_MIN_S) after
# the one before it starts a new stream: it goes out at once, as the first target
# after a pause, instead of being reached by interpolation.
PAUSE_SAMPLES = 4.0
PAUSE_MIN_S = 0.05
# Most targets kept for interpolation. The worker prunes the ones it has passed,
# so this only bounds a stream the worker cannot keep up with.
_MAX_SAMPLES = 256


class _Trace:
    """CSV of every target in and every compensated point out, for one arm.

    Rows are ``wall_time_s,event,q0..q7`` with ``event`` ``in`` (a submit) or
    ``out`` (a send to the arm), in the order they happen. Wall time lines the
    rows up with other recordings, such as a CAN trace. Submits and sends come
    from different threads, so writes take a lock.
    """

    def __init__(self, folder: str, label: str) -> None:
        path = Path(folder).expanduser()
        path.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        self.path = path / f"joint_tracker-{label}-{stamp}.csv"
        self._file = self.path.open("w", buffering=1)
        self._lock = threading.Lock()
        joints = ",".join(f"q{i}" for i in range(_N_ARM_JOINTS + 1))
        self._file.write(f"wall_time_s,event,{joints}\n")

    def write(self, event: str, q: np.ndarray) -> None:
        line = f"{time.time():.6f},{event}," + ",".join(f"{v:.6f}" for v in q) + "\n"
        with self._lock:
            if not self._file.closed:
                self._file.write(line)

    def close(self) -> None:
        with self._lock:
            self._file.close()


class JointTrackerShaper:
    """Shape one arm's position targets with Joint Tracker in a worker.

    With the default batch size of 1, the worker solves one point every
    `sample_time_s`, the time step Joint Tracker's model assumes between commands,
    on a fixed schedule, and sends the compensated point. Each point is the
    submitted motion interpolated at `DELAY_SAMPLES` sample periods before its
    slot, so consecutive points are exactly one sample period of the motion
    apart however unevenly the targets arrived. Taking the newest raw target at
    each slot instead made steps of one to three caller periods at uneven times,
    and the realtime core, which follows each target as it lands, jittered. The
    first target after a pause goes out at once. When the stream ends, the worker
    reaches its last target, never past it, and then sends nothing until the next
    submit; the realtime core holds the last target. Pacing also leaves the CPU
    to the caller: a solve takes about 6 ms per arm on an Orin NX, and solving
    at the caller's rate slowed teleop's IK and VR input.

    With a batch size N above 1, the worker waits for N targets, solves them in
    one call and sends the N compensated points one `sample_time_s` apart. Only
    the newest N targets are solved. The next batch is solved while the current
    one plays out, as soon as its targets are pending. Nothing is re-sent while
    the worker waits for a full batch, so the arm holds its last point.

    The worker runs until `reset` or `aclose`. The Python stream keeps a history
    of every point it appends, so memory grows with each solve, by N points per
    solve in batch mode, until `reset` replaces the stream. Call `reset` between
    sessions to free that memory.
    """

    def __init__(
        self,
        model_dir: str,
        sample_time_s: float,
        send: Callable[[np.ndarray], Awaitable[None]],
        *,
        label: str,
        batch_size: int = 1,
    ) -> None:
        """Load the Joint Tracker models for one arm and open its stream.

        With a batch size above 1, construction also solves once on a temporary
        stream to read the model horizon, so it takes one extra solve time.

        Args:
            model_dir: Joint Tracker model bundle directory.
            sample_time_s: Fixed time step [s] that Joint Tracker assumes between
                commands. It is also the spacing of the sent points.
            send: Coroutine function that receives each compensated target, an
                8-vector laid out like the submitted target.
            label: Arm name, `"left"` or `"right"`, used in log and error text.
            batch_size: Compensated points that Joint Tracker solves and sends
                together. Fixed for the life of the shaper. It must not exceed the
                model horizon.
        Raises:
            ValueError: If `batch_size` is not an integer of 1 or more, or is larger
                than the model horizon.
            RuntimeError: If reforge-core cannot be imported.
            LicenseError: From reforge-core, if this host has no valid
                Joint Tracker license.
        """
        if (
            isinstance(batch_size, bool)
            or not isinstance(batch_size, int)
            or batch_size < 1
        ):
            raise ValueError(
                "Joint Tracker batch size must be a whole number of 1 or more, got "
                f"{batch_size!r}."
            )
        try:
            from reforge_core.control.joint_tracker import (
                JointTrackerConfig,
                JointTrackerInterface,
                JointTrackerOptimizerOptions,
            )
        except ImportError as exc:
            raise RuntimeError(
                f"Joint Tracker for the {label} arm needs reforge-core. "
                "Install almond-axol[joint-tracker] on Python 3.12."
            ) from exc

        def open_tracker(n_apply_scale: float) -> Any:
            """Build this arm's Joint Tracker interface at one apply scale."""
            config = JointTrackerConfig(
                num_joints=_N_ARM_JOINTS,
                modeled_axis_indices=list(range(_N_ARM_JOINTS)),
                sample_time_s=sample_time_s,
                model_directory=os.path.expanduser(model_dir),
                optimizer_options=JointTrackerOptimizerOptions(
                    n_apply_scale=n_apply_scale
                ),
            )
            return JointTrackerInterface(config)

        n_apply_scale = _N_APPLY_SCALE
        if batch_size > 1:
            horizon_samples = _horizon_samples(open_tracker(1.0), label)
            if batch_size > horizon_samples:
                raise ValueError(
                    f"Joint Tracker batch size {batch_size} exceeds the model horizon "
                    f"of {horizon_samples} samples for the {label} arm. Use a batch "
                    f"size of {horizon_samples} or less."
                )
            # The native stride is the horizon times the scale, rounded down. At scale
            # 1.0 the stride is `horizon_samples`, so this scale gives a stride of
            # `batch_size`. The +0.5 keeps the product away from a rounding boundary.
            n_apply_scale = (batch_size + 0.5) / horizon_samples
        # reforge-core is imported lazily, so its types are not available here.
        self._tracker: Any = open_tracker(n_apply_scale)
        self._buffer: Any = self._tracker.process_trajectory_stream_mode()
        self._send = send
        self._label = label
        self._sample_time_s = sample_time_s
        self._batch_size = batch_size
        # Serializes stream access between the solve thread and reset() or aclose().
        self._lock = threading.Lock()
        # Bumped by reset(). A solve taken in an older generation never reaches the
        # stream, and its result is never sent.
        self._generation = 0
        # True once the current stream holds a point, so reset() must replace it.
        self._stream_used = False
        # Batch 1: recent targets and when they were submitted (event-loop time),
        # oldest first, for the worker to interpolate. Guarded by `_pending_lock`.
        self._samples: deque[tuple[float, np.ndarray]] = deque(maxlen=_MAX_SAMPLES)
        self._delay_s = DELAY_SAMPLES * sample_time_s
        self._pause_s = max(PAUSE_SAMPLES * sample_time_s, PAUSE_MIN_S)
        # Batch mode: the newest `batch_size` targets not taken yet. A full deque
        # drops its oldest target on each submit.
        self._pending: deque[np.ndarray] = deque(maxlen=batch_size)
        # Guards `_pending`. It is held only to copy or take targets, never across a
        # solve, so submit does not wait for one.
        self._pending_lock = threading.Lock()
        # The worker and the Event that wakes it belong to one event loop. A submit
        # from another loop replaces both.
        self._loop: asyncio.AbstractEventLoop | None = None
        self._wake = asyncio.Event()
        self._worker: asyncio.Task[None] | None = None
        # Failure from the worker, raised once by the next submit().
        self._error: Exception | None = None
        # Set by aclose(). A closed shaper refuses targets and never solves again.
        self._closed = False
        trace_dir = os.environ.get(TRACE_DIR_ENV, "").strip()
        self._trace = _Trace(trace_dir, label) if trace_dir else None
        if self._trace is not None:
            _logger.info(
                "Joint Tracker trace for the %s arm: %s", label, self._trace.path
            )

    def submit(self, q: np.ndarray) -> None:
        """Queue one arm target for compensation without waiting for the solve.

        With batch size 1, the target joins the stream the worker interpolates,
        stamped with the time of the submit. With a larger batch size, it joins
        the pending targets, and only the newest ones are solved. The first submit on an event loop starts the worker there. A submit
        from another loop replaces the worker and its Event, which cannot be used on
        a second loop.

        Args:
            q: Arm target [rad], shape `(8,)`: seven arm joints in the joint
                frame, then the gripper. The values are copied.
        Raises:
            RuntimeError: If the shaper is closed, from the start of `aclose` on.
            Exception: The error that stopped the worker. The first submit after
                the worker stops raises it and queues nothing. The next submit
                restarts the worker.
        """
        if self._closed:
            raise RuntimeError("Joint Tracker is closed")
        if self._error is not None:
            error, self._error = self._error, None
            raise error
        loop = asyncio.get_running_loop()
        if loop is not self._loop:
            self._loop = loop
            self._wake = asyncio.Event()
            self._worker = None  # the old worker belongs to the other loop
        if self._worker is None or self._worker.done():
            self._worker = loop.create_task(
                self._run_batched() if self._batch_size > 1 else self._run()
            )
        target = np.array(q, dtype=np.float64)
        if self._trace is not None:
            self._trace.write("in", target)
        # Not `_lock`: a solve holds that for its whole run.
        with self._pending_lock:
            if self._batch_size > 1:
                self._pending.append(target)
            else:
                self._samples.append((loop.time(), target))
        self._wake.set()

    def reset(self) -> None:
        """Drop the held, unread and pending targets, in-flight results and the error.

        The worker then waits for the next submit before it sends again. In batch
        mode, the rest of a batch that is playing out is dropped too. If the stream
        holds points, it is replaced with a fresh one. A solve that has not reached
        the stream yet is dropped, and so is its result. A send already under way is
        not stopped. The call waits for a running solve to finish, up to one solve
        time. It is safe to call without a running event loop. After `aclose` has
        started, it does nothing.
        """
        if self._closed:
            return
        self._error = None
        with self._lock:
            # The worker's take holds this lock, so no take straddles a reset. A batch
            # taken before the bump keeps the old generation, and its solve drops it.
            with self._pending_lock:
                self._pending.clear()
                self._samples.clear()
            self._generation += 1
            if self._stream_used:
                self._buffer.close()
                self._buffer = self._tracker.process_trajectory_stream_mode()
                self._stream_used = False

    async def aclose(self) -> None:
        """Stop the worker, wait for it to exit and close the Joint Tracker stream.

        Targets are refused from the start of this call, so no worker restarts
        while the old one stops. A solve already running finishes, and its result
        is discarded. Calling this again is safe.
        """
        self._closed = True
        worker = self._worker
        # A finished worker, such as one left by a closed event loop, has nothing to
        # cancel, and waiting on it from another loop raises.
        if worker is not None and not worker.done():
            worker.cancel()
            await asyncio.wait({worker})
        self._worker = None
        with self._lock:
            self._buffer.close()
        if self._trace is not None:
            self._trace.close()

    async def _run(self) -> None:
        """Solve one point per sample period on a fixed schedule until stopped.

        Joint Tracker's model steps `sample_time_s` between commands, so the worker
        solves on that schedule. At each slot it interpolates the submitted
        motion at `DELAY_SAMPLES` sample periods before the slot, solves that
        point in a thread and sends the result. A point is never past the newest
        target, so a stream that ends is reached and held, not overshot. A slot
        that comes late moves the schedule rather than being made up in a burst,
        and its point is taken at the time it actually runs, so every point is
        where the motion was at its own time.

        With no target newer than the last point, the worker waits for a submit
        and sends nothing. The first target after a pause (no worker, an idle
        worker, or a gap of `PAUSE_SAMPLES` sample periods in the targets) is
        solved and sent at once. A failure resets the stream, is logged and kept
        for the next submit, and the worker returns.

        The worker runs on the caller's event loop: the targets come from that
        loop and every send goes back through it, so a thread of its own would
        not send any steadier when the loop is late.
        """
        loop = asyncio.get_running_loop()
        generation = self._generation
        # Submit time of the motion the last sent point stands for.
        playhead_s = -math.inf
        # The slot of the last send, or None while the worker is idle.
        slot_s: float | None = None
        # The slot of the last send, kept while idle: no two sends come closer
        # than one sample period.
        last_slot_s = -math.inf
        while True:
            if generation != self._generation:  # reset() ran: forget the stream
                generation = self._generation
                playhead_s, slot_s = -math.inf, None
            if slot_s is None:
                with self._pending_lock:
                    newest = self._samples[-1] if self._samples else None
                if newest is None or newest[0] <= playhead_s:
                    # submit() runs on this loop, so none can land between the check
                    # and this clear: a wake-up set before the check is stale.
                    self._wake.clear()
                    await self._wake.wait()
                    continue
                spacing_s = last_slot_s + self._sample_time_s - loop.time()
                if spacing_s > 0.0:
                    await asyncio.sleep(spacing_s)
                    continue  # look again: reset() may have run, or newer came
                playhead_s, target = newest  # the first target after a pause
                slot_s = loop.time()
            else:
                await asyncio.sleep(
                    max(0.0, slot_s + self._sample_time_s - loop.time())
                )
                if generation != self._generation:
                    continue
                # A late slot moves the schedule: the next one is a full period on.
                slot_s = max(slot_s + self._sample_time_s, loop.time())
                step = self._next_point(playhead_s, slot_s)
                if step is None:  # the motion has not moved on since the last point
                    with self._pending_lock:
                        last_s = self._samples[-1][0] if self._samples else -math.inf
                    if slot_s - last_s > self._pause_s:
                        slot_s = None  # the stream has paused: wait for the next
                    continue
                playhead_s, target = step
            last_slot_s = slot_s
            try:
                compensated = await loop.run_in_executor(
                    None, self._solve, generation, target
                )
                # reset() ran during the solve, so this result must not be sent.
                if compensated is not None and generation == self._generation:
                    if self._trace is not None:
                        self._trace.write("out", compensated)
                    await self._send(compensated)
            except Exception as exc:
                self._stop_after_error(exc)
                return
            done_s = loop.time()
            if slot_s is not None and done_s - slot_s >= self._sample_time_s:
                # The solve or send ran past the next slot (the loop was held up):
                # the next point is a full period after this one, not at once.
                slot_s = last_slot_s = done_s
            # An instant solve can finish before the await, and then the await does
            # not yield. Yield here so other tasks run between cycles.
            await asyncio.sleep(0)

    def _next_point(
        self, playhead_s: float, slot_s: float
    ) -> tuple[float, np.ndarray] | None:
        """The point the slot at `slot_s` sends, and the submit time it stands for.

        Args:
            playhead_s: Submit time of the motion the last sent point stands for.
            slot_s: Time of this slot, on the event loop's clock.
        Returns:
            ``(time, target)``: the motion interpolated at `DELAY_SAMPLES` sample
            periods before the slot, no earlier than the last point and no later
            than the newest target. After a pause in the targets, the newest
            target. `None` when there is nothing newer than the last point.
        """
        with self._pending_lock:
            samples = list(self._samples)
            if not samples or samples[-1][0] <= playhead_s:
                return None
            # The first target after the last point, and the one before it.
            first = next(i for i, (t, _) in enumerate(samples) if t > playhead_s)
            before_s = samples[first - 1][0] if first > 0 else -math.inf
            if samples[first][0] - before_s > self._pause_s:
                # The targets stopped and started again: the newest goes out now.
                self._prune(samples[-1][0])
                return samples[-1][0], samples[-1][1].copy()
            want_s = min(max(slot_s - self._delay_s, playhead_s), samples[-1][0])
            if want_s <= playhead_s:
                return None
            self._prune(want_s)
        return want_s, _interpolate(samples, want_s)

    def _prune(self, until_s: float) -> None:
        """Drop the targets before `until_s`, keeping the last one at or before it.

        The caller holds `_pending_lock`.
        """
        samples = self._samples
        while len(samples) >= 2 and samples[1][0] <= until_s:
            samples.popleft()

    async def _run_batched(self) -> None:
        """Play out batches of `batch_size` points back to back until cancelled.

        Points go out `sample_time_s` apart on one schedule, and each batch starts
        when the previous one would have ended, so the spacing does not drift. The
        next batch is solved during the current playout, so it is ready when the
        current one ends. The worker sends nothing while it waits for a full batch.
        A reset drops the rest of the batch that is playing out. A failure resets
        the stream, is logged and kept for the next submit, and the worker returns.
        """
        loop = asyncio.get_running_loop()
        # Solve started ahead of playout: its future and the generation it was taken in.
        solving: tuple[asyncio.Future[np.ndarray | None], int] | None = None
        # Time the next batch is due if the last playout ran to its end on schedule.
        due_s: float | None = None
        try:
            while True:
                while solving is None:  # wait until a full batch is pending
                    solving = self._start_next_solve(loop)
                    if solving is None:
                        self._wake.clear()
                        await self._wake.wait()
                solve, generation = solving
                solving = None
                rows = await solve
                if rows is None:  # reset ran before the solve reached the stream
                    due_s = None
                    continue
                start_s = loop.time() if due_s is None else max(due_s, loop.time())
                for index, row in enumerate(rows):
                    # At most one solve is in flight. Start the next one as soon as
                    # its batch is full.
                    if solving is None:
                        solving = self._start_next_solve(loop)
                    point_due_s = start_s + index * self._sample_time_s
                    await asyncio.sleep(max(0.0, point_due_s - loop.time()))
                    if generation != self._generation:  # reset ran: drop the rest
                        break
                    if self._trace is not None:
                        self._trace.write("out", row)
                    await self._send(row)
                completed = generation == self._generation
                due_s = start_s + len(rows) * self._sample_time_s if completed else None
        except Exception as exc:
            self._stop_after_error(exc)
        finally:
            if solving is not None:
                solving[0].cancel()  # nothing awaits this solve any more

    def _start_next_solve(
        self, loop: asyncio.AbstractEventLoop
    ) -> tuple[asyncio.Future[np.ndarray | None], int] | None:
        """Start solving the pending targets if a full batch is waiting.

        Args:
            loop: Event loop of the worker, which owns the solve future.
        Returns:
            The solve future and the generation the batch was taken in, or `None`
            if fewer than `batch_size` targets are pending.
        """
        with self._pending_lock:
            if len(self._pending) < self._batch_size:
                return None
            targets = list(self._pending)
            self._pending.clear()
            generation = self._generation
        solve = loop.run_in_executor(None, self._solve_batch, targets, generation)
        return solve, generation

    def _stop_after_error(self, exc: Exception) -> None:
        """Log a worker failure, reset the stream and keep the error for submit.

        Args:
            exc: The error that stopped the worker. The next submit raises it once.
        """
        _logger.exception(
            "Joint Tracker stopped on the %s arm: %s. The next motion "
            "command to that arm fails with this error. The command after "
            "that restarts Joint Tracker.",
            self._label,
            exc,
        )
        # The failed solve's reference is still unread in the stream, and it would
        # delay every later output by one sample. A fresh stream drops it.
        self.reset()
        self._error = exc

    def _solve(self, generation: int, target: np.ndarray) -> np.ndarray | None:
        """Solve one raw target on the current stream. Runs in the solve thread.

        Args:
            generation: Generation the target was taken in.
            target: Raw arm target [rad], shape `(8,)`. It is not modified,
                because a held target is solved again.
        Returns:
            The compensated target, or `None` if `reset` or `aclose` ran before
            this solve reached the stream.
        Raises:
            RuntimeError: If Joint Tracker returns no point for the target.
        """
        with self._lock:
            if self._closed or generation != self._generation:
                return None
            self._stream_used = True
            self._buffer.append_reference(target[:_N_ARM_JOINTS])
            # prefill(1) runs the solve synchronously and queues its output, so
            # pop_nowait returns it at once instead of waiting for a worker thread.
            payload = (
                self._buffer.pop_nowait() if self._buffer.prefill(1) == 1 else None
            )
        if payload is None or len(payload.positions) == 0:
            raise RuntimeError(
                "Joint Tracker returned no compensated point for the "
                f"{self._label} arm."
            )
        compensated = target.copy()
        compensated[:_N_ARM_JOINTS] = payload.positions[0]
        return compensated

    def _solve_batch(
        self, targets: list[np.ndarray], generation: int
    ) -> np.ndarray | None:
        """Solve one batch of raw targets on the current stream, in the solve thread.

        Args:
            targets: Raw arm targets [rad], each shape `(8,)`, oldest first. They are
                not modified.
            generation: Generation the targets were taken in.
        Returns:
            The compensated targets, shape `(batch_size, 8)`, with each gripper value
            kept from its own target. `None` if `reset` or `aclose` ran before this
            solve reached the stream.
        Raises:
            RuntimeError: If Joint Tracker does not return one point per target.
        """
        raw = np.stack(targets)
        with self._lock:
            if self._closed or generation != self._generation:
                return None
            self._stream_used = True
            self._buffer.append_reference(raw[:, :_N_ARM_JOINTS])
            # prefill(1) runs the solve synchronously and queues its output, so
            # pop_nowait returns it at once instead of waiting for a worker thread.
            payload = (
                self._buffer.pop_nowait() if self._buffer.prefill(1) == 1 else None
            )
        returned = 0 if payload is None else len(payload.positions)
        if returned != self._batch_size:
            raise RuntimeError(
                f"Joint Tracker returned {returned} compensated points for the "
                f"{self._label} arm, expected {self._batch_size}."
            )
        raw[:, :_N_ARM_JOINTS] = payload.positions
        return raw


def _interpolate(samples: list[tuple[float, np.ndarray]], at_s: float) -> np.ndarray:
    """The target at `at_s`, linear between the two submitted around it.

    Args:
        samples: ``(submit time, target)`` pairs, oldest first.
        at_s: Time to interpolate at, clamped to the first and last sample.
    Returns:
        A new array laid out like the targets (gripper included).
    """
    for (t0, q0), (t1, q1) in zip(samples, samples[1:]):
        if t1 >= at_s:
            if t1 <= t0:
                return q1.copy()
            share = min(max((at_s - t0) / (t1 - t0), 0.0), 1.0)
            return q0 + share * (q1 - q0)
    return samples[-1][1].copy()


def _horizon_samples(tracker: Any, label: str) -> int:
    """Return the model horizon, read as the window size at apply scale 1.0.

    Solves one zero reference on a temporary stream, then closes that stream. At
    scale 1.0 a window holds one horizon of samples.

    Args:
        tracker: Joint Tracker interface built at an apply scale of 1.0.
        label: Arm name, `"left"` or `"right"`, used in error text.
    Returns:
        The model horizon [samples].
    Raises:
        RuntimeError: If Joint Tracker returns no window for the reference.
    """
    stream = tracker.process_trajectory_stream_mode()
    try:
        stream.append_reference(np.zeros((1, _N_ARM_JOINTS)))
        payload = stream.pop_nowait() if stream.prefill(1) == 1 else None
    finally:
        stream.close()
    if payload is None:
        raise RuntimeError(
            f"Joint Tracker returned no compensated point while sizing the {label} "
            "arm's batch."
        )
    return len(payload.positions)
