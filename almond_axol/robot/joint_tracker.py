"""Joint Tracker shaping of one arm's position targets."""

from __future__ import annotations

import asyncio
import logging
import os
import statistics
import threading
import time
from collections import deque
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import numpy as np

from ..constants import ARM_JOINTS
from ..utils.reforge_license import use_saved_license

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
# The caller counts as running at the sample rate when the median of its last
# _RATE_WINDOW submit intervals is within _RATE_TOLERANCE of the sample interval.
# The median ignores a stall and the burst that follows it.
_RATE_WINDOW = 31
_RATE_MIN_INTERVALS = 15
_RATE_TOLERANCE = 0.1
# In order, time without a target [s] before the last one is solved again, and at
# least two sample intervals. A repeat ahead of a target that is only late kicks the
# arm, so this outlasts the event loop's usual stalls. It stays under axol-rt's 150 ms
# watchdog, which would report a stalled stream.
_HOLD_AFTER_S = 0.1
# In order, the most waiting targets solved in one pass. With more, the arm would
# trail the caller too far, so only the newest is solved.
_MAX_IN_ORDER = 24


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
    """Shape one arm's position targets with Joint Tracker.

    Joint Tracker models consecutive references as one sample interval apart. A
    caller that submits at the sample rate produces such a sequence, one step per
    target, however unevenly the calls land. Dropping or repeating one of its
    targets makes the reference step by two intervals or by none, and the
    compensation turns that into a kick of several degrees. For that caller the
    worker therefore solves every target once, in order, as it arrives. After a
    delay it solves all that are waiting and sends only the last result. If targets
    stop, it solves the last one again each interval.

    At any other submit rate, targets are not one interval apart, and the worker
    uses a tick grid instead, with at most one target per interval. The worker solves and sends one compensated target per sample interval of
    `sample_time_s`. The first target it takes starts a tick grid at that time, and
    tick k falls k intervals later. In each interval the worker solves the newest
    target waiting at its tick. If none is waiting, it waits until the next tick and
    solves a target on arrival. If none arrives, it solves the most recent target
    again, so the arm keeps getting one command per interval. Solve time never moves
    the grid.

    The worker runs until `reset` or `aclose`. The Python stream keeps a history of
    every point it appends, so memory grows by one point per solve until `reset`
    replaces the stream. Call `reset` between sessions to free that memory.
    """

    def __init__(
        self,
        model_dir: str,
        sample_time_s: float,
        send: Callable[[np.ndarray], Awaitable[None]],
        *,
        label: str,
    ) -> None:
        """Load the Joint Tracker models for one arm and open its stream.

        Args:
            model_dir: Joint Tracker model bundle directory.
            sample_time_s: Tick grid interval [s]. Joint Tracker solves and sends one
                target per interval, and it assumes this spacing between commands.
            send: Coroutine function that receives each compensated target, an
                8-vector laid out like the submitted target.
            label: Arm name, `"left"` or `"right"`, used in log and error text.
        Raises:
            RuntimeError: If reforge-core cannot be imported.
            LicenseError: From reforge-core, if this host has no valid
                Joint Tracker license.
        """
        try:
            from reforge_core.control.joint_tracker import (
                JointTrackerConfig,
                JointTrackerInterface,
                JointTrackerOptimizerOptions,
            )
        except ImportError as exc:
            raise RuntimeError(
                f"Joint Tracker for the {label} arm needs reforge-core. "
                "Press Update in the control panel to install it, or install "
                "almond-axol[joint-tracker] on Python 3.12 or 3.13."
            ) from exc
        config = JointTrackerConfig(
            num_joints=_N_ARM_JOINTS,
            modeled_axis_indices=list(range(_N_ARM_JOINTS)),
            sample_time_s=sample_time_s,
            model_directory=os.path.expanduser(model_dir),
            # Joint Tracker uses the B-spline command basis.
            optimizer_options=JointTrackerOptimizerOptions(
                n_apply_scale=_N_APPLY_SCALE, basis_mode="b_spline"
            ),
        )
        # reforge-core checks the license when it loads the models.
        use_saved_license()
        # reforge-core is imported lazily, so its types are not available here.
        self._tracker: Any = JointTrackerInterface(config)
        self._buffer: Any = self._tracker.process_trajectory_stream_mode()
        self._send = send
        self._label = label
        self._sample_time_s = sample_time_s
        # Serializes stream access between the solve thread and reset() or aclose().
        self._lock = threading.Lock()
        # Bumped by reset(). A solve taken in an older generation never reaches the
        # stream, and its result is never sent.
        self._generation = 0
        # True once the current stream holds a point, so reset() must replace it.
        self._stream_used = False
        # Targets the worker has not taken yet, oldest first. The bound only matters
        # while the worker cannot run; _MAX_IN_ORDER is applied on the take.
        self._pending: deque[np.ndarray] = deque(maxlen=_MAX_IN_ORDER + 1)
        # Times of the last submits [s], for the submit rate.
        self._submit_times: deque[float] = deque(maxlen=_RATE_WINDOW + 1)
        # Last target the worker took. A tick with no new target solves it again.
        self._hold: np.ndarray | None = None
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
        """Queue one arm target for the worker, without waiting for the solve.

        At the sample rate every target is solved in order. At other rates only the
        newest waiting target is solved at the next tick. The first submit on an event loop starts the worker
        there. A submit from another loop replaces the worker and its Event, which
        cannot be used on a second loop.

        Args:
            q: Arm target [rad], shape `(8,)`: seven arm joints in the joint frame,
                then the gripper. The values are copied.
        Raises:
            RuntimeError: If the shaper is closed, from the start of `aclose` on.
            Exception: The error that stopped the worker. The first submit after the
                worker stops raises it and queues nothing. The next submit restarts
                the worker.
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
            self._worker = loop.create_task(self._run())
        target = np.array(q, dtype=np.float64)
        if self._trace is not None:
            self._trace.write("in", target)
        self._submit_times.append(loop.time())
        self._pending.append(target)
        self._wake.set()

    def reset(self) -> None:
        """Drop the held and unread targets, in-flight results and the error.

        The worker then waits for the next submit and starts a new tick grid at that
        target. If the stream holds points, it is replaced with a fresh one. A solve
        that has not reached the stream yet is dropped, and so is its result. A send
        already under way is not stopped. The call waits for a running solve to
        finish, up to one solve time. It is safe to call without a running event
        loop. After `aclose` has started, it does nothing.
        """
        if self._closed:
            return
        self._error = None
        with self._lock:
            # The worker takes its target under this lock, so a take never straddles a
            # reset.
            self._pending.clear()
            self._hold = None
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
        """Solve and send targets until cancelled.

        While the caller submits at the sample rate, `_run_in_order_pass` solves
        every target. Otherwise at most one target per sample interval is solved:

        Tick k of the grid falls at `t0 + k * sample_time_s`, where `t0` is the loop
        time at which the grid's first target is taken. Interval k runs from tick k
        to tick k + 1 and gets one solve:

        - At tick k, the newest waiting target is solved.
        - If none is waiting, a target that arrives before tick k + 1 is solved on
          arrival, and it belongs to interval k.
        - If none arrives by tick k + 1, the most recent target is solved again. This
          filler also belongs to interval k, although it runs at tick k + 1.

        A solve that runs past the end of an interval leaves that interval without a
        solve. The worker logs one warning, jumps to the interval that holds the
        current time, and does not solve to catch up. A `reset` ends the grid. The
        worker starts a new grid at the next target, within one interval. A failure
        resets the stream, is logged and kept for the next submit, and the worker
        returns.
        """
        loop = asyncio.get_running_loop()
        dt_s = self._sample_time_s
        # Loop time of tick 0 of the grid, or None before a target starts one.
        t0_s: float | None = None
        generation = 0  # generation the grid started in
        k = 0  # interval whose solve comes next
        while True:
            if self._submits_at_sample_rate():
                t0_s = None  # a later return to the grid starts a new one
                try:
                    await self._run_in_order_pass()
                except Exception as exc:
                    self._stop_after_error(exc)
                    return
                continue
            deadline_s: float | None = None  # no grid: wait with no deadline
            if t0_s is not None:
                tick_s = t0_s + k * dt_s
                await asyncio.sleep(max(0.0, tick_s - loop.time()))
                now_s = loop.time()
                if now_s >= tick_s + dt_s:  # a solve ran past interval k
                    next_k = int((now_s - t0_s) // dt_s)
                    _logger.warning(
                        "Joint Tracker on the %s arm fell behind and skipped %d "
                        "interval(s). No target was sent for them.",
                        self._label,
                        next_k - k,
                    )
                    k = next_k
                    tick_s = t0_s + k * dt_s
                deadline_s = tick_s + dt_s
            generation_now, target = await self._take_point(
                None if t0_s is None else generation, deadline_s
            )
            if target is None:  # a reset ended the grid, so restart it here
                t0_s = None
                continue
            if t0_s is None:  # the first target starts the grid, as interval 0
                t0_s, generation, k = loop.time(), generation_now, 0
            try:
                await self._solve_and_send(generation, [target])
            except Exception as exc:
                self._stop_after_error(exc)
                return
            k += 1

    def _submits_at_sample_rate(self) -> bool:
        """Whether the caller's recent submits are one sample interval apart."""
        if len(self._submit_times) <= _RATE_MIN_INTERVALS:
            return False
        times = list(self._submit_times)
        interval_s = statistics.median(b - a for a, b in zip(times, times[1:]))
        return (
            abs(interval_s - self._sample_time_s)
            <= _RATE_TOLERANCE * self._sample_time_s
        )

    async def _run_in_order_pass(self) -> None:
        """Wait for targets, solve all that are waiting in order, send the last.

        Without a target for `_HOLD_AFTER_S`, the held target is solved again, then
        once per interval until a target arrives. With no held target, which is the
        case after a reset, it waits for a target.
        """
        dt_s = self._sample_time_s
        wait_s = max(_HOLD_AFTER_S, 2 * dt_s)
        while True:
            # Clear before the check, so a submit in between is not missed.
            self._wake.clear()
            with self._lock:
                generation = self._generation
                targets = list(self._pending)
                self._pending.clear()
                if targets:
                    self._hold = targets[-1]
                hold = self._hold
            if targets:
                break
            try:
                await asyncio.wait_for(
                    self._wake.wait(), None if hold is None else wait_s
                )
            except TimeoutError:
                if hold is not None:
                    await self._solve_and_send(generation, [hold])
                wait_s = dt_s
        if len(targets) > _MAX_IN_ORDER:
            _logger.warning(
                "Joint Tracker on the %s arm fell behind and dropped at least %d "
                "target(s). The arm may jump.",
                self._label,
                len(targets) - 1,
            )
            targets = targets[-1:]
        await self._solve_and_send(generation, targets)

    async def _solve_and_send(self, generation: int, targets: list[np.ndarray]) -> None:
        """Solve targets in order off the event loop, then send the last result.

        Args:
            generation: Generation the targets were taken in. After a reset, nothing
                is sent.
            targets: Raw arm targets [rad], each of shape `(8,)`, oldest first.
        """

        def solve_all() -> np.ndarray | None:
            """Solve every target and return the last compensated one."""
            compensated = None
            for target in targets:
                compensated = self._solve(generation, target)
            return compensated

        compensated = await asyncio.get_running_loop().run_in_executor(None, solve_all)
        # reset() ran during the solve, so this result must not be sent.
        if compensated is not None and generation == self._generation:
            if self._trace is not None:
                self._trace.write("out", compensated)
            await self._send(compensated)

    async def _take_point(
        self, grid_generation: int | None, deadline_s: float | None
    ) -> tuple[int, np.ndarray | None]:
        """Take the newest waiting target, or wait for one until the deadline.

        A target that arrives before the deadline is taken as soon as it arrives.
        Without one by the deadline, the held target is returned again, so the caller
        solves it as the filler. A reset changes the generation, which ends a grid
        that already started. Then no target is taken for that grid.

        Args:
            grid_generation: Generation the grid started in, or None before the grid
                starts. Only a started grid can be ended by a reset.
            deadline_s: Loop time [s] at which to stop waiting, or None to wait for a
                target with no deadline.
        Returns:
            The current generation, and the target to solve. The target is None if a
            reset ended the grid.
        """
        loop = asyncio.get_running_loop()
        while True:
            # Clear the wake-up before the check, so a submit between the check and the
            # wait is not missed.
            self._wake.clear()
            with self._lock:
                generation = self._generation
                if grid_generation is not None and generation != grid_generation:
                    return generation, None
                if self._pending:
                    self._hold = self._pending[-1]
                    self._pending.clear()
                    return generation, self._hold
                if deadline_s is not None and loop.time() >= deadline_s:
                    return generation, self._hold  # no new target: the filler
            timeout_s = None if deadline_s is None else deadline_s - loop.time()
            try:
                await asyncio.wait_for(self._wake.wait(), timeout_s)
            except TimeoutError:
                pass  # the deadline passed, so the next check returns the held target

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
