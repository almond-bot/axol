"""Joint Tracker shaping of one arm's position targets."""

from __future__ import annotations

import asyncio
import logging
import os
import threading
import time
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
    """Shape one arm's position targets with Joint Tracker, at most one per interval.

    The worker solves and sends one compensated target per sample interval of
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
                "Install almond-axol[joint-tracker] on Python 3.12."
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
        # Newest target the worker has not taken yet. A newer submit overwrites it.
        self._latest: np.ndarray | None = None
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

        A target that is still waiting is replaced, so only the newest one can be
        solved at the next tick. The first submit on an event loop starts the worker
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
        self._latest = target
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
            self._latest = None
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
        """Solve and send at most one target per sample interval until cancelled.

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
            k += 1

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
                if self._latest is not None:
                    self._hold, self._latest = self._latest, None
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
