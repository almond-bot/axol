"""Joint Tracker shaping of one arm's position targets on a fixed time base."""

from __future__ import annotations

import asyncio
import logging
import os
import threading
from collections.abc import Awaitable, Callable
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


class JointTrackerShaper:
    """Shape one arm's position targets with Joint Tracker on a fixed time base.

    After the first `submit`, a worker sends one compensated target per sample
    period, whatever rate the caller submits at. Each cycle solves the newest
    unread target. With none new, it solves the last target again, so Joint
    Tracker gets one sample per period. Cycles keep to an absolute time base, so
    the period averages `sample_time_s` while a solve and send fit in it. A
    longer cycle makes the period max(solve + send time, `sample_time_s`) on
    average.

    The worker runs until `reset` or `aclose`. Joint Tracker keeps every point it
    solves in memory, about 20 MB per hour at 30 Hz. Call `reset` between
    sessions to free that memory.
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
            sample_time_s: Command sample period [s].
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
            optimizer_options=JointTrackerOptimizerOptions(
                n_apply_scale=_N_APPLY_SCALE
            ),
        )
        # reforge-core is imported lazily, so its types are not available here.
        self._tracker: Any = JointTrackerInterface(config)
        self._buffer: Any = self._tracker.process_trajectory_stream_mode()
        self._sample_time_s = sample_time_s
        self._send = send
        self._label = label
        # Serializes stream access between the solve thread and reset() or aclose().
        self._lock = threading.Lock()
        # Bumped by reset(). A solve taken in an older generation never reaches the
        # stream, and its result is never sent.
        self._generation = 0
        # True once the current stream holds a point, so reset() must replace it.
        self._stream_used = False
        # Newest target the worker has not taken yet. A newer submit overwrites it.
        self._latest: np.ndarray | None = None
        # Last target the worker took. A cycle with no new target solves it again.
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

    def submit(self, q: np.ndarray) -> None:
        """Queue one arm target for compensation without waiting for the solve.

        The target replaces any unread target. The first submit on an event loop
        starts the worker there. A submit from another loop replaces the worker
        and its Event, which cannot be used on a second loop.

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
            self._worker = loop.create_task(self._run())
        self._latest = np.array(q, dtype=np.float64)
        self._wake.set()

    def reset(self) -> None:
        """Drop the held and unread targets, any in-flight result and the stored error.

        The worker then waits for the next submit before it sends again. If the
        stream holds points, it is replaced with a fresh one. A solve that has not
        reached the stream yet is dropped, and so is its result. A send already
        under way is not stopped. The call waits for a running solve to finish, up
        to one solve time. It is safe to call without a running event loop. After
        `aclose` has started, it does nothing.
        """
        if self._closed:
            return
        self._error = None
        with self._lock:
            # The worker's take holds this lock, so no take straddles a reset.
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

    async def _run(self) -> None:
        """Run one cycle per sample period until cancelled or a step fails.

        A cycle takes the newest unread target, or else repeats the held one. It
        solves in a thread, sends the result, and waits for its tick on the time
        base. Before the first submit and after `reset`, the worker waits for the
        next submit, and the time base restarts then. A failure resets the stream,
        is logged and kept for the next submit, and the worker returns.
        """
        loop = asyncio.get_running_loop()
        next_tick_s = loop.time()
        while True:
            # Take under reset()'s lock, so no reset() can split the take.
            with self._lock:
                if self._latest is not None:
                    self._hold, self._latest = self._latest, None
                generation = self._generation
                hold = self._hold
            if hold is None:  # no target since the start or the last reset
                self._wake.clear()  # drop a wake-up left by an earlier submit
                await self._wake.wait()
                next_tick_s = loop.time()
                continue
            try:
                compensated = await loop.run_in_executor(
                    None, self._solve, generation, hold
                )
                # reset() ran during the solve, so this result must not be sent.
                if compensated is not None and generation == self._generation:
                    await self._send(compensated)
            except Exception as exc:
                _logger.exception(
                    "Joint Tracker stopped on the %s arm: %s. The next motion "
                    "command to that arm fails with this error. The command after "
                    "that restarts Joint Tracker.",
                    self._label,
                    exc,
                )
                # The failed solve's reference is still unread in the stream, and it
                # would delay every later output by one sample. A fresh stream drops it.
                self.reset()
                self._error = exc
                return
            # Ticks are absolute, so a slow wake-up does not stretch the period. A
            # cycle that overran its tick starts the next one at once, with no catch-up.
            next_tick_s = max(next_tick_s + self._sample_time_s, loop.time())
            if next_tick_s > loop.time():
                await asyncio.sleep(next_tick_s - loop.time())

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
