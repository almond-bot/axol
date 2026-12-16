"""The simulator's time.

The robot's code times itself: how old a picture is, how long a joint pushed,
when a gripper has settled. On a busy computer the physics and the cameras fall
behind the wall clock, and all of that would come out wrong. So the simulator's
processes read their time here instead. :class:`SimClock` goes at most as fast
as the wall clock, waits for the physics and the cameras, and stands still
between two requests. A slow computer then makes a tool take longer, and
changes nothing about what it finds.

:func:`install` puts it behind ``time.monotonic``, ``time.perf_counter`` and
``time.sleep`` in this process. Call it before anything of the robot's is
imported: some of it keeps those functions as defaults. The wall clock stays
at :func:`wall`.
"""

from __future__ import annotations

import contextlib
import importlib
import time
from multiprocessing import shared_memory
from typing import Any

import numpy as np

_monotonic, _sleep = time.monotonic, time.sleep
wall = _monotonic
wall_sleep = _sleep

# Between two steps the clock runs on by itself this far (s): a step's length.
BETWEEN_S = 0.008


class SimClock:
    """The time, shared by the simulator's processes. One of them moves it."""

    def __init__(self, name: str | None = None) -> None:
        self._shm = shared_memory.SharedMemory(
            name=name, create=name is None, size=40, track=name is None
        )
        self._own = name is None
        self.name = self._shm.name
        # A count before and after each change, the time, when that was on the
        # wall, and whether it runs.
        self._all = np.ndarray((5,), np.float64, self._shm.buf)
        if self._own:
            self._all[:] = (0.0, 0.0, _monotonic(), _monotonic(), 0.0)

    def now(self) -> float:
        a = self._all
        while True:
            end = a[1]
            at, was, runs = float(a[2]), float(a[3]), a[4]
            if a[0] == end:
                break
            _sleep(0)
        if not runs:
            return at
        return at + min(BETWEEN_S, max(0.0, _monotonic() - was))

    def sleep(self, seconds: float) -> None:
        """``time.sleep`` in this time."""
        if seconds <= 0:
            _sleep(0)
            return
        end = self.now() + seconds
        while (left := end - self.now()) > 0:
            _sleep(min(0.02, max(0.0005, left)))

    def step(self, to: float, *, runs: bool = True) -> None:
        """It is ``to`` now (never earlier than it was)."""
        a = self._all
        a[0] += 1
        a[2] = max(float(a[2]), to)
        a[3] = _monotonic()
        a[4] = 1.0 if runs else 0.0
        a[1] = a[0]

    def stand(self) -> None:
        """Stop here until the next :meth:`step`."""
        self.step(self.now(), runs=False)

    def close(self) -> None:
        self._all = self._all.copy()
        with contextlib.suppress(Exception):
            self._shm.close()
            if self._own:
                self._shm.unlink()


_installed: SimClock | None = None


def install(name: str | None = None) -> SimClock:
    """Make this process read the clock called ``name`` (None: a new one,
    which this process moves)."""
    global _installed
    clock = SimClock(name)
    time.monotonic = time.perf_counter = clock.now  # type: ignore[assignment]
    time.monotonic_ns = time.perf_counter_ns = (  # type: ignore[assignment]
        lambda: int(clock.now() * 1e9)
    )
    time.sleep = clock.sleep  # type: ignore[assignment]
    _installed = clock
    return clock


def installed() -> SimClock | None:
    return _installed


def remove() -> None:
    """Give the process its own clock back (tests)."""
    global _installed
    time.monotonic, time.sleep = _monotonic, _sleep
    time.perf_counter = _perf_counter  # type: ignore[assignment]
    time.monotonic_ns, time.perf_counter_ns = _ns
    clock, _installed = _installed, None
    if clock is not None:
        clock.close()


_perf_counter = time.perf_counter
_ns = (time.monotonic_ns, time.perf_counter_ns)


def run_on(clock: str, module: str, function: str, args: tuple[Any, ...]) -> None:
    """A child process's entry: its time from ``clock``, then
    ``module.function(*args)``. It also keeps its priority: the robot's worker
    gives way to a control loop that here waits for it."""
    import os  # noqa: PLC0415

    install(clock)
    os.nice = lambda _by: 0  # type: ignore[assignment]
    getattr(importlib.import_module(module), function)(*args)
