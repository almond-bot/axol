"""Stop that holds for work already under way.

Planning takes seconds, on a thread nothing can end from outside. A Stop
pressed meanwhile finds no move to cancel, and the move would start once the
plan is ready. So whoever runs such work ties it to a :class:`StopFlag` with
:meth:`StopFlag.bind`, and the jog controller asks :func:`stopped` as it starts
a move, under the lock its ``cancel`` takes: the move is refused, or it has
started and ``cancel`` ends it.

The tie is a :class:`~contextvars.ContextVar`: it goes along into
``asyncio.to_thread`` and the calls made from there, not into a plain
:class:`threading.Thread`.
"""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Iterator
from contextvars import ContextVar

_BOUND: ContextVar[threading.Event | None] = ContextVar("axol_stop", default=None)


def stopped() -> bool:
    """Whether the work this runs in was stopped."""
    event = _BOUND.get()
    return event is not None and event.is_set()


class StopFlag:
    """A stop flag that can be used again: clearing it lets new work run, and
    work bound to it before stays stopped."""

    def __init__(self) -> None:
        self._now = threading.Event()

    def is_set(self) -> bool:
        event = _BOUND.get()
        return (self._now if event is None else event).is_set()

    def set(self) -> None:
        self._now.set()

    def clear(self) -> None:
        if self._now.is_set():
            self._now = threading.Event()

    @contextlib.contextmanager
    def bind(self) -> Iterator[None]:
        """Tie the work inside to the flag as it is now (work called from
        bound work stays with what that is tied to)."""
        token = _BOUND.set(_BOUND.get() or self._now)
        try:
            yield
        finally:
            _BOUND.reset(token)
