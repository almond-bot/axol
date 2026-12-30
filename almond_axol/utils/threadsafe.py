"""Submit a coroutine to another thread's event loop, cancellable before it starts.

On Python 3.12, cancelling the future that ``asyncio.run_coroutine_threadsafe``
returns, before the loop has started the coroutine, still runs the
coroutine's first step: the cancel reaches the task through a callback queued
behind that step. A caller that timed out and cancelled a motor command would
then see the command go out anyway. Python 3.13 cancels the task first, and
:func:`run_coroutine_threadsafe` does the same on 3.12.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import sys
from collections.abc import Coroutine
from typing import Any, TypeVar

T = TypeVar("T")


def run_coroutine_threadsafe(
    coro: Coroutine[Any, Any, T], loop: asyncio.AbstractEventLoop
) -> concurrent.futures.Future[T]:
    """``asyncio.run_coroutine_threadsafe``, with Python 3.13's cancellation.

    A future cancelled before the loop starts the coroutine never runs it: the
    coroutine is closed instead. The task, when there is one, runs ``coro``
    itself, so code that finds it by ``Task.get_coro()`` still does.
    """
    if sys.version_info >= (3, 13):
        return asyncio.run_coroutine_threadsafe(coro, loop)
    if not asyncio.iscoroutine(coro):
        raise TypeError("A coroutine object is required")
    future: concurrent.futures.Future[T] = concurrent.futures.Future()

    def start() -> None:
        if future.cancelled():
            coro.close()
            return
        try:
            # The private helper asyncio's own run_coroutine_threadsafe uses.
            asyncio.futures._chain_future(  # type: ignore[attr-defined]
                asyncio.ensure_future(coro, loop=loop), future
            )
        except (SystemExit, KeyboardInterrupt):
            raise
        except BaseException as exc:
            if future.set_running_or_notify_cancel():
                future.set_exception(exc)
            raise

    loop.call_soon_threadsafe(start)
    return future
