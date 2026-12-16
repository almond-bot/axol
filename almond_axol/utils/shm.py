"""Shared memory that works the same on Python 3.12 and 3.13+.

``SharedMemory(track=...)`` arrived in Python 3.13. The robot runs 3.12 when
Joint Tracker is installed (reforge-core needs it), and passing ``track`` there
raises ``TypeError``. :func:`open_shared_memory` takes the same arguments on
both. On 3.12 an untracked block is opened without registering it with the
resource tracker, which is what ``track=False`` does on 3.13: the tracker would
otherwise unlink a block this process only attached to when it exits, and
spawned processes share one tracker, so unregistering after the fact would
also drop the owner's registration.
"""

from __future__ import annotations

import sys
import threading
from multiprocessing import resource_tracker, shared_memory

_HAS_TRACK = sys.version_info >= (3, 13)
# Serializes the brief swap of resource_tracker.register on 3.12.
_REGISTER_LOCK = threading.Lock()


def _skip_register(name: str, rtype: str) -> None:
    del name, rtype


def open_shared_memory(
    name: str | None = None,
    create: bool = False,
    size: int = 0,
    *,
    track: bool = True,
) -> shared_memory.SharedMemory:
    """``SharedMemory(name, create, size, track=track)`` on any Python."""
    if _HAS_TRACK:
        return shared_memory.SharedMemory(
            name=name, create=create, size=size, track=track
        )
    if track:
        return shared_memory.SharedMemory(name=name, create=create, size=size)
    with _REGISTER_LOCK:
        register = resource_tracker.register
        resource_tracker.register = _skip_register
        try:
            return shared_memory.SharedMemory(name=name, create=create, size=size)
        finally:
            resource_tracker.register = register
