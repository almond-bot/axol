"""Compile the IK ahead of time when the robot's setup changes.

The compiled IK belongs to one robot model and gripper. Changing the gripper
or the mount, or plugging in Jelly, would leave the compile (minutes on a
Raspberry Pi) to the next session's start. :class:`IkWarmer` runs it in the
background instead, while the robot is idle: a separate process at the lowest
priority, off the CAN cores (:func:`almond_axol.teleop.warm.run_background`).
It is killed as soon as anything else runs, and tried again once that is over.
"""

from __future__ import annotations

import logging
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Hashable, Sequence

from ..kinematics.jax_cache import cache_dir, prune_damaged_entries

_logger = logging.getLogger(__name__)

_POLL_S = 0.5
# How long the setup must stand unchanged, with the robot idle, first: long
# enough to finish editing settings, or to press start.
_SETTLE_S = 10.0
_COMMAND = (
    sys.executable,
    "-c",
    "from almond_axol.teleop.warm import run_background; run_background()",
)


class IkWarmer:
    """Watches the setup and keeps its IK compiled.

    ``setup`` returns what the compiled IK depends on, or None when there is
    no robot to compile for. ``busy`` is true while anything else runs. Both
    are called from this object's thread.
    """

    def __init__(
        self,
        setup: Callable[[], Hashable | None],
        busy: Callable[[], bool],
        *,
        command: Sequence[str] = _COMMAND,
        settle_s: float = _SETTLE_S,
    ) -> None:
        self._setup = setup
        self._busy = busy
        self._command = list(command)
        self._settle_s = settle_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._proc: subprocess.Popen[str] | None = None
        self._building: Hashable | None = None
        self._pending: Hashable | None = None
        self._since = 0.0
        self._done: Hashable | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="ik-warm", daemon=True)
        self._thread.start()

    def shutdown(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        self._kill()

    def _run(self) -> None:
        while not self._stop.wait(_POLL_S):
            try:
                self._tick(time.monotonic())
            except Exception:  # noqa: BLE001 - an optimisation must not die loudly
                _logger.debug("IK warm-up check failed", exc_info=True)

    def _tick(self, now: float) -> None:
        busy = self._busy()
        if self._proc is not None:
            if busy or self._setup() != self._building:
                self._kill()
            elif self._proc.poll() is not None:
                self._finish()
            return
        setup = None if busy else self._setup()
        if setup is None or setup == self._done:
            self._pending = None
        elif setup != self._pending:
            self._pending, self._since = setup, now
        elif now - self._since >= self._settle_s:
            self._pending, self._building = None, setup
            self._proc = subprocess.Popen(
                self._command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
            )

    def _finish(self) -> None:
        proc, self._proc = self._proc, None
        assert proc is not None
        output = proc.communicate()[0].strip()
        # Not repeated after a failure either: the next session compiles it.
        self._done = self._building
        if proc.returncode == 0:
            _logger.info("%s", output.splitlines()[-1] if output else "IK ready")
        else:
            _logger.warning(
                "Could not prepare the IK ahead of time (exit code %s). The next "
                "session prepares it when it starts.",
                proc.returncode,
            )

    def _kill(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        proc.kill()
        proc.wait()
        if proc.stdout is not None:
            proc.stdout.close()
        # It may have died halfway through writing an entry.
        prune_damaged_entries(cache_dir(), settled_s=0.0)
