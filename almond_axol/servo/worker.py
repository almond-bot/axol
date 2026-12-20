"""The tracker process: SAM 3 off ``axol serve``.

``axol serve``'s GIL is shared with the arm and base command path, so the
segmenter runs in its own process (``mode="process"``, spawned like the
scene worker, at ``nice`` 5): :class:`TrackerHandle` is the serve side.

Flow, one frame in flight at a time:

1. :meth:`TrackerHandle.begin` sends the first frame and the prompt. The
   process builds the segmenter on its first message, which is when SAM 3
   loads (a few seconds), so nothing loads during normal Teleop. When SAM 3
   can't load, SAM 2.1 small runs instead (:func:`load`).
2. Each estimate that comes back frees the handle for the next frame
   (:meth:`TrackerHandle.push`). The servo sends the newest frame it has,
   so frames that arrive while one is being segmented are skipped rather
   than queued: an estimate is never older than one frame's work.
3. :meth:`TrackerHandle.poll` returns the newest estimate. Estimates from an
   earlier :meth:`begin` are dropped.

:meth:`TrackerHandle.ask` is a question of its own: every thing one frame
shows (:mod:`.things`), with what is being followed left alone. It waits
its turn behind the frame in flight, and :meth:`TrackerHandle.answer`
returns it.

``mode="thread"`` runs the same loop on a thread (tests, tools) and
``mode="inline"`` segments in the caller's thread during :meth:`begin` and
:meth:`push` (deterministic tests). The segmenter comes from ``factory``, a
zero-argument callable; in process mode it must pickle (a module-level
function or a :func:`functools.partial` of one).
"""

from __future__ import annotations

import contextlib
import logging
import multiprocessing as mp
import os
import threading
import time
import traceback
from collections.abc import Callable
from typing import Any

import numpy as np

from .segmenter import Segmenter, make_segmenter
from .things import ThingsRequest, find_things
from .tracker import Tracker, decode
from .types import FramePacket, Prompt, TargetEstimate

_logger = logging.getLogger(__name__)

PROCESS_NAME = "axol-servo"


def load(factory: Callable[[], Segmenter]) -> tuple[Segmenter, str | None]:
    """The segmenter ``factory`` builds, loaded. When it can't load and has
    a ``fallback`` (SAM 3 without its weights or access), that one instead,
    and why. Raises when neither loads."""
    segmenter = factory()
    start = getattr(segmenter, "load", None)
    if start is None:
        return segmenter, None
    try:
        start()
        return segmenter, None
    except Exception as exc:  # noqa: BLE001 - raised again without a fallback
        name = getattr(segmenter, "fallback", None)
        if name is None:
            raise
        why = f"{type(exc).__name__}: {exc}".splitlines()[0][:300]
        _logger.warning(
            "servo: %s couldn't load, using %s instead: %s",
            getattr(segmenter, "name", "the vision model"), name, why,
        )  # fmt: skip
        with contextlib.suppress(Exception):
            segmenter.close()
        other = make_segmenter(name)
        other.no_words = True  # type: ignore[attr-defined]
        other.load()  # type: ignore[attr-defined]
        return other, why


def _answer(segmenter: Segmenter, packet: Any, request: ThingsRequest) -> dict:
    """What :meth:`TrackerHandle.ask` gets back: the things, or why not."""
    began = time.perf_counter()
    try:
        things = find_things(segmenter, decode(packet), request)
    except Exception as exc:  # noqa: BLE001 - one bad frame
        _logger.warning("servo: listing a frame's things failed: %s", exc)
        return {"error": f"{exc}"}
    return {
        "things": [t.to_dict() for t in things],
        "ms": (time.perf_counter() - began) * 1000.0,
    }


def _run(conn: Any, factory: Callable[[], Segmenter]) -> None:
    """The tracker loop: one message in, one answer out, until ``stop``."""
    try:
        segmenter, why = load(factory)
    except Exception as exc:  # noqa: BLE001 - reported to the serve side
        _logger.exception("servo: the segmenter failed to start")
        with contextlib.suppress(Exception):
            conn.send(("fatal", f"{type(exc).__name__}: {exc}"))
        return
    tracker = Tracker(segmenter)
    with contextlib.suppress(Exception):
        conn.send(
            (
                "ready",
                {
                    "backend": getattr(segmenter, "name", "?"),
                    "load_s": getattr(segmenter, "load_s", None),
                    "device": getattr(segmenter, "_device", None),
                    "encoder": getattr(segmenter, "encoder", None),
                    "instead_of": why,
                },
            )
        )
    try:
        while True:
            try:
                msg = conn.recv()
            except (EOFError, OSError):
                return
            kind = msg[0]
            if kind == "stop":
                return
            token = msg[1]
            if kind == "things":
                conn.send(("things", token, _answer(segmenter, msg[2], msg[3])))
                continue
            began = time.perf_counter()
            try:
                frame = decode(msg[2])
                decoded = time.perf_counter()
                if kind == "begin":
                    est = tracker.start(frame, msg[3], msg[4])
                else:
                    est = tracker.update(frame)
                est.decode_ms = (decoded - began) * 1000.0
            except Exception as exc:  # noqa: BLE001 - one bad frame
                _logger.warning("servo: a frame failed: %s", exc)
                est = TargetEstimate(
                    seq=getattr(msg[2], "key", (0, 0))[1],
                    t=0.0,
                    found=False,
                    note=f"error: {exc}",
                    extra={"trace": traceback.format_exc(limit=3)},
                )
            est.total_ms = (time.perf_counter() - began) * 1000.0
            conn.send(("estimate", token, est.to_dict()))
    finally:
        tracker.close()


def _process_main(conn: Any, factory: Callable[[], Segmenter]) -> None:
    """Process entry: the GPU environment when there is one (before
    anything imports torch, see :mod:`.gpu_env`), lower priority, a named
    process, then the loop."""
    from . import gpu_env  # noqa: PLC0415

    if gpu_env.activate():
        _logger.info("servo: torch and SAM 3 from %s", gpu_env.site_packages())
    with contextlib.suppress(Exception):
        import ctypes  # noqa: PLC0415

        ctypes.CDLL(None).prctl(15, PROCESS_NAME.encode(), 0, 0, 0)
    with contextlib.suppress(OSError, AttributeError):
        os.nice(5)
    with contextlib.suppress(Exception):
        import cv2  # noqa: PLC0415

        cv2.setNumThreads(2)
    _run(conn, factory)


class TrackerHandle:
    """The serve side of the tracker (see the module docs)."""

    def __init__(
        self,
        factory: Callable[[], Segmenter],
        *,
        mode: str = "process",
    ) -> None:
        if mode not in ("process", "thread", "inline"):
            raise ValueError("mode is process, thread or inline")
        self.mode = mode
        self._factory = factory
        self._lock = threading.Lock()
        self._conn: Any = None
        self._proc: Any = None
        self._thread: threading.Thread | None = None
        self._reader: threading.Thread | None = None
        self._tracker: Tracker | None = None
        self._token = 0
        self._busy = False
        self._latest: TargetEstimate | None = None
        self._asked = 0
        self._answers: dict[int, dict[str, Any]] = {}
        self._fatal: str | None = None
        self.info: dict[str, Any] | None = None
        self.last_used = time.monotonic()

    # -- lifecycle -------------------------------------------------------------------

    @property
    def running(self) -> bool:
        if self.mode == "inline":
            return self._tracker is not None
        if self.mode == "thread":
            return self._thread is not None and self._thread.is_alive()
        return self._proc is not None and self._proc.is_alive()

    def ensure_started(self) -> None:
        """Start the tracker if it isn't running (the segmenter loads there)."""
        with self._lock:
            if self.running:
                return
            self._fatal = None
            self._busy = False
            if self.mode == "inline":
                try:
                    segmenter, why = load(self._factory)
                except Exception as exc:  # noqa: BLE001 - reported to the servo
                    self._fatal = f"{type(exc).__name__}: {exc}"
                    return
                self._tracker = Tracker(segmenter)
                self.info = {
                    "backend": getattr(segmenter, "name", "?"),
                    "instead_of": why,
                }
                return
            if self.mode == "thread":
                parent, child = mp.Pipe(duplex=True)
                self._thread = threading.Thread(
                    target=_run, args=(child, self._factory), name="servo-tracker",
                    daemon=True,
                )  # fmt: skip
                self._thread.start()
            else:
                ctx = mp.get_context("spawn")
                parent, child = ctx.Pipe(duplex=True)
                self._proc = ctx.Process(
                    target=_process_main, args=(child, self._factory),
                    name=PROCESS_NAME, daemon=True,
                )  # fmt: skip
                self._proc.start()
                child.close()
            self._conn = parent
            self._reader = threading.Thread(
                target=self._read_loop, args=(parent,), name="servo-reader", daemon=True
            )
            self._reader.start()

    def close(self) -> None:
        """Stop the tracker (frees the model and its GPU memory)."""
        with self._lock:
            conn, self._conn = self._conn, None
            proc, self._proc = self._proc, None
            thread, self._thread = self._thread, None
            tracker, self._tracker = self._tracker, None
            self._busy = False
        if tracker is not None:
            tracker.close()
        if conn is not None:
            with contextlib.suppress(Exception):
                conn.send(("stop",))
        if thread is not None:
            thread.join(timeout=5.0)
        if proc is not None:
            proc.join(timeout=10.0)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=2.0)
        if conn is not None:
            with contextlib.suppress(Exception):
                conn.close()

    # -- frames and estimates --------------------------------------------------------

    @property
    def busy(self) -> bool:
        """A frame is being segmented: wait for its estimate before the next."""
        with self._lock:
            return self._busy

    @property
    def error(self) -> str | None:
        """Why the tracker couldn't start (the segmenter failed to load), or None."""
        with self._lock:
            if self._fatal is None and self.mode == "process":
                proc = self._proc
                if proc is not None and not proc.is_alive() and self._conn is not None:
                    return "The tracker process stopped."
            return self._fatal

    def begin(
        self, packet: FramePacket, prompt: Prompt, axis: np.ndarray | None = None
    ) -> None:
        """Start following ``prompt``'s target from ``packet``'s frame."""
        self.ensure_started()
        with self._lock:
            self._token += 1
            self._latest = None
            token = self._token
        self._send(("begin", token, packet, prompt, axis))

    def push(self, packet: FramePacket) -> None:
        """Send the next frame (call when not :attr:`busy`)."""
        with self._lock:
            token = self._token
        self._send(("frame", token, packet))

    def poll(self) -> TargetEstimate | None:
        """The newest estimate since the last call, or None."""
        with self._lock:
            est, self._latest = self._latest, None
            return est

    def ask(self, packet: FramePacket, request: ThingsRequest) -> int:
        """Ask for every thing ``packet``'s frame shows; the question's
        number, for :meth:`answer`."""
        self.ensure_started()
        with self._lock:
            self._asked += 1
            number = self._asked
            # An answer nobody came back for is dropped.
            self._answers.clear()
        self._send(("things", number, packet, request))
        return number

    def answer(self, number: int) -> dict[str, Any] | None:
        """The answer to :meth:`ask`'s question ``number`` once it is there:
        ``things`` and ``ms``, or ``error``."""
        with self._lock:
            return self._answers.pop(number, None)

    def _send(self, msg: tuple[Any, ...]) -> None:
        self.last_used = time.monotonic()
        if self.mode == "inline":
            if msg[0] == "things":
                if self._tracker is not None:
                    segmenter = self._tracker.segmenter
                    self._answers[msg[1]] = _answer(segmenter, msg[2], msg[3])
                return
            self._inline(msg)
            return
        with self._lock:
            conn = self._conn
            if conn is None or self._fatal is not None:
                return
            self._busy = True
        try:
            conn.send(msg)
        except (OSError, ValueError, BrokenPipeError) as exc:
            with self._lock:
                self._busy = False
                self._fatal = f"The tracker stopped: {exc}"

    def _inline(self, msg: tuple[Any, ...]) -> None:
        tracker = self._tracker
        if tracker is None:
            return
        began = time.perf_counter()
        try:
            frame = decode(msg[2])
            decoded = time.perf_counter()
            if msg[0] == "begin":
                est = tracker.start(frame, msg[3], msg[4])
            else:
                est = tracker.update(frame)
            est.decode_ms = (decoded - began) * 1000.0
        except Exception as exc:  # noqa: BLE001 - one bad frame
            est = TargetEstimate(seq=0, t=0.0, found=False, note=f"error: {exc}")
        est.total_ms = (time.perf_counter() - began) * 1000.0
        with self._lock:
            if msg[1] == self._token:
                self._latest = est

    def _read_loop(self, conn: Any) -> None:
        while True:
            try:
                msg = conn.recv()
            except (EOFError, OSError):
                with self._lock:
                    self._busy = False
                    if self._conn is conn and self._fatal is None:
                        self._fatal = "The tracker stopped."
                return
            kind = msg[0]
            with self._lock:
                if kind == "ready":
                    self.info = msg[1]
                elif kind == "fatal":
                    self._fatal = msg[1]
                    self._busy = False
                elif kind == "things":
                    self._busy = False
                    if msg[1] == self._asked:
                        self._answers[msg[1]] = msg[2]
                elif kind == "estimate":
                    self._busy = False
                    if msg[1] == self._token:
                        self._latest = TargetEstimate.from_dict(msg[2])
