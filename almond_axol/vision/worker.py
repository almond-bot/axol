"""The vision process: OCR and the detectors, off ``axol serve``.

Like the servo's tracker (:mod:`almond_axol.servo.worker`), the models run in
a process of their own, named :data:`PROCESS_NAME`, at ``nice`` 5. It takes
torch and the models' packages from the servo's GPU environment when there
is one, so serve never loads CUDA torch (:mod:`almond_axol.servo.gpu_env`).

One question at a time: :meth:`VisionHandle.ask` sends an image and what to
do with it, and waits for the answer. A model loads on its first question
and stays loaded. A process that died starts again on the next question.
``mode="inline"`` answers in the caller's thread (tests, tools).
"""

from __future__ import annotations

import contextlib
import logging
import multiprocessing as mp
import os
import threading
import time
from collections.abc import Callable
from typing import Any

import numpy as np

_logger = logging.getLogger(__name__)

PROCESS_NAME = "axol-vision"
# How long a question may take, its model's first load included (s). RF-DETR
# downloads its COCO weights on the very first use.
ASK_TIMEOUT_S = 180.0
KINDS = ("read_text", "detect")


class VisionError(RuntimeError):
    """The vision process couldn't answer."""


def _backends() -> dict[str, Callable[..., Any]]:
    from .models import Detector, Ocr  # noqa: PLC0415

    ocr = Ocr()
    detector = Detector()

    def read_text(rgb: np.ndarray, **_: Any) -> dict[str, Any]:
        return {"lines": [line.to_dict() for line in ocr(rgb)], "device": ocr.device}

    def detect(
        rgb: np.ndarray, model: str = "coco", threshold: float = 0.5, **_: Any
    ) -> dict[str, Any]:
        return {"hits": [d.to_dict() for d in detector(rgb, model, threshold)]}

    return {"read_text": read_text, "detect": detect}


def answer(
    backends: dict[str, Callable[..., Any]],
    kind: str,
    rgb: np.ndarray,
    params: dict[str, Any],
) -> dict[str, Any]:
    """One question, timed."""
    if kind not in backends:
        raise VisionError(f"No vision question {kind!r}.")
    began = time.perf_counter()
    out = backends[kind](rgb, **params)
    out["ms"] = round((time.perf_counter() - began) * 1000.0, 1)
    return out


def _run(conn: Any, factory: Callable[[], dict[str, Callable[..., Any]]]) -> None:
    backends = factory()
    while True:
        try:
            msg = conn.recv()
        except (EOFError, OSError):
            return
        if not msg or msg[0] == "stop":
            return
        _, token, kind, rgb, params = msg
        try:
            conn.send(("answer", token, answer(backends, kind, rgb, params)))
        except Exception as exc:  # noqa: BLE001 - goes back to the asker
            _logger.warning("vision: %s failed", kind, exc_info=True)
            conn.send(("error", token, f"{type(exc).__name__}: {exc}"))


def _process_main(
    conn: Any, factory: Callable[[], dict[str, Callable[..., Any]]]
) -> None:
    """Process entry: the GPU environment first (before torch loads), then a
    name, a lower priority, few OpenCV threads, and the loop."""
    from ..servo import gpu_env  # noqa: PLC0415

    if gpu_env.activate():
        _logger.info("vision: models from %s", gpu_env.site_packages())
    with contextlib.suppress(Exception):
        import ctypes  # noqa: PLC0415

        ctypes.CDLL(None).prctl(15, PROCESS_NAME.encode(), 0, 0, 0)
    with contextlib.suppress(OSError, AttributeError):
        os.nice(5)
    with contextlib.suppress(Exception):
        import cv2  # noqa: PLC0415

        cv2.setNumThreads(2)
    _run(conn, factory)


class VisionHandle:
    """The serve side of the vision process (see the module docs)."""

    def __init__(
        self,
        factory: Callable[[], dict[str, Callable[..., Any]]] = _backends,
        *,
        mode: str = "process",
    ) -> None:
        if mode not in ("process", "inline"):
            raise ValueError("mode is process or inline")
        self.mode = mode
        self._factory = factory
        self._lock = threading.Lock()
        self._conn: Any = None
        self._proc: Any = None
        self._inline: dict[str, Callable[..., Any]] | None = None
        self._token = 0

    @property
    def running(self) -> bool:
        if self.mode == "inline":
            return self._inline is not None
        return self._proc is not None and self._proc.is_alive()

    def _start(self) -> None:
        if self.mode == "inline":
            self._inline = self._factory()
            return
        ctx = mp.get_context("spawn")
        parent, child = ctx.Pipe(duplex=True)
        self._proc = ctx.Process(
            target=_process_main, args=(child, self._factory),
            name=PROCESS_NAME, daemon=True,
        )  # fmt: skip
        self._proc.start()
        child.close()
        self._conn = parent

    def ask(
        self,
        kind: str,
        rgb: np.ndarray,
        params: dict[str, Any] | None = None,
        *,
        timeout: float = ASK_TIMEOUT_S,
    ) -> dict[str, Any]:
        """The answer to one question about ``rgb`` (RGB, uint8)."""
        params = dict(params or {})
        image = np.ascontiguousarray(rgb, np.uint8)
        with self._lock:
            if not self.running:
                self._close_locked()
                self._start()
            if self.mode == "inline":
                assert self._inline is not None
                return answer(self._inline, kind, image, params)
            self._token += 1
            token = self._token
            try:
                self._conn.send(("ask", token, kind, image, params))
                end = time.monotonic() + timeout
                while True:
                    left = end - time.monotonic()
                    if left <= 0 or not self._conn.poll(left):
                        raise VisionError(
                            f"The vision process didn't answer within {timeout:g} s."
                        )
                    what, got, payload = self._conn.recv()
                    if got != token:
                        continue  # an answer to a question given up on
                    if what == "error":
                        raise VisionError(str(payload))
                    return payload
            except (EOFError, OSError, BrokenPipeError) as exc:
                self._close_locked()
                raise VisionError("The vision process stopped.") from exc

    def _close_locked(self) -> None:
        conn, self._conn = self._conn, None
        proc, self._proc = self._proc, None
        self._inline = None
        if conn is not None:
            with contextlib.suppress(Exception):
                conn.send(("stop",))
        if proc is not None:
            proc.join(timeout=5.0)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=2.0)
        if conn is not None:
            with contextlib.suppress(Exception):
                conn.close()

    def close(self) -> None:
        """Stop the process (frees the models and their GPU memory)."""
        with self._lock:
            self._close_locked()


_shared: VisionHandle | None = None
_shared_lock = threading.Lock()


def shared() -> VisionHandle:
    """This process's vision handle, made on first use."""
    global _shared
    with _shared_lock:
        if _shared is None:
            _shared = VisionHandle()
        return _shared
