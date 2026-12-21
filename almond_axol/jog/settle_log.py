"""A log of what each settle had to add, for refitting the gravity model.

When a settle (jog/settle.py) brings a joint onto its target, the offset it
ends with is the joint's resting error at that pose: ``offset · kp`` is the
torque the gravity model left out there, give or take the friction the
joint stuck with. Friction averages out over many poses reached from either
side, so a log of settles gathered in normal use is data for a whole-arm
gravity fit (:mod:`almond_axol.tuning.arm_gravity`), with no calibration
run. ``axol tune.gravity-refit`` reads it.

Each line is JSON: ``t`` (Unix time), ``arms``, ``target`` and ``offset``
(the ``(14,)`` arm joints, radians). Writes happen on a background thread,
so the control tick never waits on the disk. The file keeps its last
:data:`MAX_LINES` records.
"""

from __future__ import annotations

import json
import logging
import queue
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from ..utils.paths import almond_home

_logger = logging.getLogger(__name__)

MAX_LINES = 5000


def log_path() -> Path:
    return almond_home() / "settle_samples.jsonl"


class SettleLog:
    """Appends settle records to ``path`` from a background thread."""

    def __init__(self, path: Path | None = None) -> None:
        self._path = path
        self._queue: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=256)
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    @property
    def path(self) -> Path:
        return self._path if self._path is not None else log_path()

    def __call__(self, target: np.ndarray, offset: np.ndarray, arms: list[str]) -> None:
        record = {
            "t": round(time.time(), 3),
            "arms": list(arms),
            "target": [round(float(v), 6) for v in target],
            "offset": [round(float(v), 7) for v in offset],
        }
        try:
            self._queue.put_nowait(record)
        except queue.Full:
            return
        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(
                    target=self._drain, name="settle-log", daemon=True
                )
                self._thread.start()

    def flush(self, timeout: float = 2.0) -> None:
        """Wait for the queued records to be written (tests)."""
        deadline = time.monotonic() + timeout
        while not self._queue.empty() and time.monotonic() < deadline:
            time.sleep(0.01)
        thread = self._thread
        if thread is not None:
            thread.join(max(0.0, deadline - time.monotonic()))

    def _drain(self) -> None:
        while True:
            try:
                record = self._queue.get(timeout=1.0)
            except queue.Empty:
                return
            try:
                self._append(record)
            except OSError as exc:
                _logger.debug("settle log: %s", exc)

    def _append(self, record: dict[str, Any]) -> None:
        path = self.path
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as f:
            f.write(json.dumps(record) + "\n")
        if path.stat().st_size > MAX_LINES * 400:
            lines = path.read_text().splitlines()
            if len(lines) > MAX_LINES:
                tmp = path.with_suffix(".tmp")
                tmp.write_text("\n".join(lines[-(MAX_LINES * 4 // 5) :]) + "\n")
                tmp.replace(path)


def read(path: Path | None = None, since: float = 0.0) -> list[dict[str, Any]]:
    """The records in ``path`` written at or after ``since`` (Unix time)."""
    path = path if path is not None else log_path()
    if not path.is_file():
        return []
    out = []
    for line in path.read_text().splitlines():
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if (
            isinstance(record, dict)
            and float(record.get("t", 0.0)) >= since
            and len(record.get("target", ())) == 14
            and len(record.get("offset", ())) == 14
        ):
            out.append(record)
    return out
