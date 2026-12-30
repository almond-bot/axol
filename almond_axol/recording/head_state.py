"""The motorized head's angles as dataset columns.

With a head attached, ``axol collect-data`` adds two float32 features next to
``observation.state``:

===========================  ================================================
``observation.head``         measured angles: ``head_pan.pos``,
                             ``head_tilt.pos``
``observation.head_target``  commanded angles: ``head_pan.target``,
                             ``head_tilt.target``
===========================  ================================================

All are in rad. Pan is positive to the left and tilt is positive up, with zero
straight ahead (see :mod:`almond_axol.robot.head`).

They are separate columns rather than entries in ``observation.state`` and
``action`` so a policy trained on the arms alone keeps the same shapes, and
Run policy (which holds the head straight ahead) can still run it. The
commanded angles are there so a policy that moves the head can be trained from
the same episodes.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

_logger = logging.getLogger(__name__)

HEAD_FEATURE = "observation.head"
HEAD_TARGET_FEATURE = "observation.head_target"
HEAD_STATE_KEYS = ("head_pan.pos", "head_tilt.pos")
HEAD_TARGET_KEYS = ("head_pan.target", "head_tilt.target")
HEAD_KEYS = (*HEAD_STATE_KEYS, *HEAD_TARGET_KEYS)


def head_features() -> dict[str, dict[str, Any]]:
    """The dataset features the head readout fills."""
    return {
        name: {"dtype": "float32", "shape": (len(keys),), "names": list(keys)}
        for name, keys in (
            (HEAD_FEATURE, HEAD_STATE_KEYS),
            (HEAD_TARGET_FEATURE, HEAD_TARGET_KEYS),
        )
    }


def _stored_with_head(dataset_root: Path) -> bool:
    """Whether the dataset at ``dataset_root`` has the head columns."""
    try:
        info = json.loads((dataset_root / "meta" / "info.json").read_text())
        return HEAD_FEATURE in info["features"]
    except (OSError, ValueError, KeyError, TypeError):
        return False  # the resume check reports an unreadable dataset


def session_head_features(
    wanted: bool, head: Any, resuming: Path | None = None
) -> dict[str, dict[str, Any]]:
    """The head features this session records, empty for none.

    ``head`` is the session's :class:`~almond_axol.robot.head.Head` or
    ``None``. ``resuming`` is the root of a dataset the session adds to: its
    columns are fixed, so one recorded without the head stays without it, and
    one recorded with it needs the head. Raises ``ValueError`` when it is
    missing.
    """
    if not wanted:
        return {}
    stored = _stored_with_head(resuming) if resuming is not None else None
    if head is None:
        if stored:
            raise ValueError(
                "This dataset has the head's angles, but the head is off or not "
                "attached. Turn on Head and check its cable, or start a new dataset."
            )
        return {}
    if stored is False:
        _logger.warning(
            "This dataset was recorded without the head, so the head's angles "
            "are left out. Start a new dataset to record them."
        )
        return {}
    return head_features()


class HeadStateReader:
    """Reads :data:`HEAD_KEYS` from a running :class:`~almond_axol.robot.head.Head`."""

    def __init__(self, head: Any) -> None:
        self._head = head

    @property
    def fault(self) -> str | None:
        """Why the head stopped, or ``None`` while its readings are live."""
        return self._head.fault

    def wait_ready(self, timeout_s: float = 3.0, poll_s: float = 0.02) -> None:
        """Block until the head reported and was commanded, or raise."""
        deadline = time.monotonic() + timeout_s
        while self._head.sample.at <= 0 or self._head.latest_command is None:
            if self._head.fault is not None or time.monotonic() >= deadline:
                raise RuntimeError(
                    "The head isn't reporting its angles. Check its cable and start "
                    "again, or turn off Record head."
                )
            time.sleep(poll_s)

    def read(self) -> dict[str, float]:
        """The latest values by dataset name. Call :meth:`wait_ready` first."""
        sample = self._head.sample
        command = self._head.latest_command
        if command is None:
            raise RuntimeError("Head state read before its first command")
        values = (sample.pan, sample.tilt, command.pan, command.tilt)
        return dict(zip(HEAD_KEYS, values, strict=True))


class HeadRecorder:
    """A dataset recorder whose every published row carries the head's angles.

    For the DAgger loops, which publish from several places. Everything but
    :meth:`publish` is the wrapped recorder's.
    """

    def __init__(self, recorder: Any, reader: HeadStateReader) -> None:
        self._recorder = recorder
        self._reader = reader

    def __getattr__(self, name: str) -> Any:
        return getattr(self._recorder, name)

    def publish(self, observation: dict[str, Any], *args: Any, **kwargs: Any) -> None:
        self._recorder.publish({**observation, **self._reader.read()}, *args, **kwargs)
