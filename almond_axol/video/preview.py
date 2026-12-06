"""Who in this process can show the head camera's live image right now.

The cameras belong to whichever operation streams them (Jog's video relay,
:mod:`almond_axol.video.video_proc`); nothing else may open them. That
operation publishes the relay's live preview of the head camera here, and the
control panel's lidar stream (:mod:`almond_axol.serve.lidar_color`) reads it
to color the scan. The state also says why there is no preview, so the panel
can tell the operator in one line.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any, Protocol


class CameraPreview(Protocol):
    """A small, slow RGB view of one camera, open only while asked for.

    ``rectified`` says whether the image is already undistorted; otherwise
    the camera's lens distortion still applies. Implemented by
    :class:`almond_axol.video.video_proc.RelayPreview`.
    """

    camera: str
    serial: int
    resolution: str
    eye: str
    rectified: bool
    width: int
    height: int
    fps: int

    def request(self) -> None: ...
    def release(self) -> None: ...
    def read_nearest(self, target: float, tolerance_s: float) -> tuple[Any, float]: ...
    def read_latest(self) -> tuple[Any, float]: ...


# States: nothing streams the cameras, they are starting, the preview is
# ready, or the cameras stream without one (``message`` says why).
NONE = "none"
STARTING = "starting"
READY = "ready"
FAILED = "failed"


@dataclass(frozen=True)
class PreviewState:
    status: str = NONE
    source: CameraPreview | None = None
    message: str | None = None


_lock = threading.Lock()
_state = PreviewState()
_owner: object = None


def current() -> PreviewState:
    return _state


def _set(owner: object, state: PreviewState) -> None:
    global _state, _owner
    with _lock:
        _state, _owner = state, owner


def starting(owner: object) -> None:
    """``owner`` is opening the cameras."""
    _set(owner, PreviewState(STARTING))


def ready(owner: object, source: CameraPreview) -> None:
    _set(owner, PreviewState(READY, source))


def failed(owner: object, message: str) -> None:
    """``owner`` streams (or tried to) without a preview, because ``message``."""
    _set(owner, PreviewState(FAILED, None, message))


def clear(owner: object) -> None:
    """``owner`` stopped. A newer owner's state is left alone."""
    global _state, _owner
    with _lock:
        if _owner is owner:
            _state, _owner = PreviewState(), None
