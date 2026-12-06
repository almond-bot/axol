"""Stereo pairs from the video relay to the scene worker, through shared memory.

The relay subprocess (the only process that may open the cameras) writes a
small, slow stereo pair per depth camera with :class:`StereoPairWriter`. The
scene worker subprocess attaches with :class:`StereoPairReader` from the
picklable ``meta`` dict the writer describes itself with. That dict travels in
the relay's ready message (``depth_meta``) and on to
:attr:`almond_axol.scene.types.DepthSourceSpec.shm_meta`.

Images are unrectified: the reader rectifies with the factory calibration.
Left is RGB ``u8[h, w, 3]`` (or GRAY8 ``u8[h, w]``, see ``meta``), right is
GRAY8 ``u8[h, w]``. ``cap_ts`` is the left eye's capture time in host
``time.perf_counter`` seconds, comparable across processes.

Stub owned by WS2: signatures and contract only.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray


class StereoPairWriter:
    """Relay side: publishes the newest stereo pair of one camera.

    ``width`` x ``height`` is the size of each eye. ``color_left`` stores the
    left eye as RGB, otherwise GRAY8.
    """

    def __init__(
        self, slot: str, width: int, height: int, *, color_left: bool = True
    ) -> None:
        raise NotImplementedError

    @property
    def meta(self) -> dict[str, Any]:
        """Picklable description a :class:`StereoPairReader` attaches with."""
        raise NotImplementedError

    def publish(
        self, left: NDArray[np.uint8], right: NDArray[np.uint8], cap_ts: float
    ) -> None:
        """Store a pair captured at ``cap_ts``, replacing the previous one."""
        raise NotImplementedError

    def close(self) -> None:
        """Release and unlink the shared memory."""
        raise NotImplementedError


class StereoPairReader:
    """Worker side: reads the newest pair a :class:`StereoPairWriter` published."""

    def __init__(self, meta: dict[str, Any]) -> None:
        raise NotImplementedError

    def read_latest(self) -> tuple[NDArray[np.uint8], NDArray[np.uint8], float]:
        """``(left, right, cap_ts)``: copies of the newest pair.

        ``left`` is ``u8[h, w, 3]`` RGB or ``u8[h, w]``; ``right`` is
        ``u8[h, w]``. Raises :class:`RuntimeError` when no pair has been
        published yet or the writer closed.
        """
        raise NotImplementedError

    def close(self) -> None:
        """Detach (does not unlink; the writer owns the memory)."""
        raise NotImplementedError
