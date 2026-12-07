"""Data shared across the scene pipeline: depth frames, depth sources, pick hits.

All times are host ``time.perf_counter`` seconds (``CLOCK_MONOTONIC`` on
Linux, the same clock the video relay stamps ``cap_ts`` with), so a timestamp
taken in one process compares directly with one taken in another. Distances
are metres.

``DepthFrame`` and ``PickHit`` hold numpy arrays, so they compare by identity
(``eq=False``): two frames are never "equal" by value.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

DepthSourceKind = Literal["stereo-shm", "depth-shm", "sim"]


@dataclass(frozen=True, slots=True, eq=False)
class DepthFrame:
    """One depth image with its color, in a camera's left optical frame.

    The optical frame is the usual camera convention: +X right, +Y down,
    +Z forward out of the lens. Depth and color are pixel-aligned (the color is
    the rectified left eye the depth was computed for).
    """

    slot: str
    """Camera slot name (``head``, ``left_wrist``, ...), as in the camera settings."""

    t: float
    """Capture time of the pair (host ``perf_counter`` seconds)."""

    depth: NDArray[np.float32]
    """``[h, w]`` metres along the optical +Z axis. 0 or NaN means no depth."""

    rgb: NDArray[np.uint8]
    """``[h, w, 3]`` sRGB color of the rectified left eye."""

    K: tuple[float, float, float, float]
    """Pinhole intrinsics ``(fx, fy, cx, cy)`` in pixels at ``w`` x ``h``.
    The rectified image has no lens distortion."""

    w: int
    """Image width in pixels (``depth.shape[1]``)."""

    h: int
    """Image height in pixels (``depth.shape[0]``)."""


@dataclass(frozen=True, slots=True)
class DepthSourceSpec:
    """A camera the scene worker can read depth from, published by the operation.

    ``shm_meta`` is a dict, so a spec is not hashable even though it is frozen.
    """

    slot: str
    """Camera slot name (``head``, ``left_wrist``, ...)."""

    serial: int
    """ZED serial number. Picks the factory calibration ``SN<serial>.conf``."""

    model_name: str
    """Product name for the operator ("ZED X Mini", "ZED X Nano")."""

    kind: DepthSourceKind
    """``"stereo-shm"``: a rectifiable stereo pair in shared memory, read with
    :class:`almond_axol.video.depth_frames.StereoPairReader`. ``"depth-shm"``:
    the ZED SDK's depth and rectified left eye in shared memory, read with
    :class:`almond_axol.video.depth_frames.DepthMapReader`. ``"sim"``: the
    simulator produces :class:`DepthFrame` directly (``shm_meta`` is None)."""

    shm_meta: dict[str, Any] | None
    """What the shared-memory reader needs to attach (picklable; passed to the
    worker subprocess as is). None for sim."""

    calib_resolution: str
    """The camera's capture resolution name (``"HD1200"``, ``"HD1080"``, ...),
    which selects the calibration section in ``SN<serial>.conf``. The shared
    pair is a downscale of this resolution, so intrinsics scale with it."""


@dataclass(frozen=True, slots=True, eq=False)
class PickHit:
    """Where a ray from the viewer meets the reconstructed scene."""

    point: NDArray[np.float64]
    """``(3,)`` hit point in the scene frame (metres)."""

    normal: NDArray[np.float64]
    """``(3,)`` unit surface normal in the scene frame, pointing back toward
    the ray's origin (out of the surface)."""
