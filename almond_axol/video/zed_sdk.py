"""
ZED Python SDK capture, independent of LeRobot.

The grab-thread cameras the headset video relay and ``collect-data`` fall back
to when the GPU-resident gst pipeline (:mod:`almond_axol.video.gst_zed`) is
unavailable. This module depends only on ``pyzed`` (installed by
``axol zed.install``), OpenCV, and numpy — **not** on ``lerobot`` — so teleop
can open cameras from a base install. The LeRobot-facing adapters
(:mod:`almond_axol.lerobot.camera`) subclass these for ``collect-data`` /
``run-policy``, where LeRobot's ``Camera`` / ``CameraConfig`` contracts apply.

Each grabbed frame carries two timestamps, both on ``time.perf_counter``:

* ``capture_perf_ts`` — when the sensor exposed the frame, derived from the
  SDK's ``TIME_REFERENCE.IMAGE`` wall-clock timestamp plus a per-frame
  wall→perf offset. Used by ``collect_data`` so dataset rows record the
  moment of capture, not the moment of decode.
* ``receive_perf_ts`` — when this process retrieved the frame.

The ZED X daemon only enumerates GMSL cameras when it starts, so a camera
plugged in after boot is invisible until the daemon restarts — see
``almond_axol.zed.restart_zed_daemon``.

Typical usage::

    from almond_axol.video.zed_sdk import ZedSdkCamera, ZedSdkCameraConfig

    cam = ZedSdkCamera(ZedSdkCameraConfig(serial=41234567))
    with cam:
        frame, cap_ts, recv_ts = cam.read_latest_with_ts()
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from threading import Event, Lock, Thread
from typing import Any, Protocol

import cv2
import numpy as np
from numpy.typing import NDArray

from ..zed.calibration import calibration_hint

try:
    # pyzed ships with the ZED SDK (``axol zed.install``), not from PyPI, so it
    # is only present on provisioned robot machines. Keep this module — and the
    # config / resolution table it defines — importable everywhere; the missing
    # SDK surfaces when a camera is actually opened (see :func:`require_sdk`).
    import pyzed.sl as sl

    _SDK_IMPORT_ERROR: ImportError | None = None
except ImportError as _exc:  # pragma: no cover - depends on the ZED SDK
    sl = None  # type: ignore[assignment]
    _SDK_IMPORT_ERROR = _exc

_logger = logging.getLogger(__name__)


class ZedSdkUnavailableError(ImportError):
    """The ZED SDK Python bindings (``pyzed``) are not importable."""


def sdk_import_error() -> ImportError | None:
    """The error that made ``pyzed`` unimportable, or ``None`` when it loaded."""
    if sl is not None:
        return None
    return _SDK_IMPORT_ERROR or ZedSdkUnavailableError("pyzed is not importable")


def sdk_available() -> bool:
    """``True`` when the ZED SDK Python bindings imported."""
    return sl is not None


def require_sdk() -> Any:
    """Return the ``pyzed.sl`` module, or raise :class:`ZedSdkUnavailableError`."""
    if sl is None:
        raise ZedSdkUnavailableError(
            "ZED SDK Python bindings (pyzed) are not installed; run "
            f"`axol zed.install` on the robot ({_SDK_IMPORT_ERROR})."
        ) from _SDK_IMPORT_ERROR
    return sl


# Frame dimensions (width, height) for each ZED capture resolution name.
# For a stereo ZED X these are per eye.
ZED_RESOLUTION_DIMS: dict[str, tuple[int, int]] = {
    "SVGA": (960, 600),
    "HD1080": (1920, 1080),
    "HD1200": (1920, 1200),
}


def resolution_for_dims(width: int, height: int) -> str:
    """Resolution name for ``(width, height)`` frame dimensions.

    Raises:
        ValueError: If the dimensions match no supported ZED resolution.
    """
    for name, dims in ZED_RESOLUTION_DIMS.items():
        if dims == (width, height):
            return name
    raise ValueError(
        f"{width}x{height} matches no supported ZED resolution "
        f"({', '.join(f'{n} {w}x{h}' for n, (w, h) in ZED_RESOLUTION_DIMS.items())})"
    )


def color_mode_is_rgb(color_mode: object) -> bool:
    """``True`` when ``color_mode`` selects RGB output.

    Accepts the plain strings this module uses (``"rgb"`` / ``"bgr"``) as well
    as LeRobot's ``ColorMode`` enum (a ``str`` enum whose ``.value`` is one of
    those strings), so the LeRobot config can be passed straight through.
    """
    value = getattr(color_mode, "value", color_mode)
    return str(value).lower() == "rgb"


class ZedNotConnectedError(ConnectionError):
    """Raised when a read is attempted on a camera that isn't connected."""


class ZedAlreadyConnectedError(ConnectionError):
    """Raised when ``connect`` is called on an already-connected camera."""


class ZedConfigLike(Protocol):
    """The attributes the SDK cameras read from their config.

    Satisfied by :class:`ZedSdkCameraConfig` and by the LeRobot
    ``ZedCameraConfig`` (same field names), so either can be passed.
    """

    serial: int
    fps: int | None
    width: int | None
    height: int | None
    color_mode: Any
    warmup_s: int
    stereo: bool

    def resolution_name(self) -> str | None: ...


@dataclass
class ZedSdkCameraConfig:
    """Configuration for a locally connected ZED camera (SDK path).

    Args:
        serial:     Serial number of the camera to open. A real ZED serial is
                    always positive; ``0`` is the "unassigned" sentinel the
                    LeRobot config layer uses for camera slots the operator
                    didn't fill.
        fps:        Capture frame rate (default 60). ``None`` adopts the
                    camera default on connect.
        width:      Frame width in pixels (default 960, SVGA). Together with
                    ``height`` it must name a supported ZED resolution (see
                    ``ZED_RESOLUTION_DIMS``). ``None`` adopts the camera
                    default on connect.
        height:     Frame height in pixels (default 600, SVGA).
        color_mode: Output channel order for the converted frame, ``"rgb"``
                    (default) or ``"bgr"``. The native BGRA frame is always
                    available too (``read_latest_bgra_with_ts``).
        warmup_s:   Seconds to read frames during connect() before returning.
        stereo:     Open the camera as a stereo ZED X (:class:`ZedSdkStereoCamera`).
                    Default False (mono ZED-X One).
        unrectified: Deliver the raw sensor image (lens distortion kept, no
                    stereo rectification) instead of the SDK's rectified one.
                    Camera calibration uses this so its images match MCAP
                    recordings and their factory intrinsics.
    """

    serial: int = 0
    fps: int | None = 60
    width: int | None = 960
    height: int | None = 600
    color_mode: str = "rgb"
    warmup_s: int = 1
    stereo: bool = False
    unrectified: bool = False

    def __post_init__(self) -> None:
        mode = str(getattr(self.color_mode, "value", self.color_mode)).lower()
        if mode not in ("rgb", "bgr"):
            raise ValueError(
                f"color_mode must be 'rgb' or 'bgr'; got {self.color_mode!r}."
            )
        self.color_mode = mode

    def resolution_name(self) -> str | None:
        """Resolution name for the configured dims (``None`` = auto-detect)."""
        if self.width is None or self.height is None:
            return None
        return resolution_for_dims(self.width, self.height)


class ZedSdkCamera:
    """Local ZED camera captured through the Python SDK.

    Opens the camera by serial number via the ZED SDK. A background thread
    continuously calls grab() and stores the latest frame so read() and
    async_read() never block on the sensor.

    Subclasses may override the ``not_connected_error`` /
    ``already_connected_error`` class attributes to raise their own exception
    types (the LeRobot adapter raises LeRobot's device errors).

    Args:
        config: Serial, resolution, fps, color mode, and warmup duration.
    """

    not_connected_error: type[Exception] = ZedNotConnectedError
    already_connected_error: type[Exception] = ZedAlreadyConnectedError

    def __init__(self, config: ZedConfigLike) -> None:
        self.config = config
        self.fps: int | None = config.fps
        self.width: int | None = config.width
        self.height: int | None = config.height
        self._rgb = color_mode_is_rgb(config.color_mode)

        self.zed: sl.CameraOne | None = None

        self.thread: Thread | None = None
        self.stop_event: Event | None = None
        self.frame_lock: Lock = Lock()
        self.latest_frame: NDArray[Any] | None = None
        # Native BGRA straight from the SDK (no colorspace convert), kept for the
        # headset video relay so NVENC can be fed 4-channel without a CPU pass.
        self.latest_bgra: NDArray[Any] | None = None
        self.latest_capture_perf_ts: float | None = None
        self.latest_receive_perf_ts: float | None = None
        self.new_frame_event: Event = Event()

    def __str__(self) -> str:
        return f"{type(self).__name__}(serial={self.config.serial})"

    def __enter__(self) -> ZedSdkCamera:
        self.connect()
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.disconnect()

    def __del__(self) -> None:
        try:
            if self.is_connected:
                self.disconnect()
        except Exception:  # noqa: BLE001, S110 - destructor safety net
            pass

    @property
    def is_connected(self) -> bool:
        return self.zed is not None

    def _require_connected(self) -> None:
        if not self.is_connected:
            raise self.not_connected_error(
                f"{type(self).__name__} is not connected. Run `.connect()` first."
            )

    @staticmethod
    def find_cameras() -> list[dict[str, Any]]:
        """Enumerate locally connected mono ZED cameras."""
        sl = require_sdk()
        return [
            {"serial": int(d.serial_number), "model": str(d.camera_model)}
            for d in sl.CameraOne.get_device_list()
        ]

    def connect(self, warmup: bool = True) -> None:
        """Open the ZED camera and start the background grab thread.

        Args:
            warmup: If True, reads frames for `config.warmup_s` seconds before
                    returning so the frame buffer is primed.

        Raises:
            ZedSdkUnavailableError: If ``pyzed`` is not installed.
            ConnectionError: If the camera cannot be opened.
            RuntimeError: If the live camera parameters differ from the config.
        """
        if self.is_connected:
            raise self.already_connected_error(
                f"{type(self).__name__} is already connected."
            )
        sl = require_sdk()
        zed = sl.CameraOne()
        init_params = sl.InitParametersOne()
        init_params.set_from_serial_number(self.config.serial)
        resolution = self.config.resolution_name()
        if resolution is not None:
            init_params.camera_resolution = getattr(sl.RESOLUTION, resolution)
        if self.config.fps is not None:
            init_params.camera_fps = self.config.fps
        # Without async recovery, a briefly disrupted GMSL link makes
        # ``grab()`` block indefinitely until the camera recovers, which
        # silently freezes ``latest_*_perf_ts``. With async recovery
        # ``grab()`` returns CAMERA_REBOOTING quickly and the SDK reconnects
        # in the background, so our read loop can keep retrying.
        init_params.async_grab_camera_recovery = True

        err = zed.open(init_params)
        if err != sl.ERROR_CODE.SUCCESS:
            raise ConnectionError(
                f"{self} failed to open camera: {err}. Is the camera connected "
                "(a camera plugged in after boot needs a zed_x_daemon restart)?"
                + calibration_hint(self.config.serial)
            )

        info = zed.get_camera_information()
        opened_serial = int(info.serial_number)
        if opened_serial != self.config.serial:
            zed.close()
            raise ConnectionError(
                f"{self} requested serial {self.config.serial} but the SDK "
                f"opened serial {opened_serial}."
            )

        self.zed = zed

        params = info.camera_configuration.resolution
        live_fps = int(info.camera_configuration.fps)
        live_width = int(params.width)
        live_height = int(params.height)

        mismatches = _live_param_mismatches(
            self.config, live_fps, live_width, live_height
        )
        if mismatches:
            zed.close()
            self.zed = None
            raise RuntimeError(
                f"{self} live camera parameters do not match config — "
                + ", ".join(mismatches)
                + ". Update the camera config (the camera may not support the "
                "requested resolution/fps combination)."
            )

        self.fps = live_fps
        self.width = live_width
        self.height = live_height

        self._start_read_thread()

        if warmup:
            start = time.time()
            while time.time() - start < self.config.warmup_s:
                try:
                    self.async_read(timeout_ms=self.config.warmup_s * 1000)
                except TimeoutError:
                    pass
                time.sleep(0.05)

        self._log_pipeline_latency()

        _logger.info(f"{self} connected ({self.width}x{self.height} @ {self.fps}fps).")

    def _log_pipeline_latency(self, num_samples: int = 30) -> None:
        """Log mean/max ``receive_perf_ts - capture_perf_ts`` over ~N frames.

        Acts as a startup canary for the capture pipeline: a healthy camera
        delivers frames within a few milliseconds of exposure, so a large or
        negative latency points at a wedged daemon or a flaky GMSL link.
        """
        samples: list[float] = []
        deadline = time.perf_counter() + 5.0
        while len(samples) < num_samples and time.perf_counter() < deadline:
            self.new_frame_event.clear()
            if not self.new_frame_event.wait(timeout=0.5):
                continue
            with self.frame_lock:
                cap = self.latest_capture_perf_ts
                recv = self.latest_receive_perf_ts
            if cap is None or recv is None:
                continue
            samples.append(recv - cap)

        if not samples:
            _logger.warning(
                "%s: no frames captured during pipeline-latency probe; "
                "skipping startup latency check.",
                self,
            )
            return

        mean_ms = sum(samples) / len(samples) * 1e3
        max_ms = max(samples) * 1e3
        _logger.info(
            "%s pipeline latency over %d frames: mean=%.1fms max=%.1fms.",
            self,
            len(samples),
            mean_ms,
            max_ms,
        )

        if mean_ms < 0.0 or mean_ms > 200.0:
            _logger.warning(
                "%s pipeline latency looks unhealthy (mean=%.1fms). "
                "The capture pipeline may be stalled — check the GMSL cable "
                "and try restarting zed_x_daemon.",
                self,
                mean_ms,
            )

    def _start_read_thread(self) -> None:
        self._stop_read_thread()
        self.stop_event = Event()
        self.thread = Thread(
            target=self._read_loop, name=f"{self}_read_loop", daemon=True
        )
        self.thread.start()

    def _stop_read_thread(self) -> bool:
        """Stop the read loop; return True if the thread actually exited.

        When the camera is down, ``grab()`` can block in native code for a
        long time. We must never call ``zed.close()`` while ``grab()`` is in
        flight on another thread — that races inside the SDK and segfaults
        the whole process — so callers use the return value to decide whether
        closing is safe.
        """
        thread = self.thread
        if self.stop_event is not None:
            self.stop_event.set()
        if thread is not None and thread.is_alive():
            thread.join(timeout=5.0)
        stopped = thread is None or not thread.is_alive()
        self.thread = None
        self.stop_event = None
        with self.frame_lock:
            self.latest_frame = None
            self.latest_bgra = None
            self.latest_capture_perf_ts = None
            self.latest_receive_perf_ts = None
            self.new_frame_event.clear()
        return stopped

    def _read_loop(self) -> None:
        if self.stop_event is None or self.zed is None:
            return

        image = sl.Mat()
        failure_count = 0
        grab_failure_streak = 0
        last_grab_warning_perf = 0.0

        while not self.stop_event.is_set():
            try:
                err = self.zed.grab()
                if err != sl.ERROR_CODE.SUCCESS:
                    grab_failure_streak += 1
                    # Throttled WARN so silent freezes are visible at INFO level.
                    now = time.perf_counter()
                    if now - last_grab_warning_perf >= 1.0:
                        _logger.warning(
                            "%s grab returned %s (%d consecutive failures); "
                            "camera is recovering in the background.",
                            self,
                            err,
                            grab_failure_streak,
                        )
                        last_grab_warning_perf = now
                    # Backoff so a persistent failure doesn't pin a CPU.
                    if self.stop_event.wait(timeout=0.05):
                        return
                    continue

                if grab_failure_streak > 0:
                    _logger.info(
                        "%s grab recovered after %d failed attempts.",
                        self,
                        grab_failure_streak,
                    )
                    grab_failure_streak = 0

                if getattr(self.config, "unrectified", False):
                    self.zed.retrieve_image(image, sl.VIEW.LEFT_UNRECTIFIED)
                else:
                    self.zed.retrieve_image(image)
                raw = image.get_data()  # BGRA uint8 (height, width, 4)
                # ``raw`` views the SDK Mat buffer, which is overwritten on the
                # next grab; copy it (contiguous) so the relay thread can read
                # it safely while NVENC is fed 4-channel without a CPU convert.
                bgra = np.array(raw, dtype=np.uint8, order="C")
                frame = _convert_bgra(raw, self._rgb)

                cap_wall = (
                    self.zed.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_nanoseconds()
                    * 1e-9
                )
                # Recompute the wall→perf offset per frame so wall-clock step
                # adjustments (NTP) don't accumulate as silent skew.
                recv_wall = time.time()
                recv_perf = time.perf_counter()
                cap_perf = recv_perf - (recv_wall - cap_wall)

                with self.frame_lock:
                    self.latest_frame = frame
                    self.latest_bgra = bgra
                    self.latest_capture_perf_ts = cap_perf
                    self.latest_receive_perf_ts = recv_perf
                self.new_frame_event.set()
                failure_count = 0

            except Exception as exc:
                failure_count += 1
                if failure_count <= 10:
                    _logger.warning(f"{self} read loop error: {exc}")
                else:
                    raise RuntimeError(
                        f"{self} exceeded maximum consecutive read failures."
                    ) from exc

    def read(self) -> NDArray[Any]:
        """Return a single frame, blocking until one is available."""
        self._require_connected()
        if self.thread is None or not self.thread.is_alive():
            raise RuntimeError(f"{self} read thread is not running.")
        self.new_frame_event.clear()
        return self.async_read(timeout_ms=10000)

    def async_read(self, timeout_ms: float = 200) -> NDArray[Any]:
        """Return the latest unconsumed frame, waiting up to timeout_ms for one."""
        self._require_connected()
        if self.thread is None or not self.thread.is_alive():
            raise RuntimeError(f"{self} read thread is not running.")

        if not self.new_frame_event.wait(timeout=timeout_ms / 1000.0):
            raise TimeoutError(
                f"{self} timed out waiting for frame after {timeout_ms}ms. "
                f"Thread alive: {self.thread.is_alive()}."
            )

        with self.frame_lock:
            frame = self.latest_frame
            self.new_frame_event.clear()

        if frame is None:
            raise RuntimeError(f"{self}: event set but no frame available.")

        return frame

    def read_latest(self, max_age_ms: int = 500) -> NDArray[Any]:
        """Return the most recent frame immediately without waiting.

        Raises:
            TimeoutError: If the latest frame is older than max_age_ms
                (measured against ``receive_perf_ts``).
            RuntimeError: If no frame has been captured yet.
        """
        frame, _cap_ts, recv_ts = self.read_latest_with_ts()
        age_ms = (time.perf_counter() - recv_ts) * 1e3
        if age_ms > max_age_ms:
            raise TimeoutError(
                f"{self} latest frame is too old: {age_ms:.1f}ms (max {max_age_ms}ms)."
            )
        return frame

    def read_latest_with_ts(self) -> tuple[NDArray[Any], float, float]:
        """Return ``(frame, capture_perf_ts, receive_perf_ts)`` for the latest frame.

        Both timestamps are on the receiver's ``perf_counter`` clock (see the
        module docstring).

        Raises:
            RuntimeError: If the grab thread is not running or no frame has
                been captured yet.
        """
        self._require_connected()
        if self.thread is None or not self.thread.is_alive():
            raise RuntimeError(f"{self} read thread is not running.")

        with self.frame_lock:
            frame = self.latest_frame
            cap_ts = self.latest_capture_perf_ts
            recv_ts = self.latest_receive_perf_ts

        if frame is None or cap_ts is None or recv_ts is None:
            raise RuntimeError(f"{self} has not captured any frames yet.")

        return frame, cap_ts, recv_ts

    def read_latest_bgra_with_ts(self) -> tuple[NDArray[Any], float, float]:
        """Return the latest native BGRA frame without consuming a frame event.

        The WebRTC sampler uses this non-blocking view so its fixed-rate reads
        cannot steal wakeups from recording or policy consumers waiting in
        :meth:`read_at_or_after`.
        """
        self._require_connected()
        if self.thread is None or not self.thread.is_alive():
            raise RuntimeError(f"{self} read thread is not running.")

        with self.frame_lock:
            frame = self.latest_bgra
            cap_ts = self.latest_capture_perf_ts
            recv_ts = self.latest_receive_perf_ts

        if frame is None or cap_ts is None or recv_ts is None:
            raise RuntimeError(f"{self} has not captured any frames yet.")

        return frame, cap_ts, recv_ts

    def read_at_or_after(
        self,
        target_capture_perf_ts: float,
        timeout_ms: float = 500,
    ) -> tuple[NDArray[Any], float, float]:
        """Block until a frame with ``capture_perf_ts >= target`` is available.

        Used by ``collect-data`` so every camera and the joint sample share
        the same capture timeline.

        Args:
            target_capture_perf_ts: Earliest acceptable ``capture_perf_ts``.
            timeout_ms:             Maximum time to wait for a qualifying frame.

        Returns:
            ``(frame, capture_perf_ts, receive_perf_ts)``.

        Raises:
            TimeoutError: If no qualifying frame arrives within ``timeout_ms``.
            RuntimeError: If the grab thread is not running.
        """
        self._require_connected()
        return self._wait_at_or_after(
            "latest_frame", "frame", target_capture_perf_ts, timeout_ms
        )

    def read_bgra_at_or_after(
        self,
        target_capture_perf_ts: float,
        timeout_ms: float = 500,
    ) -> tuple[NDArray[Any], float, float]:
        """Like :meth:`read_at_or_after`, but returns the native BGRA frame.

        The headset video relay feeds 4-channel BGRA straight to the hardware
        encoder (NVENC via ``nvvidconv``), avoiding the CPU colorspace converts
        the RGB path incurs. ``color_mode`` does not apply here — the bytes are
        exactly what the SDK retrieved.

        Returns:
            ``(bgra_frame, capture_perf_ts, receive_perf_ts)``.
        """
        self._require_connected()
        return self._wait_at_or_after(
            "latest_bgra", "BGRA frame", target_capture_perf_ts, timeout_ms
        )

    def _wait_at_or_after(
        self,
        attr: str,
        what: str,
        target_capture_perf_ts: float,
        timeout_ms: float,
    ) -> tuple[NDArray[Any], float, float]:
        if self.thread is None or not self.thread.is_alive():
            raise RuntimeError(f"{self} read thread is not running.")

        deadline = time.perf_counter() + timeout_ms / 1000.0

        while True:
            self.new_frame_event.clear()
            with self.frame_lock:
                frame = getattr(self, attr)
                cap_ts = self.latest_capture_perf_ts
                recv_ts = self.latest_receive_perf_ts
            if (
                frame is not None
                and cap_ts is not None
                and recv_ts is not None
                and cap_ts >= target_capture_perf_ts
            ):
                return frame, cap_ts, recv_ts

            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                raise TimeoutError(
                    f"{self} timed out waiting for {what} at "
                    f"capture_perf_ts >= {target_capture_perf_ts:.6f} "
                    f"after {timeout_ms:.1f}ms "
                    f"(latest cap_ts={cap_ts!r})."
                )
            self.new_frame_event.wait(timeout=remaining)

    def disconnect(self) -> None:
        """Stop the grab thread and close the ZED camera."""
        if not self.is_connected and self.thread is None:
            raise self.not_connected_error(
                f"Attempted to disconnect {self}, but it is already disconnected."
            )

        stopped = self._stop_read_thread()

        if self.zed is not None:
            if stopped:
                try:
                    self.zed.close()
                except Exception as exc:  # noqa: BLE001 - best-effort close
                    _logger.warning(f"{self} close failed: {exc}")
            else:
                _logger.error(
                    "%s read thread is stuck in grab() (camera down?); leaking "
                    "the SDK handle instead of closing it concurrently, which "
                    "would crash the process.",
                    self,
                )
            self.zed = None

        _logger.info(f"{self} disconnected.")


def _convert_bgra(raw: NDArray[Any], rgb: bool) -> NDArray[Any]:
    """Colorspace-convert one native BGRA SDK frame to RGB or BGR."""
    if rgb:
        return cv2.cvtColor(raw, cv2.COLOR_BGRA2RGB)
    return cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)


def _fit(bgra: NDArray[Any], width: int, height: int) -> NDArray[Any]:
    """``bgra`` at ``width`` x ``height`` (the SDK may hand back another size)."""
    if bgra.shape[1] == width and bgra.shape[0] == height:
        return bgra
    return cv2.resize(bgra, (width, height), interpolation=cv2.INTER_AREA)


def _live_param_mismatches(
    config: ZedConfigLike, live_fps: int, live_width: int, live_height: int
) -> list[str]:
    """Describe every configured parameter the opened camera doesn't honour."""
    mismatches = []
    if config.fps is not None and live_fps != config.fps:
        mismatches.append(f"fps: expected {config.fps}, got {live_fps}")
    if config.width is not None and live_width != config.width:
        mismatches.append(f"width: expected {config.width}, got {live_width}")
    if config.height is not None and live_height != config.height:
        mismatches.append(f"height: expected {config.height}, got {live_height}")
    return mismatches


class _EyeBuffer:
    """Latest-frame slot for one eye of a stereo camera (thread-safe)."""

    def __init__(self) -> None:
        self.lock: Lock = Lock()
        self.frame: NDArray[Any] | None = None
        # Native BGRA for the headset relay (see ZedSdkCamera.latest_bgra).
        self.bgra: NDArray[Any] | None = None
        self.cap_ts: float | None = None
        self.recv_ts: float | None = None
        self.event: Event = Event()

    def set(
        self,
        frame: NDArray[Any],
        bgra: NDArray[Any],
        cap_ts: float,
        recv_ts: float,
    ) -> None:
        with self.lock:
            self.frame = frame
            self.bgra = bgra
            self.cap_ts = cap_ts
            self.recv_ts = recv_ts
        self.event.set()

    def clear(self) -> None:
        with self.lock:
            self.frame = None
            self.bgra = None
            self.cap_ts = None
            self.recv_ts = None
        self.event.clear()


class ZedSdkStereoCamera:
    """Local stereo ZED X camera with a single shared grab.

    Opens one ``sl.Camera`` by serial number and, on every grab, retrieves
    both eyes into separate :class:`_EyeBuffer` slots. The left/right eyes are
    exposed as :class:`StereoEyeView` objects (``left_view`` / ``right_view``)
    that present the same read API as :class:`ZedSdkCamera`, so collect-data /
    run-policy / teleop can treat the two eyes as ordinary cameras while only
    grabbing the sensor once.

    ``depth_sink`` adds the scene's stereo pair, like the gst pipeline's
    depth branch: every ``1 / depth_fps`` seconds, while
    :meth:`set_depth_enabled` is on, the grab thread also retrieves both
    *unrectified* eyes scaled to ``depth_dims`` and hands them to
    ``depth_sink(left_rgb, right_gray, cap_perf)`` (a
    :class:`~almond_axol.video.depth_frames.StereoPairWriter`'s ``publish``).

    Args:
        config: Serial, resolution, fps, color mode, and warmup duration
            (``stereo`` set).
    """

    def __init__(
        self,
        config: ZedConfigLike,
        *,
        depth_sink: Any = None,
        depth_dims: tuple[int, int] | None = None,
        depth_fps: int = 3,
        depth_color_left: bool = True,
    ) -> None:
        self.config = config
        self._rgb = color_mode_is_rgb(config.color_mode)
        self._depth_sink = depth_sink
        self.depth_width, self.depth_height = 0, 0
        self.depth_fps = int(depth_fps)
        self.depth_color_left = bool(depth_color_left)
        if depth_sink is not None:
            if depth_dims is None:
                raise ValueError("a depth sink needs depth_dims")
            w, h = int(depth_dims[0]), int(depth_dims[1])
            if w <= 0 or h <= 0:
                raise ValueError(f"depth dims must be positive, got {depth_dims}")
            if self.depth_fps <= 0:
                raise ValueError(f"depth fps must be positive, got {depth_fps}")
            self.depth_width, self.depth_height = w, h
        self._depth_enabled = False
        self._depth_last = float("-inf")
        self._depth_warned = 0.0
        # Nothing to negotiate on the SDK path: a configured branch is ready.
        self.depth_ready = depth_sink is not None
        self.zed: sl.Camera | None = None
        self.thread: Thread | None = None
        self.stop_event: Event | None = None
        self.fps: int = config.fps or 60
        self.width: int | None = config.width
        self.height: int | None = config.height
        self._left = _EyeBuffer()
        self._right = _EyeBuffer()
        self.left_view = StereoEyeView(self, self._left, "left")
        self.right_view = StereoEyeView(self, self._right, "right")

    def __str__(self) -> str:
        return f"{type(self).__name__}(serial={self.config.serial})"

    def __enter__(self) -> ZedSdkStereoCamera:
        self.connect()
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.disconnect()

    @property
    def is_connected(self) -> bool:
        return self.zed is not None

    def connect(self, warmup: bool = True) -> None:
        """Open the stereo camera and start the shared grab thread.

        Raises:
            ZedSdkUnavailableError: If ``pyzed`` is not installed.
            ConnectionError: If the camera cannot be opened.
            RuntimeError: If the live camera parameters differ from the config.
        """
        if self.is_connected:
            return
        sl = require_sdk()
        zed = sl.Camera()
        init_params = sl.InitParameters()
        init_params.set_from_serial_number(self.config.serial)
        resolution = self.config.resolution_name()
        if resolution is not None:
            init_params.camera_resolution = getattr(sl.RESOLUTION, resolution)
        if self.config.fps is not None:
            init_params.camera_fps = self.config.fps
        # We only need the rectified images; skip depth to save GPU.
        init_params.depth_mode = sl.DEPTH_MODE.NONE
        # See ZedSdkCamera.connect for why async recovery matters on a flaky link.
        init_params.async_grab_camera_recovery = True

        err = zed.open(init_params)
        if err != sl.ERROR_CODE.SUCCESS:
            raise ConnectionError(
                f"{self} failed to open camera: {err}. Is the camera connected "
                "(a camera plugged in after boot needs a zed_x_daemon restart)?"
                + calibration_hint(self.config.serial)
            )

        info = zed.get_camera_information()
        opened_serial = int(info.serial_number)
        if opened_serial != self.config.serial:
            zed.close()
            raise ConnectionError(
                f"{self} requested serial {self.config.serial} but the SDK "
                f"opened serial {opened_serial}."
            )

        self.zed = zed

        params = info.camera_configuration.resolution
        live_fps = int(info.camera_configuration.fps)
        # For a stereo sl.Camera the SDK reports per-eye resolution, which is
        # exactly what retrieve_image(LEFT/RIGHT) returns.
        live_width = int(params.width)
        live_height = int(params.height)

        # Enforce config == live camera (per eye) like the mono camera, so the
        # dataset features built from config before connect stay valid.
        mismatches = _live_param_mismatches(
            self.config, live_fps, live_width, live_height
        )
        if mismatches:
            zed.close()
            self.zed = None
            raise RuntimeError(
                f"{self} live camera parameters do not match config (per eye) — "
                + ", ".join(mismatches)
                + ". Update the camera config (the camera may not support the "
                "requested resolution/fps combination)."
            )

        self.fps = live_fps
        self.width = live_width
        self.height = live_height

        self._start_read_thread()

        if warmup:
            start = time.time()
            while time.time() - start < self.config.warmup_s:
                if self._left.event.wait(timeout=self.config.warmup_s):
                    break

        _logger.info(
            f"{self} connected ({self.width}x{self.height} @ {self.fps}fps, stereo)."
        )

    def _start_read_thread(self) -> None:
        self._stop_read_thread()
        self.stop_event = Event()
        self.thread = Thread(
            target=self._read_loop, name=f"{self}_read_loop", daemon=True
        )
        self.thread.start()

    @property
    def has_depth(self) -> bool:
        return self._depth_sink is not None

    def set_depth_enabled(self, enabled: bool) -> None:
        """Start or stop retrieving the scene's stereo pair (see class doc)."""
        self._depth_enabled = bool(enabled) and self._depth_sink is not None

    def _depth_due(self, cap_perf: float) -> bool:
        if not self._depth_enabled:
            return False
        # Half a capture frame of slack so 60 fps / 3 Hz lands on every 20th.
        slack = 0.5 / max(1, self.fps)
        return cap_perf - self._depth_last >= 1.0 / self.depth_fps - slack

    def _publish_depth(self, mats: tuple[Any, Any], cap_perf: float) -> None:
        """Retrieve both unrectified eyes at the pair size and hand them over."""
        try:
            w, h = self.depth_width, self.depth_height
            size = sl.Resolution(w, h)
            left_mat, right_mat = mats
            self.zed.retrieve_image(
                left_mat, sl.VIEW.LEFT_UNRECTIFIED, sl.MEM.CPU, size
            )
            self.zed.retrieve_image(
                right_mat, sl.VIEW.RIGHT_UNRECTIFIED, sl.MEM.CPU, size
            )
            left_bgra = _fit(left_mat.get_data(), w, h)
            right_bgra = _fit(right_mat.get_data(), w, h)
            left = cv2.cvtColor(
                left_bgra,
                cv2.COLOR_BGRA2RGB if self.depth_color_left else cv2.COLOR_BGRA2GRAY,
            )
            right = cv2.cvtColor(right_bgra, cv2.COLOR_BGRA2GRAY)
            self._depth_sink(left, right, cap_perf)
            self._depth_last = cap_perf
        except Exception as exc:  # noqa: BLE001 - never cost the eyes a frame
            self._depth_last = cap_perf
            now = time.perf_counter()
            if now - self._depth_warned >= 5.0:
                self._depth_warned = now
                _logger.warning("%s stereo pair for depth failed: %s", self, exc)

    def _stop_read_thread(self) -> bool:
        """Stop the read loop; return True if the thread actually exited.

        See :meth:`ZedSdkCamera._stop_read_thread` — closing the SDK handle
        while ``grab()`` is in flight on another thread segfaults.
        """
        thread = self.thread
        if self.stop_event is not None:
            self.stop_event.set()
        if thread is not None and thread.is_alive():
            thread.join(timeout=5.0)
        stopped = thread is None or not thread.is_alive()
        self.thread = None
        self.stop_event = None
        self._left.clear()
        self._right.clear()
        return stopped

    def _read_loop(self) -> None:
        if self.stop_event is None or self.zed is None:
            return

        left_mat = sl.Mat()
        right_mat = sl.Mat()
        depth_mats = (sl.Mat(), sl.Mat()) if self._depth_sink is not None else None
        grab_failure_streak = 0
        last_grab_warning_perf = 0.0

        while not self.stop_event.is_set():
            try:
                err = self.zed.grab()
                if err != sl.ERROR_CODE.SUCCESS:
                    grab_failure_streak += 1
                    now = time.perf_counter()
                    if now - last_grab_warning_perf >= 1.0:
                        _logger.warning(
                            "%s grab returned %s (%d consecutive failures); "
                            "camera is recovering in the background.",
                            self,
                            err,
                            grab_failure_streak,
                        )
                        last_grab_warning_perf = now
                    if self.stop_event.wait(timeout=0.05):
                        return
                    continue

                if grab_failure_streak > 0:
                    _logger.info(
                        "%s grab recovered after %d failed attempts.",
                        self,
                        grab_failure_streak,
                    )
                    grab_failure_streak = 0

                if getattr(self.config, "unrectified", False):
                    self.zed.retrieve_image(left_mat, sl.VIEW.LEFT_UNRECTIFIED)
                    self.zed.retrieve_image(right_mat, sl.VIEW.RIGHT_UNRECTIFIED)
                else:
                    self.zed.retrieve_image(left_mat, sl.VIEW.LEFT)
                    self.zed.retrieve_image(right_mat, sl.VIEW.RIGHT)

                # One grab → both eyes share the same capture instant.
                cap_wall = (
                    self.zed.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_nanoseconds()
                    * 1e-9
                )
                recv_wall = time.time()
                recv_perf = time.perf_counter()
                cap_perf = recv_perf - (recv_wall - cap_wall)

                for mat, buf in ((left_mat, self._left), (right_mat, self._right)):
                    raw = mat.get_data()  # BGRA uint8 (height, width, 4)
                    # Copy the native BGRA before the next grab overwrites the
                    # Mat buffer; the relay feeds it to NVENC without a convert.
                    bgra = np.array(raw, dtype=np.uint8, order="C")
                    buf.set(_convert_bgra(raw, self._rgb), bgra, cap_perf, recv_perf)

                if depth_mats is not None and self._depth_due(cap_perf):
                    self._publish_depth(depth_mats, cap_perf)

            except Exception as exc:  # noqa: BLE001 - keep the loop alive
                _logger.warning(f"{self} read loop error: {exc}")
                if self.stop_event.wait(timeout=0.05):
                    return

    def disconnect(self) -> None:
        """Stop the grab thread and close the stereo camera."""
        if not self.is_connected and self.thread is None:
            return
        stopped = self._stop_read_thread()
        if self.zed is not None:
            if stopped:
                try:
                    self.zed.close()
                except Exception as exc:  # noqa: BLE001 - best-effort close
                    _logger.warning(f"{self} close failed: {exc}")
            else:
                _logger.error(
                    "%s read thread is stuck in grab() (camera down?); leaking "
                    "the SDK handle instead of closing it concurrently, which "
                    "would crash the process.",
                    self,
                )
            self.zed = None
        _logger.info(f"{self} disconnected.")


class StereoEyeView:
    """One eye of a :class:`ZedSdkStereoCamera`, presented as a camera.

    Implements the subset of the :class:`ZedSdkCamera` read API that the Axol
    robot, collect-data, and teleop use (``read_latest`` / ``read_latest_with_ts``
    / ``read_at_or_after`` plus ``fps`` / ``width`` / ``height``). ``connect`` /
    ``disconnect`` defer to the shared parent so the camera is opened and closed
    exactly once regardless of iteration order.
    """

    def __init__(self, parent: ZedSdkStereoCamera, buf: _EyeBuffer, eye: str) -> None:
        self._parent = parent
        self._buf = buf
        self._eye = eye

    def __str__(self) -> str:
        c = self._parent.config
        return f"ZedStereoEye({self._eye}@serial={c.serial})"

    @property
    def fps(self) -> int:
        return self._parent.fps

    @property
    def width(self) -> int | None:
        return self._parent.width

    @property
    def height(self) -> int | None:
        return self._parent.height

    @property
    def is_connected(self) -> bool:
        return self._parent.is_connected

    def connect(self, warmup: bool = True) -> None:
        if not self._parent.is_connected:
            self._parent.connect(warmup=warmup)

    def disconnect(self) -> None:
        if self._parent.is_connected:
            self._parent.disconnect()

    def _running(self) -> bool:
        return self._parent.thread is not None and self._parent.thread.is_alive()

    def read_latest_with_ts(self) -> tuple[NDArray[Any], float, float]:
        if not self._running():
            raise RuntimeError(f"{self} read thread is not running.")
        with self._buf.lock:
            frame = self._buf.frame
            cap_ts = self._buf.cap_ts
            recv_ts = self._buf.recv_ts
        if frame is None or cap_ts is None or recv_ts is None:
            raise RuntimeError(f"{self} has not captured any frames yet.")
        return frame, cap_ts, recv_ts

    def read_latest_bgra_with_ts(self) -> tuple[NDArray[Any], float, float]:
        """Return this eye's latest BGRA frame without consuming its event."""
        if not self._running():
            raise RuntimeError(f"{self} read thread is not running.")
        with self._buf.lock:
            frame = self._buf.bgra
            cap_ts = self._buf.cap_ts
            recv_ts = self._buf.recv_ts
        if frame is None or cap_ts is None or recv_ts is None:
            raise RuntimeError(f"{self} has not captured any frames yet.")
        return frame, cap_ts, recv_ts

    def read_latest(self, max_age_ms: int = 500) -> NDArray[Any]:
        frame, _cap_ts, recv_ts = self.read_latest_with_ts()
        age_ms = (time.perf_counter() - recv_ts) * 1e3
        if age_ms > max_age_ms:
            raise TimeoutError(
                f"{self} latest frame is too old: {age_ms:.1f}ms (max {max_age_ms}ms)."
            )
        return frame

    def read_at_or_after(
        self,
        target_capture_perf_ts: float,
        timeout_ms: float = 500,
    ) -> tuple[NDArray[Any], float, float]:
        return self._wait_at_or_after(
            "frame", "frame", target_capture_perf_ts, timeout_ms
        )

    def read_bgra_at_or_after(
        self,
        target_capture_perf_ts: float,
        timeout_ms: float = 500,
    ) -> tuple[NDArray[Any], float, float]:
        """Like :meth:`read_at_or_after`, but returns the native BGRA frame.

        See :meth:`ZedSdkCamera.read_bgra_at_or_after`.
        """
        return self._wait_at_or_after(
            "bgra", "BGRA frame", target_capture_perf_ts, timeout_ms
        )

    def _wait_at_or_after(
        self,
        attr: str,
        what: str,
        target_capture_perf_ts: float,
        timeout_ms: float,
    ) -> tuple[NDArray[Any], float, float]:
        if not self._running():
            raise RuntimeError(f"{self} read thread is not running.")
        deadline = time.perf_counter() + timeout_ms / 1000.0
        while True:
            self._buf.event.clear()
            with self._buf.lock:
                frame = getattr(self._buf, attr)
                cap_ts = self._buf.cap_ts
                recv_ts = self._buf.recv_ts
            if (
                frame is not None
                and cap_ts is not None
                and recv_ts is not None
                and cap_ts >= target_capture_perf_ts
            ):
                return frame, cap_ts, recv_ts
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                raise TimeoutError(
                    f"{self} timed out waiting for {what} at "
                    f"capture_perf_ts >= {target_capture_perf_ts:.6f} "
                    f"after {timeout_ms:.1f}ms (latest cap_ts={cap_ts!r})."
                )
            self._buf.event.wait(timeout=remaining)
