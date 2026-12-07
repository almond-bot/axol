"""Out-of-process WebRTC video relay (GPU-resident gst grab + aiortc).

Sending video from inside the teleop process measurably starves the
control loops: pushing thousands of RTP packets per second plus encoding
is real CPU/GIL work, and it stretches the IK round-trip the moment a
headset connects. The same isolation pattern used for the IK solver
applies here — video runs in a dedicated subprocess and the control
process never touches it.

The subprocess owns the ZED cameras through :mod:`almond_axol.video.gst_zed`:
the ``zedxonesrc`` / ``zedsrc`` GStreamer elements grab and NVENC-encode
entirely on the GPU, and Python only ever sees the encoded H.264 access
units, which aiortc forwards as pre-encoded packets (no Python encode step).
If the gst stack is unavailable the relay falls back to the ZED SDK grab +
in-Python NVENC path (``hw_video``). Either way aiortc owns the ICE / DTLS /
SRTP transport, which connects reliably on this multi-homed LAN where
gstreamer ``webrtcbin``'s libnice stalls. WebRTC media flows over the
subprocess's own UDP sockets, so the only traffic crossing the process
boundary is SDP signaling (a few messages per headset connection) over a
``multiprocessing`` pipe.

:class:`VideoRelayProcess` is the parent-side handle. It implements the
same async interface as ``WebRTCManager`` (``create_offer`` /
``set_answer`` / ``close`` / ``close_all`` / ``has_sources``), so
``VRServer.set_video_manager`` can use it as a drop-in.
"""

from __future__ import annotations

import asyncio
import logging
import multiprocessing
import multiprocessing.connection
import os
import threading
import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..scene.types import DepthSourceSpec

_logger = logging.getLogger(__name__)

# How long the relay subprocess may take to open every camera and report
# readiness (each camera takes a few seconds to start streaming).
_READY_TIMEOUT_S = 60.0

_REQUEST_TIMEOUT_S = 15.0
# ``Future.cancel()`` cannot stop a function already running in an executor.
# Poll the pipe in short slices so cancellation of the owning asyncio task can
# cooperatively release the signaling lock well inside VRTeleop's 5 s teardown
# bound, even when the relay never answers the offer request.
_REQUEST_CANCEL_POLL_S = 0.05

# The live preview of one camera (``spec["preview"]``): a small, slow RGB copy
# of its left eye that the control panel colors the lidar scan with. It runs
# only while the parent keeps asking for it (:meth:`RelayPreview.request`).
PREVIEW_WIDTH = 640
PREVIEW_FPS = 10
# The preview stays open this long after the parent's last request (s).
_PREVIEW_HOLD_S = 2.0
_PREVIEW_POLL_S = 0.2
# A preview open that fails sooner than this never built its pipeline (an
# element or caps the host lacks), so the camera is worth reopening without
# the branch. A slower failure is a camera that never streamed, which a second
# open would only repeat.
_PREVIEW_FAST_FAIL_S = 5.0

# The scene's stereo pair of a depth camera (``spec["depth"]``, see
# :mod:`almond_axol.video.depth_specs`): both eyes, small and slow, in shared
# memory (:class:`~almond_axol.video.depth_frames.StereoPairWriter`). The
# branch runs only while a reader keeps reading it.
_DEPTH_HOLD_S = 2.0
_DEPTH_POLL_S = 0.2


# ---------------------------------------------------------------------------
# Subprocess side
# ---------------------------------------------------------------------------


def _open_sdk_camera(name: str, spec: dict, depth: dict | None = None) -> object | None:
    """Open one ZED camera with the Python SDK, preferring 60 fps capture.

    Returns the connected ``ZedSdkCamera`` / ``ZedSdkStereoCamera`` (or ``None``
    if the camera is absent or the SDK isn't installed). 60 fps halves frame
    staleness vs the GMSL 30 fps default; cameras that reject it fall back to
    their default rate.

    ``depth`` (stereo only) adds the scene's stereo pair: ``{"sink", "dims",
    "fps", "color_left"}`` as :class:`ZedSdkStereoCamera` takes them.
    """
    from . import zed_sdk

    sdk_error = zed_sdk.sdk_import_error()
    if sdk_error is not None:
        _logger.error(
            "video relay: %s cannot be opened — the gst pipeline is unavailable "
            "and the ZED SDK fallback is missing (%s). Run `axol zed.install` "
            "(and `axol gst.install`) on the robot.",
            name,
            sdk_error,
        )
        return None

    serial = spec["serial"]
    resolution = spec.get("resolution") or "HD1200"
    stereo = bool(spec.get("stereo"))
    dims = zed_sdk.ZED_RESOLUTION_DIMS.get(resolution)
    width, height = dims if dims is not None else (None, None)
    cls = zed_sdk.ZedSdkStereoCamera if stereo else zed_sdk.ZedSdkCamera
    depth_kwargs = _depth_kwargs(depth) if stereo and depth is not None else {}
    for fps in (spec.get("fps", 60), None):
        cam = cls(
            zed_sdk.ZedSdkCameraConfig(
                serial=serial,
                fps=fps,
                width=width,
                height=height,
                stereo=stereo,
            ),
            **depth_kwargs,
        )
        try:
            cam.connect(warmup=False)
            return cam
        except RuntimeError as exc:  # live-param mismatch (e.g. 60 fps) → retry
            _logger.info("video relay: %s rejected %s fps (%s)", name, fps, exc)
        except Exception as exc:  # noqa: BLE001 - camera absent → skip it
            _logger.warning("video relay: %s failed to open (%s)", name, exc)
            return None
    return None


def _set_dataset_branches_enabled(owned: list[object], enabled: bool) -> None:
    """Gate every dataset branch as one fail-closed camera transaction.

    Opening uses one future ``perf_counter`` instant for every physical camera.
    Each gst camera installs all of its valve probes before any caller waits, so
    the first admitted exposure is selected by sensor PTS instead of by a series
    of host-side property writes which can straddle multiple 60 Hz frames.
    """
    if enabled:
        from .gst_zed import _DATASET_ENABLE_LEAD_S, _DATASET_GATE_TIMEOUT_S

        target = time.perf_counter() + _DATASET_ENABLE_LEAD_S
        armed: list[object] = []
        legacy: list[object] = []
        errors: list[str] = []
        for cam in owned:
            if hasattr(cam, "begin_raw_enable") and hasattr(cam, "finish_raw_enable"):
                try:
                    cam.begin_raw_enable(target)
                    armed.append(cam)
                except Exception as exc:  # noqa: BLE001 - fail all branches below
                    errors.append(f"{cam}: {exc}")
            elif hasattr(cam, "set_raw_enabled"):
                legacy.append(cam)

        if not errors and armed and time.perf_counter() >= target:
            errors.append(
                "missed the shared dataset exposure boundary while arming cameras"
            )

        # A begin failure means the common barrier was not installed everywhere;
        # do not admit frames on the cameras which did arm successfully.
        if not errors:
            for cam in legacy:
                try:
                    cam.set_raw_enabled(True)
                except Exception as exc:  # noqa: BLE001 - fail all branches below
                    errors.append(f"{cam}: {exc}")

        if not errors:
            deadline = target + _DATASET_GATE_TIMEOUT_S
            for cam in armed:
                try:
                    cam.finish_raw_enable(deadline)
                except Exception as exc:  # noqa: BLE001 - collect every failure
                    errors.append(f"{cam}: {exc}")

        if errors:
            # Some peers may already have crossed the timestamp boundary. Abort
            # all cameras, including completed ones whose local pending list is
            # now empty, so the relay never acknowledges a partially open set.
            close_errors: list[str] = []
            for cam in owned:
                try:
                    if hasattr(cam, "abort_raw_enable"):
                        cam.abort_raw_enable()
                    elif hasattr(cam, "set_raw_enabled"):
                        cam.set_raw_enabled(False)
                except Exception as exc:  # noqa: BLE001 - report original too
                    close_errors.append(f"{cam}: fail-close failed: {exc}")
            raise RuntimeError("; ".join([*errors, *close_errors]))
        return

    # Keep the two-phase camera API even though all-intra closes are immediate:
    # legacy/raw cameras can still need an arm followed by a bounded finish.
    armed = []
    errors = []
    for cam in owned:
        if hasattr(cam, "begin_raw_disable") and hasattr(cam, "finish_raw_disable"):
            try:
                cam.begin_raw_disable()
                armed.append(cam)
            except Exception as exc:  # noqa: BLE001 - finish other cameras
                errors.append(f"{cam}: {exc}")
        elif hasattr(cam, "set_raw_enabled"):
            try:
                cam.set_raw_enabled(False)
            except Exception as exc:  # noqa: BLE001 - finish other cameras
                errors.append(f"{cam}: {exc}")
    # Matches gst_zed's gate bound for any legacy/raw finish transaction.
    deadline = time.perf_counter() + 2.0
    for cam in armed:
        try:
            cam.finish_raw_disable(deadline)
        except Exception as exc:  # noqa: BLE001 - collect every failure
            errors.append(f"{cam}: {exc}")
    if errors:
        raise RuntimeError("; ".join(errors))


def _gsth264_meta(
    socket_path: str,
    width: int,
    height: int,
    dataset_fps: int,
    capture_fps: int,
    pts_perf_offset_s: float,
    codec: str = "h264",
    keyframe_interval: int = 1,
    **identity: object,
) -> dict:
    """Describe the encoded shared-memory transport for one dataset source.

    ``codec`` names the stream (``"h264"`` for LeRobot datasets, ``"h265"``
    for MCAP episodes) and selects the transport name, ``gstshm-<codec>``.
    ``keyframe_interval`` is how many frames apart the stream's keyframes
    are (1: every frame).
    ``identity`` carries which physical camera this is (``camera``, ``eye``,
    ``serial``, ``resolution``, ``stereo``), which the MCAP recorder uses to
    find its calibration.

    The relay encodes the dataset stream on the GPU and writes GDP-wrapped,
    AU-aligned H.264 to ``socket_path`` via ``shmsink``; the recorder attaches an
    :class:`~almond_axol.video.shm_frames.EncodedAuReader` and muxes it. GDP
    preserves each GStreamer buffer's nanosecond PTS. ``pts_perf_offset_s`` is
    the sender pipeline's fixed running-time-to-``perf_counter`` mapping, letting
    the recorder convert that PTS to the same system-wide clock as joint/action
    snapshots: ``capture_perf = pts / 1e9 + pts_perf_offset_s``.
    """
    return {
        "transport": f"gstshm-{codec}",
        "codec": codec,
        "keyframe_interval": int(keyframe_interval),
        "socket_path": socket_path,
        "width": width,
        "height": height,
        "fps": dataset_fps,
        "capture_fps": capture_fps,
        "pts_perf_offset_s": pts_perf_offset_s,
        **identity,
    }


def _pyshm_meta(shm_name: str, width: int, height: int, fps: int) -> dict:
    return {
        "transport": "pyshm",
        "shm_name": shm_name,
        "width": width,
        "height": height,
        "fps": fps,
    }


def _gsth264_transport_available() -> bool:
    """Whether both ends of the metadata-preserving shm path are installed."""
    from .gst_zed import _element_available

    return all(
        _element_available(element)
        for element in ("shmsink", "shmsrc", "gdppay", "gdpdepay")
    )


def _plan(name: str, eyes: list[str], suffix: bool) -> list[tuple[str, str]]:
    """``[(eye_side, source_name)]`` from an eye list + naming flag.

    With ``suffix`` the eyes are exposed as ``{name}_left`` / ``{name}_right``
    (the head camera, rendered per-lens); without it a single eye is exposed
    under the plain ``{name}`` so it is indistinguishable from a mono camera
    downstream — one encode/record, one source.
    """
    return [(side, f"{name}_{side}" if suffix else name) for side in eyes]


def _eye_plan(name: str, spec: dict) -> list[tuple[str, str]]:
    """Encoded (headset stream) ``[(eye_side, source_name)]`` for a stereo spec.

    Prefers the stream-specific keys (``stream_eyes`` / ``stream_suffix``) and
    falls back to the legacy coupled keys (``eyes`` / ``eye_suffix``) so an
    encoded-only spec (teleop) keeps working unchanged.
    """
    eyes = spec.get("stream_eyes") or spec.get("eyes") or ["left", "right"]
    suffix = spec.get("stream_suffix", spec.get("eye_suffix", True))
    return _plan(name, eyes, suffix)


def _stream_sbs(spec: dict) -> bool:
    """Whether a stereo spec streams both eyes packed side-by-side (one track).

    Packing both eyes into a single double-width stream halves the headset's
    decoder sessions (its actual bottleneck: two full-res sessions drop the
    Quest's render rate from 120 Hz). Only the gst pipeline can pack; the SDK
    fallback ignores the flag and streams per-eye as before.
    """
    return bool(spec.get("stream_sbs"))


def _raw_plan(name: str, spec: dict) -> list[tuple[str, str]]:
    """Raw (dataset recording) ``[(eye_side, source_name)]`` for a stereo spec.

    Independent of :func:`_eye_plan`: the recorded eyes (``record_eyes`` /
    ``record_suffix``) can differ from the streamed eyes — e.g. stream both
    eyes for depth while recording only the left. Falls back to the legacy
    coupled keys so a spec that only sets ``eyes`` records what it streams.
    """
    eyes = spec.get("record_eyes") or spec.get("eyes") or ["left", "right"]
    suffix = spec.get("record_suffix", spec.get("eye_suffix", True))
    return _plan(name, eyes, suffix)


def _open_gst_camera_raw(
    name: str, spec: dict, cond: object, socket_dir: str | None
) -> tuple[object, dict[str, object], list, dict[str, dict], dict[str, dict]] | None:
    """Open one camera via the gst pipeline with both encoded + raw branches.

    Like :func:`_open_gst_camera`, but additionally exports each source's
    dataset frames to the recorder process. Two transports:

    * **gstshm** (``socket_dir`` set — gst's ``shm`` + GDP plugins are available):
      the dataset branch GPU-encodes H.264, wraps it with ``gdppay``, and ends in
      a native ``shmsink`` (pure C), so the relay does **zero** Python per frame
      and its interpreter stays free for the WebRTC send. The recorder reads via
      ``shmsrc ! gdpdepay`` (:class:`EncodedAuReader`); GDP retains exposure PTS.
    * **pyshm** (fallback): a Python pull loop copies each frame into a
      :class:`RawFrameWriter` shared-memory block (the older path; runs the copy
      in the relay's interpreter).

    A spec can force the pyshm transport with ``raw_transport: "pyshm"`` even
    when gst's shm plugin is available: pyshm blocks are readable by the
    *control* process (``VideoRelayProcess.raw_cameras`` become real
    :class:`RawFrameReader` proxies instead of dims-only stubs), which callers
    need when something in the control process must consume the raw frames —
    e.g. a policy building observations. The cost is the relay-side per-frame
    Python copy this path always had — and, when the recorder subprocess
    records the same frames, a recorder that re-encodes four raw streams
    itself instead of muxing: on the 8-core Orin that recorder and its NVENC
    feeders share two cores with the relay's camera threads and kept only
    ~35-40 % of a 60 fps take's rows (2026-09-14), so the saved episode
    played ~2.7x fast.

    ``raw_transport: "gstshm+pyshm"`` is the fix for that case: the dataset
    branch stays on **gstshm** (the recorder muxes AUs, zero raw work) and a
    second, RGBA-appsink branch off the same exposures feeds a
    :class:`RawFrameWriter` ring the control process reads (the policy's
    observations). Both branches open on one exposure boundary behind their
    own valves. The recorder's per-source meta is the gsth264 one; the ring's
    pyshm meta comes back separately (``policy_meta``) for the parent to hand
    to its :class:`RawFrameReader`\\ s. Without gst's shm plugin it degrades
    to plain pyshm. ``policy_fps`` in the spec decimates that ring ahead of
    its VIC convert (the policy reads an observation a few times a second;
    see ``gst_zed._policy_rate_limit``) — the reader's ``fps`` is the ring's
    rate, so the control process paces its freshness rules on it.

    Returns ``(owned_camera, {track: source}, [writers], {source: meta},
    {source: policy_meta})`` — where ``meta`` is the per-source dict from
    :func:`_gsth264_meta` / :func:`_pyshm_meta` and ``policy_meta`` holds a
    :func:`_pyshm_meta` per source only on the combined transport — or
    ``None`` when the gst stack/camera is unavailable (the caller then falls
    back to the in-process camera pipeline).
    """
    from .gst_zed import (
        _RESOLUTION_DIMS,
        ZedGstCamera,
        ZedGstStereoCamera,
        zed_gst_available,
        zed_stereo_gst_available,
    )
    from .shm_frames import RawFrameWriter

    serial = int(spec["serial"])
    resolution = spec.get("resolution") or "HD1200"
    stereo = bool(spec.get("stereo"))
    if stereo and not zed_stereo_gst_available(require_sensor_timestamps=True):
        return None
    if not stereo and not zed_gst_available(require_sensor_timestamps=True):
        return None
    if resolution not in _RESOLUTION_DIMS:
        return None
    width, height = _RESOLUTION_DIMS[resolution]
    # The dataset (raw) frames are what cross to the recorder process and feed the
    # NVENC encoder; downscale them on the relay's VIC when the caller asks for a
    # smaller dataset resolution (clamped here, so it never upscales). The encoded
    # headset stream keeps the full capture resolution. The shm blocks/sockets,
    # raw_meta, and gst raw caps must all agree on these dims.
    raw_w, raw_h = width, height
    ds_name = spec.get("dataset_resolution")
    if ds_name in _RESOLUTION_DIMS:
        dw, dh = _RESOLUTION_DIMS[ds_name]
        if dw < width or dh < height:
            raw_w, raw_h = dw, dh
    raw_dims = (raw_w, raw_h)
    transport = spec.get("raw_transport")
    use_shm = socket_dir is not None and transport != "pyshm"
    # The combined transport adds the control-process ring beside the encoded
    # dataset branch; the pyshm meta for that ring is returned as policy_meta.
    policy_ring = use_shm and transport == "gstshm+pyshm"
    dataset_fps = int(spec.get("dataset_fps", spec.get("fps", 60)))
    # The recording encoder's codec: H.264 for LeRobot datasets, H.265 for MCAP
    # episodes (``dataset_codec`` in the spec). Only the shm transport encodes
    # in the relay; the pyshm fallback ships raw frames.
    dataset_codec = str(spec.get("dataset_codec") or "h264")
    # Frames between the recording encoder's keyframes: 1 (all-intra) unless
    # an MCAP take asks for longer (``dataset_keyframe_interval``).
    dataset_keyframe_interval = int(spec.get("dataset_keyframe_interval") or 1)
    # The headset's size when it is smaller than the capture (the Streaming
    # resolution, with the camera capturing at a larger Recording resolution):
    # the encoded branch scales down on the VIC.
    stream_name = spec.get("stream_resolution")
    stream_dims = _RESOLUTION_DIMS.get(stream_name) if stream_name else None
    # MCAP recording asks a stereo camera to send its IMU samples to this
    # socket; only a zedsrc built with Axol's IMU patch can.
    imu_socket = spec.get("imu_socket") if stereo else None
    if imu_socket:
        from .gst_zed import zedsrc_exports_imu

        if not zedsrc_exports_imu():
            _logger.warning(
                "video relay: %s's ZED plugin can't send IMU samples; run "
                "`axol gst.build-zed` to update it",
                name,
            )
            imu_socket = None
    # The control-process ring's rate (``policy_fps``; 0/absent = capture rate).
    # Only the combined transport has a ring that is the policy's alone; on the
    # plain pyshm fallback the ring is also the recorder's input and stays at
    # the dataset rate.
    policy_fps_wanted = int(spec.get("policy_fps") or 0)
    # A camera can opt out of either branch: stream-only (no raw / dataset) or
    # record-only (no encoded / headset). This path is only entered when the
    # camera records (see _relay_main), so the raw branch is always built; the
    # encoded branch is gated on ``stream``.
    wants_stream = bool(spec.get("stream", True))

    for fps in (int(spec.get("fps", 60)), 30):
        writers: list = []
        policy_fps = (
            min(policy_fps_wanted, fps) if policy_ring and policy_fps_wanted else fps
        )
        try:
            if stereo and use_shm:
                # Encoded eyes feed the headset; raw eyes feed the dataset — they
                # may differ (stream both, record one). Build the union; each eye
                # is cropped once and tee'd into whichever branch wants it. When
                # both eyes stream they are packed into one side-by-side track
                # ({name}_sbs) instead of two per-eye ones (see _stream_sbs).
                sbs = wants_stream and _stream_sbs(spec)
                enc_plan = _eye_plan(name, spec) if wants_stream and not sbs else []
                raw_plan = _raw_plan(name, spec)
                enc_sides = [side for side, _ in enc_plan]
                raw_sides = [side for side, _ in raw_plan]
                socks = {
                    side: os.path.join(socket_dir, f"{src}.sock")
                    for side, src in raw_plan
                }
                eye_kwargs: dict = {}
                if "left" in socks:
                    eye_kwargs["left_raw_socket_path"] = socks["left"]
                if "right" in socks:
                    eye_kwargs["right_raw_socket_path"] = socks["right"]
                ring_writers: dict[str, RawFrameWriter] = {}
                if policy_ring:
                    ring_writers = {
                        side: RawFrameWriter.create(raw_w, raw_h, cond)
                        for side, _ in raw_plan
                    }
                    writers = list(ring_writers.values())
                    for side, writer in ring_writers.items():
                        eye_kwargs[f"{side}_raw_sink"] = writer.publish
                cam: object = ZedGstStereoCamera(
                    serial,
                    resolution,
                    fps,
                    raw_dims=raw_dims,
                    stream_dims=stream_dims,
                    dataset_fps=dataset_fps,
                    policy_fps=policy_fps,
                    dataset_codec=dataset_codec,
                    dataset_keyframe_interval=dataset_keyframe_interval,
                    imu_socket=imu_socket,
                    encoded_eyes=enc_sides,
                    raw_eyes=raw_sides,
                    encoded_sbs=sbs,
                    **eye_kwargs,
                )
                cam.connect()
                sources = {
                    src: (cam.left_view if side == "left" else cam.right_view)
                    for side, src in enc_plan
                }
                if sbs:
                    sources[f"{name}_sbs"] = cam.sbs_view
                pts_perf_offset_s = cam.pts_perf_offset_s
                raw_meta = {
                    src: _gsth264_meta(
                        socks[side],
                        raw_w,
                        raw_h,
                        dataset_fps,
                        fps,
                        pts_perf_offset_s,
                        dataset_codec,
                        dataset_keyframe_interval,
                        camera=name,
                        eye=side,
                        serial=serial,
                        resolution=resolution,
                        stereo=True,
                        imu_socket=imu_socket,
                        imu_requested=bool(spec.get("imu_socket")),
                    )
                    for side, src in raw_plan
                }
                policy_meta = {
                    src: _pyshm_meta(ring_writers[side].name, raw_w, raw_h, policy_fps)
                    for side, src in raw_plan
                    if side in ring_writers
                }
                return cam, sources, writers, raw_meta, policy_meta
            if stereo:
                sbs = wants_stream and _stream_sbs(spec)
                enc_plan = _eye_plan(name, spec) if wants_stream and not sbs else []
                raw_plan = _raw_plan(name, spec)
                enc_sides = [side for side, _ in enc_plan]
                raw_sides = [side for side, _ in raw_plan]
                eye_writers = {
                    side: RawFrameWriter.create(raw_w, raw_h, cond)
                    for side, _ in raw_plan
                }
                writers = list(eye_writers.values())
                eye_kwargs = {}
                if "left" in eye_writers:
                    eye_kwargs["left_raw_sink"] = eye_writers["left"].publish
                if "right" in eye_writers:
                    eye_kwargs["right_raw_sink"] = eye_writers["right"].publish
                cam = ZedGstStereoCamera(
                    serial,
                    resolution,
                    fps,
                    raw_dims=raw_dims,
                    stream_dims=stream_dims,
                    encoded_eyes=enc_sides,
                    raw_eyes=raw_sides,
                    encoded_sbs=sbs,
                    **eye_kwargs,
                )
                cam.connect()
                sources = {
                    src: (cam.left_view if side == "left" else cam.right_view)
                    for side, src in enc_plan
                }
                if sbs:
                    sources[f"{name}_sbs"] = cam.sbs_view
                raw_meta = {
                    src: _pyshm_meta(eye_writers[side].name, raw_w, raw_h, fps)
                    for side, src in raw_plan
                }
                return cam, sources, writers, raw_meta, {}
            # Mono: the camera streams only when ``stream`` is set; a record-only
            # mono camera builds the raw branch alone (no encoded source, so it is
            # not exposed to the headset).
            if use_shm:
                sock = os.path.join(socket_dir, f"{name}.sock")
                ring: RawFrameWriter | None = None
                if policy_ring:
                    ring = RawFrameWriter.create(raw_w, raw_h, cond)
                    writers = [ring]
                cam = ZedGstCamera(
                    serial,
                    resolution,
                    fps,
                    want_encoded=wants_stream,
                    raw_sink=ring.publish if ring is not None else None,
                    raw_socket_path=sock,
                    raw_dims=raw_dims,
                    stream_dims=stream_dims,
                    dataset_fps=dataset_fps,
                    policy_fps=policy_fps,
                    dataset_codec=dataset_codec,
                    dataset_keyframe_interval=dataset_keyframe_interval,
                )
                cam.connect()
                meta = {
                    name: _gsth264_meta(
                        sock,
                        raw_w,
                        raw_h,
                        dataset_fps,
                        fps,
                        cam.pts_perf_offset_s,
                        dataset_codec,
                        dataset_keyframe_interval,
                        camera=name,
                        eye=None,
                        serial=serial,
                        resolution=resolution,
                        stereo=False,
                    )
                }
                policy_meta = (
                    {name: _pyshm_meta(ring.name, raw_w, raw_h, policy_fps)}
                    if ring is not None
                    else {}
                )
                return (
                    cam,
                    {name: cam} if wants_stream else {},
                    writers,
                    meta,
                    policy_meta,
                )
            writer = RawFrameWriter.create(raw_w, raw_h, cond)
            writers = [writer]
            cam = ZedGstCamera(
                serial,
                resolution,
                fps,
                want_encoded=wants_stream,
                raw_sink=writer.publish,
                raw_dims=raw_dims,
                stream_dims=stream_dims,
            )
            cam.connect()
            return (
                cam,
                {name: cam} if wants_stream else {},
                writers,
                {name: _pyshm_meta(writer.name, raw_w, raw_h, fps)},
                {},
            )
        except Exception as exc:  # noqa: BLE001 - try lower fps, then give up
            for w in writers:
                w.close()
            _logger.info("video relay: gst-raw %s @ %s fps failed (%s)", name, fps, exc)
    return None


def _depth_kwargs(depth: dict) -> dict:
    """Camera constructor kwargs for a depth request.

    ``{"sink", "dims", "fps", "color_left"}`` asks for the stereo pair;
    ``{"writer", "fps", "mode"}`` for the ZED SDK's depth (gst only).
    """
    if "writer" in depth:
        return {
            "sdk_depth": depth["writer"],
            "sdk_depth_fps": depth["fps"],
            "sdk_depth_mode": depth["mode"],
        }
    return {
        "depth_sink": depth["sink"],
        "depth_dims": depth["dims"],
        "depth_fps": depth["fps"],
        "depth_color_left": depth.get("color_left", True),
    }


def _open_gst_camera(
    name: str, spec: dict, preview: dict | None = None, depth: dict | None = None
) -> tuple[object, dict[str, object]] | None:
    """Open one camera via the GPU-resident gst pipeline (encoded only).

    Returns ``(owned_camera, {track_name: source})`` where each source exposes
    ``subscribe()`` so the WebRTC manager forwards its pre-encoded H.264 AUs
    directly. The relay never needs raw frames, so the raw branch is omitted
    (lowest cost). Returns ``None`` when the gst stack or camera is unavailable
    so the caller can fall back to the SDK path.

    ``preview`` (stereo only) adds the camera's live preview branch:
    ``{"sink", "dims", "fps"}`` as :class:`ZedGstStereoCamera` takes them.
    ``depth`` (stereo only) adds the scene's stereo-pair branch:
    ``{"sink", "dims", "fps", "color_left"}``.
    """
    from .gst_zed import (
        ZedGstCamera,
        ZedGstStereoCamera,
        zed_gst_available,
        zed_stereo_gst_available,
    )

    serial = int(spec["serial"])
    resolution = spec.get("resolution") or "HD1200"
    stereo = bool(spec.get("stereo"))
    if stereo and not zed_stereo_gst_available():
        return None
    if not stereo and not zed_gst_available():
        return None

    preview_kwargs: dict = {}
    if preview is not None and stereo:
        preview_kwargs = {
            "preview_sink": preview["sink"],
            "preview_dims": preview["dims"],
            "preview_fps": preview["fps"],
        }
    if depth is not None and stereo:
        preview_kwargs.update(_depth_kwargs(depth))
    for fps in (int(spec.get("fps", 60)), 30):
        try:
            if stereo and _stream_sbs(spec):
                # Both eyes packed into one side-by-side track ({name}_sbs).
                cam: object = ZedGstStereoCamera(
                    serial,
                    resolution,
                    fps,
                    want_encoded=True,
                    want_raw=False,
                    encoded_eyes=[],
                    encoded_sbs=True,
                    **preview_kwargs,
                )
                cam.connect()
                return cam, {f"{name}_sbs": cam.sbs_view}
            if stereo:
                plan = _eye_plan(name, spec)
                gst_eyes = "both" if len(plan) == 2 else plan[0][0]
                cam = ZedGstStereoCamera(
                    serial,
                    resolution,
                    fps,
                    want_encoded=True,
                    want_raw=False,
                    eyes=gst_eyes,
                    **preview_kwargs,
                )
                cam.connect()
                sources = {
                    src: (cam.left_view if side == "left" else cam.right_view)
                    for side, src in plan
                }
                return cam, sources
            cam = ZedGstCamera(
                serial,
                resolution,
                fps,
                want_encoded=True,
                want_raw=False,
            )
            cam.connect()
            return cam, {name: cam}
        except Exception as exc:  # noqa: BLE001 - try lower fps, then SDK
            _logger.info("video relay: gst %s @ %s fps failed (%s)", name, fps, exc)
    return None


def preview_dims(width: int, height: int) -> tuple[int, int]:
    """The live preview's size for a ``width`` x ``height`` eye (even, same shape)."""
    pw = PREVIEW_WIDTH
    ph = max(2, int(round(pw * height / width / 2)) * 2)
    return pw, ph


def _open_preview_camera(
    name: str, spec: dict, cond: object
) -> tuple[object, dict[str, object], object | None, dict | None] | None:
    """Open the stereo camera that has the live preview, with its preview branch.

    Returns ``(owned_camera, sources, writer, meta)``: ``writer`` is the
    preview's :class:`RawFrameWriter` and ``meta`` what the parent needs to
    read it, both None when the camera streams without a preview (its branch
    never delivered, so the camera was reopened without it, keeping the
    headset stream safe). Returns ``None`` when gst can't open the camera; the
    caller falls back as for any camera.
    """
    opened = _open_camera_with_branches(name, spec, preview_cond=cond)
    if opened is None:
        return None
    return opened.cam, opened.sources, opened.preview_writer, opened.preview_meta


class _Opened:
    """A camera the relay opened with its optional preview and depth branches."""

    __slots__ = (
        "cam",
        "sources",
        "preview_writer",
        "preview_meta",
        "depth_writer",
        "depth_meta",
    )

    def __init__(self, cam: object, sources: dict[str, object]) -> None:
        self.cam = cam
        self.sources = sources
        self.preview_writer: object | None = None
        self.preview_meta: dict | None = None
        self.depth_writer: object | None = None
        self.depth_meta: dict | None = None


def _depth_writer_for(
    name: str, spec: dict, *, sdk_mode: str | None = None
) -> tuple[object, dict] | None:
    """A shared-memory writer and the depth request for a spec with ``depth``.

    With ``sdk_mode`` (a ``zedsrc`` depth mode), a
    :class:`~almond_axol.video.depth_frames.DepthMapWriter` the camera writes
    the ZED SDK's depth into; otherwise a stereo-pair writer.
    """
    from .depth_frames import DepthMapWriter, StereoPairWriter
    from .depth_specs import DEPTH_DIMS, DEPTH_FPS, pair_dims
    from .gst_zed import _RESOLUTION_DIMS

    resolution = spec.get("resolution") or "HD1200"
    request = spec.get("depth") or {}
    eye = _RESOLUTION_DIMS.get(resolution)
    if eye is None:
        return None
    dims = pair_dims(eye[0], eye[1], tuple(request.get("dims") or DEPTH_DIMS))
    fps = int(request.get("fps") or DEPTH_FPS)
    if sdk_mode is not None:
        maps = DepthMapWriter(name, dims[0], dims[1])
        return maps, {"writer": maps, "fps": fps, "mode": sdk_mode}
    writer = StereoPairWriter(name, dims[0], dims[1], color_left=True)
    return writer, {"sink": writer.publish, "dims": dims, "fps": fps}


def _sdk_depth_mode(name: str, spec: dict) -> str | None:
    """The ZED SDK depth mode to open ``spec``'s camera with, or None.

    None unless the depth request asks for the SDK's depth (``"sdk"``), the
    installed ``zedsrc`` can write it and the SDK's depth model is ready to
    load: otherwise the scene gets the stereo pair.
    """
    from .depth_specs import neural_depth_ready
    from .gst_zed import zedsrc_exports_depth

    mode = (spec.get("depth") or {}).get("sdk")
    if not mode:
        return None
    if not zedsrc_exports_depth():
        _logger.info(
            "video relay: %s uses stereo depth: the installed zedsrc can't "
            "share the ZED SDK's depth (run 'axol gst.build-zed')",
            name,
        )
        return None
    if not neural_depth_ready(str(mode)):
        _logger.warning(
            "video relay: %s uses stereo depth: the ZED SDK's %s depth model "
            "isn't optimized for this computer yet (run 'axol zed.depth-model')",
            name,
            mode,
        )
        return None
    return str(mode)


def _depth_meta(name: str, spec: dict, writer: object, backend: str) -> dict:
    """The ready-message entry for one camera's stereo pair or depth maps."""
    from .depth_specs import DEPTH_FPS

    meta = dict(writer.meta)  # type: ignore[attr-defined]
    sdk_depth = meta.get("format") == "depth"
    meta.update(
        {
            "slot": name,
            "serial": int(spec["serial"]),
            "resolution": spec.get("resolution") or "HD1200",
            "fps": int((spec.get("depth") or {}).get("fps") or DEPTH_FPS),
            # stream-type=7 and the SDK's *_UNRECTIFIED views both hand over
            # the sensor's own image: the scene worker rectifies. The SDK's
            # depth comes with its rectified left eye.
            "rectified": sdk_depth,
            "backend": backend,
        }
    )
    if sdk_depth:
        meta["depth_mode"] = str((spec.get("depth") or {}).get("sdk"))
    if spec.get("model") is not None:
        meta["model"] = str(spec["model"])
    return meta


def _open_camera_with_branches(
    name: str, spec: dict, *, preview_cond: object = None, want_depth: bool = False
) -> _Opened | None:
    """Open a stereo camera on gst with its preview and/or depth branch.

    ``preview_cond`` (the relay's shared Condition) asks for the live preview,
    ``want_depth`` for the scene's stereo pair. A branch that never delivers
    is dropped and the camera reopened without it, so neither can cost the
    headset its stream. Returns ``None`` when gst can't open the camera; the
    caller falls back as for any camera.
    """
    from .gst_zed import _RESOLUTION_DIMS
    from .shm_frames import RawFrameWriter

    resolution = spec.get("resolution") or "HD1200"
    if not spec.get("stereo") or resolution not in _RESOLUTION_DIMS:
        return None
    want = {"preview": preview_cond is not None, "depth": bool(want_depth)}
    # The ZED SDK's depth when asked for and possible; a camera that writes
    # no depth map is reopened with the stereo pair instead.
    sdk_mode = _sdk_depth_mode(name, spec) if want_depth else None
    while True:
        kwargs: dict[str, dict] = {}
        writers: dict[str, object] = {}
        if want["preview"]:
            pw, ph = preview_dims(*_RESOLUTION_DIMS[resolution])
            writers["preview"] = RawFrameWriter.create(pw, ph, preview_cond)
            kwargs["preview"] = {
                "sink": writers["preview"].publish,  # type: ignore[attr-defined]
                "dims": (pw, ph),
                "fps": PREVIEW_FPS,
            }
        if want["depth"]:
            made = _depth_writer_for(name, spec, sdk_mode=sdk_mode)
            if made is None:
                want["depth"] = False
            else:
                writers["depth"], kwargs["depth"] = made
        started = time.monotonic()
        opened = _open_gst_camera(name, spec, **kwargs)
        if opened is None:
            failed = list(writers)
        else:
            failed = [k for k in writers if not getattr(opened[0], f"{k}_ready", False)]
        dropped_sdk = False
        for key in failed:
            writers.pop(key).close()  # type: ignore[attr-defined]
            if key == "depth" and sdk_mode is not None:
                # Keep depth, from the stereo pair.
                _logger.warning(
                    "video relay: %s wrote no ZED SDK depth; using stereo depth",
                    name,
                )
                sdk_mode = None
                dropped_sdk = True
                continue
            want[key] = False
        if opened is None:
            if dropped_sdk:
                # The SDK's depth mode may be what kept the camera from
                # opening: try once more the way it always opens.
                continue
            if not failed or time.monotonic() - started >= _PREVIEW_FAST_FAIL_S:
                # Nothing to drop, or a camera that never streamed: a second
                # open would only repeat it.
                return None
            continue
        if failed:
            # A branch can stop the whole pipeline when it fails to negotiate.
            what = " or ".join(
                "live preview" if k == "preview" else "depth" for k in failed
            )
            _logger.warning(
                "video relay: %s has no %s; reopening it without", name, what
            )
            try:
                opened[0].disconnect()  # type: ignore[attr-defined]
            except Exception:  # noqa: BLE001 - best-effort before the reopen
                pass
            # The reopen makes fresh writers for the branches that worked.
            for writer in writers.values():
                writer.close()  # type: ignore[attr-defined]
            continue
        result = _Opened(opened[0], opened[1])
        preview_writer = writers.get("preview")
        if preview_writer is not None:
            pw, ph = preview_dims(*_RESOLUTION_DIMS[resolution])
            result.preview_writer = preview_writer
            result.preview_meta = {
                "camera": name,
                "serial": int(spec["serial"]),
                "resolution": resolution,
                "eye": "left",
                # stream-type=7 hands over the sensor's own (unrectified) image.
                "rectified": False,
                "shm_name": preview_writer.name,  # type: ignore[attr-defined]
                "width": pw,
                "height": ph,
                "fps": PREVIEW_FPS,
            }
        depth_writer = writers.get("depth")
        if depth_writer is not None:
            result.depth_writer = depth_writer
            result.depth_meta = _depth_meta(
                name, spec, depth_writer, "zed-sdk" if sdk_mode else "gst"
            )
        return result


def _preview_gate(cam: object, alive: object, stop: threading.Event) -> None:
    """Keep ``cam``'s preview open while the parent's request is fresh."""
    on = False
    while not stop.is_set():
        want = time.monotonic() - float(alive.value) < _PREVIEW_HOLD_S  # type: ignore[attr-defined]
        if want != on:
            try:
                cam.set_preview_enabled(want)  # type: ignore[attr-defined]
                on = want
            except Exception as exc:  # noqa: BLE001 - retried next poll
                _logger.warning("video relay: preview gate failed: %s", exc)
        stop.wait(_PREVIEW_POLL_S)


def _depth_gate(entries: list[tuple[object, object]], stop: threading.Event) -> None:
    """Keep each camera's stereo-pair branch open while its reader reads.

    ``entries`` is ``[(camera, StereoPairWriter)]``; a camera's branch is
    open while its writer's ``demand_age()`` is under :data:`_DEPTH_HOLD_S`.
    """
    on = [False] * len(entries)
    while not stop.is_set():
        for i, (cam, writer) in enumerate(entries):
            want = writer.demand_age() < _DEPTH_HOLD_S  # type: ignore[attr-defined]
            if want == on[i]:
                continue
            try:
                cam.set_depth_enabled(want)  # type: ignore[attr-defined]
                on[i] = want
            except Exception as exc:  # noqa: BLE001 - retried next poll
                _logger.warning("video relay: depth gate failed: %s", exc)
        stop.wait(_DEPTH_POLL_S)


def _relay_main(
    conn: multiprocessing.connection.Connection,
    cameras: dict[str, dict],
    log_level: int,
    want_raw: bool = False,
    raw_cond: object = None,
    preview_alive: object = None,
) -> None:
    """Relay subprocess entry point: open cameras, serve signaling requests.

    When ``want_raw`` is set (data collection), each camera is opened on the gst
    pipeline with a raw branch whose frames are published to shared memory for
    the control process; ``raw_cond`` is the shared
    :class:`multiprocessing.Condition` guarding those blocks. Cameras that can't
    provide raw via gst still stream to the headset (encoded only) but are
    omitted from ``raw_meta`` so the parent can fall back to the in-process
    camera path.

    A camera whose spec sets ``preview`` also gets a live preview (see
    :func:`_open_preview_camera`), written to shared memory under
    ``raw_cond`` and open only while the parent's ``preview_alive`` timestamp
    (``time.monotonic``, shared) is recent.

    A stereo camera whose spec sets ``depth`` (see
    :func:`almond_axol.video.depth_specs.apply_depth_specs`) also writes the
    scene's stereo pair to shared memory, open only while a reader reads it.
    The ready message lists those pairs (``depth_meta``). A camera the relay
    records from (``want_raw``) gets no depth branch.
    """
    logging.basicConfig(level=log_level)
    # aiortc logs every RTP packet it sends at DEBUG — several hundred lines a
    # second per track — which would bury the relay's own queue/exposure
    # diagnostics the level was raised for.
    from ..utils.logquiet import quiet_noisy_loggers

    quiet_noisy_loggers()

    # Disable the cyclic garbage collector in the relay. aiortc sends WebRTC media
    # on this process's asyncio loop, and a stop-the-world gen2 GC pause freezes
    # that loop for ~100ms — which is exactly what stalls the send during
    # recording (the raw branch's per-frame allocations push GC over its
    # threshold), making the headset feed laggy + grainy. The per-frame objects
    # (numpy frame views, encoded byte buffers) are all refcounted, so they free
    # promptly without the collector; only reference cycles would linger, which is
    # acceptable for a session-scoped subprocess.
    import gc

    gc.disable()

    # Pin the relay to its own cores (away from both the control loop and the
    # dataset recorder/encoders). Its WebRTC send is latency-sensitive; sharing
    # cores with the dataset throughput during recording starves the send and
    # makes the headset feed laggy + grainy. Isolated, it gets prompt CPU like in
    # teleop. Where affinity isn't available, fall back to a positive nice so it
    # at least doesn't preempt the control loop.
    from ..utils import affinity

    if not affinity.pin_relay():
        try:
            os.nice(10)
        except (AttributeError, OSError):
            pass

    from .video import WebRTCManager

    # Keep the camera objects alive for the relay's lifetime; ``sources`` maps
    # the per-track names the headset sees to a video source per camera/eye.
    # Prefer the GPU-resident gst pipeline; fall back to the SDK grab — a bare
    # ZedSdkCamera/eye, which WebRTCManager samples on its fixed-rate NVENC track.
    owned: list[object] = []
    sources: dict[str, object] = {}
    writers: list[object] = []
    raw_meta: dict[str, dict] = {}
    policy_meta: dict[str, dict] = {}
    # The camera with the live preview, and what the parent needs to read it.
    preview_cam: object = None
    preview_meta: dict | None = None
    # Each depth camera and its stereo-pair writer, and their ready entries.
    depth_entries: list[tuple[object, object]] = []
    depth_meta: list[dict] = []
    # Prefer the gst-native GDP/shmsink transport for dataset video: it encodes
    # and exports every timestamped AU in C, so the relay does zero Python per
    # dataset frame and the WebRTC send keeps the GIL it needs. Falls back to the
    # in-relay Python raw-frame copy (RawFrameWriter) when any required gst
    # element is absent — GDP is what preserves caps and sensor-exposure PTS
    # across shm, so all four elements are required as one transport; silently
    # falling back to bare shm would recreate the receive-time synchronization
    # regression. A per-relay-PID dir holds one socket per source.
    socket_dir: str | None = None
    if want_raw:
        if _gsth264_transport_available():
            import tempfile

            socket_dir = tempfile.mkdtemp(prefix="axol-raw-")
    for name, spec in cameras.items():
        # A camera participates per its spec: ``stream`` adds it to the headset
        # feed, ``record`` (only meaningful when the relay wants raw) adds it to
        # the dataset. A camera in neither is skipped — never opened.
        wants_stream = bool(spec.get("stream", True))
        wants_record = want_raw and bool(spec.get("record", True))
        if not (wants_stream or wants_record):
            continue
        if wants_record:
            raw = _open_gst_camera_raw(name, spec, raw_cond, socket_dir)
            if raw is not None:
                cam, gst_sources, cam_writers, cam_meta, cam_policy_meta = raw
                owned.append(cam)
                sources.update(gst_sources)
                writers.extend(cam_writers)
                raw_meta.update(cam_meta)
                policy_meta.update(cam_policy_meta)
                continue
            # No gst raw path for this camera. If it also streams, fall through to
            # the encoded-only path below; if it's record-only, there's nothing
            # the relay can supply (SDK has no raw export), so skip it and let
            # collect-data fall back to the in-process camera path.
            if not wants_stream:
                continue
        wants_preview = bool(
            spec.get("preview")
            and preview_alive is not None
            and raw_cond is not None
            and preview_cam is None
        )
        wants_depth = bool(spec.get("depth") and spec.get("stereo"))
        if wants_preview or wants_depth:
            opened = _open_camera_with_branches(
                name,
                spec,
                preview_cond=raw_cond if wants_preview else None,
                want_depth=wants_depth,
            )
            if opened is not None:
                owned.append(opened.cam)
                sources.update(opened.sources)
                if opened.preview_writer is not None:
                    writers.append(opened.preview_writer)
                    preview_cam, preview_meta = opened.cam, opened.preview_meta
                if opened.depth_writer is not None and opened.depth_meta:
                    writers.append(opened.depth_writer)
                    depth_entries.append((opened.cam, opened.depth_writer))
                    depth_meta.append(opened.depth_meta)
                continue
        gst = _open_gst_camera(name, spec)
        if gst is not None:
            cam, gst_sources = gst
            owned.append(cam)
            sources.update(gst_sources)
            continue
        sdk_depth = _depth_writer_for(name, spec) if wants_depth else None
        cam = _open_sdk_camera(
            name, spec, depth=sdk_depth[1] if sdk_depth is not None else None
        )
        if cam is None:
            if sdk_depth is not None:
                sdk_depth[0].close()  # type: ignore[attr-defined]
            continue
        owned.append(cam)
        if sdk_depth is not None:
            writers.append(sdk_depth[0])
            depth_entries.append((cam, sdk_depth[0]))
            depth_meta.append(_depth_meta(name, spec, sdk_depth[0], "sdk"))
        if spec.get("stereo"):
            # One grab, per-eye views. The head camera maps both eyes
            # (overhead_left / overhead_right); a wrist stereo camera maps only
            # its left eye under the plain name (see _eye_plan).
            for side, src in _eye_plan(name, spec):
                sources[src] = cam.left_view if side == "left" else cam.right_view
        else:
            sources[name] = cam

    manager = WebRTCManager(sources) if sources else None
    conn.send(
        ("ready", sorted(sources), raw_meta, policy_meta, preview_meta, depth_meta)
    )
    preview_stop = threading.Event()
    if preview_cam is not None:
        threading.Thread(
            target=_preview_gate,
            args=(preview_cam, preview_alive, preview_stop),
            name="relay-preview-gate",
            daemon=True,
        ).start()
    if depth_entries:
        threading.Thread(
            target=_depth_gate,
            args=(depth_entries, preview_stop),
            name="relay-depth-gate",
            daemon=True,
        ).start()
    if manager is None:
        if raw_meta:
            # Record-only: every camera has streaming disabled, so there's no
            # headset feed — but the raw branch still exports frames for the
            # dataset. Not an error.
            _logger.info(
                "video relay: recording only (%d raw source(s), no headset streams)",
                len(raw_meta),
            )
        else:
            _logger.warning(
                "video relay opened no cameras; nothing to stream or record"
            )

    async def _loop_lag_monitor() -> None:
        """Log the relay event-loop's worst scheduling lag each second.

        This is the asyncio analog of the control loop's maxgap: it measures how
        late a fixed-interval wakeup actually fires on the relay's loop — the same
        loop aiortc sends WebRTC media on. A large lag during recording means the
        send is being starved *inside the relay process* (by the dataset raw
        branch), which core isolation can't fix; a small lag means the send is
        prompt and a degraded feed is downstream (network).
        """
        loop = asyncio.get_running_loop()
        period = 0.05
        worst = 0.0
        last = loop.time()
        while True:
            t0 = loop.time()
            await asyncio.sleep(period)
            worst = max(worst, loop.time() - t0 - period)
            now = loop.time()
            if now - last >= 1.0:
                _logger.info("relay event-loop maxlag=%.1fms", 1e3 * worst)
                worst = 0.0
                last = now

    def _set_raw_enabled(enabled: bool) -> None:
        """Gate every dataset branch at a coordinated exposure boundary."""
        _set_dataset_branches_enabled(owned, bool(enabled))

    async def serve() -> None:
        loop = asyncio.get_running_loop()
        # The WebRTC send-health logger (packets sent / lost / RTT) and event-loop
        # lag monitor were the recording-jitter instrumentation; only run them at
        # DEBUG so the default output stays quiet (they're dedicated diagnostic
        # tasks — no point spinning them when nothing logs).
        if _logger.isEnabledFor(logging.DEBUG):
            if manager is not None:
                loop.create_task(manager.log_stats_loop())
            loop.create_task(_loop_lag_monitor())
        while True:
            try:
                msg = await loop.run_in_executor(None, conn.recv)
            except (EOFError, OSError):  # parent exited — shut down
                break
            if msg is None:
                break
            kind = msg[0]
            try:
                if kind == "offer":
                    _, request_id, client_id = msg
                    if manager is None:
                        conn.send(("offer_err", request_id, client_id, "no cameras"))
                        continue
                    try:
                        sdp, tracks = await manager.create_offer(client_id)
                        conn.send(("offer_ok", request_id, client_id, sdp, tracks))
                    except Exception as exc:  # noqa: BLE001 - report upstream
                        _logger.error("video relay: offer failed: %s", exc)
                        conn.send(("offer_err", request_id, client_id, str(exc)))
                elif kind == "answer" and manager is not None:
                    _, client_id, sdp = msg
                    await manager.set_answer(client_id, sdp)
                elif kind == "close" and manager is not None:
                    _, client_id = msg
                    await manager.close(client_id)
                elif kind == "close_all" and manager is not None:
                    await manager.close_all()
                elif kind == "raw_enable":
                    _, enabled = msg
                    try:
                        # Dataset gates can wait for a shared exposure boundary.
                        # Keep that wait off aiortc's event loop so RTP, RTCP,
                        # and signaling continue uninterrupted.
                        await loop.run_in_executor(
                            None, _set_raw_enabled, bool(enabled)
                        )
                    except Exception as exc:  # noqa: BLE001 - report to parent
                        _logger.error("video relay: dataset gate failed: %s", exc)
                        conn.send(("raw_enable_err", bool(enabled), str(exc)))
                    else:
                        conn.send(("raw_enable_ok", bool(enabled)))
            except Exception as exc:  # noqa: BLE001 - keep serving
                _logger.error("video relay: error handling %s: %s", kind, exc)
        if manager is not None:
            await manager.close_all()

    # Keep all Python threads (this WebRTC-send main thread + encoded-AU pull
    # loops) on one relay core, and spread GStreamer's much wider C thread pool
    # over the other relay/background throughput cores. Done here — after the
    # camera pipelines are PLAYING (their workers exist) and before this event
    # loop starts.
    affinity.isolate_relay_cpu()
    # The capture chain (source streaming thread, SDK workers, and the
    # consumers of the two-buffer queues that still hold camera surfaces) must
    # run every 60 Hz period or the exposure is lost; a CFS slot behind the
    # encode pool is not guaranteed once recording starts, so it gets a
    # real-time class of its own — confined to the camera cores, never the
    # CPU that delivers the CAN adapters' replies (see
    # prioritize_capture_threads / realtime_camera_cores).
    from .gst_zed import exposure_critical_thread_comms

    affinity.prioritize_capture_threads(exposure_critical_thread_comms())

    try:
        asyncio.run(serve())
    finally:
        preview_stop.set()
        if manager is not None:
            manager.shutdown()
        for cam in owned:
            try:
                cam.disconnect()
            except Exception:  # noqa: BLE001 - best-effort cleanup
                pass
        for writer in writers:
            try:
                writer.close()  # type: ignore[attr-defined]
            except Exception:  # noqa: BLE001 - best-effort cleanup
                pass
        if socket_dir is not None:
            import shutil

            shutil.rmtree(socket_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Parent side
# ---------------------------------------------------------------------------


class _RawCameraStub:
    """Dims-only stand-in for a relay raw source on the gst-shm transport.

    On the shmsink path the control process never reads raw frames — the recorder
    owns the ``shmsrc`` consumer — so the control process needs only the camera's
    width/height/fps to size the dataset observation features and to satisfy the
    robot's camera lifecycle (``connect``/``disconnect`` are no-ops on a proxy).
    Reads raise: nothing in the control process should pull frames from these.
    """

    def __init__(self, width: int, height: int, fps: int) -> None:
        self.width = width
        self.height = height
        self.fps = fps

    @property
    def is_connected(self) -> bool:
        return True

    def connect(self, warmup: bool = True) -> None:
        pass

    def disconnect(self) -> None:
        pass

    close = disconnect

    def _no_read(self, *args: object, **kwargs: object):
        raise RuntimeError(
            "raw frames are read by the recorder subprocess on the gst-shm "
            "transport, not the control process."
        )

    read = read_at_or_after = read_latest = read_latest_with_ts = _no_read


class RelayPreview:
    """Parent-side handle on the relay's live preview of one camera.

    Implements :class:`almond_axol.video.preview.CameraPreview`. The relay
    keeps the preview open while :meth:`request` was called within the last
    couple of seconds; the frames are a :class:`RawFrameReader` over its
    shared-memory ring (RGB, ``width`` x ``height``, ``fps`` per second).
    """

    def __init__(self, meta: dict, reader: object, alive: object) -> None:
        self.camera = str(meta["camera"])
        self.serial = int(meta["serial"])
        self.resolution = str(meta["resolution"])
        self.eye = str(meta.get("eye", "left"))
        self.rectified = bool(meta.get("rectified", False))
        self.width = int(meta["width"])
        self.height = int(meta["height"])
        self.fps = int(meta["fps"])
        self._reader = reader
        self._alive = alive
        self._lock = threading.Lock()

    def request(self) -> None:
        """Ask the relay to keep the preview open for a little while."""
        self._alive.value = time.monotonic()  # type: ignore[attr-defined]

    def release(self) -> None:
        """Let the relay close the preview now."""
        self._alive.value = 0.0  # type: ignore[attr-defined]

    def read_nearest(self, target: float, tolerance_s: float) -> tuple[object, float]:
        """``(rgb, capture_time)`` of the frame exposed nearest ``target``.

        Raises :class:`LookupError` when no kept frame is that close, and
        :class:`RuntimeError` when there is none yet or the preview closed.
        """
        with self._lock:
            reader = self._reader
            if reader is None:
                raise RuntimeError("the camera preview is closed")
            frame, cap, _recv = reader.read_nearest(target, tolerance_s)  # type: ignore[attr-defined]
        return frame, cap

    def read_latest(self) -> tuple[object, float]:
        """``(rgb, capture_time)`` of the newest frame (RuntimeError: none)."""
        with self._lock:
            reader = self._reader
            if reader is None:
                raise RuntimeError("the camera preview is closed")
            frame, cap, _recv = reader.read_latest_with_ts()  # type: ignore[attr-defined]
        return frame, cap

    def close(self) -> None:
        with self._lock:
            reader, self._reader = self._reader, None
        try:
            self.release()
        except Exception:  # noqa: BLE001 - shared value already gone
            pass
        if reader is not None:
            reader.disconnect()  # type: ignore[attr-defined]


class VideoRelayProcess:
    """Parent-side handle for the video relay subprocess.

    Implements the ``WebRTCManager`` interface so it can be handed to
    ``VRServer.set_video_manager``. Signaling requests are serialized over
    one pipe (they are rare — a handful per headset connection), each run
    in an executor so the caller's event loop never blocks.
    """

    def __init__(self, cameras: dict[str, dict], want_raw: bool = False) -> None:
        """Spawn the relay and block until its cameras are streaming.

        Args:
            cameras: Per-source spec: ``{name: {"serial": int,
                "resolution": str, "fps": int, "stereo": bool}}``. ``fps``
                is the physical capture/data rate; headset encoding is fixed
                independently at 30 fps. Optional ``dataset_fps`` decimates
                the recorder branch and ``policy_fps`` the control-process
                ring of the ``gstshm+pyshm`` transport (see
                :func:`_open_gst_camera_raw`).
            want_raw: Also publish each camera's dataset feed to shared memory
                (encoded GDP/H.264 when available, raw RGB as fallback).
                Successfully exported sources appear in :attr:`raw_cameras` as
                lightweight camera proxies.
        """
        # Calibration files cached by another account (typically the root
        # service) make every camera open in the child fail with CALIBRATION
        # FILE NOT AVAILABLE; reconcile the cache here in the parent, where an
        # interactive `axol teleop` can still escalate via sudo if needed.
        from ..zed import ensure_calibration_readable

        ensure_calibration_readable()

        ctx = multiprocessing.get_context("spawn")
        self._conn, child_conn = ctx.Pipe()
        wants_preview = any(spec.get("preview") for spec in cameras.values())
        # One Condition guards every source's shared-memory metadata; it must be
        # created here and passed at spawn so parent (readers) and child
        # (writers) share the same underlying primitive.
        self._raw_cond = ctx.Condition() if want_raw or wants_preview else None
        # When the live preview was last asked for (time.monotonic, shared):
        # the relay opens it while this is recent (see RelayPreview).
        self._preview_alive = ctx.Value("d", 0.0, lock=False) if wants_preview else None
        self._proc = ctx.Process(
            target=_relay_main,
            args=(
                child_conn,
                cameras,
                logging.getLogger().level or logging.INFO,
                want_raw,
                self._raw_cond,
                self._preview_alive,
            ),
            daemon=True,
            name="video-relay",
        )
        self._lock = threading.Lock()
        self._next_offer_request_id = 0
        self._shutdown_requested = threading.Event()

        self.sources: list[str] = []
        self.raw_cameras: dict[str, object] = {}
        # The live preview of the camera whose spec sets ``preview``, when the
        # relay could open one (see RelayPreview).
        self.preview: RelayPreview | None = None
        # The scene's stereo pairs the relay writes (one per depth camera, see
        # almond_axol.video.depth_specs): the raw ready entries, and the
        # DepthSourceSpec list built from them for scene.feed.set_depth_sources.
        self.depth_meta: list[dict] = []
        self.depth_sources: list[DepthSourceSpec] = []
        # ``{source: meta}`` describing each raw source's transport (gstshm socket
        # + caps, or pyshm block name) and dims — exposed (with :attr:`raw_cond`)
        # so the recorder subprocess can attach its own consumer per source.
        self.raw_meta: dict[str, dict] = {}
        # ``{source: pyshm meta}`` of the control-process rings on the combined
        # ``gstshm+pyshm`` transport (empty otherwise); those sources'
        # :attr:`raw_cameras` are real :class:`RawFrameReader`\\ s while the
        # recorder keeps consuming the encoded ``raw_meta`` transport.
        self.policy_meta: dict[str, dict] = {}
        try:
            # Retain every field shutdown() needs before the fallible spawn. A
            # Process.start() interruption can arrive after the child has already
            # inherited all camera devices but before start() returns.
            self._proc.start()
            child_conn.close()
            deadline = time.perf_counter() + _READY_TIMEOUT_S
            while True:
                if self._conn.poll(0.1):
                    try:
                        msg = self._conn.recv()
                    except (EOFError, OSError) as exc:
                        raise RuntimeError("video relay exited during startup") from exc
                    if not (isinstance(msg, tuple) and msg[0] == "ready"):
                        raise RuntimeError(
                            f"video relay sent unexpected ready message: {msg!r}"
                        )
                    self.sources = list(msg[1])
                    raw_meta = msg[2] if len(msg) > 2 else {}
                    policy_meta = msg[3] if len(msg) > 3 else {}
                    self.raw_meta = dict(raw_meta)
                    self.policy_meta = dict(policy_meta)
                    self._attach_raw_readers(raw_meta, policy_meta)
                    self._attach_preview(msg[4] if len(msg) > 4 else None)
                    self._attach_depth(msg[5] if len(msg) > 5 else None)
                    break
                if not self._proc.is_alive():
                    raise RuntimeError(
                        "video relay exited during startup "
                        f"(exit code {self._proc.exitcode})"
                    )
                if time.perf_counter() >= deadline:
                    raise RuntimeError("video relay did not become ready in time")
        except BaseException as startup_error:
            try:
                self.shutdown()
            except BaseException as cleanup_error:
                startup_error.add_note(
                    "additional video-relay startup cleanup failure: "
                    f"{type(cleanup_error).__name__}: {cleanup_error}"
                )
            raise
        finally:
            try:
                child_conn.close()
            except OSError:
                pass
        if not self.sources and not self.raw_cameras:
            _logger.warning("video relay started no camera streams or raw sources")
        elif not self.sources:
            _logger.info(
                "video relay: recording only (%d raw source(s), no headset streams)",
                len(self.raw_cameras),
            )

    @property
    def raw_cond(self) -> object:
        """The shared ``multiprocessing.Condition`` guarding the raw shm blocks.

        Must be passed at spawn time to any other process that attaches a
        :class:`~almond_axol.video.shm_frames.RawFrameReader` to these blocks.
        """
        return self._raw_cond

    def _attach_raw_readers(
        self, raw_meta: dict[str, dict], policy_meta: dict[str, dict] | None = None
    ) -> None:
        """Expose each relay raw source to the control process.

        On the **gstshm** transport the control process never reads frames (the
        recorder owns the shmsrc consumer), so attach a dims-only
        :class:`_RawCameraStub` — unless the source also has a control-process
        ring (``policy_meta``, the combined ``gstshm+pyshm`` transport), which
        gets a :class:`RawFrameReader` over that ring. On the **pyshm**
        fallback, attach a :class:`RawFrameReader` over the shared-memory
        block.
        """
        if not raw_meta:
            return
        from .shm_frames import RawFrameReader

        policy_meta = policy_meta or {}
        for source, meta in raw_meta.items():
            try:
                ring = policy_meta.get(source)
                if ring is not None and self._raw_cond is not None:
                    self.raw_cameras[source] = RawFrameReader(
                        ring["shm_name"],
                        ring["width"],
                        ring["height"],
                        ring["fps"],
                        self._raw_cond,
                    )
                elif str(meta["transport"]).startswith("gstshm"):
                    self.raw_cameras[source] = _RawCameraStub(
                        meta["width"], meta["height"], meta["fps"]
                    )
                elif self._raw_cond is not None:
                    self.raw_cameras[source] = RawFrameReader(
                        meta["shm_name"],
                        meta["width"],
                        meta["height"],
                        meta["fps"],
                        self._raw_cond,
                    )
            except Exception as exc:  # noqa: BLE001 - skip a source we can't map
                _logger.warning(
                    "video relay: could not attach raw frames for %s: %s",
                    source,
                    exc,
                )

    def _attach_preview(self, meta: dict | None) -> None:
        """Read the relay's live preview, when it opened one."""
        if not meta or self._raw_cond is None or self._preview_alive is None:
            return
        from .shm_frames import RawFrameReader

        try:
            reader = RawFrameReader(
                meta["shm_name"],
                meta["width"],
                meta["height"],
                meta["fps"],
                self._raw_cond,
            )
        except Exception as exc:  # noqa: BLE001 - streaming goes on without it
            _logger.warning("video relay: could not read the camera preview: %s", exc)
            return
        self.preview = RelayPreview(meta, reader, self._preview_alive)

    def _attach_depth(self, depth_meta: list[dict] | None) -> None:
        """Describe the relay's stereo pairs as depth sources for the scene."""
        if not depth_meta:
            return
        from .depth_specs import depth_sources_from_meta

        self.depth_meta = [dict(m) for m in depth_meta]
        try:
            self.depth_sources = depth_sources_from_meta(self.depth_meta)
        except Exception as exc:  # noqa: BLE001 - streaming goes on without it
            _logger.warning("video relay: could not describe depth sources: %s", exc)
            self.depth_sources = []

    @property
    def has_sources(self) -> bool:
        return bool(self.sources)

    def _request_offer(
        self, client_id: int, cancelled: threading.Event
    ) -> tuple[str, dict[str, str]] | None:
        with self._lock:
            self._next_offer_request_id += 1
            request_id = self._next_offer_request_id
            if self._shutdown_requested.is_set():
                raise RuntimeError("video relay is shutting down")
            self._conn.send(("offer", request_id, client_id))
            deadline = time.monotonic() + _REQUEST_TIMEOUT_S
            while True:
                # The asyncio wrapper sets this before propagating cancellation.
                # Returning releases ``_lock``; the result is discarded because
                # its Future is already cancelled.
                if cancelled.is_set():
                    return None
                if self._shutdown_requested.is_set():
                    raise RuntimeError("video relay is shutting down")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("video relay did not answer the offer request")
                if not self._conn.poll(min(_REQUEST_CANCEL_POLL_S, remaining)):
                    continue
                msg = self._conn.recv()
                # A cancelled/timed-out request may receive its response after a
                # replacement has started. Request IDs let the replacement drain
                # that stale response instead of accepting the wrong SDP (the
                # same client ID can legitimately reconnect).
                if (
                    isinstance(msg, tuple)
                    and len(msg) >= 3
                    and msg[0] in {"offer_ok", "offer_err"}
                    and msg[1] != request_id
                ):
                    continue
                break
        if (
            isinstance(msg, tuple)
            and len(msg) == 5
            and msg[0] == "offer_ok"
            and msg[1] == request_id
            and msg[2] == client_id
        ):
            return msg[3], msg[4]
        raise RuntimeError(f"video relay offer failed: {msg}")

    def _send(self, msg: object) -> None:
        with self._lock:
            try:
                self._conn.send(msg)
            except (OSError, ValueError):
                pass  # relay already gone

    def _request_raw_enabled(self, enabled: bool) -> None:
        """Synchronously gate dataset branches and surface alignment errors."""
        with self._lock:
            try:
                self._conn.send(("raw_enable", enabled))
            except (OSError, ValueError) as exc:
                raise RuntimeError("video relay is unavailable") from exc
            if not self._conn.poll(_REQUEST_TIMEOUT_S):
                raise TimeoutError("video relay did not acknowledge dataset gate")
            try:
                msg = self._conn.recv()
            except (EOFError, OSError) as exc:
                raise RuntimeError("video relay closed during dataset gate") from exc
        if msg[:2] == ("raw_enable_ok", enabled):
            return
        if len(msg) >= 3 and msg[:2] == ("raw_enable_err", enabled):
            raise RuntimeError(f"video relay dataset gate failed: {msg[2]}")
        raise RuntimeError(f"unexpected video relay dataset-gate response: {msg}")

    # -- WebRTCManager interface --------------------------------------------

    async def create_offer(self, client_id: int) -> tuple[str, dict[str, str]]:
        """Build a peer connection in the relay; returns ``(sdp, tracks)``."""
        loop = asyncio.get_running_loop()
        cancelled = threading.Event()
        request = loop.run_in_executor(None, self._request_offer, client_id, cancelled)
        try:
            result = await request
        except asyncio.CancelledError:
            cancelled.set()
            raise
        if result is None:  # only reachable if cancellation raced task delivery
            raise asyncio.CancelledError
        return result

    async def set_answer(self, client_id: int, sdp: str) -> None:
        """Forward the headset's SDP answer to the relay."""
        await asyncio.get_running_loop().run_in_executor(
            None, self._send, ("answer", client_id, sdp)
        )

    async def close(self, client_id: int) -> None:
        """Close the relay's peer connection for ``client_id``."""
        await asyncio.get_running_loop().run_in_executor(
            None, self._send, ("close", client_id)
        )

    async def close_all(self) -> None:
        """Close every peer connection in the relay."""
        await asyncio.get_running_loop().run_in_executor(
            None, self._send, ("close_all",)
        )

    @property
    def readable_raw_cameras(self) -> dict[str, object]:
        """The raw sources this process can actually read frames from.

        Every :attr:`raw_cameras` entry minus the dims-only stubs of the
        gstshm transport — the pyshm blocks, and on ``gstshm+pyshm`` the
        control-process rings. A policy that builds observations from the
        relay must find all of its cameras here, not in :attr:`raw_cameras`.
        """
        return {
            name: cam
            for name, cam in self.raw_cameras.items()
            if not isinstance(cam, _RawCameraStub)
        }

    def set_raw_enabled(self, enabled: bool) -> None:
        """Open/close the raw dataset branch in the relay (recording only).

        The dataset branch (GPU encode + GDP/shared-memory transport, or raw
        fallback) is unnecessary between episodes. ``collect-data`` keeps it
        closed during pre-record teleop and opens it for each episode. No-op if
        the relay has no dataset sources.
        """
        if not self.raw_cameras:
            return
        self._request_raw_enabled(bool(enabled))

    # -- Lifecycle ------------------------------------------------------------

    def shutdown(self) -> None:
        """Stop the relay subprocess and prove camera ownership was released."""
        # Wake an executor thread polling for an offer response before taking
        # its signaling lock. Some callers own the relay outside VRTeleop's
        # context and shut it down just before VRServer cancels signaling tasks.
        self._shutdown_requested.set()
        failures: list[tuple[str, BaseException]] = []
        preview, self.preview = getattr(self, "preview", None), None
        if preview is not None:
            try:
                preview.close()
            except BaseException as error:
                failures.append(("camera preview", error))
        remaining_readers: dict[str, object] = {}
        for name, reader in self.raw_cameras.items():
            try:
                reader.disconnect()  # type: ignore[attr-defined]
            except BaseException as error:
                failures.append((f"raw reader {name}", error))
                remaining_readers[name] = reader
        self.raw_cameras = remaining_readers
        try:
            with self._lock:
                self._conn.send(None)
        except (OSError, ValueError):
            pass  # child exit is proved independently below

        process_started = getattr(self._proc, "pid", object()) is not None
        process_alive = False
        if process_started:
            try:
                self._proc.join(timeout=5.0)
                process_alive = self._proc.is_alive()
            except BaseException as error:
                failures.append(("initial process reap", error))
                process_alive = True
        if process_alive:
            try:
                self._proc.terminate()
            except BaseException as error:
                failures.append(("process terminate", error))
            try:
                self._proc.join(timeout=2.0)
                process_alive = self._proc.is_alive()
            except BaseException as error:
                failures.append(("post-terminate reap", error))
                process_alive = True
        if process_alive:
            try:
                self._proc.kill()
            except BaseException as error:
                failures.append(("process kill", error))
            try:
                self._proc.join(timeout=2.0)
                process_alive = self._proc.is_alive()
            except BaseException as error:
                failures.append(("post-kill reap", error))
                process_alive = True
        try:
            self._conn.close()
        except BaseException as error:
            failures.append(("parent pipe close", error))

        if process_alive:
            failure = RuntimeError(
                "video relay did not stop after terminate and kill; camera "
                "ownership remains uncertain"
            )
            for label, error in failures:
                failure.add_note(
                    f"additional {label} failure: {type(error).__name__}: {error}"
                )
            raise failure
        if failures:
            failure = RuntimeError("video relay cleanup did not complete safely")
            for label, error in failures:
                failure.add_note(f"{label}: {type(error).__name__}: {error}")
            raise failure from failures[0][1]
