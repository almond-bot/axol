"""Out-of-process NVENC video encoder for LeRobot dataset recording (Jetson).

A drop-in replacement for LeRobot's in-process ``StreamingVideoEncoder`` that
offloads H.264 encoding to the Jetson hardware encoder (``nvv4l2h264enc``) via a
per-camera ``gst-launch-1.0`` subprocess.

Why this exists
---------------
LeRobot encodes recorded video with libx264 **in the control process**. On the
Jetson that is fatal during ``collect-data``: encoding three camera streams at
60 fps not only burns CPU cores but does per-frame Python work (PIL conversion,
running stats) that holds the GIL, starving the asyncio control loop. The loop
collapses from 120 Hz to ~50 Hz (jerky arm) and the encoder still can't keep up,
overflowing its queue and dropping frames. Tuning the libx264 preset/GOP is not
enough — the work is simply in the wrong place.

The Jetson's hardware encoder is only reachable through GStreamer
(``nvv4l2h264enc``); the PyAV encoders LeRobot can use either don't open on Tegra
(``h264_nvenc``, ``h264_v4l2m2m``) or are software (libx264). So each camera gets
its own ``gst-launch`` pipeline:

    # NV12 in (the relay's shmsink path — the common case on Jetson):
    fdsrc -> rawvideoparse(nv12) -> nvvidconv -> NV12(NVMM) ->
    nvv4l2h264enc -> h264parse -> mp4mux -> filesink

    # RGB in (in-process / pyshm fallback, and the SDK-camera recorder):
    fdsrc -> rawvideoparse(rgba) -> nvvidconv -> NV12(NVMM) -> ...

The control process only writes raw frame bytes to a pipe (the ``os.write``
releases the GIL), so the encode cost — colorspace convert on the VIC and H.264
on NVENC — lands on dedicated hardware blocks, not the CPU cores the control loop
needs.

The relay already produces NV12 (the camera's native format) and ships it across
shared memory, so the recorder feeds those bytes straight in: no colorspace
round-trip and no per-frame channel copy on the recorder's GIL — which is what
was saturating the recorder's cores and dropping frames. The RGB path is kept for
the fallbacks that still deliver packed frames (``nvvidconv`` rejects packed
24-bit RGB, so those are padded RGB->RGBA — the alpha byte is ignored by the
RGBA path — before being fed in). The input format is detected per frame from the
array shape: 2-D ``(h*3//2, w)`` is packed NV12, 3-D ``(h, w, c)`` is RGB.
"""

from __future__ import annotations

import contextlib
import logging
import os
import queue
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from ..video.hw_video import (
    dataset_vbr_bitrate,
    hw_h264_available,
    nvenc_maxperf_prop,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray

_logger = logging.getLogger(__name__)

# Per-camera feed-queue depth (frames). LeRobot's default is 30 (0.5 s at 60 fps),
# too shallow to ride out the gst pipeline's spin-up: gst-launch takes ~1 s to
# negotiate caps and allocate NVMM before its first frame is consumed, during
# which the queue fills at the capture rate and overflows. 90 frames (~1.5 s) buys
# enough slack to absorb that transient; steady-state throughput is handled by the
# pipelined gst queues (see `_gst_argv`), so in normal running it stays near empty.
# Cost is ~1.7 MB/frame (HWC RGB uint8): 90 x 3 cameras ~= 460 MB peak.
_FEED_QUEUE_MAXSIZE = 90
_WRITER_FINISH_TIMEOUT_S = 120.0
_WRITER_ABORT_TIMEOUT_S = 5.0

# Image stats are accumulated *during* the episode on the encoder's writer
# thread in the recorder subprocess (not by decoding the finished mp4 afterwards,
# which made save_episode slow). Like LeRobot's streaming encoder we use
# auto_downsample_height_width + RunningQuantileStats, but on a *sampled* subset
# of frames rather than every frame: each update costs ~4.3 ms (downsample +
# quantile sketch), so updating all three cameras at 60 fps would need ~780 ms of
# GIL-held time per wall-clock second. Since the recorder's three writer threads
# share one GIL, that alone saturates it, the threads can't drain their feed
# queues, and frames overflow ("queue full, dropped N" storm). Sampling at
# ~_STATS_SAMPLE_HZ keeps the per-second stats cost ~6x lower while still feeding
# the quantile sketch hundreds of uniformly-spaced frames per episode — far more
# than enough for image normalization stats.
#
# Target rate (Hz) at which each camera folds a frame into its running image
# stats. The per-camera stride is derived from this and the dataset fps.
_STATS_SAMPLE_HZ = 10


# Encoder-dropped frames since the last reset, across all cameras in this
# process. A dropped frame is never encoded but its dataset row still exists,
# so the episode's video is silently misaligned with its rows — the recorder
# resets this at episode start and refuses to save an episode when it is
# non-zero (see record_proc). Single process, GIL-atomic int updates.
_EPISODE_DROPPED = {"n": 0}


def reset_dropped_frames() -> None:
    """Zero the per-episode dropped-frame counter (call at episode start)."""
    _EPISODE_DROPPED["n"] = 0


def dropped_frames() -> int:
    """Encoder-dropped frames since the last reset (0 = episode video intact)."""
    return _EPISODE_DROPPED["n"]


def hw_dataset_encoder_available() -> bool:
    """True when the Jetson NVENC GStreamer encoder is usable."""
    return hw_h264_available()


def _gst_argv(
    width: int, height: int, fps: int, out_path: Path, nv12: bool
) -> list[str]:
    """``gst-launch-1.0`` argv: packed frames on stdin -> H.264 mp4 file.

    ``nv12`` selects the input format: packed NV12 (1.5 B/px, the relay's shmsink
    path — fed straight through, so ``nvvidconv`` only imports it into NVMM) or
    packed RGBA (4 B/px, the fallback path — ``nvvidconv`` does the RGBA->NV12
    colorspace convert on the VIC). Either way ``nvv4l2h264enc`` encodes on NVENC,
    so no CPU ``videoconvert`` is involved. ``h264parse`` + ``mp4mux`` produce a
    standard mp4; closing stdin sends EOS so ``mp4mux`` finalizes the moov atom
    and ``filesink`` flushes the file.

    The two ``queue`` elements are load-bearing, not cosmetic. Without them the
    whole chain runs in ``fdsrc``'s single streaming thread, so ``fdsrc`` only
    reads the next frame off the pipe *after* VIC convert + NVENC + mux finish the
    previous one — i.e. the pipe-drain rate equals the full serial chain rate. On
    the recorder's niced/background cores that can't keep up with 60 fps x 3
    cameras, the ``os.write`` on the feeding side blocks, the writer thread stalls,
    and the Python feed queue overflows (the "queue full, dropped N frames" storm).
    A ``queue`` after ``fdsrc`` lets it keep draining the pipe (unblocking the
    writer) while a ``queue`` before the encoder puts the VIC and NVENC on separate
    threads, so chain throughput is ``min(VIC, NVENC)`` instead of their sum. The
    queues are non-leaky (back-pressure is fine; real drops are counted/logged in
    Python ``feed``) and bounded by buffer count to cap latency and memory.
    """
    fmt = "nv12" if nv12 else "rgba"
    blocksize = width * height * 3 // 2 if nv12 else width * height * 4
    target, peak = dataset_vbr_bitrate(width, height, fps)
    pipeline = [
        f"fdsrc fd=0 blocksize={blocksize}",
        (
            f"rawvideoparse use-sink-caps=false format={fmt} "
            f"width={width} height={height} framerate={fps}/1"
        ),
        "queue max-size-buffers=8 max-size-bytes=0 max-size-time=0",
        "nvvidconv",
        "video/x-raw(memory:NVMM),format=NV12",
        "queue max-size-buffers=8 max-size-bytes=0 max-size-time=0",
        (
            # VBR with a peak cap (control-rate=0): NVENC's rate control targets the
            # average bitrate, bounding each camera's size uniformly and compressing
            # a noisy sensor down instead of letting it balloon the dataset — while
            # keyframes may burst up to the peak (see dataset_vbr_bitrate).
            # preset-level=1 is the fast NVENC preset; idrinterval keeps a ~1 s
            # keyframe cadence.
            f"nvv4l2h264enc control-rate=0 bitrate={target} peak-bitrate={peak} "
            f"preset-level=1 insert-sps-pps=true idrinterval={fps} {nvenc_maxperf_prop()}"
        ),
        "h264parse",
        # trak-timescale a multiple of fps so each sample duration is an exact
        # integer tick and PTS lands precisely on k / fps (mp4mux's default can't
        # represent 1/fps, and that rounding breaks LeRobot's per-row timestamp
        # lookup — see H264MuxStreamingEncoder / the concat re-stamp).
        f"mp4mux trak-timescale={fps * 1000}",
    ]
    # The output path is one argv item of its own: the dataset folder is named
    # after the repo ID, which may contain spaces, so it must not go through
    # the whitespace split.
    return [
        "gst-launch-1.0",
        "-q",
        *" ! ".join(pipeline).split(),
        "!",
        "filesink",
        f"location={out_path}",
        "sync=false",
    ]


def _to_hwc_rgb_uint8(frame: "NDArray") -> "NDArray":
    """Normalize an observation image to HWC uint8 (mirrors LeRobot)."""
    if frame.ndim == 3 and frame.shape[0] == 3:
        frame = frame.transpose(1, 2, 0)
    if frame.dtype != np.uint8:
        frame = (frame * 255).astype(np.uint8)
    return np.ascontiguousarray(frame)


class _CameraNvencEncoder:
    """One camera's NVENC pipeline plus the thread that feeds it.

    ``feed`` (called from the capture thread) only enqueues; a dedicated writer
    thread writes the frame bytes to the gst subprocess and folds a sampled subset
    into a running image-stats accumulator (the same per-frame stats LeRobot's
    streaming encoder does). Packed NV12 frames (the relay's shmsink path) are
    written straight through; packed RGB frames (the fallbacks) are padded
    RGB->RGBA first, since ``nvvidconv`` rejects packed 24-bit RGB. The input
    format is inferred from the array shape on the first frame and must not change
    within an episode. ``finish()`` just returns the accumulated stats, so
    save_episode no longer re-decodes the whole mp4. This work runs in the
    recorder subprocess, off the control loop and the relay's WebRTC send.
    """

    def __init__(self, video_path: Path, fps: int, queue_maxsize: int) -> None:
        self.video_path = video_path
        self._fps = fps
        self._queue: queue.Queue = queue.Queue(maxsize=max(1, queue_maxsize))
        self._stop = threading.Event()
        self._cancelled = threading.Event()
        self._proc: subprocess.Popen | None = None
        self._stdin_fd: int | None = None
        self._rgba: NDArray | None = None
        self._nv12: bool | None = None
        self._dims: tuple[int, int] | None = None
        self._frame_count = 0
        self._dropped = 0
        self._error: str | None = None

        # Running image stats, accumulated inline from a sampled subset of frames
        # (LeRobot's auto_downsample + RunningQuantileStats; see _STATS_SAMPLE_HZ
        # for why we sample). Disabled if lerobot's compute_stats can't import.
        self._stats: object | None = None
        self._downsample = None
        self._stats_samples = 0
        # Fold every Nth frame into the running stats (uniform sampling) so the
        # quantile sketch stays cheap on the shared-GIL writer threads. >=1.
        self._stats_stride = max(1, round(fps / _STATS_SAMPLE_HZ))
        try:
            from lerobot.datasets.compute_stats import (
                RunningQuantileStats,
                auto_downsample_height_width,
            )

            self._stats = RunningQuantileStats()
            self._downsample = auto_downsample_height_width
        except Exception as exc:  # noqa: BLE001 - no lerobot -> record without stats
            _logger.warning(
                "video stats unavailable for %s, recording without them: %s",
                video_path.name,
                exc,
            )

        # Rolling per-second writer-thread cost, logged at DEBUG: how much work
        # each camera's encode does (the RGB->RGBA copy + stats; the os.write
        # releases the GIL) and whether its queue is backing up.
        self._t_copy = 0.0
        self._frames_window = 0
        self._last_log = time.perf_counter()

        self._thread = threading.Thread(
            target=self._run, name=f"nvenc-{video_path.stem}", daemon=True
        )
        self._thread.start()

    @property
    def alive(self) -> bool:
        return self._thread.is_alive()

    @property
    def dropped(self) -> int:
        """Frames this episode that overflowed the feed queue (never encoded)."""
        return self._dropped

    def feed(self, image: "NDArray") -> None:
        if self._error is not None:
            raise RuntimeError(
                f"NVENC encoder for {self.video_path.name} failed: {self._error}"
            )
        if self._stop.is_set() or not self._thread.is_alive():
            raise RuntimeError(
                f"NVENC encoder for {self.video_path.name} is not alive: {self._error}"
            )
        try:
            self._queue.put_nowait(image)
        except queue.Full:
            self._dropped += 1
            _EPISODE_DROPPED["n"] += 1
            self._error = (
                f"feed queue overflow dropped frame {self._dropped}; the episode's "
                "video is shorter than its dataset rows"
            )
            _logger.error(
                "NVENC encoder queue full for %s; aborting the episode before a "
                "misaligned video can be saved",
                self.video_path.name,
            )
            raise RuntimeError(
                f"NVENC encoder for {self.video_path.name}: {self._error}"
            )

    def finish(self) -> tuple[Path, dict | None]:
        """Signal end of episode, wait for the mp4 to finalize, return stats."""
        self._request_stop(cancel=False)
        self._thread.join(timeout=_WRITER_FINISH_TIMEOUT_S)
        if self._thread.is_alive():
            message = (
                f"NVENC encoder for {self.video_path.name} did not finish within "
                f"{_WRITER_FINISH_TIMEOUT_S:g}s; its MP4 may be truncated"
            )
            _logger.error(message)
            self._request_stop(cancel=True)
            try:
                self._kill()
            except Exception as exc:  # noqa: BLE001 - preserve timeout failure
                message += f"; forced pipeline stop also failed: {exc}"
            self._thread.join(timeout=_WRITER_ABORT_TIMEOUT_S)
            if self._thread.is_alive():
                message += (
                    f"; writer remained alive {_WRITER_ABORT_TIMEOUT_S:g}s after "
                    "forced pipeline stop"
                )
            raise RuntimeError(message)
        if self._error is not None:
            raise RuntimeError(
                f"NVENC encoder for {self.video_path.name} failed: {self._error}"
            )
        self._validate_finalized_file()
        # Stats were accumulated inline during the episode, so finishing is just
        # the mp4 finalize (moov flush) above — no re-decode of the whole file.
        # Require >=2 samples, matching LeRobot's streaming encoder.
        stats = (
            self._stats.get_statistics()  # type: ignore[attr-defined]
            if self._stats is not None and self._stats_samples >= 2
            else None
        )
        return self.video_path, stats

    def _validate_finalized_file(self) -> None:
        """Require one muxed packet for every raw frame written to gst."""
        import av

        with av.open(str(self.video_path)) as container:
            streams = [stream for stream in container.streams if stream.type == "video"]
            if len(streams) != 1:
                raise RuntimeError(
                    f"{self.video_path.name} contains {len(streams)} video streams; "
                    "expected exactly one"
                )
            stream = streams[0]
            advertised = int(stream.frames or 0)
            packets = sum(
                1
                for packet in container.demux(stream)
                if packet.pts is not None and packet.dts is not None
            )
        if packets != self._frame_count or (
            advertised and advertised != self._frame_count
        ):
            raise RuntimeError(
                f"{self.video_path.name} finalized with {packets} packets "
                f"({advertised} advertised) after writing {self._frame_count} raw "
                "frames; refusing to commit mismatched video/state rows"
            )

    def cancel(self) -> None:
        self._request_stop(cancel=True)
        kill_error: BaseException | None = None
        try:
            self._kill()
        except BaseException as error:
            kill_error = error
        self._thread.join(timeout=_WRITER_ABORT_TIMEOUT_S)
        if self._thread.is_alive():
            message = (
                f"NVENC encoder writer for {self.video_path.name} remained alive "
                f"{_WRITER_ABORT_TIMEOUT_S:g}s after cancel"
            )
            _logger.error(message)
            failure = RuntimeError(message)
            if kill_error is not None:
                failure.add_note(
                    "pipeline kill/reap also failed: "
                    f"{type(kill_error).__name__}: {kill_error}"
                )
            raise failure
        if kill_error is not None:
            raise kill_error

    def _request_stop(self, *, cancel: bool) -> None:
        """Stop accepting frames and wake the writer without waiting for queue room."""
        if cancel:
            self._cancelled.set()
        self._stop.set()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            # Finish drains the full queue and then observes _stop. Cancel also
            # kills the gst child, unblocking a writer stuck in os.write.
            pass

    # -- writer thread -------------------------------------------------------

    def _run(self) -> None:
        try:
            while not self._cancelled.is_set():
                try:
                    item = self._queue.get(timeout=0.1)
                except queue.Empty:
                    if self._stop.is_set():
                        break
                    continue
                if item is None:
                    break
                self._encode(item)
                if self._stop.is_set() and self._queue.empty():
                    break
            if not self._cancelled.is_set():
                self._finalize()
        except BaseException as exc:
            self._error = str(exc)
            _logger.error(
                "NVENC encoder thread for %s failed: %s", self.video_path.name, exc
            )
            self._kill()

    def _encode(self, image: "NDArray") -> None:
        t0 = time.perf_counter()
        # Sample stats every _stats_stride-th frame to keep the GIL-bound quantile
        # update off the per-frame hot path (see _STATS_SAMPLE_HZ). frame 0 is
        # always sampled so even short episodes contribute.
        sample = self._stats is not None and self._frame_count % self._stats_stride == 0
        if image.ndim == 2:
            # Packed NV12 from the relay: (h*3//2, w). Written straight through —
            # no per-frame channel copy — and converted to RGB only when sampled.
            h = (image.shape[0] * 2) // 3
            w = image.shape[1]
            if self._proc is None:
                self._start(w, h, nv12=True)
            self._write(image)
            if sample:
                rgb = self._nv12_to_rgb(image, w, h)
                if rgb is not None:
                    self._update_stats(rgb)
        else:
            frame = _to_hwc_rgb_uint8(image)
            h, w = frame.shape[:2]
            if self._proc is None:
                self._start(w, h, nv12=False)
            assert self._rgba is not None
            # RGB->RGBA pad into the preallocated buffer. Prefer cv2 (SIMD,
            # releases the GIL) over the strided numpy assignment — the pad
            # is on the per-frame hot path and its cost decides whether the
            # feed keeps up with 60 fps.
            try:
                import cv2

                cv2.cvtColor(frame, cv2.COLOR_RGB2RGBA, dst=self._rgba)
            except Exception:  # noqa: BLE001 - fall back to the numpy copy
                self._rgba[:, :, :3] = frame
            self._write(self._rgba)
            if sample:
                self._update_stats(frame)
        self._t_copy += time.perf_counter() - t0
        self._frame_count += 1
        self._frames_window += 1
        self._maybe_log()

    def _nv12_to_rgb(self, nv12: "NDArray", w: int, h: int) -> "NDArray | None":
        """Convert one packed NV12 frame to HWC RGB uint8 (for sampled stats).

        Only runs on the ~``_STATS_SAMPLE_HZ`` sampled frames, so the cost stays
        off the per-frame hot path. Returns ``None`` (stats skipped for this
        frame) if OpenCV isn't importable, rather than failing the encode.
        """
        try:
            import cv2

            return cv2.cvtColor(nv12.reshape(h * 3 // 2, w), cv2.COLOR_YUV2RGB_NV12)
        except Exception as exc:  # noqa: BLE001 - never kill encode over stats
            _logger.debug("nv12->rgb failed for %s: %s", self.video_path.name, exc)
            return None

    def _update_stats(self, frame: "NDArray") -> None:
        """Fold one (HWC RGB uint8) frame into the running image stats.

        Mirrors LeRobot's ``compute_stats`` pipeline (downsample then quantile
        update) so the values match the software encoder path.
        """
        try:
            ds = self._downsample(frame.transpose(2, 0, 1))  # type: ignore[misc]
            self._stats.update(ds.transpose(1, 2, 0).reshape(-1, ds.shape[0]))  # type: ignore[attr-defined]
            self._stats_samples += 1
        except Exception as exc:  # noqa: BLE001 - never kill encode over stats
            _logger.debug("stats update failed for %s: %s", self.video_path.name, exc)

    def _maybe_log(self) -> None:
        now = time.perf_counter()
        dt = now - self._last_log
        if dt < 1.0:
            return
        n = self._frames_window
        copy_ms = 1e3 * self._t_copy / n if n else 0.0
        _logger.info(
            "nvenc %s: %.1f fps  copy+write=%.1fms  qdepth=%d/%d dropped=%d",
            self.video_path.stem,
            n / dt,
            copy_ms,
            self._queue.qsize(),
            self._queue.maxsize,
            self._dropped,
        )
        self._t_copy = 0.0
        self._frames_window = 0
        self._last_log = now

    def _start(self, width: int, height: int, nv12: bool) -> None:
        self.video_path.parent.mkdir(parents=True, exist_ok=True)
        self._proc = subprocess.Popen(
            _gst_argv(width, height, self._fps, self.video_path, nv12),
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        assert self._proc.stdin is not None
        self._stdin_fd = self._proc.stdin.fileno()
        self._dims = (width, height)
        self._nv12 = nv12
        # Reusable RGB->RGBA scratch only for the packed-RGB fallback path; the
        # NV12 path writes the frame bytes straight through with no scratch.
        if not nv12:
            self._rgba = np.empty((height, width, 4), dtype=np.uint8)
            self._rgba[:, :, 3] = 255
        target, peak = dataset_vbr_bitrate(width, height, self._fps)
        _logger.info(
            "NVENC mp4 pipeline started: %s %dx%d@%dfps VBR %.1f/%.1f Mbps %s (pid %d)",
            self.video_path.name,
            width,
            height,
            self._fps,
            target / 1e6,
            peak / 1e6,
            "nv12" if nv12 else "rgba",
            self._proc.pid,
        )

    def _write(self, buf: "NDArray") -> None:
        """Write the whole frame to the pipe (os.write releases the GIL)."""
        assert self._stdin_fd is not None
        mv = memoryview(buf).cast("B")
        n = 0
        total = len(mv)
        while n < total:
            n += os.write(self._stdin_fd, mv[n:])

    def _finalize(self) -> None:
        """Close stdin so mp4mux writes the moov atom, then reap the process."""
        if self._proc is None:
            return
        try:
            if self._proc.stdin is not None:
                self._proc.stdin.close()
        except OSError:
            pass
        rc = self._proc.wait(timeout=30)
        if rc != 0:
            err = b""
            if self._proc.stderr is not None:
                with contextlib.suppress(Exception):
                    err = self._proc.stderr.read() or b""
            raise RuntimeError(f"gst pipeline exited with {rc}: {err.decode()[-300:]}")

    def _kill(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.kill()
            with contextlib.suppress(Exception):
                self._proc.wait(timeout=2)


def _remove_nvenc_staging(video_path: Path) -> None:
    """Remove one exact temporary camera file/directory after cancellation."""
    if not (video_path.exists() or video_path.parent.exists()):
        return
    from ..utils.state_files import (
        privileged_service_active,
        secure_rmdir,
        secure_unlink,
    )

    if privileged_service_active():
        secure_unlink(video_path, missing_ok=True)
        secure_rmdir(video_path.parent, missing_ok=True)
    else:
        shutil.rmtree(str(video_path.parent), ignore_errors=True)


class NvencStreamingEncoder:
    """LeRobot ``StreamingVideoEncoder``-compatible encoder backed by Jetson NVENC.

    Implements the subset of the interface that ``DatasetWriter`` uses:
    ``start_episode`` / ``feed_frame`` / ``finish_episode`` / ``cancel_episode``
    / ``close``. One ``_CameraNvencEncoder`` (and one gst subprocess) per camera.
    """

    def __init__(self, fps: int, queue_maxsize: int = _FEED_QUEUE_MAXSIZE) -> None:
        self.fps = fps
        self.queue_maxsize = queue_maxsize
        self._cams: dict[str, _CameraNvencEncoder] = {}
        self._prepared_results: dict[str, tuple[Path, dict | None]] | None = None
        self._episode_active = False
        self._closed = False

    def start_episode(
        self,
        video_keys: list[str],
        temp_dir: Path,
        depth_video_keys: list[str] | None = None,
    ) -> None:
        # depth_video_keys is part of LeRobot's StreamingVideoEncoder interface;
        # Axol declares no depth features, so it is always empty here.
        if depth_video_keys:
            raise ValueError("NvencStreamingEncoder does not support depth features")
        if self._episode_active or self._prepared_results is not None:
            self.cancel_episode()
        temp_dir = Path(temp_dir)
        self._cams = {}
        self._episode_active = True
        try:
            for video_key in video_keys:
                ep_dir = Path(tempfile.mkdtemp(dir=temp_dir))
                video_path = ep_dir / f"{video_key.replace('/', '_')}_streaming.mp4"
                try:
                    camera = _CameraNvencEncoder(
                        video_path,
                        self.fps,
                        self.queue_maxsize,
                    )
                except BaseException as error:
                    try:
                        _remove_nvenc_staging(video_path)
                    except BaseException as cleanup_error:
                        error.add_note(
                            "additional failed-camera staging cleanup failure: "
                            f"{type(cleanup_error).__name__}: {cleanup_error}"
                        )
                    raise
                self._cams[video_key] = camera
        except BaseException as error:
            try:
                self.cancel_episode()
            except BaseException as cleanup_error:
                error.add_note(
                    "additional NVENC episode-start rollback failure: "
                    f"{type(cleanup_error).__name__}: {cleanup_error}"
                )
            raise

    def feed_frame(self, video_key: str, image: "NDArray") -> None:
        if not self._episode_active:
            raise RuntimeError("No active episode. Call start_episode() first.")
        self._cams[video_key].feed(image)

    def _finalize_active_episode(self) -> dict[str, tuple[Path, dict | None]]:
        if not self._episode_active:
            raise RuntimeError("No active episode to finish.")
        results: dict[str, tuple[Path, dict | None]] = {}
        dropped: dict[str, int] = {}
        for video_key, cam in self._cams.items():
            results[video_key] = cam.finish()
            if cam.dropped:
                dropped[video_key] = cam.dropped
        if dropped:
            # A dropped frame is never encoded, but its dataset row (state/action)
            # still exists, so the mp4 ends up shorter than the action track and —
            # since the survivors are muxed at a constant fps with no gap markers —
            # every frame after a drop slides onto an earlier timestamp. The result
            # is a silent, progressive video<->action (and camera<->camera)
            # misalignment, so flag the episode as suspect for the operator.
            raise RuntimeError(
                "episode dropped encoder frames ("
                + ", ".join(f"{k}={v}" for k, v in dropped.items())
                + "); refusing to return shorter/misaligned videos"
            )
        self._cams = {}
        self._episode_active = False
        return results

    def prepare_finish_episode(self) -> None:
        """Finalize/count-check video before LeRobot commits parquet rows."""
        if self._prepared_results is not None or not self._episode_active:
            return
        self._prepared_results = self._finalize_active_episode()

    def finish_episode(self) -> dict[str, tuple[Path, dict | None]]:
        if self._prepared_results is not None:
            results, self._prepared_results = self._prepared_results, None
            return results
        return self._finalize_active_episode()

    def cancel_episode(self) -> None:
        first_error: BaseException | None = None

        def record(error: BaseException, note: str) -> None:
            nonlocal first_error
            if first_error is None:
                first_error = error
            else:
                first_error.add_note(f"{note}: {type(error).__name__}: {error}")

        remaining: dict[str, _CameraNvencEncoder] = {}
        for video_key, cam in self._cams.items():
            camera_stopped = False
            try:
                cam.cancel()
            except BaseException as error:
                record(error, "additional NVENC camera cancellation failure")
            else:
                camera_stopped = True
            if camera_stopped:
                try:
                    _remove_nvenc_staging(cam.video_path)
                except BaseException as error:
                    record(error, "additional NVENC staging cleanup failure")
                else:
                    continue
            remaining[video_key] = cam
        # Videos already finalized by prepare_finish_episode() but never
        # committed (LeRobot's parquet write failed) are staging too.
        if self._prepared_results is not None:
            for path, _stats in self._prepared_results.values():
                try:
                    _remove_nvenc_staging(path)
                except BaseException as error:
                    record(error, "additional NVENC prepared-video cleanup failure")
        self._prepared_results = None
        self._cams = remaining
        self._episode_active = bool(remaining)
        if first_error is not None:
            raise first_error

    def close(self) -> None:
        if self._closed:
            return
        if self._episode_active or self._prepared_results is not None:
            self.cancel_episode()
        self._closed = True
