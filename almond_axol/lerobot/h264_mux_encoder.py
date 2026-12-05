"""Mux pre-encoded H.264 into LeRobot dataset video (no re-encode).

This is the recorder side of the "encode once, in the relay" data path. Where
:mod:`almond_axol.lerobot.nvenc_encoder` receives *raw* frames and runs a full
NVENC encode per camera in the recorder subprocess, this encoder receives the
relay's **already-encoded** H.264 access units (one per frame) and only muxes
them into an mp4 — no colorspace convert, no NVENC, no raw frame copy on the
recorder at all.

Why
---
During ``collect-data`` the relay downscales each camera to the dataset
resolution on its VIC and, in the old path, shipped the *raw* NV12 frames to the
recorder over shared memory (~51 MB/s per camera) where a per-camera NVENC
subprocess re-encoded them. That raw copy plus the recorder-side re-encode was
the bulk of the recording CPU (relay's shm memcpy core + the recorder's three
encoder cores), and with the headset stream encoding the *same* cameras at full
resolution it saturated every core. Moving the dataset encode into the relay
(one extra NVENC branch on the GPU, already holding the frame) and shipping the
~1 MB/s compressed stream instead removes both costs: the recorder just parses
and muxes, which is nearly free.

Alignment contract
------------------
LeRobot decodes dataset video **by timestamp** with a razor-thin tolerance
(``tolerance_s`` defaults to ``1e-4`` s), and ``add_frame`` stamps row *i* at
``timestamp = i / fps``. So the mp4 must be perfectly constant-fps: frame *i* at
exactly ``i / fps``, with exactly as many frames as dataset rows. GDP preserves
the physical capture PTS across ``shmsink``/``shmsrc`` for state association;
this muxer independently assigns the dataset timeline: the *k*-th access unit is
muxed at ``pts = k / fps`` (``dts`` and ``duration`` match). The caller
(:func:`~almond_axol.recording.record_proc.run_encoded_capture_loop`) ordinarily
requires one fresh AU per camera per row. It may explicitly repeat an all-intra
AU for one bounded one/two-frame source hole, while retaining the future AU, so
frame-count and subsequent exposure/row alignment remain exact. The concat step
reasserts that grid across episodes (see
:func:`~almond_axol.recording.record_proc._concatenate_video_files_rebased`).

Because the frames arrive pre-encoded, the first muxed AU of an episode must be
an IDR or the mp4 is undecodable from frame 0. The relay's dataset stream is
all-intra: every AU is an actual type-5 IDR, which removes hidden Jetson encoder
GOP phase from episode boundaries and permits timestamp-based row-zero
alignment. :class:`~almond_axol.video.shm_frames.EncodedAuReader` verifies that
contract before delivering any AU.

Image stats
-----------
LeRobot folds a sampled subset of frames into running image-normalization stats.
Here the recorder no longer has raw frames, so each camera samples its all-intra
AUs at a fixed low rate and decodes those on a per-camera background thread
(:class:`_StatsWorker`). Sampling is time-based rather than "every IDR" because
every dataset frame is now an IDR; this preserves the old ~4 Hz stats workload
instead of accidentally decoding four 60 Hz feeds in software. The worker folds
decoded frames into the same ``RunningQuantileStats`` the raw path uses (batched
updates — the per-call histogram build dominates otherwise);
:meth:`_CameraH264Muxer.finish` just joins the worker and reads the result. If
the worker produced nothing (deps missing, decode errors), finish falls back to
sampling the finalized file; if that fails too the encoder still records
correctly and returns ``None`` stats (recomputable offline).
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import logging
import queue
import shutil
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from ..video.hw_video import gst_quote, hw_h264_available

_logger = logging.getLogger(__name__)

# How long finish() waits for a muxer pipeline to flush EOS (write the moov atom)
# before giving up on that camera's mp4.
_EOS_TIMEOUT_S = 30.0

# Per-camera appsrc bound (bytes): how much encoded video may queue ahead of
# the mux/filesink thread before push-buffer blocks the capture thread. This
# is the recorder's entire tolerance for a storage stall. The all-intra
# dataset branch runs ~21 Mbit/s per camera at SVGA@60 (peak ~31), so the
# former 8 MiB held only ~2-3 s — the same window as the encoded-AU reader's
# 120-frame (2 s) backlog limit, which is why a multi-second write stall
# surfaced as "encoded-AU backlog exceeded" with the control loop healthy.
# 64 MiB rides out ~20 s of stalled writes (eMMC/SD garbage collection,
# dirty-page throttling behind a previous episode's writeback) for at most
# 256 MiB across four cameras; a genuinely wedged pipeline still stops the
# episode, just later.
_APPSRC_MAX_BYTES = 64 * 1024 * 1024
# Queue depth at which feed() starts warning that storage is falling behind
# (one line per _APPSRC_PRESSURE_LOG_PERIOD_S per camera). In steady state the
# queue holds at most a frame or two (~50 KB), so this only fires on a stall.
_APPSRC_PRESSURE_WARN_BYTES = 4 * 1024 * 1024
_APPSRC_PRESSURE_LOG_PERIOD_S = 2.0
# ``appsrc`` must block to preserve every dependency-bearing AU, but its action
# signal therefore cannot run on the capture thread. A bounded feeder thread
# absorbs normal mux jitter; once appsrc itself is full (_APPSRC_MAX_BYTES,
# ~20 s of stalled writes) the feeder blocks and this queue starts filling —
# another ~5 s at 60 fps — after which the stall turns into a capture error
# instead of wedging robot/dataset shutdown forever.
_FEED_QUEUE_MAX = 300
_FEED_DRAIN_TIMEOUT_S = 10.0
_FEED_ABORT_TIMEOUT_S = 2.0

# How long finish() waits for the live stats worker to drain its queue. The
# worker decodes keyframes as they arrive (~4/s), so the queue is near-empty at
# episode end; this only bounds a wedged decoder.
_STATS_JOIN_TIMEOUT_S = 10.0


def _set_pipeline_state_checked(pipeline: Any, gst: Any, state: Any) -> None:
    """Set Gst state, treating its non-exception FAILURE result as an error."""
    result = pipeline.set_state(state)
    state_change_return = getattr(gst, "StateChangeReturn", None)
    failure = (
        getattr(state_change_return, "FAILURE", None)
        if state_change_return is not None
        else None
    )
    if failure is not None and result == failure:
        raise RuntimeError(f"GStreamer pipeline rejected state {state!s}")


# Live stats decode queue depth. Keyframes arrive ~4/s and decode in ~10 ms, so
# this never fills in practice; if it does (decoder wedged), further keyframes
# are dropped — stats are a sampled estimate, losing samples is harmless.
_STATS_QUEUE_MAX = 64

# Fold decoded stats samples into RunningQuantileStats in batches of this many
# frames: per-update overhead (histogram build) dominates single-frame updates,
# while batching everything to the end would move the whole cost into finish().
_STATS_BATCH_FRAMES = 48
# Match the former quarter-second GOP's image-stats sampling density without
# coupling CPU work to keyframe frequency. Dataset AUs are now all keyframes.
_STATS_SAMPLE_HZ = 4


def _au_is_idr(au: bytes) -> bool:
    """True if the Annex-B access unit contains an IDR (type-5 VCL) NAL."""
    i, n = 0, len(au)
    while i + 3 < n:
        if au[i] == 0 and au[i + 1] == 0:
            if au[i + 2] == 1:
                if (au[i + 3] & 0x1F) == 5:
                    return True
                i += 4
                continue
            if au[i + 2] == 0 and i + 4 < n and au[i + 3] == 1:
                if (au[i + 4] & 0x1F) == 5:
                    return True
                i += 5
                continue
        i += 1
    return False


class _StatsWorker:
    """Decode a camera's IDR AUs on a background thread and fold image stats.

    ``feed`` is called from the capture path with sampled IDR AUs only; the actual
    decode/convert/downsample/update runs on this worker's thread (PyAV and
    numpy release the GIL for the heavy parts), so the per-row cost on the
    capture loop is one non-blocking queue put about four times a second. ``result``
    joins the worker and returns the LeRobot-shaped stats dict, or ``None`` if
    nothing was decoded (caller falls back to the post-finalize file decode).
    """

    def __init__(self, name: str) -> None:
        self._name = name
        self._queue: queue.Queue[bytes | None] = queue.Queue(_STATS_QUEUE_MAX)
        self._stop = threading.Event()
        self._cancelled = threading.Event()
        self._failed = False
        self._stats = None
        self._pending: list[Any] = []
        self._decoded = 0
        self._thread = threading.Thread(
            target=self._run, name=f"stats-{name}", daemon=True
        )
        self._thread.start()

    def feed(self, au: bytes) -> None:
        if self._failed or self._stop.is_set():
            return
        try:
            self._queue.put_nowait(au)
        except queue.Full:
            pass  # sampled stats: dropping a sample is harmless

    def _run(self) -> None:
        try:
            import av
            import numpy as np
            from lerobot.datasets.compute_stats import (
                RunningQuantileStats,
                auto_downsample_height_width,
            )

            # Same reason as _compute_stats_from_file: the yuv420p -> rgb24
            # conversion has no SIMD path in this ffmpeg build and libswscale
            # logs a WARNING per scaler context. Left unsilenced here, every
            # sampled IDR during a take printed one (dozens per second across
            # four cameras), burying the recorder's own diagnostics.
            av.logging.set_level(av.logging.ERROR)
            codec = av.CodecContext.create("h264", "r")
            self._stats = RunningQuantileStats()
        except Exception as exc:  # noqa: BLE001 - deps missing -> no live stats
            _logger.warning("live video stats unavailable for %s: %s", self._name, exc)
            self._failed = True
            return

        def _flush() -> None:
            if self._pending:
                self._stats.update(np.concatenate(self._pending, axis=0))
                self._pending.clear()

        while not self._cancelled.is_set():
            try:
                au = self._queue.get(timeout=0.1)
            except queue.Empty:
                if self._stop.is_set():
                    break
                continue
            if au is None:
                break
            try:
                for frame in codec.decode(av.Packet(au)):
                    rgb = frame.to_ndarray(format="rgb24")  # H, W, C
                    ds = auto_downsample_height_width(
                        np.ascontiguousarray(rgb).transpose(2, 0, 1)  # -> C, H, W
                    )
                    self._pending.append(ds.transpose(1, 2, 0).reshape(-1, ds.shape[0]))
                    self._decoded += 1
                if len(self._pending) >= _STATS_BATCH_FRAMES:
                    _flush()
            except Exception as exc:  # noqa: BLE001 - stats must never kill capture
                _logger.warning("live stats decode failed for %s: %s", self._name, exc)
                self._failed = True
                return
            if self._stop.is_set() and self._queue.empty():
                break
        if self._cancelled.is_set():
            return
        # An open GOP is impossible here (IDR-only feed); no draining decode
        # needed — flush the remainder and compute the result.
        try:
            _flush()
        except Exception as exc:  # noqa: BLE001
            _logger.warning("live stats flush failed for %s: %s", self._name, exc)
            self._failed = True

    def _request_stop(self, *, cancel: bool) -> None:
        """Stop accepting work and wake the worker without blocking on a full queue."""
        if cancel:
            self._cancelled.set()
        self._stop.set()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            # A running worker will observe _stop after it drains the queue. A
            # wedged worker is bounded by the caller's timed join below.
            pass

    def result(self) -> dict | None:
        """Stop the worker, wait for the drain, and return the stats (or None)."""
        self._request_stop(cancel=False)
        self._thread.join(timeout=_STATS_JOIN_TIMEOUT_S)
        if self._thread.is_alive() or self._failed or self._decoded == 0:
            return None
        return self._stats.get_statistics()

    def cancel(self) -> None:
        self._request_stop(cancel=True)
        self._thread.join(timeout=1.0)


def hw_mux_encoder_available() -> bool:
    """True when the gst stack needed to mux pre-encoded H.264 is usable.

    Only the parser + muxer are strictly required (the encode happens in the
    relay); those ship with the same GStreamer install the NVENC path needs, so
    gate on the same hardware-H.264 probe.
    """
    return hw_h264_available()


class _CameraH264Muxer:
    """One camera's ``appsrc -> h264parse -> mp4mux -> filesink`` pipeline.

    ``feed`` queues one pre-encoded access unit with its next constant-fps PTS.
    A bounded feeder thread owns the potentially blocking ``appsrc`` push, so a
    wedged downstream muxer cannot wedge the capture thread. Image-normalization
    stats are decoded live from the fed IDR AUs on another background thread
    (see the module "Image stats" note); :meth:`finish` drains both.
    """

    def __init__(self, video_path: Path, fps: int, want_stats: bool = True) -> None:
        from ..video.gst_zed import _require_gst

        self._gst, _ = _require_gst()
        self.video_path = video_path
        self._fps = fps
        self._dur = self._gst.SECOND // fps
        # mp4 media timescale: a multiple of fps so each sample's duration
        # (SECOND // fps ns) converts to an *exact* integer tick and cumulative
        # PTS lands precisely on k / fps. mp4mux's default (10000 for 60 fps)
        # can't represent 1/fps, leaving ~0.05 ms of per-frame rounding that,
        # compounded across the concat, breaks LeRobot's 1e-4 s per-row lookup.
        self._mux_timescale = fps * 1000
        self._count = 0
        self._stats_stride = max(1, round(fps / _STATS_SAMPLE_HZ))
        self._error: str | None = None
        self._peak_queued = 0
        self._last_pressure_log = 0.0
        self._feed_error: str | None = None
        self._feed_error_lock = threading.Lock()
        self._feed_queue: queue.Queue[tuple[int, bytes] | None] = queue.Queue(
            _FEED_QUEUE_MAX
        )
        self._feed_stop = threading.Event()
        self._feed_cancelled = threading.Event()

        self._want_stats = want_stats
        self._stats_worker: _StatsWorker | None = None
        self._pipeline: Any | None = None
        self._src: Any | None = None
        self._feed_thread: threading.Thread | None = None

        try:
            video_path.parent.mkdir(parents=True, exist_ok=True)
            self._pipeline, self._src = self._build()
            _set_pipeline_state_checked(
                self._pipeline, self._gst, self._gst.State.PLAYING
            )
            # Start best-effort stats before the required feeder. Once the
            # feeder thread starts there are no later fallible constructor
            # steps that could strand its pipeline without returning an owner.
            if want_stats:
                self._stats_worker = _StatsWorker(video_path.name)
            self._feed_thread = threading.Thread(
                target=self._push_loop,
                name=f"h264-mux-{video_path.stem}",
                daemon=True,
            )
            self._feed_thread.start()
        except BaseException as error:
            if self._stats_worker is not None:
                try:
                    self._stats_worker.cancel()
                except BaseException as cleanup_error:
                    error.add_note(
                        "stats-worker rollback failed: "
                        f"{type(cleanup_error).__name__}: {cleanup_error}"
                    )
            if self._feed_thread is not None:
                self._request_feed_stop(cancel=True)
            if self._pipeline is not None:
                try:
                    _set_pipeline_state_checked(
                        self._pipeline, self._gst, self._gst.State.NULL
                    )
                except BaseException as cleanup_error:
                    error.add_note(
                        "pipeline rollback failed: "
                        f"{type(cleanup_error).__name__}: {cleanup_error}"
                    )
            if self._feed_thread is not None:
                try:
                    self._feed_thread.join(timeout=_FEED_ABORT_TIMEOUT_S)
                except RuntimeError:
                    # Thread.start itself failed, so there is no live owner.
                    pass
                if self._feed_thread.is_alive():
                    error.add_note(
                        "appsrc feeder remained alive after constructor rollback"
                    )
                else:
                    self._feed_thread = None
            raise
        _logger.info(
            "H264 mux pipeline started: %s @ %dfps (stats=%s)",
            video_path.name,
            fps,
            self._want_stats,
        )

    def _build(self) -> tuple[Any, Any]:
        """Build the ``appsrc -> h264parse -> mp4mux -> filesink`` pipeline."""
        Gst = self._gst
        mux = (
            f"mp4mux trak-timescale={self._mux_timescale} "
            f"! filesink location={gst_quote(str(self.video_path))} sync=false"
        )
        pipeline = Gst.parse_launch(
            "appsrc name=src is-live=false format=time do-timestamp=false "
            f"! h264parse ! {mux}"
        )
        try:
            src = pipeline.get_by_name("src")
            # The framerate is load-bearing: h264parse re-stamps each frame's
            # duration from the caps framerate (the encoder's SPS carries no
            # timing, so without it the duration we set on the appsrc buffer is
            # dropped). mp4mux derives a sample's duration from the *next*
            # buffer's PTS and, for the final sample at EOS, from the buffer's
            # duration — so without a framerate the last sample is written with
            # duration 0, the track/edit list ends one frame early, and ffmpeg
            # (honouring the edit list) never yields that frame: a file with
            # ``n`` advertised samples that demuxes to ``n - 1``, which
            # ``_validate_finalized_file`` rightly rejects.
            src.set_property(
                "caps",
                Gst.Caps.from_string(
                    "video/x-h264,stream-format=byte-stream,alignment=au,"
                    f"framerate={self._fps}/1"
                ),
            )
            # Bound appsrc so a wedged pipeline surfaces as back-pressure, not
            # unbounded memory; block so we never silently drop a
            # (dependency-bearing) encoded frame. The bound is most of the
            # recorder's tolerance for a storage stall: filesink writes through
            # the page cache, and when the device falls behind (eMMC/SD garbage
            # collection, dirty-page throttling) the streaming thread parks in
            # write(), this queue fills, and push-buffer blocks — on our bounded
            # feeder thread, never on the capture thread (see _FEED_QUEUE_MAX).
            src.set_property("max-bytes", _APPSRC_MAX_BYTES)
            src.set_property("block", True)
            return pipeline, src
        except BaseException:
            with contextlib.suppress(Exception):
                pipeline.set_state(Gst.State.NULL)
            raise

    def queued_bytes(self) -> int:
        """Bytes parked in appsrc waiting for the mux/filesink thread."""
        if self._src is None:
            return 0
        return int(self._src.get_property("current-level-bytes"))

    def _note_write_pressure(self) -> None:
        """Warn (rate-limited) when the mux queue shows the disk falling behind."""
        level = self.queued_bytes()
        if level > self._peak_queued:
            self._peak_queued = level
        if level < _APPSRC_PRESSURE_WARN_BYTES:
            return
        now = time.perf_counter()
        if now - self._last_pressure_log < _APPSRC_PRESSURE_LOG_PERIOD_S:
            return
        self._last_pressure_log = now
        _logger.warning(
            "dataset mux %s: %.1f MiB of encoded video queued ahead of filesink "
            "(%.0f%% of the %d MiB bound) — storage is not keeping up with the "
            "write; at the bound the feeder blocks and the episode aborts once "
            "its queue fills",
            self.video_path.name,
            level / 2**20,
            100.0 * level / _APPSRC_MAX_BYTES,
            _APPSRC_MAX_BYTES // 2**20,
        )

    def feed(self, au: bytes) -> None:
        """Queue one fresh AU without entering blocking GStreamer code."""
        if self._feed_error is not None:
            raise RuntimeError(self._feed_error)
        if self._feed_stop.is_set() or not self._feed_thread.is_alive():
            raise RuntimeError(
                f"H264 muxer feeder for {self.video_path.name} is not running"
            )
        frame_index = self._count
        try:
            self._feed_queue.put_nowait((frame_index, au))
        except queue.Full as exc:
            message = (
                f"H264 muxer feeder queue filled for {self.video_path.name}; "
                "downstream appsrc is stalled, aborting the episode"
            )
            self._set_feed_error(message)
            raise RuntimeError(message) from exc
        self._count += 1
        self._note_write_pressure()
        if (
            self._stats_worker is not None
            and frame_index % self._stats_stride == 0
            and _au_is_idr(au)
        ):
            self._stats_worker.feed(au)

    def _set_feed_error(self, message: str) -> None:
        with self._feed_error_lock:
            if self._feed_error is None:
                self._feed_error = message
                _logger.error(message)
        self._feed_stop.set()

    def _push_loop(self) -> None:
        Gst = self._gst
        while not self._feed_cancelled.is_set():
            try:
                item = self._feed_queue.get(timeout=0.1)
            except queue.Empty:
                if self._feed_stop.is_set():
                    return
                continue
            if item is None:
                return
            frame_index, au = item
            try:
                buf = Gst.Buffer.new_wrapped(au)
                pts = frame_index * self._dur
                buf.pts = pts
                buf.dts = pts
                buf.duration = self._dur
                ret = self._src.emit("push-buffer", buf)
                if ret != Gst.FlowReturn.OK:
                    self._set_feed_error(
                        f"H264 muxer push returned {ret} for "
                        f"{self.video_path.name} at frame {frame_index}; "
                        "pipeline is flushing/errored, aborting the episode"
                    )
                    return
            except BaseException as exc:
                self._set_feed_error(
                    f"H264 muxer push failed for {self.video_path.name} at "
                    f"frame {frame_index}: {exc}"
                )
                return
            if self._feed_stop.is_set() and self._feed_queue.empty():
                return

    def _request_feed_stop(self, *, cancel: bool) -> None:
        if cancel:
            self._feed_cancelled.set()
        self._feed_stop.set()
        try:
            self._feed_queue.put_nowait(None)
        except queue.Full:
            # A healthy feeder drains and observes _feed_stop. A feeder blocked
            # in appsrc is released by setting the pipeline to NULL below.
            pass

    def _compute_stats_from_file(self) -> dict | None:
        """Decode the finalized mp4's keyframes for image-normalization stats.

        Runs once per episode after the file is written (recording paused between
        episodes), so it never competes with the live capture loop. Every packet
        is independently decodable, so demux all packets but send only the same
        ~4 Hz stride used by the live worker into the decoder. All sampled frames
        are folded in one
        batched ``RunningQuantileStats.update`` (as stock LeRobot's
        ``sample_images`` path does; the per-call histogram build dominates when
        updating frame by frame), using the same downsample + (H*W, C) layout so
        LeRobot consumes the result identically. Best-effort: any failure (no
        lerobot, no PyAV, an unreadable file) logs and returns ``None`` rather
        than aborting the episode save.
        """
        if not self._want_stats or not self.video_path.exists():
            return None
        try:
            import av
            import numpy as np
            from lerobot.datasets.compute_stats import (
                RunningQuantileStats,
                auto_downsample_height_width,
            )
        except Exception as exc:  # noqa: BLE001 - deps missing -> no stats
            _logger.warning(
                "video stats unavailable for %s, recording without them: %s",
                self.video_path.name,
                exc,
            )
            return None

        batches: list = []
        # The yuv420p -> rgb24 conversion has no SIMD path in this ffmpeg build,
        # so libswscale logs a WARNING per scaler context; silence ffmpeg below
        # ERROR so it doesn't flood the recorder console. Set (not save/restore):
        # cameras finalize concurrently and a restore would race across threads;
        # the recorder subprocess has no other use for ffmpeg's non-error logs.
        av.logging.set_level(av.logging.ERROR)
        try:
            with av.open(str(self.video_path)) as container:
                stream = container.streams.video[0]
                stream.thread_type = "AUTO"
                frame_index = 0
                for packet in container.demux(stream):
                    if packet.dts is None:
                        continue
                    sample = frame_index % self._stats_stride == 0
                    frame_index += 1
                    if not sample:
                        continue
                    if not packet.is_keyframe:
                        raise RuntimeError(
                            "all-intra dataset contains a predictive packet"
                        )
                    for frame in packet.decode():
                        rgb = frame.to_ndarray(format="rgb24")  # H, W, C
                        ds = auto_downsample_height_width(
                            np.ascontiguousarray(rgb).transpose(2, 0, 1)  # -> C, H, W
                        )
                        batches.append(ds.transpose(1, 2, 0).reshape(-1, ds.shape[0]))
        except Exception as exc:  # noqa: BLE001 - never fail the save over stats
            _logger.warning(
                "post-finalize stats decode failed for %s: %s",
                self.video_path.name,
                exc,
            )
            return None
        if not batches:
            return None
        stats = RunningQuantileStats()
        stats.update(np.concatenate(batches, axis=0))
        return stats.get_statistics()

    def _validate_finalized_file(self) -> None:
        """Require one muxed packet for every AU accepted by ``appsrc``.

        This runs during ``prepare_finish_episode``, before LeRobot commits
        parquet rows.  EOS alone only proves that mp4mux wrote a footer; a
        short sample table would still make every later row/video timestamp
        association dishonest.
        """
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
        if packets != self._count or (advertised and advertised != self._count):
            raise RuntimeError(
                f"{self.video_path.name} finalized with {packets} packets "
                f"({advertised} advertised) after accepting {self._count} access "
                "units; refusing to commit mismatched video/state rows"
            )

    def finish(self) -> tuple[Path, dict | None]:
        """EOS the pipeline (flush the moov), then return the path + stats.

        Feeds exactly one muxed frame per fed AU (== one dataset row); the
        constant-fps PTS grid that keeps the mp4 aligned with the rows is
        re-asserted by the concat step (see
        :func:`~almond_axol.recording.record_proc._concatenate_video_files_rebased`),
        so no trailing guard frame is added here — an extra frame would shift the
        index-based alignment of every later episode in the concatenated file.
        Image-normalization stats come from the live keyframe-decode worker,
        falling back to decoding the just-written file if the worker produced
        nothing.

        Raises if the pipeline errored or never delivered EOS: the mp4 may be
        truncated (moov missing or short), and returning it as a success would
        let LeRobot append/move a corrupt segment into the dataset.
        """
        t0 = time.perf_counter()
        self._teardown(finalize=True)
        if self._error:
            if self._stats_worker is not None:
                self._stats_worker.cancel()
            raise RuntimeError(
                f"H264 muxer for {self.video_path.name} failed to finalize: "
                f"{self._error}"
            )
        try:
            self._validate_finalized_file()
        except Exception:
            if self._stats_worker is not None:
                self._stats_worker.cancel()
            raise
        t_eos = time.perf_counter()
        stats = None
        if self._stats_worker is not None:
            stats = self._stats_worker.result()
        if stats is None and self._want_stats:
            # Live worker produced nothing (deps/decode failure): fall back to
            # decoding the finalized file's keyframes.
            stats = self._compute_stats_from_file()
        # peak-queue is the storage-headroom number for the take: bytes that
        # sat in appsrc waiting on filesink at the worst moment. Tens of KB
        # is healthy; MBs mean the disk stalled (see _APPSRC_MAX_BYTES).
        _logger.info(
            "H264 mux finalize %s: eos=%.2fs stats=%.2fs (%d frames, peak-queue %.1f MiB)",
            self.video_path.name,
            t_eos - t0,
            time.perf_counter() - t_eos,
            self._count,
            self._peak_queued / 2**20,
        )
        return self.video_path, stats

    def cancel(self) -> None:
        if self._stats_worker is not None:
            self._stats_worker.cancel()
        self._teardown(finalize=False)

    def _teardown(self, finalize: bool) -> None:
        Gst = self._gst
        if self._pipeline is None:
            if self._feed_thread is not None and self._feed_thread.is_alive():
                self._request_feed_stop(cancel=True)
                self._feed_thread.join(timeout=_FEED_ABORT_TIMEOUT_S)
                if self._feed_thread.is_alive():
                    raise RuntimeError(
                        f"H264 appsrc feeder for {self.video_path.name} remains "
                        "alive after pipeline teardown"
                    )
            return
        pipeline = self._pipeline

        if not finalize:
            # Setting NULL is the cancellation primitive for a feeder blocked
            # inside appsrc.emit("push-buffer"). Signal first, tear down the
            # native pipeline, then prove the Python owner exited.
            self._request_feed_stop(cancel=True)
            state_error: BaseException | None = None
            try:
                _set_pipeline_state_checked(pipeline, Gst, Gst.State.NULL)
            except BaseException as error:
                state_error = error
            self._feed_thread.join(timeout=_FEED_ABORT_TIMEOUT_S)
            feeder_alive = self._feed_thread.is_alive()
            if feeder_alive:
                self._error = (
                    f"appsrc feeder did not stop within "
                    f"{_FEED_ABORT_TIMEOUT_S:g}s after cancellation"
                )
                _logger.error(
                    "H264 muxer for %s: %s",
                    self.video_path.name,
                    self._error,
                )
            if not feeder_alive and state_error is None:
                self._pipeline = None
            if feeder_alive:
                failure = RuntimeError(
                    f"H264 muxer for {self.video_path.name}: {self._error}"
                )
                if state_error is not None:
                    failure.add_note(
                        "pipeline NULL transition also failed: "
                        f"{type(state_error).__name__}: {state_error}"
                    )
                raise failure
            if state_error is not None:
                raise state_error
            return

        self._request_feed_stop(cancel=False)
        self._feed_thread.join(timeout=_FEED_DRAIN_TIMEOUT_S)
        if self._feed_thread.is_alive():
            message = (
                f"appsrc feeder did not drain within {_FEED_DRAIN_TIMEOUT_S:g}s; "
                "downstream muxer is stalled"
            )
            self._set_feed_error(message)
            self._feed_cancelled.set()
            state_error: BaseException | None = None
            try:
                _set_pipeline_state_checked(pipeline, Gst, Gst.State.NULL)
            except BaseException as error:
                state_error = error
            self._feed_thread.join(timeout=_FEED_ABORT_TIMEOUT_S)
            if self._feed_thread.is_alive():
                message += (
                    f" and remained alive {_FEED_ABORT_TIMEOUT_S:g}s after "
                    "pipeline cancellation"
                )
            if state_error is not None:
                message += (
                    "; pipeline NULL transition failed: "
                    f"{type(state_error).__name__}: {state_error}"
                )
            self._error = message
            if state_error is None and not self._feed_thread.is_alive():
                self._pipeline = None
            return

        if self._feed_error is not None:
            self._error = self._feed_error
            _set_pipeline_state_checked(pipeline, Gst, Gst.State.NULL)
            self._pipeline = None
            return

        try:
            self._src.emit("end-of-stream")
            bus = pipeline.get_bus()
            msg = bus.timed_pop_filtered(
                int(_EOS_TIMEOUT_S * Gst.SECOND),
                Gst.MessageType.EOS | Gst.MessageType.ERROR,
            )
            if msg is None:
                # A wedged muxer that never flushes the moov atom: the file
                # on disk is not a complete mp4. Record it so finish()
                # raises instead of handing the truncated file to LeRobot.
                self._error = f"no EOS within {_EOS_TIMEOUT_S:.0f}s"
                _logger.error(
                    "H264 muxer for %s did not EOS in %.0fs",
                    self.video_path.name,
                    _EOS_TIMEOUT_S,
                )
            elif msg.type == Gst.MessageType.ERROR:
                err, _ = msg.parse_error()
                self._error = str(err)
                _logger.error(
                    "H264 muxer for %s errored: %s", self.video_path.name, err
                )
        finally:
            _set_pipeline_state_checked(pipeline, Gst, Gst.State.NULL)
            self._pipeline = None


def _remove_h264_staging(video_path: Path) -> None:
    """Remove one exact temporary camera file/directory after cancellation."""
    if not (video_path.exists() or video_path.parent.exists()):
        return
    from ..utils.state_files import (
        privileged_service_active,
        secure_rmdir,
        secure_unlink,
    )

    if privileged_service_active():
        # The episode directory is below an operator-owned dataset. Remove only
        # the exact Axol-created file and an empty parent through pinned
        # descriptors; never recurse through names that can be swapped.
        secure_unlink(video_path, missing_ok=True)
        secure_rmdir(video_path.parent, missing_ok=True)
    else:
        shutil.rmtree(str(video_path.parent), ignore_errors=True)


class H264MuxStreamingEncoder:
    """LeRobot ``StreamingVideoEncoder``-compatible muxer for pre-encoded H.264.

    Drop-in for :class:`~almond_axol.lerobot.nvenc_encoder.NvencStreamingEncoder`
    on the encoded transport: implements ``start_episode`` / ``feed_frame`` /
    ``finish_episode`` / ``cancel_episode`` / ``close``. ``feed_frame`` takes a
    pre-encoded access unit (``bytes``) rather than a raw frame array.
    """

    # Image-normalization stats are decoded from each finalized episode mp4 (see
    # _CameraH264Muxer._compute_stats_from_file), which happens between episodes
    # with recording paused, so it costs nothing on the live loop and avoids the
    # Jetson nvv4l2decoder EOS-drain that an inline decode branch used to hit. On
    # (best-effort) failure the dataset still records with ``None`` video stats,
    # which LeRobot accepts and which can be recomputed offline.
    def __init__(self, fps: int, want_stats: bool = True) -> None:
        self.fps = fps
        self._want_stats = want_stats
        self._cams: dict[str, _CameraH264Muxer] = {}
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
            raise ValueError("H264MuxStreamingEncoder does not support depth features")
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
                    camera = _CameraH264Muxer(
                        video_path,
                        self.fps,
                        self._want_stats,
                    )
                except BaseException as error:
                    try:
                        _remove_h264_staging(video_path)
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
                    "additional H264 episode-start rollback failure: "
                    f"{type(cleanup_error).__name__}: {cleanup_error}"
                )
            raise

    def feed_frame(self, video_key: str, au: bytes) -> None:
        if not self._episode_active:
            raise RuntimeError("No active episode. Call start_episode() first.")
        self._cams[video_key].feed(au)

    def _finalize_active_episode(self) -> dict[str, tuple[Path, dict | None]]:
        """Finalize active muxers, leaving no fallible video work pending."""
        if not self._episode_active:
            raise RuntimeError("No active episode to finish.")
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=len(self._cams) or 1
        ) as pool:
            futures = {
                video_key: pool.submit(cam.finish)
                for video_key, cam in self._cams.items()
            }
            results = {video_key: fut.result() for video_key, fut in futures.items()}
        self._cams = {}
        self._episode_active = False
        return results

    def prepare_finish_episode(self) -> None:
        """Finalize video before LeRobot commits this episode's parquet rows.

        LeRobot 0.6 writes row data before calling ``finish_episode``. Caching
        the finalized mux results at the operator boundary makes its later call
        infallible with respect to EOS/muxing, avoiding orphan parquet rows when
        a camera pipeline cannot finalize.
        """
        if self._prepared_results is not None or not self._episode_active:
            return
        self._prepared_results = self._finalize_active_episode()

    def finish_episode(self) -> dict[str, tuple[Path, dict | None]]:
        """Finalize every camera's mp4; raises if any muxer failed to finalize.

        Cameras finalize in parallel (one thread each): the EOS flush waits on
        gst's own threads and the stats decode releases the GIL inside
        PyAV/numpy, so the wall time is one camera's finalize instead of the
        sum over cameras — this is the bulk of ``save_episode`` latency.

        A raise leaves ``_episode_active`` set; the next ``start_episode``
        cancels (and cleans up) the half-finished episode first.
        """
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

        remaining: dict[str, _CameraH264Muxer] = {}
        for video_key, cam in self._cams.items():
            camera_stopped = False
            try:
                cam.cancel()
            except BaseException as error:
                record(error, "additional H264 camera cancellation failure")
            else:
                camera_stopped = True
            if camera_stopped:
                try:
                    _remove_h264_staging(cam.video_path)
                except BaseException as error:
                    record(error, "additional H264 staging cleanup failure")
                else:
                    continue
            remaining[video_key] = cam
        # Videos already finalized by prepare_finish_episode() but never
        # committed (LeRobot's parquet write failed) are staging too.
        if self._prepared_results is not None:
            for path, _stats in self._prepared_results.values():
                try:
                    _remove_h264_staging(path)
                except BaseException as error:
                    record(error, "additional H264 prepared-video cleanup failure")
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
