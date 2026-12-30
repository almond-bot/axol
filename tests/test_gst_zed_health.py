"""Frame health and reopen of a gst ZED camera, without GStreamer or a camera.

After an Argus restart the patched ``zedsrc`` either stops delivering, or
delivers frames whose sensor timestamps stand still or lag by seconds, while
its pipeline stays PLAYING. ``frame_problem`` must see each of those, and
``reopen`` must rebuild the pipeline on the same headset streams and depth
block after the old pipeline is closed.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from almond_axol.video.depth_frames import DepthMapReader, DepthMapWriter
from almond_axol.video.gst_zed import (
    DEPTH_STALL_S,
    FRAME_AGE_LIMIT_S,
    FRAME_STALL_S,
    ZedGstStereoCamera,
)

GST = SimpleNamespace(
    State=SimpleNamespace(NULL="null", PLAYING="playing"),
    MessageType=SimpleNamespace(ERROR="error", STATE_CHANGED="state"),
)


class _Msg:
    def __init__(self, kind: str, text: str = "") -> None:
        self.type = kind
        self.text = text

    def parse_error(self) -> tuple[str, str]:
        return self.text, "gstzedsrc.cpp(4740): grab() failed"


class _Bus:
    def __init__(self) -> None:
        self.messages: list[_Msg] = []

    def pop(self) -> _Msg | None:
        return self.messages.pop(0) if self.messages else None


class _Pipeline:
    def __init__(self) -> None:
        self.state = GST.State.PLAYING
        self.bus = _Bus()
        self.states: list[str] = []

    def get_bus(self) -> _Bus:
        return self.bus

    def get_state(self, _timeout: int) -> tuple[None, str, None]:
        return None, self.state, None

    def set_state(self, state: str) -> None:
        self.states.append(state)
        self.state = state

    def get_by_name(self, _name: str) -> None:
        return None


class _Camera(ZedGstStereoCamera):
    """A stereo camera whose connect builds a fake pipeline."""

    def __init__(self, *, depth: DepthMapWriter | None = None) -> None:
        super().__init__(
            41,
            "HD1200",
            60,
            want_encoded=True,
            encoded_eyes=[],
            encoded_sbs=True,
            sdk_depth=depth,
            sdk_depth_fps=10,
        )
        self.events: list[str] = []
        self.pipelines: list[_Pipeline] = []
        self.connect_ok = True
        self.depth_comes_back = True

    def connect(self, warmup: bool = True) -> None:
        self.events.append("connect")
        pipe = _Pipeline()
        self.pipelines.append(pipe)
        self._gst = GST
        self._pipeline = pipe
        self._pts_perf_offset_s = 0.0
        if not self.connect_ok:
            self.disconnect()
            raise RuntimeError("did not start streaming")
        if self._sdk_depth is not None and self.depth_comes_back:
            self._sdk_depth.publish(
                np.ones((4, 4), np.float32),
                np.zeros((4, 4, 3), np.uint8),
                1.0,
                (2.0, 2.0, 2.0, 2.0),
            )
        self.depth_ready = self._sdk_depth is not None and self.depth_comes_back
        self._mark_opened()

    def disconnect(self) -> None:
        self.events.append("disconnect")
        super().disconnect()


def _frames(cam: _Camera, start: float, seconds: float, *, fps: float = 60.0) -> float:
    """Feed fresh frames (PTS on the perf clock, offset 0) for ``seconds``."""
    t = start
    while t < start + seconds:
        cam._note_frame(int(t * 1e9), t)
        t += 1.0 / fps
    return t


def _opened(cam: _Camera, now: float) -> None:
    cam.connect()
    cam._opened_perf = now


def test_a_streaming_camera_has_no_problem() -> None:
    cam = _Camera()
    _opened(cam, 100.0)
    t = _frames(cam, 100.0, 10.0)
    assert cam.frame_problem(t) is None


def test_a_camera_that_stops_is_caught_within_the_stall_time() -> None:
    cam = _Camera()
    _opened(cam, 100.0)
    t = _frames(cam, 100.0, 2.0)
    assert cam.frame_problem(t + FRAME_STALL_S - 0.1) is None
    problem = cam.frame_problem(t + FRAME_STALL_S + 0.1)
    assert problem is not None and "no new frame" in problem


def test_frames_whose_timestamp_stands_still_count_as_stopped() -> None:
    # The SDK hands back the last good frame again and again.
    cam = _Camera()
    _opened(cam, 100.0)
    t = _frames(cam, 100.0, 1.0)
    pts = int((t - 0.01) * 1e9)
    while t < 106.0:
        cam._note_frame(pts, t)
        t += 1 / 60
    assert cam.frame_problem(t) is not None


def test_frames_with_old_exposure_times_count_as_stopped() -> None:
    # Frames arrive, but their sensor timestamps lag by seconds: the
    # scene's depth reads every one as stale, and the video drops them.
    cam = _Camera()
    _opened(cam, 100.0)
    t = _frames(cam, 100.0, 1.0)
    lag = FRAME_AGE_LIMIT_S + 2.0
    while t < 106.0:
        cam._note_frame(int((t - lag) * 1e9), t)
        t += 1 / 60
    assert cam.frame_problem(t) is not None


def test_a_pipeline_error_is_caught_at_once_and_the_bus_is_drained() -> None:
    cam = _Camera()
    _opened(cam, 100.0)
    t = _frames(cam, 100.0, 1.0)
    bus = cam.pipelines[-1].bus
    bus.messages += [_Msg("state"), _Msg("error", "Internal data stream error.")]
    problem = cam.frame_problem(t)
    assert problem is not None and "Internal data stream error." in problem
    assert bus.messages == []


def test_a_closed_camera_reports_nothing() -> None:
    cam = _Camera()
    assert cam.frame_problem(1e9) is None
    _opened(cam, 100.0)
    cam.disconnect()
    assert cam.frame_problem(1e9) is None


def test_depth_that_stops_while_asked_for_is_caught() -> None:
    writer = DepthMapWriter("overhead", 4, 4)
    try:
        cam = _Camera(depth=writer)
        _opened(cam, 100.0)
        t = _frames(cam, 100.0, 1.0)
        reader = DepthMapReader(writer.meta)
        reader.request()
        assert cam.frame_problem(t) is None
        # Video keeps flowing; depth stays at the same map while asked for.
        t = _frames(cam, t, DEPTH_STALL_S + 0.5)
        reader.request()
        problem = cam.frame_problem(t)
        assert problem is not None and "depth" in problem
        reader.close()
    finally:
        writer.close()


def test_depth_nobody_asks_for_is_not_a_problem() -> None:
    writer = DepthMapWriter("overhead", 4, 4)
    try:
        cam = _Camera(depth=writer)
        _opened(cam, 100.0)
        t = _frames(cam, 100.0, 1.0)
        assert cam.frame_problem(t) is None
        t = _frames(cam, t, DEPTH_STALL_S + 2.0)
        # No reader asked for depth, so no new map is expected.
        assert cam.frame_problem(t) is None
    finally:
        writer.close()


def test_reopen_closes_the_old_pipeline_first_and_keeps_the_streams() -> None:
    writer = DepthMapWriter("overhead", 4, 4)
    try:
        cam = _Camera(depth=writer)
        cam.connect()
        stream = cam.sbs_view
        channel = cam._sbs_enc
        assert channel is not None
        queue = stream.subscribe()
        old = cam.pipelines[-1]

        cam.release()
        # The old pipeline went to NULL (zedsrc closes the ZED camera).
        assert old.states == [GST.State.NULL]
        # The headset track keeps waiting instead of ending.
        assert not cam.alive and cam.stream_alive

        cam.events.clear()
        cam.depth_comes_back = False
        writer_seq_before = writer.latest_seq()
        assert writer_seq_before > 0
        with pytest.raises(RuntimeError, match="depth"):
            cam.reopen()
        # A reopen that lost its depth is closed again and reported.
        assert cam.events == ["connect", "disconnect"]
        assert cam.stream_alive

        cam.events.clear()
        cam.depth_comes_back = True
        cam.reopen()
        assert cam.events[-1] == "connect"
        assert cam.alive and cam.stream_alive and not cam._recovering
        # The same streams carry on: the subscriber is still on the channel.
        assert cam._sbs_enc is channel
        channel.broadcast([b"\x65"])
        assert queue.get_nowait() == [b"\x65"]
        # The depth block was renumbered for the new zedsrc.
        assert writer.latest_seq() == 1
    finally:
        writer.close()


def test_reopen_resets_the_frame_clocks() -> None:
    cam = _Camera()
    _opened(cam, 100.0)
    _frames(cam, 100.0, 1.0)
    cam.pipelines[-1].bus.messages.append(_Msg("error", "boom"))
    assert cam.frame_problem(101.0) is not None
    cam.release()
    cam.reopen()
    assert cam._bus_error is None and cam._last_pts is None
    assert cam.frame_problem() is None


def test_the_preview_check_leaves_the_valve_as_the_relay_wanted() -> None:
    cam = _Camera()
    cam.connect()
    cam._preview_sink = object()
    cam.set_preview_enabled(True)
    cam._preview_first.set()
    cam._check_preview(timeout=0.0)
    assert cam.preview_ready and cam._preview_on
