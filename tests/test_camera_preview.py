"""The overhead camera's live preview: gst branch, relay, and Jog publishing it."""

from __future__ import annotations

import asyncio
import threading
import time
from typing import Any
from unittest.mock import patch

import pytest

from almond_axol.video import preview as camera_preview
from almond_axol.video import video_proc
from almond_axol.video.gst_zed import ZedGstStereoCamera

# -- the gst branch -----------------------------------------------------------


def _sbs_camera(**kw: Any) -> ZedGstStereoCamera:
    return ZedGstStereoCamera(
        7,
        "HD1200",
        60,
        want_encoded=True,
        encoded_eyes=[],
        encoded_sbs=True,
        **kw,
    )


def test_preview_branch_is_decimated_gated_and_crops_the_left_eye() -> None:
    camera = _sbs_camera(
        preview_sink=lambda *_: None, preview_dims=(640, 400), preview_fps=10
    )
    pipeline = camera._pipeline_str()
    branch = pipeline.split("split. ! ")[-1]
    # Decimated in the source thread, ahead of a valve born closed.
    assert branch.startswith(
        "videorate drop-only=true max-rate=10 ! "
        "video/x-raw(memory:NVMM),format=NV12,framerate=10/1 ! "
        "valve name=prevvalve drop=true ! queue name=prev_q leaky=downstream"
    )
    # The VIC work (left-eye crop, then RGBA at the preview size) sits after it.
    assert "nvvidconv left=0 right=1920 top=0 bottom=1200" in branch
    assert "video/x-raw,format=RGBA,width=640,height=400 ! appsink name=prev " in branch
    # Born closed, the sink gets no buffer: it must not hold the pipeline's
    # preroll, or the camera never starts streaming.
    assert branch.endswith("sync=false async=false")
    assert branch.index("valve") < branch.index("nvvidconv")
    # The headset's packed stream is untouched.
    assert "appsink name=enc_s" in pipeline


def test_no_preview_branch_unless_asked() -> None:
    assert "prevvalve" not in _sbs_camera()._pipeline_str()
    with pytest.raises(ValueError):
        _sbs_camera(preview_sink=lambda *_: None)
    with pytest.raises(ValueError):
        _sbs_camera(preview_sink=lambda *_: None, preview_dims=(641, 400))
    with pytest.raises(ValueError):
        _sbs_camera(
            preview_sink=lambda *_: None, preview_dims=(640, 400), preview_fps=90
        )


def test_preview_dims_keep_the_eye_shape() -> None:
    assert video_proc.preview_dims(1920, 1200) == (640, 400)
    assert video_proc.preview_dims(1920, 1080) == (640, 360)
    assert video_proc.preview_dims(960, 600) == (640, 400)


# -- the relay ----------------------------------------------------------------


class _Writer:
    closed = 0

    def __init__(self) -> None:
        self.name = "ring-preview"

    @classmethod
    def create(cls, width: int, height: int, cond: object) -> _Writer:
        writer = cls()
        writer.dims = (width, height)
        return writer

    def publish(self, *_: object) -> None:
        pass

    def close(self) -> None:
        type(self).closed += 1


class _Cam:
    def __init__(self, ready: bool) -> None:
        self.preview_ready = ready
        self.disconnected = False

    def disconnect(self) -> None:
        self.disconnected = True


SPEC = {"serial": 41, "resolution": "HD1200", "stereo": True, "preview": True}


def _open_with(results: list[Any]):
    calls: list[dict | None] = []

    def fake(name: str, spec: dict, preview: dict | None = None):
        calls.append(preview)
        return results.pop(0)

    return fake, calls


def test_relay_opens_the_preview_camera_with_its_ring() -> None:
    cam = _Cam(ready=True)
    fake, calls = _open_with([(cam, {"overhead_sbs": cam})])
    with (
        patch.object(video_proc, "_open_gst_camera", fake),
        patch("almond_axol.video.shm_frames.RawFrameWriter", _Writer),
    ):
        opened = video_proc._open_preview_camera("overhead", SPEC, object())
    owned, sources, writer, meta = opened
    assert owned is cam and "overhead_sbs" in sources
    assert calls[0]["dims"] == (640, 400) and calls[0]["fps"] == 10
    assert meta["camera"] == "overhead" and meta["serial"] == 41
    assert meta["shm_name"] == "ring-preview" and meta["rectified"] is False


def test_a_preview_that_never_delivers_reopens_the_camera_without_it() -> None:
    broken, plain = _Cam(ready=False), _Cam(ready=False)
    fake, calls = _open_with([(broken, {"a": broken}), (plain, {"a": plain})])
    _Writer.closed = 0
    with (
        patch.object(video_proc, "_open_gst_camera", fake),
        patch("almond_axol.video.shm_frames.RawFrameWriter", _Writer),
    ):
        owned, sources, writer, meta = video_proc._open_preview_camera(
            "overhead", SPEC, object()
        )
    assert broken.disconnected and owned is plain
    assert writer is None and meta is None and _Writer.closed == 1
    assert calls[0] is not None and calls[1] is None


def test_a_camera_that_never_streamed_is_not_opened_twice() -> None:
    fake, calls = _open_with([None, None])
    # Any failure counts as slow: the camera took its time and never streamed.
    with (
        patch.object(video_proc, "_open_gst_camera", fake),
        patch("almond_axol.video.shm_frames.RawFrameWriter", _Writer),
        patch.object(video_proc, "_PREVIEW_FAST_FAIL_S", -1.0),
    ):
        assert video_proc._open_preview_camera("overhead", SPEC, object()) is None
    assert len(calls) == 1


def test_a_pipeline_that_wont_build_is_retried_without_the_preview() -> None:
    plain = _Cam(ready=False)
    fake, calls = _open_with([None, (plain, {"a": plain})])
    with (
        patch.object(video_proc, "_open_gst_camera", fake),
        patch("almond_axol.video.shm_frames.RawFrameWriter", _Writer),
    ):
        owned, _, writer, _ = video_proc._open_preview_camera(
            "overhead", SPEC, object()
        )
    assert owned is plain and writer is None and calls[1] is None


class _Alive:
    def __init__(self) -> None:
        self.value = 0.0


def test_the_gate_opens_while_asked_and_closes_after() -> None:
    alive = _Alive()
    seen: list[bool] = []

    class Cam:
        def set_preview_enabled(self, on: bool) -> None:
            seen.append(on)

    stop = threading.Event()
    with (
        patch.object(video_proc, "_PREVIEW_POLL_S", 0.01),
        patch.object(video_proc, "_PREVIEW_HOLD_S", 0.1),
    ):
        thread = threading.Thread(
            target=video_proc._preview_gate, args=(Cam(), alive, stop), daemon=True
        )
        thread.start()
        alive.value = time.monotonic()
        deadline = time.monotonic() + 2
        while seen != [True, False] and time.monotonic() < deadline:
            time.sleep(0.01)
        stop.set()
        thread.join(1)
    assert seen == [True, False]


class _Reader:
    def __init__(self, name: str, width: int, height: int, fps: int, cond: object):
        self.args = (name, width, height, fps)
        self.disconnected = False

    def read_nearest(self, target: float, tolerance: float):
        return "frame", target - 0.01, target

    def read_latest_with_ts(self):
        return "latest", 1.0, 1.0

    def disconnect(self) -> None:
        self.disconnected = True


def test_parent_reads_the_preview_and_asks_for_it() -> None:
    relay = video_proc.VideoRelayProcess.__new__(video_proc.VideoRelayProcess)
    relay._raw_cond = object()
    relay._preview_alive = _Alive()
    relay.preview = None
    meta = {
        "camera": "overhead",
        "serial": 41,
        "resolution": "HD1200",
        "eye": "left",
        "rectified": False,
        "shm_name": "ring",
        "width": 640,
        "height": 400,
        "fps": 10,
    }
    with patch("almond_axol.video.shm_frames.RawFrameReader", _Reader):
        relay._attach_preview(meta)
    preview = relay.preview
    assert preview is not None and preview._reader.args == ("ring", 640, 400, 10)
    preview.request()
    assert relay._preview_alive.value > 0
    assert preview.read_nearest(5.0, 0.1) == ("frame", pytest.approx(4.99))
    assert preview.read_latest() == ("latest", 1.0)
    reader = preview._reader
    preview.close()
    assert reader.disconnected and relay._preview_alive.value == 0.0
    with pytest.raises(RuntimeError):
        preview.read_latest()
    # No preview from the relay: nothing to read.
    relay.preview = None
    relay._attach_preview(None)
    assert relay.preview is None


# -- Jog publishes it ---------------------------------------------------------


class _FakeServer:
    def __init__(self, *_: object) -> None:
        self.manager = None

    def set_video_expected(self, expected: bool) -> None:
        pass

    def set_video_manager(self, manager: object) -> None:
        self.manager = manager

    async def __aenter__(self) -> _FakeServer:
        return self

    async def __aexit__(self, *_: object) -> None:
        pass


class _Relay:
    def __init__(self, preview: object = None) -> None:
        self.preview = preview
        self.closed = False

    def shutdown(self) -> None:
        self.closed = True


class _Session:
    def __init__(self) -> None:
        self.seen: list[camera_preview.PreviewState] = []

    async def run(self, stop_event: object) -> None:
        for _ in range(50):
            await asyncio.sleep(0.01)
            self.seen.append(camera_preview.current())


def _jog(cameras: dict[str, int], relay: object, stereo: set[int], **kw: Any):
    from almond_axol.cli import camera_stream
    from almond_axol.cli.config import TeleopCmdConfig

    kw.setdefault("preview", kw.get("name") != "sensors")

    session = _Session()
    started: list[Any] = []

    def start(cfg: Any, stereo_set: set[int], preview: str | None = None):
        started.append(preview)
        if isinstance(relay, Exception):
            raise relay
        return relay

    with (
        patch("almond_axol.vr.VRServer", _FakeServer),
        patch("almond_axol.cli.teleop._stereo_serials_for", return_value=stereo),
        patch("almond_axol.cli.teleop._start_video_relay", start),
    ):
        asyncio.run(
            camera_stream.run_with_cameras(
                TeleopCmdConfig(cameras=cameras), session, None, **kw
            )
        )
    return session, started


def test_jog_publishes_the_overhead_preview_while_it_runs() -> None:
    preview = object()
    relay = _Relay(preview)
    session, started = _jog({"overhead": 41, "left_arm": 5}, relay, {41})
    assert started == ["overhead"]
    assert session.seen[-1].status == camera_preview.READY
    assert session.seen[-1].source is preview
    # Gone once Jog stops, before the relay closes.
    assert camera_preview.current().status == camera_preview.NONE
    assert relay.closed


def test_jog_says_why_there_is_no_preview() -> None:
    from almond_axol.cli import camera_stream as jog

    session, started = _jog({"left_arm": 5}, _Relay(), set())
    assert started == [None]
    assert session.seen[-1].message == jog.NO_HEAD_CAMERA
    session, _ = _jog({"overhead": 41}, _Relay(), set())
    assert session.seen[-1].message == jog.MONO_HEAD_CAMERA
    session, _ = _jog({"overhead": 41}, _Relay(), {41})
    assert session.seen[-1].message == jog.NO_PREVIEW
    session, _ = _jog({"overhead": 41}, RuntimeError("no ZED"), {41})
    assert session.seen[-1].message == jog.CAMERAS_FAILED
    assert camera_preview.current().status == camera_preview.NONE


def test_sensors_streams_without_a_preview() -> None:
    session, started = _jog({"overhead": 41}, _Relay(object()), {41}, name="sensors")
    assert started == [None]
    assert all(s.status == camera_preview.NONE for s in session.seen)
