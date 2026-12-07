"""The scene's stereo pairs: shared memory, the gst and SDK branches, the relay.

No camera is needed: the gst branch is checked through its pipeline string and
a fake buffer, the SDK branch through a fake ``pyzed.sl``, and the relay
through fake camera openers.
"""

from __future__ import annotations

import multiprocessing
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest

from almond_axol.scene.types import DepthSourceSpec
from almond_axol.video import depth_specs, video_proc, zed_sdk
from almond_axol.video.depth_frames import (
    StereoPairReader,
    StereoPairWriter,
    split_sbs,
    to_gray,
)
from almond_axol.video.gst_zed import ZedGstStereoCamera

# -- shared memory ---------------------------------------------------------------


@pytest.fixture
def writer():
    w = StereoPairWriter("overhead", 64, 40)
    yield w
    w.close()


def _pair(seed: int, w: int = 64, h: int = 40) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    left = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    right = rng.integers(0, 256, (h, w), dtype=np.uint8)
    return left, right


def test_round_trip(writer: StereoPairWriter) -> None:
    reader = StereoPairReader(writer.meta)
    try:
        assert (reader.width, reader.height, reader.color_left) == (64, 40, True)
        with pytest.raises(RuntimeError, match="no stereo pair yet"):
            reader.read_latest()
        for seed in range(5):
            left, right = _pair(seed)
            writer.publish(left, right, 100.0 + seed)
            got_left, got_right, cap = reader.read_latest()
            assert np.array_equal(got_left, left)
            assert np.array_equal(got_right, right)
            assert cap == 100.0 + seed
            assert reader.seq == seed + 1 == reader.latest_seq()
        # Copies: the next publish leaves what was read alone.
        writer.publish(*_pair(99), 200.0)
        assert np.array_equal(got_left, left)
    finally:
        reader.close()


def test_meta_is_picklable_and_describes_the_block(writer: StereoPairWriter) -> None:
    import pickle

    meta = pickle.loads(pickle.dumps(writer.meta))
    assert meta["slot"] == "overhead"
    assert (meta["width"], meta["height"]) == (64, 40)
    assert meta["left"] == "rgb" and meta["right"] == "gray"
    assert meta["shm_name"] == writer.name and len(writer.name) <= 30


def test_publish_converts_rgba_and_color_right(writer: StereoPairWriter) -> None:
    reader = StereoPairReader(writer.meta)
    try:
        rgba = np.zeros((40, 64, 4), np.uint8)
        rgba[..., 0] = 200
        rgba[..., 3] = 7
        right_rgb = np.full((40, 64, 3), 100, np.uint8)
        writer.publish(rgba, right_rgb, 1.0)
        left, right, _ = reader.read_latest()
        assert left.shape == (40, 64, 3) and int(left[0, 0, 0]) == 200
        assert right.shape == (40, 64) and int(right[0, 0]) == 100
    finally:
        reader.close()


def test_gray_left_writer() -> None:
    w = StereoPairWriter("left_arm", 32, 20, color_left=False)
    reader = StereoPairReader(w.meta)
    try:
        assert w.meta["left"] == "gray" and reader.color_left is False
        w.publish(np.full((20, 32, 3), 255, np.uint8), np.zeros((20, 32), np.uint8), 2)
        left, right, cap = reader.read_latest()
        assert left.shape == (20, 32) and int(left[0, 0]) == 255
        assert cap == 2.0
    finally:
        reader.close()
        w.close()


def test_publish_rejects_the_wrong_size(writer: StereoPairWriter) -> None:
    left, right = _pair(0, 32, 20)
    with pytest.raises(ValueError, match="64x40"):
        writer.publish(left, right, 0.0)
    with pytest.raises(ValueError, match="color left"):
        writer.publish(np.zeros((40, 64), np.uint8), np.zeros((40, 64), np.uint8), 0)


def test_demand_follows_the_reader(writer: StereoPairWriter) -> None:
    assert writer.demand_age() == float("inf")
    reader = StereoPairReader(writer.meta)
    try:
        # Asking for a pair before there is one still counts as demand: that
        # is what opens the relay's branch in the first place.
        with pytest.raises(RuntimeError):
            reader.read_latest()
        assert writer.demand_age() < 1.0
        reader.request()
        assert writer.demand_age() < 1.0
    finally:
        reader.close()


def test_reader_sees_the_writer_close() -> None:
    w = StereoPairWriter("overhead", 16, 10)
    reader = StereoPairReader(w.meta)
    try:
        w.publish(*_pair(1, 16, 10), 5.0)
        reader.read_latest()
        w.close()
        w.close()  # idempotent
        assert w.demand_age() == float("inf")
        w.publish(*_pair(1, 16, 10), 6.0)  # a no-op once closed
        with pytest.raises(RuntimeError, match="closed"):
            reader.read_latest()
    finally:
        reader.close()
    with pytest.raises(RuntimeError, match="closed"):
        reader.read_latest()


def test_a_torn_copy_is_retried(writer: StereoPairWriter) -> None:
    """A write landing mid-copy is detected by the slot's two sequence numbers."""
    reader = StereoPairReader(writer.meta)
    try:
        writer.publish(*_pair(1), 1.0)
        writer.publish(*_pair(2), 2.0)
        left3, right3 = _pair(3)
        real_copy = np.ndarray.copy
        calls = {"n": 0}

        def copy_then_write(arr: np.ndarray, *a: Any, **k: Any) -> np.ndarray:
            out = real_copy(arr, *a, **k)
            calls["n"] += 1
            if calls["n"] == 1:
                # Two publishes during the first copy: the slot being read is
                # rewritten, so this copy must be thrown away.
                writer.publish(*_pair(9), 9.0)
                writer.publish(left3, right3, 3.0)
            return out

        # ndarray.copy can't be patched, so hook the reader's left-eye views.
        views = reader._views
        reader._views = [(_Hook(v[0], copy_then_write), v[1]) for v in views]  # type: ignore[assignment]
        left, right, cap = reader.read_latest()
        assert cap == 3.0
        assert np.array_equal(left, left3) and np.array_equal(right, right3)
        assert calls["n"] >= 2
    finally:
        reader._views = []
        reader.close()


class _Hook:
    """A view whose ``copy()`` runs a hook (ndarray.copy can't be patched)."""

    def __init__(self, view: np.ndarray, hook: Any) -> None:
        self._view = view
        self._hook = hook

    def copy(self) -> np.ndarray:
        return self._hook(self._view)


def _read_in_child(meta: dict, out: Any) -> None:
    reader = StereoPairReader(meta)
    try:
        left, right, cap = reader.read_latest()
        out.put((int(left.sum()), int(right.sum()), cap, left.shape, right.shape))
    finally:
        reader.close()


def test_round_trip_across_processes(writer: StereoPairWriter) -> None:
    left, right = _pair(4)
    writer.publish(left, right, 42.5)
    ctx = multiprocessing.get_context("spawn")
    out = ctx.Queue()
    proc = ctx.Process(target=_read_in_child, args=(writer.meta, out))
    proc.start()
    try:
        got = out.get(timeout=60)
    finally:
        proc.join(10)
    assert got == (int(left.sum()), int(right.sum()), 42.5, (40, 64, 3), (40, 64))
    # The child detached without unlinking: the block is still readable here.
    reader = StereoPairReader(writer.meta)
    try:
        assert reader.read_latest()[2] == 42.5
    finally:
        reader.close()


def test_split_sbs() -> None:
    sbs = np.zeros((4, 8, 4), np.uint8)
    sbs[:, :4, 0] = 10  # left eye red
    sbs[:, 4:, :3] = 90  # right eye gray 90
    left, right = split_sbs(sbs, 4)
    assert left.shape == (4, 4, 3) and int(left[0, 0, 0]) == 10
    assert right.shape == (4, 4) and int(right[0, 0]) == 90
    gray_left, _ = split_sbs(sbs, 4, color_left=False)
    assert gray_left.shape == (4, 4)
    assert to_gray(right) is right


# -- which cameras get a pair ----------------------------------------------------


def test_fast_jetsons_share_pairs_faster_and_match_them_at_full_size(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    thor = depth_specs.host_profile("NVIDIA Jetson AGX Thor Developer Kit\x00")
    assert (thor.fps, thor.match_scale) == (10, 1.0)
    assert depth_specs.host_profile("NVIDIA Jetson AGX Orin").match_scale == 1.0
    nx = depth_specs.host_profile("NVIDIA Jetson Orin NX Engineering Reference")
    assert (nx.fps, nx.match_scale) == (depth_specs.DEPTH_FPS, 0.5)
    model = tmp_path / "model"
    model.write_text("NVIDIA Jetson AGX Thor\x00")
    monkeypatch.setattr(depth_specs, "_MODEL_PATH", model)
    specs = {"overhead": {"serial": 1, "stereo": True}}
    depth_specs.apply_depth_specs(specs, ["overhead"])
    assert specs["overhead"]["depth"]["fps"] == 10


def test_apply_depth_specs_marks_only_stereo_cameras(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(depth_specs, "_MODEL_PATH", tmp_path / "no-model")
    specs = {
        "overhead": {"serial": 1, "stereo": True},
        "left_arm": {"serial": 2},  # mono ZED X One S: never
        "right_arm": {"serial": 3, "stereo": True, "model": "ZED_X_NANO"},
    }
    depth_specs.apply_depth_specs(specs, ["overhead", "left_arm", "right_arm", "x"])
    assert specs["overhead"]["depth"] == {"dims": (640, 400), "fps": 3}
    assert "depth" not in specs["left_arm"]
    assert specs["right_arm"]["depth"]["fps"] == depth_specs.DEPTH_FPS
    # Slots not asked for are left alone.
    specs2 = {"overhead": {"serial": 1, "stereo": True}}
    depth_specs.apply_depth_specs(specs2, [])
    assert "depth" not in specs2["overhead"]


def test_pair_dims_keep_the_eye_shape() -> None:
    assert depth_specs.pair_dims(1920, 1200) == (640, 400)
    assert depth_specs.pair_dims(1920, 1080) == (640, 360)
    assert depth_specs.pair_dims(960, 600) == (640, 400)
    assert depth_specs.pair_dims(1920, 1200, (960, 600)) == (960, 600)


# -- gst pipeline ----------------------------------------------------------------


def _stereo(**kw: Any) -> ZedGstStereoCamera:
    base: dict[str, Any] = {
        "want_encoded": True,
        "encoded_eyes": [],
        "encoded_sbs": True,
    }
    base.update(kw)
    return ZedGstStereoCamera(7, "HD1200", 60, **base)


def _sink(*_: Any) -> None:
    pass


def test_depth_branch_takes_both_eyes_slowly_behind_a_closed_valve() -> None:
    camera = _stereo(depth_sink=_sink, depth_dims=(640, 400), depth_fps=3)
    pipeline = camera._pipeline_str()
    branch = pipeline.split("split. ! ")[-1]
    assert branch.startswith(
        "videorate drop-only=true max-rate=3 ! "
        "video/x-raw(memory:NVMM),format=NV12,framerate=3/1 ! "
        "valve name=depthvalve drop=true ! queue name=depth_q leaky=downstream"
    )
    # The whole side-by-side frame, scaled once: no eye crop.
    assert "nvvidconv ! video/x-raw,format=RGBA,width=1280,height=400" in branch
    assert "left=" not in branch
    assert "appsink name=depth " in branch
    assert branch.endswith("sync=false async=false")
    assert branch.index("valve") < branch.index("nvvidconv")


def test_depth_leaves_the_headset_stream_alone() -> None:
    for kw in (
        {},
        {"encoded_sbs": False, "encoded_eyes": None, "eyes": "left"},
        {"preview_sink": _sink, "preview_dims": (640, 400)},
    ):
        plain = _stereo(**kw)._pipeline_str()
        with_depth = _stereo(
            depth_sink=_sink, depth_dims=(640, 400), **kw
        )._pipeline_str()
        # The depth branch is one more tee branch after everything else.
        assert with_depth.startswith(plain)
        assert with_depth[len(plain) :].startswith("  split. ! videorate")
        assert "depthvalve" not in plain


def test_a_left_eye_wrist_still_gives_both_eyes() -> None:
    camera = ZedGstStereoCamera(
        8,
        "HD1200",
        60,
        want_encoded=True,
        eyes="left",
        depth_sink=_sink,
        depth_dims=(640, 400),
    )
    pipeline = camera._pipeline_str()
    assert camera.right_view is None
    assert "appsink name=enc_l" in pipeline and "enc_r" not in pipeline
    assert "width=1280,height=400 ! appsink name=depth" in pipeline


def test_no_depth_branch_unless_asked() -> None:
    assert "depthvalve" not in _stereo()._pipeline_str()
    assert not _stereo().has_depth
    with pytest.raises(ValueError, match="depth_dims"):
        _stereo(depth_sink=_sink)
    with pytest.raises(ValueError, match="even"):
        _stereo(depth_sink=_sink, depth_dims=(641, 400))
    with pytest.raises(ValueError, match="fps"):
        _stereo(depth_sink=_sink, depth_dims=(640, 400), depth_fps=90)


class _Buf:
    def __init__(self, data: bytes, pts: int = 0) -> None:
        self.data = data
        self.pts = pts

    def map(self, _flags: Any) -> tuple[bool, Any]:
        return True, SimpleNamespace(data=self.data)

    def unmap(self, _info: Any) -> None:
        pass


def test_depth_handler_splits_the_frame_and_stamps_it() -> None:
    got: list[tuple[np.ndarray, np.ndarray, float]] = []
    camera = _stereo(
        depth_sink=lambda left, right, t: got.append((left.copy(), right.copy(), t)),
        depth_dims=(4, 2),
    )
    camera._gst = SimpleNamespace(
        MapFlags=SimpleNamespace(READ=1), CLOCK_TIME_NONE=2**64 - 1
    )
    camera._pts_perf_offset_s = 10.0
    sbs = np.zeros((2, 8, 4), np.uint8)
    sbs[:, :4, 1] = 50
    sbs[:, 4:, :3] = 120
    handle = camera._make_depth_handler()
    handle(_Buf(sbs.tobytes(), pts=2_000_000_000), recv_perf=99.0)
    left, right, cap = got[0]
    assert left.shape == (2, 4, 3) and int(left[0, 0, 1]) == 50
    assert right.shape == (2, 4) and int(right[0, 0]) == 120
    assert cap == pytest.approx(12.0)
    assert camera._depth_first.is_set()
    # A short buffer is ignored.
    handle(_Buf(b"\0" * 10), recv_perf=1.0)
    assert len(got) == 1


class _Valve:
    def __init__(self) -> None:
        self.drops: list[bool] = []

    def set_property(self, name: str, value: bool) -> None:
        assert name == "drop"
        self.drops.append(value)


def test_check_depth_opens_the_valve_then_closes_it() -> None:
    camera = _stereo(depth_sink=_sink, depth_dims=(640, 400))
    valve = _Valve()
    camera._pipeline = SimpleNamespace(
        get_by_name=lambda n: valve if n == "depthvalve" else None
    )
    camera._depth_first.set()
    with patch.object(ZedGstStereoCamera, "alive", True):
        camera._check_depth(timeout=0.01)
    assert camera.depth_ready is True
    assert valve.drops == [False, True]
    # A branch that never delivers is reported, not raised.
    camera2 = _stereo(depth_sink=_sink, depth_dims=(640, 400))
    camera2._pipeline = camera._pipeline
    with patch.object(ZedGstStereoCamera, "alive", True):
        camera2._check_depth(timeout=0.01)
    assert camera2.depth_ready is False


# -- relay -----------------------------------------------------------------------


class _Cam:
    def __init__(self, preview: bool = True, depth: bool = True) -> None:
        self.preview_ready = preview
        self.depth_ready = depth
        self.disconnected = False
        self.depth_on: list[bool] = []

    def disconnect(self) -> None:
        self.disconnected = True

    def set_depth_enabled(self, on: bool) -> None:
        self.depth_on.append(on)


class _PreviewWriter:
    closed = 0

    def __init__(self) -> None:
        self.name = "ring-preview"

    @classmethod
    def create(cls, width: int, height: int, cond: object) -> _PreviewWriter:
        return cls()

    def publish(self, *_: object) -> None:
        pass

    def close(self) -> None:
        type(self).closed += 1


SPEC = {
    "serial": 41,
    "resolution": "HD1200",
    "stereo": True,
    "depth": {"dims": (640, 400), "fps": 3},
}


def _opener(results: list[Any]):
    calls: list[dict] = []

    def fake(name: str, spec: dict, **kwargs: Any):
        calls.append(kwargs)
        return results.pop(0)

    return fake, calls


def test_relay_opens_a_depth_camera_with_its_pair() -> None:
    cam = _Cam()
    fake, calls = _opener([(cam, {"overhead_sbs": cam})])
    with patch.object(video_proc, "_open_gst_camera", fake):
        opened = video_proc._open_camera_with_branches(
            "overhead", dict(SPEC, model="ZED_XM"), want_depth=True
        )
    try:
        assert opened is not None and opened.cam is cam
        assert opened.preview_writer is None
        request = calls[0]["depth"]
        assert request["dims"] == (640, 400) and request["fps"] == 3
        assert request["sink"] == opened.depth_writer.publish
        meta = opened.depth_meta
        assert meta["slot"] == "overhead" and meta["serial"] == 41
        assert meta["resolution"] == "HD1200" and meta["rectified"] is False
        assert meta["shm_name"] == opened.depth_writer.name
        assert (meta["width"], meta["height"], meta["fps"]) == (640, 400, 3)
        assert meta["model"] == "ZED_XM" and meta["backend"] == "gst"
    finally:
        opened.depth_writer.close()


def test_an_hd1080_pair_keeps_the_eye_shape() -> None:
    cam = _Cam()
    fake, calls = _opener([(cam, {})])
    with patch.object(video_proc, "_open_gst_camera", fake):
        opened = video_proc._open_camera_with_branches(
            "overhead", dict(SPEC, resolution="HD1080"), want_depth=True
        )
    try:
        assert calls[0]["depth"]["dims"] == (640, 360)
    finally:
        opened.depth_writer.close()


def test_a_pair_that_never_arrives_reopens_the_camera_without_it() -> None:
    broken, plain = _Cam(depth=False), _Cam(depth=False)
    fake, calls = _opener([(broken, {"a": broken}), (plain, {"a": plain})])
    with patch.object(video_proc, "_open_gst_camera", fake):
        opened = video_proc._open_camera_with_branches(
            "overhead", SPEC, want_depth=True
        )
    assert broken.disconnected and opened.cam is plain
    assert opened.depth_writer is None and opened.depth_meta is None
    assert "depth" in calls[0] and calls[1] == {}


def test_a_failed_pair_keeps_the_preview() -> None:
    first, second = _Cam(preview=True, depth=False), _Cam(preview=True, depth=False)
    fake, calls = _opener([(first, {}), (second, {})])
    _PreviewWriter.closed = 0
    with (
        patch.object(video_proc, "_open_gst_camera", fake),
        patch("almond_axol.video.shm_frames.RawFrameWriter", _PreviewWriter),
    ):
        opened = video_proc._open_camera_with_branches(
            "overhead", dict(SPEC, preview=True), preview_cond=object(), want_depth=True
        )
    assert set(calls[0]) == {"preview", "depth"} and set(calls[1]) == {"preview"}
    assert opened.cam is second and opened.preview_meta["camera"] == "overhead"
    assert opened.depth_writer is None
    # The first attempt's preview ring was released before the reopen.
    assert _PreviewWriter.closed == 1


def test_a_camera_that_never_streamed_is_not_reopened() -> None:
    fake, calls = _opener([None, None])
    with (
        patch.object(video_proc, "_open_gst_camera", fake),
        patch.object(video_proc, "_PREVIEW_FAST_FAIL_S", -1.0),
    ):
        assert (
            video_proc._open_camera_with_branches("overhead", SPEC, want_depth=True)
            is None
        )
    assert len(calls) == 1


def test_mono_cameras_get_no_pair() -> None:
    fake, calls = _opener([])
    with patch.object(video_proc, "_open_gst_camera", fake):
        assert (
            video_proc._open_camera_with_branches(
                "left_arm", {"serial": 2, "depth": {}}, want_depth=True
            )
            is None
        )
    assert calls == []


def test_the_gate_follows_the_readers_demand() -> None:
    class Writer:
        age = float("inf")

        def demand_age(self) -> float:
            return self.age

    cam, writer = _Cam(), Writer()
    stop = threading.Event()
    with (
        patch.object(video_proc, "_DEPTH_POLL_S", 0.01),
        patch.object(video_proc, "_DEPTH_HOLD_S", 0.5),
    ):
        thread = threading.Thread(
            target=video_proc._depth_gate, args=([(cam, writer)], stop), daemon=True
        )
        thread.start()
        time.sleep(0.05)
        assert cam.depth_on == []
        writer.age = 0.1
        deadline = time.monotonic() + 2
        while cam.depth_on != [True] and time.monotonic() < deadline:
            time.sleep(0.01)
        writer.age = 5.0
        while cam.depth_on != [True, False] and time.monotonic() < deadline:
            time.sleep(0.01)
        stop.set()
        thread.join(1)
    assert cam.depth_on == [True, False]


class _Conn:
    def __init__(self) -> None:
        self.sent: list[Any] = []

    def send(self, msg: Any) -> None:
        self.sent.append(msg)

    def recv(self) -> Any:
        return None


def test_relay_reports_its_pairs_in_the_ready_message() -> None:
    writer = StereoPairWriter("overhead", 640, 400)
    opened = video_proc._Opened(_Cam(), {})
    opened.depth_writer = writer
    opened.depth_meta = video_proc._depth_meta("overhead", SPEC, writer, "gst")
    conn = _Conn()
    with (
        patch.object(video_proc, "_open_camera_with_branches", return_value=opened),
        patch("almond_axol.utils.affinity.pin_relay", return_value=True),
        patch("almond_axol.utils.affinity.isolate_relay_cpu"),
        patch("almond_axol.utils.affinity.prioritize_capture_threads"),
    ):
        video_proc._relay_main(conn, {"overhead": dict(SPEC)}, 30)
    ready = conn.sent[0]
    assert ready[0] == "ready" and len(ready) == 6
    (meta,) = ready[5]
    assert meta["slot"] == "overhead" and meta["shm_name"].startswith("axsp_")
    # The relay owns the writer and released it on the way out.
    with pytest.raises(FileNotFoundError):
        StereoPairReader(meta)


def test_the_parent_turns_ready_entries_into_depth_sources(tmp_path: Path) -> None:
    from almond_axol.zed import models

    (tmp_path / "SN41.conf").write_text(
        "[STEREO]\nBaseline=18.2\n"
        "[LEFT_CAM_FHD1200]\nfx=1200\nfy=1200\ncx=960\ncy=600\n"
    )
    relay = video_proc.VideoRelayProcess.__new__(video_proc.VideoRelayProcess)
    relay.depth_meta, relay.depth_sources = [], []
    meta = {
        "slot": "left_arm",
        "serial": 41,
        "resolution": "HD1200",
        "shm_name": "axsp_x",
        "width": 640,
        "height": 400,
    }
    with patch.object(models, "SETTINGS_DIR", tmp_path):
        relay._attach_depth([meta])
    (spec,) = relay.depth_sources
    assert isinstance(spec, DepthSourceSpec)
    assert spec.kind == "stereo-shm" and spec.slot == "left_arm"
    assert spec.serial == 41 and spec.calib_resolution == "HD1200"
    # No model given or enumerated: the 18 mm baseline says ZED X Nano.
    assert spec.model_name == "ZED X Nano"
    shm = spec.shm_meta
    assert shm["shm_name"] == "axsp_x"
    assert shm["mount_link"] == "left_wrist_camera_optical"
    assert shm["baseline_m"] == pytest.approx(0.0182)
    assert shm["K"] == pytest.approx([400.0, 400.0, 320.0, 200.0])
    assert shm["min_depth_m"] == pytest.approx(0.1)
    # Nothing from the relay: no sources, and a bad entry is skipped.
    relay2 = video_proc.VideoRelayProcess.__new__(video_proc.VideoRelayProcess)
    relay2.depth_meta, relay2.depth_sources = [], []
    relay2._attach_depth(None)
    assert relay2.depth_sources == []
    assert depth_specs.depth_sources_from_meta([{"slot": "x"}]) == []


def test_depth_source_names_come_from_the_spec_or_the_enumeration(
    tmp_path: Path,
) -> None:
    from almond_axol.zed import devices, models

    base = {"serial": 5, "resolution": "HD1200", "width": 640, "height": 400}
    with patch.object(models, "SETTINGS_DIR", tmp_path):
        (spec,) = depth_specs.depth_sources_from_meta(
            [dict(base, slot="overhead", model="ZED_XM")]
        )
        assert spec.model_name == "ZED X Mini"
        # No calibration file: nominal baseline, no intrinsics.
        assert spec.shm_meta["baseline_m"] == pytest.approx(0.05)
        assert spec.shm_meta["K"] is None
        assert spec.shm_meta["mount_link"] == "head_camera_left_optical"
        try:
            devices._remember(
                [
                    {
                        "serial": 5,
                        "model": "ZED_X",
                        "kind": "stereo",
                        "name": "ZED X",
                        "depth": True,
                    }
                ]
            )
            (spec,) = depth_specs.depth_sources_from_meta([dict(base, slot="overhead")])
            assert spec.model_name == "ZED X"
        finally:
            devices._remember([])
        # Nothing known at all: still a depth source, under a generic name.
        (spec,) = depth_specs.depth_sources_from_meta([dict(base, slot="overhead")])
        assert spec.model_name == "ZED stereo camera"


# -- SDK fallback ----------------------------------------------------------------


class _FakeMat:
    def __init__(self) -> None:
        self.data: np.ndarray | None = None

    def get_data(self) -> np.ndarray:
        assert self.data is not None
        return self.data


class _FakeZed:
    def __init__(self, sl: Any) -> None:
        self._sl = sl
        self.closed = False
        self.views: list[tuple[str, Any]] = []

    def open(self, params: Any) -> str:
        return "SUCCESS"

    def get_camera_information(self) -> Any:
        return SimpleNamespace(
            serial_number=41,
            camera_configuration=SimpleNamespace(
                fps=60, resolution=SimpleNamespace(width=96, height=60)
            ),
        )

    def grab(self) -> str:
        time.sleep(0.002)
        return "SUCCESS"

    def retrieve_image(self, mat: _FakeMat, view: str, mem: Any = None, size=None):
        self.views.append((view, size))
        w, h = (size.width, size.height) if size is not None else (96, 60)
        # BGRA: blue for the left eye, red for the right.
        mat.data = np.zeros((h, w, 4), np.uint8)
        if view.startswith("LEFT"):
            mat.data[..., 0] = 200
        else:
            mat.data[..., 2] = 200
        mat.data[..., 3] = 255

    def get_timestamp(self, _ref: str) -> Any:
        return SimpleNamespace(get_nanoseconds=lambda: time.time_ns())

    def close(self) -> None:
        self.closed = True


def _fake_sl() -> Any:
    sl = SimpleNamespace(created=[])
    sl.ERROR_CODE = SimpleNamespace(SUCCESS="SUCCESS")
    sl.RESOLUTION = SimpleNamespace(SVGA="SVGA", HD1080="HD1080", HD1200="HD1200")
    sl.TIME_REFERENCE = SimpleNamespace(IMAGE="IMAGE")
    sl.VIEW = SimpleNamespace(
        LEFT="LEFT",
        RIGHT="RIGHT",
        LEFT_UNRECTIFIED="LEFT_UNRECTIFIED",
        RIGHT_UNRECTIFIED="RIGHT_UNRECTIFIED",
    )
    sl.MEM = SimpleNamespace(CPU="CPU")
    sl.DEPTH_MODE = SimpleNamespace(NONE="NONE")
    sl.Resolution = lambda w, h: SimpleNamespace(width=w, height=h)
    sl.Mat = _FakeMat
    sl.InitParameters = lambda: SimpleNamespace(set_from_serial_number=lambda s: None)

    def _camera() -> _FakeZed:
        cam = _FakeZed(sl)
        sl.created.append(cam)
        return cam

    sl.Camera = _camera
    return sl


def test_sdk_camera_writes_unrectified_pairs_only_while_asked() -> None:
    sl = _fake_sl()
    writer = StereoPairWriter("overhead", 32, 20)
    reader = StereoPairReader(writer.meta)
    cam = zed_sdk.ZedSdkStereoCamera(
        zed_sdk.ZedSdkCameraConfig(serial=41, stereo=True, width=None, height=None),
        depth_sink=writer.publish,
        depth_dims=(32, 20),
        depth_fps=20,
    )
    assert cam.has_depth and cam.depth_ready
    try:
        with patch.object(zed_sdk, "sl", sl):
            cam.connect(warmup=False)
            time.sleep(0.1)
            # Off until the relay's gate asks: only the eyes are retrieved.
            zed = sl.created[0]
            assert all(not v.endswith("UNRECTIFIED") for v, _ in zed.views)
            assert reader.latest_seq() == 0
            cam.set_depth_enabled(True)
            deadline = time.monotonic() + 3
            while reader.latest_seq() < 3 and time.monotonic() < deadline:
                time.sleep(0.01)
            cam.set_depth_enabled(False)
            left, right, cap = reader.read_latest()
            cam.disconnect()
        assert reader.latest_seq() >= 3
        # BGRA blue left -> RGB with blue in channel 2; right eye to gray.
        assert left.shape == (20, 32, 3) and int(left[0, 0, 2]) == 200
        assert right.shape == (20, 32) and 50 < int(right[0, 0]) < 70
        assert cap <= time.perf_counter()
        unrect = [s for v, s in zed.views if v.endswith("UNRECTIFIED")]
        assert unrect and all((s.width, s.height) == (32, 20) for s in unrect)
        # 20 Hz out of a ~500 Hz fake grab: the pair is decimated.
        eyes = sum(1 for v, _ in zed.views if v == "LEFT")
        assert len(unrect) / 2 < eyes / 4
    finally:
        reader.close()
        writer.close()


def test_sdk_depth_needs_dims() -> None:
    cfg = zed_sdk.ZedSdkCameraConfig(serial=41, stereo=True)
    with pytest.raises(ValueError, match="depth_dims"):
        zed_sdk.ZedSdkStereoCamera(cfg, depth_sink=_sink)
    plain = zed_sdk.ZedSdkStereoCamera(cfg)
    assert not plain.has_depth and not plain.depth_ready
    plain.set_depth_enabled(True)
    assert plain._depth_enabled is False


def test_sdk_fallback_passes_the_depth_request() -> None:
    made: list[dict] = []

    class Cam:
        def __init__(self, config: Any, **kwargs: Any) -> None:
            made.append(kwargs)

        def connect(self, warmup: bool = True) -> None:
            pass

    with (
        patch.object(zed_sdk, "ZedSdkStereoCamera", Cam),
        patch.object(zed_sdk, "sdk_import_error", return_value=None),
    ):
        video_proc._open_sdk_camera(
            "overhead",
            SPEC,
            depth={"sink": _sink, "dims": (640, 400), "fps": 3},
        )
        video_proc._open_sdk_camera("overhead", SPEC)
    assert made[0]["depth_sink"] is _sink and made[0]["depth_dims"] == (640, 400)
    assert made[1] == {}
