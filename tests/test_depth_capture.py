"""The relay's side of the scene's depth: map sizes, branches, the ready message.

No camera is needed: the relay is checked through fake camera openers, and the
parent's side through the ready-message entries it turns into depth sources.
The ZED SDK's depth block and the zedsrc pipeline are in ``test_sdk_depth``.
"""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from almond_axol.scene.types import DepthSourceSpec
from almond_axol.video import depth_specs, video_proc
from almond_axol.video.depth_frames import DepthMapReader, DepthMapWriter


class _Cam:
    def __init__(self, preview: bool = True, depth: bool = True) -> None:
        self.preview_ready = preview
        self.depth_ready = depth
        self.disconnected = False

    def disconnect(self) -> None:
        self.disconnected = True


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
    "depth": {"fps": 10, "mode": "NEURAL_LIGHT"},
}


def _opener(results: list[Any]):
    calls: list[dict] = []

    def fake(name: str, spec: dict, **kwargs: Any):
        calls.append(kwargs)
        return results.pop(0)

    return fake, calls


@pytest.fixture
def depth_ready():
    """A host whose zedsrc writes depth and whose depth model is ready."""
    with (
        patch("almond_axol.video.gst_zed.zedsrc_exports_depth", return_value=True),
        patch.object(depth_specs, "neural_depth_ready", return_value=True),
    ):
        yield


@pytest.mark.parametrize(
    ("resolution", "dims"),
    [("HD1200", (960, 600)), ("HD1080", (960, 540)), ("SVGA", (960, 600))],
)
def test_the_depth_map_size_follows_the_capture(
    depth_ready: None, resolution: str, dims: tuple[int, int]
) -> None:
    cam = _Cam()
    fake, calls = _opener([(cam, {})])
    with patch.object(video_proc, "_open_gst_camera", fake):
        opened = video_proc._open_camera_with_branches(
            "overhead",
            dict(SPEC, resolution=resolution, model="ZED_XM"),
            want_depth=True,
        )
    try:
        writer = calls[0]["depth"]["writer"]
        assert (writer.width, writer.height) == dims
        meta = opened.depth_meta
        assert meta["slot"] == "overhead" and meta["serial"] == 41
        assert meta["resolution"] == resolution and meta["model"] == "ZED_XM"
        assert meta["shm_name"] == opened.depth_writer.name
        assert (meta["width"], meta["height"], meta["fps"]) == (*dims, 10)
    finally:
        opened.depth_writer.close()


def test_a_failed_depth_map_keeps_the_preview(depth_ready: None) -> None:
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
    assert opened.depth_problem == depth_specs.NO_DEPTH_MAP
    # The first attempt's preview ring was released before the reopen.
    assert _PreviewWriter.closed == 1


def test_a_camera_that_never_streamed_is_not_reopened(depth_ready: None) -> None:
    fake, calls = _opener([None, None])
    with (
        patch.object(video_proc, "_open_gst_camera", fake),
        patch.object(video_proc, "_PREVIEW_FAST_FAIL_S", -1.0),
    ):
        assert (
            video_proc._open_camera_with_branches(
                "overhead", dict(SPEC, depth=None), want_depth=False
            )
            is None
        )
    assert len(calls) == 1


def test_mono_cameras_get_no_depth() -> None:
    fake, calls = _opener([])
    with patch.object(video_proc, "_open_gst_camera", fake):
        assert (
            video_proc._open_camera_with_branches(
                "left_arm", {"serial": 2, "depth": {}}, want_depth=True
            )
            is None
        )
    assert calls == []


class _Conn:
    def __init__(self) -> None:
        self.sent: list[Any] = []

    def send(self, msg: Any) -> None:
        self.sent.append(msg)

    def recv(self) -> Any:
        return None


def _relay_ready(**patches: Any) -> list[dict]:
    conn = _Conn()
    # The relay turns the garbage collector off for good, since it is a
    # process of its own. Here it runs in the test worker, which the tests
    # after this one share, so the collector goes back on.
    collecting = gc.isenabled()
    try:
        with (
            patch("almond_axol.utils.affinity.pin_relay", return_value=True),
            patch("almond_axol.utils.affinity.isolate_relay_cpu"),
            patch("almond_axol.utils.affinity.prioritize_capture_threads"),
        ):
            with patch.multiple(video_proc, **patches):
                video_proc._relay_main(conn, {"overhead": dict(SPEC)}, 30)
    finally:
        if collecting:
            gc.enable()
    ready = conn.sent[0]
    assert ready[0] == "ready" and len(ready) == 6
    return ready[5]


def test_relay_reports_its_depth_maps_in_the_ready_message() -> None:
    writer = DepthMapWriter("overhead", 960, 600)
    opened = video_proc._Opened(_Cam(), {})
    opened.depth_writer = writer
    opened.depth_meta = video_proc._depth_meta("overhead", SPEC, writer)
    (meta,) = _relay_ready(_open_camera_with_branches=lambda *a, **k: opened)
    assert meta["slot"] == "overhead" and meta["shm_name"].startswith("axdm_")
    assert meta["backend"] == "zed-sdk" and meta["depth_mode"] == "NEURAL_LIGHT"
    # The relay owns the writer and released it on the way out.
    with pytest.raises(FileNotFoundError):
        DepthMapReader(meta)


def test_relay_reports_why_a_camera_has_no_depth() -> None:
    opened = video_proc._Opened(_Cam(), {})
    opened.depth_problem = depth_specs.NO_DEPTH_MODEL
    (meta,) = _relay_ready(_open_camera_with_branches=lambda *a, **k: opened)
    assert meta == {
        "slot": "overhead",
        "serial": 41,
        "resolution": "HD1200",
        "error": depth_specs.NO_DEPTH_MODEL,
    }


def test_a_camera_opened_without_gstreamer_says_depth_needs_it() -> None:
    class SdkCam:
        left_view = right_view = object()

    (meta,) = _relay_ready(
        _open_camera_with_branches=lambda *a, **k: None,
        _open_gst_camera=lambda *a, **k: None,
        _open_sdk_camera=lambda *a, **k: SdkCam(),
    )
    assert meta["error"] == depth_specs.NO_GSTREAMER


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
        "shm_name": "axdm_x",
        "width": 960,
        "height": 600,
    }
    with patch.object(models, "SETTINGS_DIR", tmp_path):
        relay._attach_depth([meta])
    (spec,) = relay.depth_sources
    assert isinstance(spec, DepthSourceSpec)
    assert spec.kind == "depth-shm" and spec.slot == "left_arm"
    assert spec.serial == 41 and spec.calib_resolution == "HD1200"
    # No model given or enumerated: the 18 mm baseline says ZED X Nano.
    assert spec.model_name == "ZED X Nano"
    shm = spec.shm_meta
    assert shm["shm_name"] == "axdm_x"
    assert shm["mount_link"] == "left_wrist_camera_optical"
    assert shm["baseline_m"] == pytest.approx(0.0182)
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

    base = {"serial": 5, "resolution": "HD1200", "width": 960, "height": 600}
    with patch.object(models, "SETTINGS_DIR", tmp_path):
        (spec,) = depth_specs.depth_sources_from_meta(
            [dict(base, slot="overhead", model="ZED_XM")]
        )
        assert spec.model_name == "ZED X Mini"
        # No calibration file: the nominal baseline.
        assert spec.shm_meta["baseline_m"] == pytest.approx(0.05)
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


def test_the_sdk_fallback_opens_the_camera_without_depth() -> None:
    from almond_axol.video import zed_sdk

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
        assert video_proc._open_sdk_camera("overhead", SPEC) is not None
    assert made == [{}]
