"""The ZED SDK's depth for the scene: shared memory, zedsrc, the relay, the worker.

No camera is needed: the patched ``zedsrc`` is checked through the pipeline
string and the block layout it writes, the relay through fake camera openers,
and the worker through a :class:`DepthMapWriter` fed with rendered depth.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest

from almond_axol.cli.gst import build_zed
from almond_axol.constants import AxolModel, urdf_path
from almond_axol.nav.sim import TABLE_HEIGHT, tabletop_world
from almond_axol.scene.feed import BaseSample, FeedBatch, JointSample
from almond_axol.scene.posing import RobotPoser
from almond_axol.scene.sdk_depth import SdkDepth
from almond_axol.scene.sim import WorldRenderer, pinhole
from almond_axol.scene.types import DepthSourceSpec
from almond_axol.scene.worker import EngineOptions, SceneEngine
from almond_axol.video import depth_frames, depth_specs, video_proc
from almond_axol.video.depth_frames import (
    SDM_REJECTED,
    SDM_WAITING,
    SDM_WRITING,
    DepthMapReader,
    DepthMapWriter,
)
from almond_axol.video.gst_zed import ZedGstStereoCamera

PATCH = Path(build_zed.__file__).parent / "patches" / "zed-gstreamer-depth-shm.patch"
K = (300.0, 301.0, 31.5, 19.5)

# -- shared memory ---------------------------------------------------------------


@pytest.fixture
def writer():
    w = DepthMapWriter("overhead", 64, 40)
    yield w
    w.close()


def _map(seed: int, w: int = 64, h: int = 40) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    depth = rng.uniform(0.3, 4.0, (h, w)).astype(np.float32)
    rgb = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    return depth, rgb


def test_round_trip(writer: DepthMapWriter) -> None:
    reader = DepthMapReader(writer.meta)
    try:
        with pytest.raises(RuntimeError, match="no depth map yet"):
            reader.read_latest()
        assert reader.K is None and reader.baseline_m is None
        assert writer.state == SDM_WAITING
        for seed in range(3):
            depth, rgb = _map(seed)
            depth[0, :3] = (np.nan, np.inf, -np.inf)
            writer.publish(depth, rgb, 10.0 + seed, K, 0.05, compute_ms=7.5)
            got_depth, got_rgb, cap = reader.read_latest()
            expect = depth.copy()
            expect[0, :3] = 0.0
            np.testing.assert_array_equal(got_depth, expect)
            np.testing.assert_array_equal(got_rgb, rgb)
            assert cap == 10.0 + seed and reader.seq == seed + 1
        assert writer.state == SDM_WRITING
        assert reader.K == pytest.approx(K)
        assert reader.baseline_m == pytest.approx(0.05)
        assert reader.compute_ms == pytest.approx(7.5)
        assert reader.latest_seq() == writer.latest_seq() == 3
    finally:
        reader.close()


def test_meta_describes_the_block(writer: DepthMapWriter) -> None:
    meta = writer.meta
    assert meta["format"] == "depth" and meta["shm_name"] == writer.name
    assert (meta["width"], meta["height"]) == (64, 40)
    assert writer.name.startswith("axdm_") and len(writer.name) < 31


def test_reading_asks_the_camera_for_depth(writer: DepthMapWriter) -> None:
    reader = DepthMapReader(writer.meta)
    try:
        assert writer.demand_age() == float("inf")
        reader.request()
        assert writer.demand_age() < 1.0
    finally:
        reader.close()


def test_reader_sees_the_writer_close() -> None:
    w = DepthMapWriter("overhead", 8, 6)
    reader = DepthMapReader(w.meta)
    w.publish(*_map(1, 8, 6), 1.0, K)
    w.close()
    with pytest.raises(RuntimeError, match="closed"):
        reader.read_latest()
    reader.close()


def test_a_stereo_pair_block_is_not_a_depth_block() -> None:
    pair = depth_frames.StereoPairWriter("overhead", 8, 6)
    try:
        with pytest.raises(RuntimeError, match="not a depth map block"):
            DepthMapReader(pair.meta)
    finally:
        pair.close()


def test_publish_rejects_the_wrong_size(writer: DepthMapWriter) -> None:
    depth, rgb = _map(0, 32, 20)
    with pytest.raises(ValueError, match="64x40"):
        writer.publish(depth, rgb, 1.0, K)


def test_the_layout_matches_the_zedsrc_patch() -> None:
    # The C++ side writes this block: header and slot sizes, the magic and the
    # field offsets must agree with depth_frames.
    text = PATCH.read_text()
    assert depth_frames._SDM_HEADER.size == 64
    assert "#define AXOL_SDM_MAGIC 0x314D4453u" in text
    assert f"#define AXOL_SDM_VERSION {depth_frames._SDM_VERSION}u" in text
    header = re.search(r"struct AxolSdmHeader \{(.*?)\};", text, re.S).group(1)
    fields = re.findall(r"\+\s+(g\w+) (\w+)(?:\[(\d)\])?;", header)
    sizes = {"guint32": 4, "guint64": 8, "gdouble": 8, "gfloat": 4}
    offsets, at = {}, 0
    for kind, name, count in fields:
        offsets[name] = at
        at += sizes[kind] * int(count or 1)
    assert at == 64
    assert offsets["closed"] == depth_frames._SDM_OFF_CLOSED
    assert offsets["state"] == depth_frames._SDM_OFF_STATE
    assert offsets["seq"] == depth_frames._OFF_SEQ
    assert offsets["demand"] == depth_frames._OFF_DEMAND
    assert offsets["K"] == depth_frames._SDM_OFF_K
    slot = re.search(r"struct AxolSdmSlot \{(.*?)\};", text, re.S).group(1)
    fields = re.findall(r"\+\s+(g\w+) (\w+)(?:\[(\d)\])?;", slot)
    at = sum(sizes[kind] * int(count or 1) for kind, _n, count in fields)
    assert at == depth_frames._SDM_SLOT_HEAD == 64


def test_the_build_applies_the_depth_patch_last() -> None:
    assert build_zed._PATCHES[-1] == PATCH
    assert PATCH.exists()


# -- the depth model -------------------------------------------------------------


def test_the_depth_model_must_be_optimized(tmp_path: Path) -> None:
    ready = depth_specs.neural_depth_ready
    assert not ready("NEURAL_LIGHT", tmp_path)
    (tmp_path / "neural_depth_light_5.3.model2").write_bytes(b"m")
    (tmp_path / "neural_depth_5.3.model2").write_bytes(b"m")
    assert not ready("NEURAL_LIGHT", tmp_path)
    (tmp_path / ".neural_depth_light_5.3.model2_optimized-e3-1").write_bytes(b"o")
    assert ready("NEURAL_LIGHT", tmp_path)
    # NEURAL's own model is not optimized, only the light one.
    assert not ready("NEURAL", tmp_path)
    assert not ready("PERFORMANCE", tmp_path)
    assert not ready("NEURAL_LIGHT", tmp_path / "missing")


# -- specs and sources -------------------------------------------------------------


def test_apply_depth_specs_can_ask_for_the_sdk_depth() -> None:
    specs = {"overhead": {"stereo": True}, "left_arm": {}}
    depth_specs.apply_depth_specs(
        specs, ["overhead", "left_arm"], sdk_mode="NEURAL_LIGHT"
    )
    assert specs["overhead"]["depth"]["sdk"] == "NEURAL_LIGHT"
    assert "depth" not in specs["left_arm"]
    plain = {"overhead": {"stereo": True}}
    depth_specs.apply_depth_specs(plain, ["overhead"])
    assert "sdk" not in plain["overhead"]["depth"]


def test_a_depth_block_becomes_a_depth_shm_source(tmp_path: Path) -> None:
    w = DepthMapWriter("overhead", 640, 400)
    try:
        meta = dict(
            w.meta,
            serial=41,
            resolution="HD1200",
            fps=10,
            model="ZED_XM",
            rectified=True,
            depth_mode="NEURAL_LIGHT",
        )
        with patch("almond_axol.zed.models.read_stereo_calibration", return_value=None):
            (spec,) = depth_specs.depth_sources_from_meta([meta])
        assert spec.kind == "depth-shm" and spec.model_name == "ZED X Mini"
        assert spec.shm_meta["shm_name"] == w.name
        pair = dict(meta, format=None)
        with patch("almond_axol.zed.models.read_stereo_calibration", return_value=None):
            (spec2,) = depth_specs.depth_sources_from_meta([pair])
        assert spec2.kind == "stereo-shm"
    finally:
        w.close()


# -- zedsrc ----------------------------------------------------------------------


def _stereo(**kw: Any) -> ZedGstStereoCamera:
    base: dict[str, Any] = {
        "want_encoded": True,
        "encoded_eyes": [],
        "encoded_sbs": True,
    }
    base.update(kw)
    return ZedGstStereoCamera(7, "HD1200", 60, **base)


def test_the_camera_opens_with_the_sdk_depth(writer: DepthMapWriter) -> None:
    plain = _stereo()._pipeline_str()
    assert "stream-type=7 depth-mode=0 do-timestamp=false" in plain
    camera = _stereo(sdk_depth=writer, sdk_depth_fps=10)
    pipeline = camera._pipeline_str()
    assert (
        "stream-type=7 depth-mode=NEURAL_LIGHT depth-stabilization=0 "
        f"depth-shm={writer.name} depth-fps=10 do-timestamp=false"
    ) in pipeline
    # No stereo-pair branch: the camera writes the depth itself, and the
    # headset branches are unchanged.
    assert "depthvalve" not in pipeline
    assert (
        pipeline.split("! tee name=split", 1)[1]
        == plain.split("! tee name=split", 1)[1]
    )
    assert camera.has_sdk_depth and not camera.has_depth


def test_the_sdk_depth_is_checked() -> None:
    w = DepthMapWriter("overhead", 8, 6)
    try:
        with pytest.raises(ValueError, match="one of"):
            _stereo(sdk_depth=w, depth_sink=print, depth_dims=(8, 6))
        with pytest.raises(ValueError, match="mode"):
            _stereo(sdk_depth=w, sdk_depth_mode="ULTRA")
        with pytest.raises(ValueError, match="fps"):
            _stereo(sdk_depth=w, sdk_depth_fps=90)
    finally:
        w.close()


def test_check_sdk_depth_waits_for_the_first_map(writer: DepthMapWriter) -> None:
    camera = _stereo(sdk_depth=writer)
    camera._pipeline = object()
    with patch.object(ZedGstStereoCamera, "alive", True):
        camera._check_sdk_depth(timeout=0.05)
        assert camera.depth_ready is False
        # The check asked for depth, so the camera would start computing it.
        assert writer.demand_age() < 1.0
        writer.publish(*_map(0), 1.0, K)
        camera._check_sdk_depth(timeout=0.05)
    assert camera.depth_ready is True


def test_a_rejected_block_stops_the_wait_early(writer: DepthMapWriter) -> None:
    camera = _stereo(sdk_depth=writer)
    camera._pipeline = object()
    depth_frames._U32.pack_into(writer._shm.buf, depth_frames._SDM_OFF_STATE, 2)
    assert writer.state == SDM_REJECTED
    with patch.object(ZedGstStereoCamera, "alive", True):
        camera._check_sdk_depth(timeout=5.0)
    assert camera.depth_ready is False


# -- relay -------------------------------------------------------------------------


class _Cam:
    def __init__(self, depth: bool = True) -> None:
        self.depth_ready = depth
        self.disconnected = False

    def disconnect(self) -> None:
        self.disconnected = True


SPEC = {
    "serial": 41,
    "resolution": "HD1200",
    "stereo": True,
    "depth": {"dims": (640, 400), "fps": 10, "sdk": "NEURAL_LIGHT"},
}


def _opener(results: list[Any]):
    calls: list[dict] = []

    def fake(name: str, spec: dict, **kwargs: Any):
        calls.append(kwargs)
        return results.pop(0)

    return fake, calls


def test_relay_opens_the_camera_with_the_sdk_depth() -> None:
    cam = _Cam()
    fake, calls = _opener([(cam, {"overhead_sbs": cam})])
    with (
        patch.object(video_proc, "_open_gst_camera", fake),
        patch.object(video_proc, "_sdk_depth_mode", return_value="NEURAL_LIGHT"),
    ):
        opened = video_proc._open_camera_with_branches(
            "overhead", SPEC, want_depth=True
        )
    try:
        request = calls[0]["depth"]
        assert isinstance(request["writer"], DepthMapWriter)
        assert request["fps"] == 10 and request["mode"] == "NEURAL_LIGHT"
        assert video_proc._depth_kwargs(request) == {
            "sdk_depth": request["writer"],
            "sdk_depth_fps": 10,
            "sdk_depth_mode": "NEURAL_LIGHT",
        }
        meta = opened.depth_meta
        assert meta["format"] == "depth" and meta["rectified"] is True
        assert meta["backend"] == "zed-sdk" and meta["depth_mode"] == "NEURAL_LIGHT"
        assert (meta["width"], meta["height"], meta["fps"]) == (640, 400, 10)
    finally:
        opened.depth_writer.close()


def test_a_camera_without_sdk_depth_falls_back_to_the_stereo_pair() -> None:
    broken, good = _Cam(depth=False), _Cam(depth=True)
    fake, calls = _opener([(broken, {}), (good, {})])
    with (
        patch.object(video_proc, "_open_gst_camera", fake),
        patch.object(video_proc, "_sdk_depth_mode", return_value="NEURAL_LIGHT"),
    ):
        opened = video_proc._open_camera_with_branches(
            "overhead", SPEC, want_depth=True
        )
    try:
        assert broken.disconnected and opened.cam is good
        assert "writer" in calls[0]["depth"] and "sink" in calls[1]["depth"]
        assert opened.depth_meta["backend"] == "gst"
        assert "format" not in opened.depth_meta
    finally:
        opened.depth_writer.close()


def test_a_camera_that_fails_to_open_with_sdk_depth_is_retried_without() -> None:
    good = _Cam(depth=True)
    fake, calls = _opener([None, (good, {})])
    with (
        patch.object(video_proc, "_open_gst_camera", fake),
        patch.object(video_proc, "_sdk_depth_mode", return_value="NEURAL_LIGHT"),
        patch.object(video_proc, "_PREVIEW_FAST_FAIL_S", -1.0),
    ):
        opened = video_proc._open_camera_with_branches(
            "overhead", SPEC, want_depth=True
        )
    try:
        assert opened.cam is good and "sink" in calls[1]["depth"]
    finally:
        opened.depth_writer.close()


def test_the_relay_uses_the_sdk_depth_only_when_it_can() -> None:
    mode = video_proc._sdk_depth_mode
    plain = dict(SPEC, depth={"dims": (640, 400), "fps": 3})
    assert mode("overhead", plain) is None
    with (
        patch("almond_axol.video.gst_zed.zedsrc_exports_depth", return_value=False),
        patch.object(depth_specs, "neural_depth_ready", return_value=True),
    ):
        assert mode("overhead", SPEC) is None
    with (
        patch("almond_axol.video.gst_zed.zedsrc_exports_depth", return_value=True),
        patch.object(depth_specs, "neural_depth_ready", return_value=False),
    ):
        assert mode("overhead", SPEC) is None
    with (
        patch("almond_axol.video.gst_zed.zedsrc_exports_depth", return_value=True),
        patch.object(depth_specs, "neural_depth_ready", return_value=True),
    ):
        assert mode("overhead", SPEC) == "NEURAL_LIGHT"


# -- worker ------------------------------------------------------------------------


def test_sdk_depth_frames_are_cleaned_and_halved() -> None:
    depth = np.full((40, 64), 2.0, np.float32)
    depth[:, 32:] = 9.0  # past the range
    rgb = np.zeros((40, 64, 3), np.uint8)
    frame = SdkDepth(min_depth=0.3, max_depth=6.0, decimate=2).frame(
        "overhead", 1.0, depth, rgb, (100.0, 100.0, 31.5, 19.5)
    )
    assert (frame.w, frame.h) == (32, 20) and frame.rgb.shape == (20, 32, 3)
    assert frame.K == pytest.approx((50.0, 50.0, 15.5, 9.5))
    assert (frame.depth[:, 17:] == 0).all() and (frame.depth[2:-2, 2:14] == 2.0).all()


def test_the_worker_fuses_the_sdk_depth() -> None:
    poser = RobotPoser.from_urdf(urdf_path(AxolModel.MOBILE))
    world = WorldRenderer(tabletop_world())
    T_cam = poser.base_from("head_camera_left_optical", lift_raised=1.0)
    k = pinhole(640, 400, 100.0)
    depth, rgb = world.render(T_cam, k, 640, 400)
    w = DepthMapWriter("overhead", 640, 400)
    now = [100.0]
    try:
        spec = DepthSourceSpec(
            "overhead",
            1234,
            "ZED X Mini",
            "depth-shm",
            dict(w.meta, fps=10),
            "HD1200",
        )
        engine = SceneEngine(poser, EngineOptions(), lods=(0,), clock=lambda: now[0])
        engine.set_sources([spec])
        seq = 0
        for _ in range(30):
            joints, base = [], []
            for k10 in range(10):
                t = now[0] + k10 * 0.01
                seq += 1
                joints.append(JointSample(seq, t, np.zeros(8), np.zeros(8), 1.0))
                seq += 1
                base.append(BaseSample(seq, t, np.eye(4), "fixed", 0))
            now[0] += 0.1
            w.publish(depth, rgb, now[0] - 0.08, k)
            engine.feed(FeedBatch(tuple(joints), tuple(base)))
            engine.step()
            engine.take_updates()
        status = engine.status()
        assert status["backend"] == "zed-sdk"
        assert status["cameras"][0]["fps"] > 5
        assert abs(status["floor"]["offsetM"]) < 0.02
        origin = T_cam[:3, 3]
        hit = engine.pick(origin, np.array([0.85, 0.4, TABLE_HEIGHT]) - origin)
        assert hit is not None
        assert hit.point[2] == pytest.approx(TABLE_HEIGHT, abs=0.03)
        engine.close()
    finally:
        w.close()


# -- zed.depth-model -----------------------------------------------------------------


class _FakeSl:
    """pyzed.sl with the AI model calls the command uses."""

    class AI_MODELS:  # noqa: N801 - pyzed's spelling
        NEURAL_LIGHT_DEPTH = "light"
        NEURAL_DEPTH = "neural"

    class _Status:
        def __init__(self, optimized: bool) -> None:
            self.optimized = optimized

    def __init__(self, optimized: bool = False, result: str = "SUCCESS") -> None:
        self.optimized = optimized
        self.result = result
        self.calls: list[tuple[Any, int]] = []

    def check_ai_model_status(self, model: Any) -> Any:
        return self._Status(self.optimized)

    def optimize_ai_model(self, model: Any, gpu: int) -> str:
        self.calls.append((model, gpu))
        return f"ERROR_CODE.{self.result}"


def test_depth_model_optimizes_the_light_model() -> None:
    from almond_axol.cli.zed import depth_model

    sl = _FakeSl()
    with patch.object(depth_model, "neural_depth_ready", return_value=False):
        assert depth_model.optimize(sl=sl)
    assert sl.calls == [("light", 0)]


def test_depth_model_skips_a_ready_model() -> None:
    from almond_axol.cli.zed import depth_model

    sl = _FakeSl(optimized=True)
    with patch.object(depth_model, "neural_depth_ready", return_value=False):
        assert depth_model.optimize("NEURAL", sl=sl)
    assert sl.calls == []
    with patch.object(depth_model, "neural_depth_ready", return_value=True):
        assert depth_model.optimize(sl=object())


def test_depth_model_reports_failures(capsys: pytest.CaptureFixture[str]) -> None:
    from almond_axol.cli.zed import depth_model

    with patch.object(depth_model, "neural_depth_ready", return_value=False):
        assert not depth_model.optimize(sl=_FakeSl(result="NO_GPU_COMPATIBLE"))
        # This fake SDK has no NEURAL_PLUS model to optimize.
        assert not depth_model.optimize("NEURAL_PLUS", sl=_FakeSl())
    err = capsys.readouterr().err
    assert "NO_GPU_COMPATIBLE" in err
    assert "can't optimize the NEURAL_PLUS" in err


def test_depth_model_is_a_command() -> None:
    from almond_axol.cli import build_parser

    args = build_parser().parse_args(["zed.depth-model", "--mode", "NEURAL"])
    assert args.mode == "NEURAL"
    assert build_parser().parse_args(["zed.depth-model"]).mode == "NEURAL_LIGHT"
