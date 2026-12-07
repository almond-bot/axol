"""Stereo depth: ZED calibration, rectification, backends, depth accuracy."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from almond_axol.nav.sim import tabletop_world
from almond_axol.scene import stereo
from almond_axol.scene.sim import WorldRenderer, pinhole
from almond_axol.scene.stereo import (
    Rectifier,
    SgbmBackend,
    StereoCalibration,
    StereoDepth,
    clean_depth,
    decimate_depth,
    disparity_range,
    make_backend,
    parse_zed_stereo,
    read_zed_stereo,
)
from almond_axol.serve.lidar_color import CalibrationError

CONF = """
[LEFT_CAM_FHD1200]
fx=740.0
fy=740.5
cx=959.5
cy=599.5
k1=-0.02
k2=0.004
p1=0.0001
p2=-0.0001
k3=-0.0005

[RIGHT_CAM_FHD1200]
fx=741.0
fy=741.5
cx=961.0
cy=601.0
k1=-0.021
k2=0.0041
p1=0.0
p2=0.0
k3=-0.0004

[STEREO]
Baseline=50.12
TY_FHD1200=0.21
TZ_FHD1200=-0.35
CV_FHD1200=0.0021
RX_FHD1200=-0.0012
RZ_FHD1200=0.0004
"""


def test_parse_zed_stereo_reads_baseline_offsets_and_rotation() -> None:
    baseline, R, T = parse_zed_stereo(CONF, "HD1200")
    assert baseline == pytest.approx(0.05012)
    expected, _ = cv2.Rodrigues(np.array([-0.0012, 0.0021, 0.0004]))
    np.testing.assert_allclose(R, expected)
    # (Baseline, TY, TZ) is the right lens in the left lens's frame, so
    # OpenCV's T (x_r = R x_l + T) is -R times it.
    np.testing.assert_allclose(T, -expected @ [0.05012, 0.00021, -0.00035])
    # Missing rotation keys (another resolution) are zero.
    _b, R2, T2 = parse_zed_stereo(CONF, "SVGA")
    np.testing.assert_allclose(R2, np.eye(3))
    np.testing.assert_allclose(T2, [-0.05012, 0, 0])
    # The SDK writes TY and TZ without a resolution suffix.
    bare = "[STEREO]\nBaseline=49.8\nTY=-0.09\nTZ=0.14\n"
    _b, R3, T3 = parse_zed_stereo(bare, "SVGA")
    np.testing.assert_allclose(T3, [-0.0498, 0.00009, -0.00014])
    with pytest.raises(CalibrationError, match="stereo"):
        parse_zed_stereo("[LEFT_CAM_FHD]\nfx=1\n", "HD1080")


def test_read_zed_stereo_combines_both_lenses(tmp_path: Path) -> None:
    (tmp_path / "SN42.conf").write_text(CONF)
    calib = read_zed_stereo(42, "HD1200", tmp_path)
    assert (calib.left.width, calib.left.height) == (1920, 1200)
    assert calib.right.fx == 741.0
    assert calib.baseline == pytest.approx(0.05012, abs=1e-5)
    with pytest.raises(CalibrationError, match="depth camera 7"):
        read_zed_stereo(7, "HD1200", tmp_path)


def test_an_ideal_pair_passes_through_rectification_unchanged() -> None:
    calib = StereoCalibration.ideal(320, 200, 160.0, 0.05)
    rect = Rectifier(calib, 320, 200)
    assert rect.identity
    assert rect.K == (160.0, 160.0, 159.5, 99.5)
    np.testing.assert_allclose(rect.left_from_rect, np.eye(4))
    img = np.random.default_rng(0).integers(0, 255, (200, 320), np.uint8)
    left, right = rect.rectify(img, img)
    assert left is img and right is img
    with pytest.raises(ValueError, match="320x200"):
        rect.rectify(img[:100], img[:100])


def test_a_real_calibration_rectifies_at_the_pair_size(tmp_path: Path) -> None:
    (tmp_path / "SN42.conf").write_text(CONF)
    calib = read_zed_stereo(42, "HD1200", tmp_path)
    rect = Rectifier(calib, 640, 400)
    assert not rect.identity
    fx, fy, cx, cy = rect.K
    # The lens scaled to a third of 1920x1200 (alpha=0 crops a little).
    assert 240 < fx < 280 and fx == fy
    assert 300 < cx < 340 and 180 < cy < 220
    R = rect.left_from_rect[:3, :3]
    np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-9)
    assert np.degrees(np.arccos((np.trace(R) - 1) / 2)) < 1.0
    color = np.zeros((400, 640, 3), np.uint8)
    gray = np.zeros((400, 640), np.uint8)
    left, right = rect.rectify(color, gray)
    assert left.shape == (400, 640, 3) and right.shape == (400, 640)


def test_disparity_range_reaches_the_minimum_depth() -> None:
    assert disparity_range(134.0, 0.05, 0.3) == 32
    assert disparity_range(134.0, 0.05, 0.1) == 80
    assert disparity_range(1000.0, 0.12, 0.01) == 256
    assert disparity_range(10.0, 0.05, 4.0) == 16


def _head_pose() -> np.ndarray:
    """A head camera 1.4 m up, looking forward and 30 degrees down."""
    c, s = np.cos(np.radians(30)), np.sin(np.radians(30))
    T = np.eye(4)
    T[:3, :3] = np.array([[0, -s, c], [-1, 0, 0], [0, -c, -s]])
    T[:3, 3] = [0.2, 0.0, 1.4]
    return T


def _sim_pair(width: int = 640, height: int = 400) -> tuple[np.ndarray, ...]:
    """``(depth, left RGB, right GRAY, K)`` of the tabletop, 5 cm baseline."""
    K = pinhole(width, height, 100.0)
    T = _head_pose()
    renderer = WorldRenderer(tabletop_world())
    depth, left = renderer.render(T, K, width, height)
    shift = np.eye(4)
    shift[0, 3] = 0.05
    _d, right = renderer.render(T @ shift, K, width, height)
    return depth, left, cv2.cvtColor(right, cv2.COLOR_RGB2GRAY), K


@pytest.mark.parametrize(("scale", "rel"), [(0.5, 0.05), (1.0, 0.03)])
def test_sgbm_depth_matches_the_rendered_scene(scale: float, rel: float) -> None:
    _truth, left, right, K = _sim_pair()
    calib = StereoCalibration.ideal(640, 400, K[0], 0.05)
    sd = StereoDepth(calib, 640, 400, scale=scale, min_depth=0.3, backend="sgbm")
    assert sd.backend.name == "sgbm"
    frame = sd.frame("overhead", 12.5, left, right)
    w, h = int(640 * scale), int(400 * scale)
    assert (frame.w, frame.h) == (w, h) and frame.depth.shape == (h, w)
    assert frame.rgb.shape == (h, w, 3) and frame.t == 12.5
    assert frame.K[0] == pytest.approx(K[0] * scale)
    truth, _rgb = WorldRenderer(tabletop_world()).render(_head_pose(), frame.K, w, h)
    both = (frame.depth > 0) & (truth > 0)
    assert both.mean() > 0.75
    err = (frame.depth - truth)[both] / truth[both]
    assert abs(float(np.median(err))) < 0.01  # unbiased
    assert float(np.median(np.abs(err))) < rel


def test_a_failing_backend_falls_back_to_sgbm(monkeypatch: pytest.MonkeyPatch) -> None:
    class Broken:
        name = "vpi"

        def disparity(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
            raise RuntimeError("no VIC")

    truth, left, right, K = _sim_pair(320, 200)
    calib = StereoCalibration.ideal(320, 200, K[0], 0.05)
    sd = StereoDepth(calib, 320, 200, scale=1.0, backend="sgbm")
    sd.backend = Broken()
    depth, _rgb = sd.compute(left, right)
    assert isinstance(sd.backend, SgbmBackend)
    assert (depth > 0).mean() > 0.5


def test_make_backend_prefers_vpi_only_when_it_works(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(stereo, "vpi_available", lambda: False)
    assert make_backend(64).name == "sgbm"
    monkeypatch.setattr(stereo, "vpi_available", lambda: True)

    class Exploding:
        def __init__(self, *a: object, **k: object) -> None:
            raise RuntimeError("bad driver")

    monkeypatch.setattr(stereo, "VpiBackend", Exploding)
    assert make_backend(64).name == "sgbm"
    assert make_backend(64, prefer="sgbm").name == "sgbm"


def test_clean_depth_drops_edge_pixels_and_specks() -> None:
    depth = np.full((400, 640), 2.0, np.float32)
    depth[:, 320:] = 1.0  # a step from 2 m to 1 m
    depth[100:104, 100:104] = 0.7  # a 16-pixel speck
    out = clean_depth(depth)
    # The column on each side of the step goes; the rest stays.
    assert (out[:, 319:321] == 0).all()
    assert (out[200, 310:318] == 2.0).all() and (out[200, 323:330] == 1.0).all()
    assert (out[100:104, 100:104] == 0).all()
    assert (out > 0).mean() > 0.95
    assert depth[100, 100] == 0.7  # the input is left alone


def test_decimate_depth_keeps_only_blocks_that_agree() -> None:
    depth = np.array(
        [[1.0, 1.0, 2.0, 1.0], [1.0, 1.02, 2.0, 2.0], [0.0, 1.0, 3.0, 3.0]],
        np.float32,
    )
    out = decimate_depth(depth)
    assert out.shape == (1, 2)
    assert out[0, 0] == pytest.approx(1.005)
    assert out[0, 1] == 0.0  # 1 m and 2 m in one block: an edge


def test_a_full_size_match_can_return_half_size_depth() -> None:
    _truth, left, right, K = _sim_pair()
    calib = StereoCalibration.ideal(640, 400, K[0], 0.05)
    sd = StereoDepth(calib, 640, 400, scale=1.0, backend="sgbm", decimate=2)
    frame = sd.frame("overhead", 1.0, left, right)
    assert (frame.w, frame.h) == (320, 200) and frame.rgb.shape == (200, 320, 3)
    assert frame.K[0] == pytest.approx(K[0] / 2)
    truth, _rgb = WorldRenderer(tabletop_world()).render(
        _head_pose(), frame.K, 320, 200
    )
    both = (frame.depth > 0) & (truth > 0)
    assert both.mean() > 0.6
    err = (frame.depth - truth)[both] / truth[both]
    assert abs(float(np.median(err))) < 0.01
    assert float(np.percentile(np.abs(err), 90)) < 0.05
