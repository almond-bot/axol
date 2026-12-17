"""A ZED camera's factory lens calibration (``scene/zed_lens``)."""

from __future__ import annotations

from pathlib import Path

import pytest

from almond_axol.scene.zed_lens import (
    CalibrationError,
    CameraIntrinsics,
    max_valid_r2,
    read_zed_intrinsics,
)


def test_a_folding_lens_has_a_valid_range() -> None:
    # Strong barrel distortion folds back past r ~ 0.6 (r^2 = 1/3).
    dist = (-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    assert max_valid_r2(dist) == pytest.approx(1 / 3, abs=1e-2)


def test_intrinsics_scale_with_the_image() -> None:
    full = CameraIntrinsics(1920, 1200, 740.0, 740.0, 959.5, 599.5)
    small = full.scaled(640, 400)
    assert (small.width, small.height) == (640, 400)
    assert small.fx == pytest.approx(740 / 3)
    # The image centre stays the image centre.
    assert small.cx == pytest.approx(319.5)
    assert small.cy == pytest.approx(199.5)


def test_zed_calibration_file(tmp_path: Path) -> None:
    (tmp_path / "SN123.conf").write_text(
        "[LEFT_CAM_FHD1200]\nfx=740.5\nfy=741.0\ncx=960.1\ncy=598.2\n"
        "k1=-0.05\nk2=0.01\np1=0.0001\np2=-0.0002\nk3=-0.001\n\n"
        "[LEFT_CAM_SVGA]\nfx = 370.2\nfy = 370.4\ncx = 480.0\ncy = 299.0\n"
    )
    lens = read_zed_intrinsics(123, "HD1200", directory=tmp_path)
    assert (lens.width, lens.height, lens.fx, lens.cy) == (1920, 1200, 740.5, 598.2)
    assert lens.dist[:5] == (-0.05, 0.01, 0.0001, -0.0002, -0.001)
    svga = read_zed_intrinsics(123, "SVGA", directory=tmp_path)
    assert (svga.width, svga.fx, svga.dist) == (960, 370.2, (0.0,) * 8)
    with pytest.raises(CalibrationError, match="HD1080"):
        read_zed_intrinsics(123, "HD1080", directory=tmp_path)
    # The SDK keeps each eye's distortion in its own section.
    (tmp_path / "SN124.conf").write_text(
        "[LEFT_CAM_SVGA]\nfx=367.5\nfy=367.4\ncx=473.5\ncy=303.5\n\n"
        "[RIGHT_CAM_SVGA]\nfx=368.8\nfy=368.7\ncx=465.4\ncy=307.2\n\n"
        "[LEFT_DISTO]\nk1=0.109\nk2=0.063\nk3=-0.039\nk4=0.117\nk5=0.114\n"
        "k6=-0.053\np1=-0.0002\np2=-0.00016\n\n"
        "[RIGHT_DISTO]\nk1=0.026\nk2=0.019\nk3=-0.008\nk4=0.044\nk5=0.050\n"
        "k6=-0.015\np1=-0.0001\np2=-0.0001\n"
    )
    left = read_zed_intrinsics(124, "SVGA", "left", tmp_path)
    assert left.dist == (0.109, 0.063, -0.0002, -0.00016, -0.039, 0.117, 0.114, -0.053)
    right = read_zed_intrinsics(124, "SVGA", "right", tmp_path)
    assert right.dist[0] == 0.026 and right.fx == 368.8
    with pytest.raises(CalibrationError, match="No calibration file"):
        read_zed_intrinsics(999, "HD1200", directory=tmp_path)
