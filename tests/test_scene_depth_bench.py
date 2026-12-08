"""The scene depth benchmark's offline maths (scripts/scene_depth_bench.py)."""

from __future__ import annotations

import numpy as np
import pytest

from scripts.scene_depth_bench import (
    depth_quality,
    fit_floor,
    gr3d_from_tegrastats,
    summarize,
)

K = (300.0, 300.0, 159.5, 99.5)


def _floor_depth(
    w: int = 320, h: int = 200, cam_h: float = 1.2, pitch_deg: float = 35.0
):
    """Depth of a flat floor seen by a camera ``cam_h`` up, pitched down."""
    fx, fy, cx, cy = K
    v, u = np.mgrid[0:h, 0:w].astype(np.float64)
    ray = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u)], axis=-1)
    p = np.radians(pitch_deg)
    # Camera y (down) and z (forward) in a world with z up.
    down = ray[..., 1] * np.cos(p) + ray[..., 2] * np.sin(p)
    with np.errstate(divide="ignore"):
        t = np.where(down > 1e-3, cam_h / down, 0.0)
    depth = (t * ray[..., 2]).astype(np.float32)
    depth[depth > 8] = 0
    return depth


def test_a_flat_floor_is_flat_and_nothing_is_below_it() -> None:
    q = depth_quality(_floor_depth(), K)
    assert q is not None
    assert q["floor_rms_mm"] < 1.0
    assert q["below_3cm_pct"] == 0.0
    assert q["fill_lower_half"] == 1.0


def test_points_below_the_floor_are_counted() -> None:
    depth = _floor_depth()
    # Push a block of the lower half 20% deeper: those points drop below it.
    depth[120:160, 100:200] *= 1.2
    q = depth_quality(depth, K)
    assert q is not None
    share = 40 * 100 / depth.size * 100
    assert q["below_10cm_pct"] == pytest.approx(share, rel=0.2)


def test_the_floor_faces_the_camera() -> None:
    from scripts.scene_depth_bench import back_project

    n, d = fit_floor(back_project(_floor_depth(), K))
    assert d == pytest.approx(1.2, abs=1e-3)
    assert n[1] < 0  # up is camera -y (image up) for a camera pitched down


def test_summary_counts_skipped_exposures() -> None:
    period = 1e9 / 60
    pts = [int(i * period) for i in range(200) if i not in (50, 51, 120)]
    src = [(1.0 + i / 60, p) for i, p in enumerate(pts)]
    enc = [(1.0 + i / 30 + 0.04, 1.0 + i / 30) for i in range(100)]
    out = summarize(
        src,
        enc,
        [0.05, 0.06],
        [30.0, 32.0],
        [40.0, 60.0],
        warm=0.0,
        seconds=4.0,
        cpu_pct=12.0,
    )
    assert out["src_missing_frames"] == 3
    assert out["src_gaps"] == 2
    assert out["enc_fps"] == pytest.approx(30, rel=0.01)
    assert out["enc_lat_ms_p50"] == pytest.approx(40, abs=0.5)
    assert out["depth_lat_ms_p50"] == pytest.approx(55, abs=0.5)
    assert out["compute_ms_p95"] == pytest.approx(31.9, abs=0.1)
    assert out["gr3d_pct_mean"] == 50.0


def test_gpu_load_is_read_from_tegrastats() -> None:
    lines = [
        (1.0, "RAM 1/2MB GR3D_FREQ 37% cpu@50C"),
        (2.0, "RAM 1/2MB GR3D_FREQ 12%@[1300] cpu@50C"),
        (9.0, "RAM 1/2MB GR3D_FREQ 99% cpu@50C"),
        (1.5, "no gpu field"),
        (3.0, "41, 9.87"),
    ]
    assert gr3d_from_tegrastats(lines, 0.0, 5.0) == [37.0, 12.0, 41.0]
