"""The head camera's floor anchor: fit, correction, smoothing, limits."""

from __future__ import annotations

import math

import numpy as np
import pytest

from almond_axol.scene.floor import FloorAnchor, correction, fit_floor

CAM_XY = np.array([0.2, 0.0])


def _floor(z0: float, tilt_deg: float = 0.0, n: int = 8000, seed: int = 0):
    """Points on a floor at height ``z0`` under the camera, tilted about y."""
    rng = np.random.default_rng(seed)
    xy = rng.uniform([0.5, -1.0], [2.5, 1.0], size=(n, 2))
    slope = math.tan(math.radians(tilt_deg))
    z = z0 + slope * (xy[:, 0] - CAM_XY[0]) + rng.normal(0, 0.004, n)
    return np.c_[xy, z]


def _apply(T: np.ndarray, p: np.ndarray) -> np.ndarray:
    return p @ T[:3, :3].T + T[:3, 3]


@pytest.mark.parametrize(("z0", "tilt"), [(-0.09, 0.0), (0.05, 2.0), (-0.12, -3.0)])
def test_the_correction_puts_the_floor_on_zero(z0: float, tilt: float) -> None:
    pts = _floor(z0, tilt)
    fit = fit_floor(pts, CAM_XY)
    assert fit is not None
    assert fit.height == pytest.approx(z0, abs=0.005)
    fixed = _apply(correction(fit, CAM_XY), pts)
    assert abs(float(np.median(fixed[:, 2]))) < 0.004
    assert float(np.percentile(np.abs(fixed[:, 2]), 95)) < 0.012


def test_a_table_or_too_few_points_is_not_the_floor() -> None:
    assert fit_floor(_floor(0.45), CAM_XY) is None  # out of the search band
    assert fit_floor(_floor(-0.09, n=500), CAM_XY) is None
    steep = _floor(0.0, tilt_deg=15.0)
    fit = fit_floor(steep, CAM_XY)
    assert fit is None or math.degrees(math.acos(fit.normal[2])) <= 6.0


def test_the_anchor_smooths_and_restarts_when_the_lift_moves() -> None:
    anchor = FloorAnchor()
    assert not anchor.active
    np.testing.assert_allclose(anchor.matrix(CAM_XY), np.eye(4))
    assert anchor.update(_floor(-0.09), CAM_XY, lift=0.75)
    assert anchor.offset == pytest.approx(0.09, abs=0.005)
    # The first fits are averaged ...
    for seed in range(1, 20):
        assert anchor.update(_floor(-0.09, seed=seed), CAM_XY, lift=0.75)
    assert anchor.offset == pytest.approx(0.09, abs=0.003)
    # ... and once settled, a stray fit barely moves it.
    assert anchor.update(_floor(-0.03, seed=40), CAM_XY, lift=0.75)
    assert 0.086 < anchor.offset < 0.09
    # No floor in view: the correction is kept.
    assert not anchor.update(_floor(0.6), CAM_XY, lift=0.75)
    assert anchor.active
    fixed = _apply(anchor.matrix(CAM_XY), _floor(-0.09))
    assert abs(float(np.median(fixed[:, 2]))) < 0.03
    # The lift moved, with no floor in view: the correction stays as it
    # was (dropping it would move the camera 9 cm for those frames) ...
    before = anchor.offset
    anchor.update(np.zeros((0, 3)), CAM_XY, lift=0.5)
    assert anchor.active and anchor.offset == before
    fixed = _apply(anchor.matrix(CAM_XY), _floor(-0.09))
    assert abs(float(np.median(fixed[:, 2]))) < 0.03
    # ... and the first fit at the new height replaces it.
    assert anchor.update(_floor(-0.05, seed=50), CAM_XY, lift=0.5)
    assert anchor.offset == pytest.approx(0.05, abs=0.005)
    anchor.reset()
    assert not anchor.active
    np.testing.assert_allclose(anchor.matrix(CAM_XY), np.eye(4))
