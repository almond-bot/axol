"""The head camera's floor anchor: fit, correction, smoothing, limits."""

from __future__ import annotations

import math

import numpy as np
import pytest

from almond_axol.scene.floor import SETTLE_FITS, FloorAnchor, correction, fit_floor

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


@pytest.mark.parametrize("tilt", [0.0, 2.5, -3.0])
def test_any_pivot_puts_the_floor_on_zero(tilt: float) -> None:
    pts = _floor(-0.04, tilt)
    fit = fit_floor(pts, CAM_XY)
    assert fit is not None
    column = np.array([-0.2, 0.05, 0.49])
    T = correction(fit, CAM_XY, column)
    fixed = _apply(T, pts)
    assert abs(float(np.median(fixed[:, 2]))) < 0.004
    # The same tilt as about the camera's floor point, and the pivot
    # stays where it was but for the height.
    np.testing.assert_allclose(T[:3, :3], correction(fit, CAM_XY)[:3, :3])
    moved = _apply(T, column[None])[0]
    np.testing.assert_allclose(moved[:2], column[:2], atol=1e-12)


def _settle(anchor: FloorAnchor, z0: float, lift: float, seed: int = 0) -> None:
    """Fit ``z0`` until the anchor settles."""
    for k in range(SETTLE_FITS - anchor.fits):
        assert anchor.update(_floor(z0, seed=seed + k), CAM_XY, lift=lift)


def test_the_anchor_settles_then_holds_until_the_lift_moves() -> None:
    anchor = FloorAnchor()
    assert not anchor.active
    np.testing.assert_allclose(anchor.matrix(CAM_XY), np.eye(4))
    # From the first fit, the median of the fits so far.
    assert anchor.update(_floor(-0.09), CAM_XY, lift=0.75)
    assert anchor.active and not anchor.settled
    assert anchor.offset == pytest.approx(0.09, abs=0.005)
    # A stray fit while it settles barely moves it.
    assert anchor.update(_floor(-0.03, seed=99), CAM_XY, lift=0.75)
    assert anchor.update(_floor(-0.09, seed=98), CAM_XY, lift=0.75)
    assert anchor.offset == pytest.approx(0.09, abs=0.005)
    _settle(anchor, -0.09, 0.75, seed=1)
    assert anchor.settled
    held = anchor.matrix(CAM_XY)
    assert anchor.offset == pytest.approx(0.09, abs=0.003)
    # Settled: later fits leave it as it is, whatever they say.
    for seed in range(200, 210):
        assert not anchor.update(_floor(-0.06, 1.0, seed=seed), CAM_XY, lift=0.75)
    np.testing.assert_array_equal(anchor.matrix(CAM_XY), held)
    # A lift reading that creeps within LIFT_RESET of where it was fitted
    # keeps it.
    for lift in (0.755, 0.76, 0.765):
        anchor.update(_floor(-0.06, seed=7), CAM_XY, lift=lift)
    np.testing.assert_array_equal(anchor.matrix(CAM_XY), held)
    # The lift moved, with no floor in view: the correction stays as it
    # was (dropping it would move the camera 9 cm for those frames) ...
    assert not anchor.update(np.zeros((0, 3)), CAM_XY, lift=0.5)
    assert anchor.active and not anchor.settled
    np.testing.assert_array_equal(anchor.matrix(CAM_XY), held)
    # ... and so it does while the new fit settles ...
    for k in range(SETTLE_FITS - 1):
        assert anchor.update(_floor(-0.05, seed=50 + k), CAM_XY, lift=0.5)
    np.testing.assert_array_equal(anchor.matrix(CAM_XY), held)
    # ... which then replaces it at once.
    assert anchor.update(_floor(-0.05, seed=49), CAM_XY, lift=0.5)
    assert anchor.settled
    assert anchor.offset == pytest.approx(0.05, abs=0.003)
    anchor.reset()
    assert not anchor.active
    np.testing.assert_allclose(anchor.matrix(CAM_XY), np.eye(4))


def test_the_anchor_tilts_about_its_pivot() -> None:
    column = np.array([-0.3, 0.0, 0.49])
    anchor = FloorAnchor(column)
    _settle(anchor, -0.03, 0.5)
    for seed in range(SETTLE_FITS):
        anchor.update(_floor(-0.03, 2.0, seed=seed), CAM_XY, lift=0.9)
    T = anchor.matrix(CAM_XY)
    assert math.degrees(math.acos(T[2, 2])) == pytest.approx(2.0, abs=0.1)
    np.testing.assert_allclose(_apply(T, column[None])[0, :2], column[:2], atol=1e-12)
    fixed = _apply(T, _floor(-0.03, 2.0, seed=500))
    assert abs(float(np.median(fixed[:, 2]))) < 0.004
