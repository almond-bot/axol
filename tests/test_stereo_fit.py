"""The head camera's measured eye-to-eye calibration (zed/stereo_fit.py)."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from almond_axol.zed import stereo_fit as sf

_D = np.array([0.109, 0.063, -2e-4, -1.6e-4, -0.039, 0.117, 0.1135, -0.0526])
LEFT = sf.Eye(np.array([[735.0, 0, 947], [0, 734.8, 607], [0, 0, 1]]), _D)
RIGHT = sf.Eye(np.array([[737.5, 0, 931], [0, 737.5, 614], [0, 0, 1]]), _D * 0.4)
STEREO = np.eye(4)
STEREO[:3, 3] = [0.0498, -9e-5, 1.4e-4]
TRUE = sf.Correction(np.radians([0.014, -0.046, 0.016]), 0.00105)
ACROSS, DOWN, SQUARE = 8, 6, 0.03


def _frames(seed: int, truth: sf.Correction, n: int = 24) -> list[dict]:
    """Corners a real pair (the factory's plus ``truth``) sees, as a
    calibration package keeps them."""
    rng = np.random.default_rng(seed)
    ids = np.arange((ACROSS - 1) * (DOWN - 1))
    board = np.c_[ids % (ACROSS - 1), ids // (ACROSS - 1), 0 * ids] * SQUARE
    turned = STEREO[:3, :3] @ Rotation.from_rotvec(truth.turn).as_matrix()
    k = RIGHT.k.copy()
    k[0, 0] *= 1 + truth.focal
    out = []
    for i in range(n):
        R = Rotation.from_euler("xyz", rng.uniform(-30, 30, 3), degrees=True)
        z = rng.uniform(0.3, 0.7)
        at = np.array([rng.uniform(-0.5, 0.5) * z, rng.uniform(-0.3, 0.3) * z, z])
        points = (board - board.mean(axis=0)) @ R.as_matrix().T + at
        for camera, p, kk, d in (
            ("head_left", points, LEFT.k, LEFT.d),
            ("head_right", (points - STEREO[:3, 3]) @ turned, k, RIGHT.d),
        ):
            px = cv2.projectPoints(p, np.zeros(3), np.zeros(3), kk, d)[0][:, 0]
            px = px + rng.normal(0, 0.1, px.shape)
            out.append(
                {
                    "camera": camera,
                    "stamp_ns": i * 10**9,
                    "ids": ids.tolist(),
                    "pixels": px.tolist(),
                }
            )
    return out


PAIR = sf.Pair(123, LEFT, RIGHT, STEREO)


@pytest.fixture(scope="module")
def result() -> sf.Result:
    return sf.measure_corners(PAIR, _frames(1, TRUE), _frames(2, TRUE), ACROSS, SQUARE)


def test_the_turn_and_focal_length_come_back(result: sf.Result) -> None:
    np.testing.assert_allclose(
        np.degrees(result.correction.turn), np.degrees(TRUE.turn), atol=0.01
    )
    assert result.correction.focal == pytest.approx(TRUE.focal, abs=2e-4)
    # The factory's pair reads about 1% too far at the board; corrected, not.
    assert result.before.distance_error > 0.007
    assert abs(result.after.distance_error) < 0.001


def test_recordings_that_disagree_are_refused() -> None:
    other = sf.Correction(-3 * TRUE.turn, -TRUE.focal)
    with pytest.raises(sf.StereoFitError, match="don't agree"):
        sf.measure_corners(PAIR, _frames(1, TRUE), _frames(2, other), ACROSS, SQUARE)


def test_too_few_views_and_a_damaged_camera_are_refused() -> None:
    views = sf.pair_views(_frames(1, TRUE), ACROSS, SQUARE)
    with pytest.raises(sf.StereoFitError, match="Only 3 moments"):
        sf.fit(views[:3], LEFT, RIGHT, STEREO)
    bent = sf.Correction(np.radians([0.0, 1.0, 0.0]), 0.0)
    views = sf.pair_views(_frames(1, bent), ACROSS, SQUARE)
    with pytest.raises(sf.StereoFitError, match="damage"):
        sf.fit(views, LEFT, RIGHT, STEREO)


def test_views_of_different_moments_dont_pair() -> None:
    frames = _frames(1, TRUE, 2)
    for f in frames:
        if f["camera"] == "head_right":
            f["stamp_ns"] += 5_000_000
    assert sf.pair_views(frames, ACROSS, SQUARE) == []


def test_the_sdk_file_holds_the_corrected_pair(
    tmp_path: Path, result: sf.Result
) -> None:
    path = sf.save(PAIR, result, directory=tmp_path, factory_dir=tmp_path)
    assert path.read_text().splitlines()[2] == "Size: [ 1920, 1200 ]"
    fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    k = fs.getNode("K_RIGHT").mat()
    assert k[0, 0] == pytest.approx(737.5 * (1 + result.correction.focal))
    assert k[1, 1] == pytest.approx(737.5)
    # R is a rotation vector and T is in millimetres, left to right.
    assert fs.getNode("R").mat().shape == (3, 1)
    assert fs.getNode("T").mat()[0, 0] == pytest.approx(-49.8, abs=0.01)


def test_it_is_used_only_for_its_camera_size_and_factory_file(
    tmp_path: Path, result: sf.Result
) -> None:
    factory = tmp_path / "SN123.conf"
    factory.write_text("[STEREO]\nBaseline=49.8\n")
    out = tmp_path / "fitted"
    where = {"directory": out, "factory_dir": tmp_path}
    path = sf.save(PAIR, result, **where)
    assert sf.calibration_file(123, "HD1200", **where) == path
    assert sf.calibration_file(123, "SVGA", **where) is None
    assert sf.calibration_file(124, "HD1200", **where) is None
    factory.write_text("[STEREO]\nBaseline=50.1\n")
    assert sf.calibration_file(123, "HD1200", **where) is None
    assert sf.remove(123, out) and not sf.remove(123, out)


def test_a_finished_calibration_gives_the_same_correction(
    tmp_path: Path, result: sf.Result
) -> None:
    def lens(eye: sf.Eye) -> dict:
        k = eye.k
        return {
            "width": 1920, "height": 1200, "fx": k[0, 0], "fy": k[1, 1],
            "cx": k[0, 2], "cy": k[1, 2], "d": eye.d.tolist(),
        }  # fmt: skip

    package = {
        "intrinsics": {"head_left": lens(LEFT), "head_right": lens(RIGHT)},
        "identity": {"board": {"squares": [ACROSS, DOWN], "square_mm": 30.0}},
        "transforms": {
            "calibrated": [{"child": "head_camera_left_optical", "camera_serial": 123}],
            "verified_factory": [
                {
                    "child": "head_camera_right_optical",
                    "translation_m": STEREO[:3, 3].tolist(),
                    "rotation_xyzw": [0.0, 0.0, 0.0, 1.0],
                }
            ],
        },
    }
    with pytest.raises(sf.StereoFitError, match="no calibration"):
        sf.measure_package(tmp_path)
    (tmp_path / "package.json").write_text(json.dumps(package))
    for name, seed in (("A", 1), ("B", 2)):
        (tmp_path / f"corners_{name}.json").write_text(
            json.dumps({"frames": _frames(seed, TRUE)})
        )
    pair, again = sf.measure_package(tmp_path)
    assert pair.serial == 123
    np.testing.assert_allclose(again.correction.turn, result.correction.turn, atol=1e-9)


def test_the_camera_opens_with_it_when_it_gives_depth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from almond_axol.video.gst_zed import ZedGstStereoCamera

    monkeypatch.setattr(sf, "calibration_file", lambda *_: tmp_path / "SN123.yml")
    camera = ZedGstStereoCamera.__new__(ZedGstStereoCamera)
    camera.serial, camera.resolution, camera._sdk_depth = 123, "HD1200", None
    assert camera._stereo_props() == ""
    camera._sdk_depth = object()
    props = camera._stereo_props()
    assert f'opencv-calibration-file="{tmp_path}/SN123.yml"' in props
    assert "camera-disable-self-calib=true" in props
    monkeypatch.setattr(sf, "calibration_file", lambda *_: None)
    assert camera._stereo_props() == ""
