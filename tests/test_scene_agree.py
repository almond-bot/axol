"""Lining the wrist cameras up with the head camera (almond_axol/scene/agree.py)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from almond_axol.constants import AxolModel, urdf_path
from almond_axol.scene import agree
from almond_axol.scene.agree import Agreement, line_up
from almond_axol.scene.posing import RobotPoser
from almond_axol.scene.sim import sim_spec
from almond_axol.scene.worker import SceneEngine

K = (300.0, 300.0, 160.0, 100.0)
SHAPE = (200, 320)


def _pose(xyz, rpy_deg) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("xyz", rpy_deg, degrees=True).as_matrix()
    T[:3, 3] = xyz
    return T


def _boxes(T: np.ndarray, *, corner: bool = True) -> np.ndarray:
    """Depth of a floor (z = 0), and with ``corner`` a box standing on it."""
    h, w = SHAPE
    v, u = np.mgrid[0:h, 0:w]
    rays = np.stack([(u - K[2]) / K[0], (v - K[3]) / K[1], np.ones(SHAPE)], -1)
    d = rays @ T[:3, :3].T
    o = T[:3, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(d[..., 2] < 0, -o[2] / d[..., 2], np.inf)
        if corner:
            lo, hi = np.array([-0.15, -0.12, 0.0]), np.array([0.15, 0.12, 0.2])
            a, b = (lo - o) / d, (hi - o) / d
            near = np.minimum(a, b).max(-1)
            far = np.maximum(a, b).min(-1)
            t = np.where((near < far) & (near > 0), np.minimum(near, t), t)
    return np.where(np.isfinite(t) & (t < 3), t, 0.0).astype(np.float32)


HEAD = _pose((-0.6, 0.0, 0.9), (-145.0, 0.0, -90.0))
WRIST = _pose((-0.3, 0.3, 0.5), (-150.0, 10.0, -120.0))
OFF = _pose((0.012, -0.008, 0.015), (0.3, -0.4, 0.2))


def _agreement(T_wrist: np.ndarray, off: np.ndarray, **kw) -> Agreement:
    """The head and a wrist camera at ``T_wrist`` that is believed to be at
    ``T_wrist @ inv(off)``, so its right correction is ``off``."""
    a = Agreement("overhead")
    _see(a, 0.0, T_wrist, off, **kw)
    return a


def _see(a: Agreement, t: float, T_wrist, off, **kw) -> np.ndarray:
    believed = T_wrist @ np.linalg.inv(off)
    a.see("overhead", t, _boxes(HEAD, **kw), K, HEAD, HEAD)
    a.see("left_arm", t, _boxes(T_wrist, **kw), K, believed, believed)
    return believed


def _off_by(C: np.ndarray | None, off: np.ndarray) -> np.ndarray:
    """How far (scene x, y, z) the box is drawn from where it stands."""
    C = np.eye(4) if C is None else C
    box = np.array([-0.1, 0.0, 0.1, 1.0])
    return (WRIST @ np.linalg.inv(off) @ C @ np.linalg.inv(WRIST) @ box - box)[:3]


def test_the_scene_is_in_view() -> None:
    for T in (HEAD, WRIST):
        depth = _boxes(T)
        assert (depth > 0).mean() > 0.6


def test_a_wrist_view_two_centimetres_off_is_put_on_the_heads() -> None:
    a = _agreement(WRIST, OFF)
    believed = WRIST @ np.linalg.inv(OFF)
    assert a.correction("left_arm", believed) is None
    # Farther than NEAR_M from no correction: used once it shows twice.
    assert a.step()
    assert a.correction("left_arm", believed) is None
    assert not a.step()  # nothing new to fit
    _see(a, 0.2, WRIST, OFF)
    assert a.step()
    C = a.correction("left_arm", believed)
    was, now = _off_by(None, OFF), _off_by(C, OFF)
    assert abs(was[0]) > 0.009 and abs(was[2]) > 0.009
    assert abs(now[0]) < 0.001 and abs(now[2]) < 0.001
    # The head camera is square to the box, so neither view shows how far to
    # the side it is, and the fit doesn't make that up.
    assert now[1] == pytest.approx(was[1], abs=0.002)
    fit = a.status("left_arm")
    assert fit["afterMm"] < 2 < fit["beforeMm"]


def test_a_bare_floor_moves_a_camera_only_up_or_down() -> None:
    # A floor says nothing about where along it the camera is.
    depth_w, depth_h = _boxes(WRIST, corner=False), _boxes(HEAD, corner=False)
    believed = _pose((0.02, 0.01, 0.015), (0, 0, 0)) @ WRIST
    fit = line_up(
        agree.grid_points(depth_w, K, agree.WRIST_RANGE_M, 5000),
        believed,
        agree.grid_points(depth_h, K, agree.HEAD_RANGE_M, 30000),
        HEAD,
    )
    assert fit is not None
    middle = np.array([0.0, 0.0, 0.5, 1.0])
    moved = (believed @ fit.C @ middle - believed @ middle)[:3]
    assert moved[2] == pytest.approx(-0.015, abs=0.002)
    assert np.linalg.norm(moved[:2]) < 0.003


def test_views_too_far_apart_or_with_no_overlap_are_left_alone() -> None:
    far = _pose((0.0, 0.0, 0.09), (0, 0, 0))
    a = _agreement(WRIST, np.linalg.inv(WRIST) @ far @ WRIST)
    a.step()
    assert a.status("left_arm") is None
    away = _pose((5.0, 5.0, 0.0), (0, 0, 0)) @ WRIST
    a = Agreement("overhead")
    a.see("overhead", 0.0, _boxes(HEAD), K, HEAD, HEAD)
    a.see("left_arm", 0.0, _boxes(WRIST), K, away, away)
    assert a.step() and a.status("left_arm") is None


def test_a_correction_fades_as_the_arm_moves_away() -> None:
    a = _agreement(WRIST, OFF)
    a.step()
    believed = _see(a, 0.2, WRIST, OFF)
    a.step()

    def share(dx: float) -> float:
        C = a.correction("left_arm", believed @ _pose((dx, 0, 0), (0, 0, 0)))
        return 0.0 if C is None else float(np.linalg.norm(C[:3, 3]))

    whole = share(0.0)
    assert whole > 0.01
    assert share(agree.HOLD_M * 0.9) == pytest.approx(whole)
    assert 0.3 * whole < share(agree.HOLD_M * 1.5) < 0.7 * whole
    assert share(agree.HOLD_M * 2.1) == 0.0


def test_one_odd_fit_does_not_move_the_picture() -> None:
    a = _agreement(WRIST, OFF)
    a.step()
    believed = _see(a, 0.2, WRIST, OFF)
    a.step()
    steady = a.correction("left_arm", believed)
    # One frame that shows something else, then the same as before.
    odd = _pose((-0.02, 0.01, -0.01), (0, 0, 0))
    a.see("overhead", 0.4, _boxes(HEAD), K, HEAD, HEAD)
    a.see("left_arm", 0.4, _boxes(believed @ odd), K, believed, believed)
    a.step()
    np.testing.assert_allclose(a.correction("left_arm", believed), steady)


def test_without_a_head_camera_or_after_it_goes_nothing_is_corrected() -> None:
    a = Agreement("overhead")
    a.see("left_arm", 0.0, _boxes(WRIST), K, WRIST, WRIST)
    assert not a.step()
    a = _agreement(WRIST, OFF)
    a.step()
    believed = _see(a, 0.2, WRIST, OFF)
    a.step()
    assert a.correction("left_arm", believed) is not None
    a.forget("left_arm")
    assert a.correction("left_arm", believed) is None


def test_a_real_wrist_camera_is_drawn_where_the_head_camera_sees_things() -> None:
    engine = SceneEngine(RobotPoser.from_urdf(urdf_path(AxolModel.MOBILE)))
    engine.set_sources([sim_spec("overhead", world="tabletop")])
    believed = WRIST @ np.linalg.inv(OFF)

    def show(slot: str, t: float, T: np.ndarray, seen: np.ndarray, kind="depth-shm"):
        cam = SimpleNamespace(
            spec=SimpleNamespace(kind=kind), slot=slot, speed=(0.0, 0.0)
        )
        frame = SimpleNamespace(t=t, K=K)
        return engine._lined_up(cam, frame, _boxes(seen), T, T)

    for t in (0.0, 0.2):
        np.testing.assert_array_equal(show("overhead", t, HEAD, HEAD), HEAD)
        np.testing.assert_array_equal(show("left_arm", t, believed, WRIST), believed)
        assert engine.agreement.step()
    # No thread of its own while the caller steps the engine.
    assert engine._agree_thread is None
    shown = show("left_arm", 0.4, believed, WRIST)
    box = np.array([-0.1, 0.0, 0.1, 1.0])
    off = (shown @ np.linalg.inv(WRIST) @ box - box)[:3]
    assert abs(off[0]) < 0.001 and abs(off[2]) < 0.001
    assert engine.agreement.status("left_arm")["movedMm"] > 9
    # A simulated camera is exactly where the model puts it.
    np.testing.assert_array_equal(
        show("left_arm", 0.6, believed, WRIST, kind="sim"), believed
    )
    engine.set_sources([])
    engine.close()
