"""Coloring the live lidar scan with the overhead camera (``serve/lidar_color``)."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from almond_axol.constants import AxolModel, urdf_path
from almond_axol.lidar.config import LidarConfig
from almond_axol.lidar.stream import LidarFrame, StreamStats
from almond_axol.serve import app as app_module
from almond_axol.serve import lidar_color
from almond_axol.serve.lidar_color import (
    CalibrationError,
    CameraIntrinsics,
    CameraMount,
    LidarColorizer,
    UrdfChain,
    colorize,
    max_valid_r2,
    project,
    read_zed_intrinsics,
)
from almond_axol.serve.lidar_link import (
    LidarHub,
    decode_color_frame,
    decode_frame,
    encode_color_frame,
)
from almond_axol.video import preview as camera_preview

# A camera at the base origin looking along +x: optical x is the base's -y
# (right), optical y its -z (down), optical z its +x (forward).
LOOK_FORWARD = np.array(
    [[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1]], dtype=float
)
LENS = CameraIntrinsics(64, 40, 32.0, 32.0, 31.5, 19.5)


def _image() -> np.ndarray:
    """Left half red, right half blue."""
    img = np.zeros((40, 64, 3), np.uint8)
    img[:, :32] = (255, 0, 0)
    img[:, 32:] = (0, 0, 255)
    return img


# -- projection ---------------------------------------------------------------


def test_project_pinhole_lands_points_in_the_image() -> None:
    cam = np.array(
        [
            [0.0, 0.0, 2.0],  # straight ahead: the principal point
            [1.0, -0.5, 2.0],  # right and up
            [0.0, 0.0, -2.0],  # behind
            [10.0, 0.0, 2.0],  # far off to the side
        ],
        np.float32,
    )
    u, v, ok = project(cam, LENS, distorted=False)
    assert list(ok) == [True, True, False, False]
    np.testing.assert_allclose([u[0], v[0]], [31.5, 19.5])
    np.testing.assert_allclose([u[1], v[1]], [31.5 + 16, 19.5 - 8])


def test_project_matches_opencv_distortion() -> None:
    import cv2

    dist = (-0.08, 0.02, 0.001, -0.0005, -0.003, 0.0, 0.0, 0.0)
    lens = CameraIntrinsics(1920, 1200, 740.0, 741.0, 958.2, 601.7, dist)
    rng = np.random.default_rng(1)
    pts = np.column_stack(
        [rng.uniform(-1.2, 1.2, 200), rng.uniform(-0.8, 0.8, 200), np.full(200, 1.0)]
    ).astype(np.float64) * rng.uniform(0.5, 6, (200, 1))
    u, v, ok = project(pts.astype(np.float32), lens)
    k = np.array([[lens.fx, 0, lens.cx], [0, lens.fy, lens.cy], [0, 0, 1]])
    ref, _ = cv2.projectPoints(pts, np.zeros(3), np.zeros(3), k, np.array(dist))
    ref = ref.reshape(-1, 2)
    assert ok.sum() > 100
    np.testing.assert_allclose(u[ok], ref[ok, 0], atol=1e-2)
    np.testing.assert_allclose(v[ok], ref[ok, 1], atol=1e-2)


def test_a_folding_lens_rejects_points_past_its_valid_range() -> None:
    # Strong barrel distortion folds back past r ~ 0.6: a point far outside
    # the view must not wrap into the image.
    dist = (-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    assert max_valid_r2(dist) == pytest.approx(1 / 3, abs=1e-2)
    lens = CameraIntrinsics(64, 40, 32.0, 32.0, 31.5, 19.5, dist)
    _, _, ok = project(np.array([[0.2, 0, 1.0], [1.5, 0, 1.0]], np.float32), lens)
    assert list(ok) == [True, False]


def test_intrinsics_scale_with_the_image() -> None:
    full = CameraIntrinsics(1920, 1200, 740.0, 740.0, 959.5, 599.5)
    small = full.scaled(640, 400)
    assert (small.width, small.height) == (640, 400)
    assert small.fx == pytest.approx(740 / 3)
    # The image centre stays the image centre.
    assert small.cx == pytest.approx(319.5)
    assert small.cy == pytest.approx(199.5)


# -- coloring -----------------------------------------------------------------


def test_colorize_takes_each_points_pixel() -> None:
    base = np.array(
        [
            [2.0, 0.5, 0.0],  # ahead, left: red
            [2.0, -0.5, 0.0],  # ahead, right: blue
            [-2.0, 0.0, 0.0],  # behind the camera
            [2.0, 5.0, 0.0],  # outside the view
        ],
        np.float32,
    )
    rgb, mask = colorize(base, np.linalg.inv(LOOK_FORWARD), LENS, _image(), False)
    assert list(mask) == [True, True, False, False]
    assert tuple(rgb[0]) == (255, 0, 0)
    assert tuple(rgb[1]) == (0, 0, 255)
    assert tuple(rgb[2]) == (0, 0, 0)


def test_points_hidden_behind_nearer_ones_stay_uncolored() -> None:
    # Both on the same ray from the camera: the far one is behind the near one.
    base = np.array([[1.0, 0.5, 0.0], [3.0, 1.5, 0.0], [3.1, 1.55, 0.0]], np.float32)
    _, mask = colorize(base, np.linalg.inv(LOOK_FORWARD), LENS, _image(), False)
    assert list(mask) == [True, False, False]
    # A surface seen at a slant (nearby depths) isn't hidden by itself.
    base = np.array([[2.0, 1.0, 0.0], [2.2, 1.1, 0.0]], np.float32)
    _, mask = colorize(base, np.linalg.inv(LOOK_FORWARD), LENS, _image(), False)
    assert list(mask) == [True, True]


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


# -- where the camera is ------------------------------------------------------

_LIFT_URDF = """
<robot name="t">
  <link name="world"/><link name="floor"/><link name="base"/>
  <link name="stage"/><link name="top"/><link name="cam"/>
  <joint name="floor_0" type="fixed"><parent link="world"/><child link="floor"/>
    <origin xyz="0 0 0.01"/></joint>
  <joint name="base_0" type="fixed"><parent link="world"/><child link="base"/></joint>
  <joint name="lift" type="prismatic"><parent link="base"/><child link="stage"/>
    <axis xyz="0 0 -1"/><limit lower="0" upper="0.3"/></joint>
  <joint name="lift_2" type="prismatic"><parent link="stage"/><child link="top"/>
    <origin xyz="0.1 0 1.0"/><axis xyz="0 0 -1"/><mimic joint="lift"/></joint>
  <joint name="cam_0" type="fixed"><parent link="top"/><child link="cam"/>
    <origin xyz="0 0 0.2" rpy="0 0 1.5707963"/></joint>
</robot>
"""


def test_urdf_chain_follows_the_lift_and_its_mimic() -> None:
    chain = UrdfChain(_LIFT_URDF)
    top = chain.relative("cam", "floor")
    np.testing.assert_allclose(top[:3, 3], [0.1, 0, 1.19], atol=1e-9)
    np.testing.assert_allclose(top[:3, 0], [0, 1, 0], atol=1e-6)
    low = chain.relative("cam", "floor", {"lift": 0.3})
    np.testing.assert_allclose(low[:3, 3], [0.1, 0, 0.59], atol=1e-9)
    mount = CameraMount(chain, 0.3, camera="cam")
    assert mount.base == "floor"
    np.testing.assert_allclose(mount.base_from_camera(None), top)
    np.testing.assert_allclose(mount.base_from_camera(0.0), low)
    with pytest.raises(LookupError):
        CameraMount(chain, 0.3, camera="nope")


def test_parcel_jelly_overhead_camera_looks_ahead_and_down() -> None:
    path = urdf_path(AxolModel.MOBILE, jelly="parcel")
    mount = CameraMount(UrdfChain.load(path), lidar_color._travel_from_xml(path))
    up = mount.base_from_camera(1.0)
    down = mount.base_from_camera(0.0)
    # Optical z (the view direction) points forward and down; x points right.
    assert up[0, 2] > 0.3 and up[2, 2] < -0.5
    assert up[1, 0] < -0.9
    # Lowering the lift all the way (both stages) lowers the camera 0.61 m.
    assert up[2, 3] - down[2, 3] == pytest.approx(0.61, abs=1e-6)
    assert 1.0 < up[2, 3] < 1.6


# -- wire format --------------------------------------------------------------


def test_color_frame_round_trip_sends_colored_points_first() -> None:
    xyz = np.array([[1, 0, 0], [2, 0, 0], [3, 0, 0], [4, 0, 0]], np.float32)
    refl = np.array([10, 20, 30, 40], np.uint8)
    rgb = np.array([[0, 0, 0], [9, 8, 7], [0, 0, 0], [1, 2, 3]], np.uint8)
    mask = np.array([False, True, False, True])
    buf = encode_color_frame(5, xyz, refl, rgb, mask)
    assert len(buf) == 16 + 4 * 7 + 2 * 3
    seq, out, out_refl, colors = decode_color_frame(buf)
    assert seq == 5
    np.testing.assert_allclose(out[:, 0], [2, 4, 1, 3])
    assert list(out_refl) == [20, 40, 10, 30]
    assert colors.tolist() == [[9, 8, 7], [1, 2, 3]]
    # No colors: every point still goes out.
    seq, out, _, colors = decode_color_frame(encode_color_frame(6, xyz, refl))
    assert len(out) == 4 and colors.shape == (0, 3)
    with pytest.raises(ValueError):
        decode_color_frame(b"LDR1" + bytes(12))


# -- the colorizer ------------------------------------------------------------


class _Source:
    camera = "overhead"
    serial = 123
    resolution = "SVGA"
    eye = "left"
    rectified = True
    width = 64
    height = 40
    fps = 10

    def __init__(self, image: np.ndarray | None = None) -> None:
        self.image = image
        self.requests = 0
        self.released = 0

    def request(self) -> None:
        self.requests += 1

    def release(self) -> None:
        self.released += 1

    def read_nearest(self, target: float, tolerance_s: float):
        if self.image is None:
            raise RuntimeError("no frames yet")
        return self.image, target

    def read_latest(self):
        return self.read_nearest(0.0, 0.0)


class _Mount:
    def base_from_camera(self, raised: float | None) -> np.ndarray:
        return LOOK_FORWARD


def _lens(serial: int, resolution: str, eye: str) -> CameraIntrinsics:
    assert (serial, resolution, eye) == (123, "SVGA", "left")
    return CameraIntrinsics(960, 600, 480.0, 480.0, 479.5, 299.5)


def _colorizer(state: list[camera_preview.PreviewState], **kw) -> LidarColorizer:
    return LidarColorizer(
        preview_state=lambda: state[0],
        mount_factory=kw.pop("mount_factory", _Mount),
        intrinsics=kw.pop("intrinsics", _lens),
        lift_raised=lambda: 1.0,
        **kw,
    )


AHEAD = np.array([[2.0, 0.5, 0.0], [2.0, -0.5, 0.0], [-2.0, 0, 0]], np.float32)


def test_colorizer_says_why_there_are_no_colors() -> None:
    state = [camera_preview.PreviewState()]
    c = _colorizer(state)
    assert c.color(AHEAD, 0.0, 0.1) is None
    assert c.status() == {"state": "unavailable", "message": lidar_color.START_JOG}
    state[0] = camera_preview.PreviewState(camera_preview.STARTING)
    assert c.color(AHEAD, 0.0, 0.1) is None
    assert c.status()["state"] == "waiting"
    state[0] = camera_preview.PreviewState(
        camera_preview.FAILED, None, "Camera color needs the overhead camera."
    )
    assert c.color(AHEAD, 0.0, 0.1) is None
    assert c.status() == {
        "state": "unavailable",
        "message": "Camera color needs the overhead camera.",
    }


def test_colorizer_colors_scans_and_keeps_the_preview_open() -> None:
    source = _Source(_image())
    state = [camera_preview.PreviewState(camera_preview.READY, source)]
    c = _colorizer(state)
    rgb, mask = c.color(AHEAD, 10.0, 0.1)
    assert list(mask) == [True, True, False]
    assert tuple(rgb[0]) == (255, 0, 0) and tuple(rgb[1]) == (0, 0, 255)
    assert c.status() == {"state": "live", "message": None}
    c.color(AHEAD, 10.1, 0.1)
    assert source.requests == 2
    c.release()
    assert source.released == 1


def test_colorizer_reports_a_camera_that_stopped() -> None:
    now = [100.0]
    source = _Source(None)
    state = [camera_preview.PreviewState(camera_preview.READY, source)]
    c = _colorizer(state, clock=lambda: now[0])
    assert c.color(AHEAD, 0.0, 0.1) is None
    assert c.status()["message"] == lidar_color.WAITING_CAMERA
    now[0] += lidar_color.STOPPED_S + 1
    assert c.color(AHEAD, 0.0, 0.1) is None
    assert c.status() == {"state": "unavailable", "message": lidar_color.CAMERA_STOPPED}


def test_colorizer_reports_calibration_and_pose_problems() -> None:
    source = _Source(_image())
    state = [camera_preview.PreviewState(camera_preview.READY, source)]

    def no_lens(*_a):
        raise CalibrationError("No calibration file for the overhead camera.")

    c = _colorizer(state, intrinsics=no_lens)
    assert c.color(AHEAD, 0.0, 0.1) is None
    assert c.status()["message"] == "No calibration file for the overhead camera."

    def no_mount():
        raise LookupError("no camera link")

    c = _colorizer(state, mount_factory=no_mount)
    assert c.color(AHEAD, 0.0, 0.1) is None
    assert c.status()["message"] == lidar_color.NO_POSE
    # Neither problem opened the camera's preview.
    assert source.requests == 0


# -- the live stream ----------------------------------------------------------


class _AheadStream:
    """Two points ahead of the base, ten times a second (lidar at the origin)."""

    def __init__(self, config: LidarConfig, *, on_frame, **_: object) -> None:
        self.on_frame = on_frame
        self.shared = False
        self.error = None
        self._stop = threading.Event()
        self._last: float | None = None

    def start(self) -> _AheadStream:
        def run() -> None:
            seq = 0
            while not self._stop.wait(0.05):
                self._last = time.monotonic()
                self.on_frame(
                    LidarFrame(
                        self._last,
                        0,
                        AHEAD.copy(),
                        np.array([10, 20, 30], np.uint8),
                        np.zeros(3),
                        np.zeros(3),
                        0.1,
                        seq,
                    )
                )
                seq += 1

        threading.Thread(target=run, daemon=True).start()
        return self

    def stop(self) -> None:
        self._stop.set()

    def tap_readers(self) -> int:
        return 0

    def stats(self) -> StreamStats:
        age = None if self._last is None else time.monotonic() - self._last
        return StreamStats(30, 10, 200, 10, 0, 0, age)


def _receive(ws, want, limit: int = 80):
    for _ in range(limit):
        msg = ws.receive()
        if want(msg):
            return msg
    raise AssertionError("message never came")


def _status_with(key: str, value):
    def want(msg) -> bool:
        if not msg.get("text"):
            return False
        body = json.loads(msg["text"])
        color = body.get("color")
        return body.get("type") == "status" and (color or {}).get(key) == value

    return want


def _hub_app(monkeypatch: pytest.MonkeyPatch, state: list) -> TestClient:
    config = LidarConfig(lidar_ip="192.168.1.199", host_ip="192.168.1.5")
    monkeypatch.setattr(
        app_module,
        "LidarHub",
        lambda: LidarHub(
            load_config=lambda: config,
            stream_factory=_AheadStream,
            linger=0.1,
            retry=0.1,
            colorizer_factory=lambda: _colorizer(state),
        ),
    )
    return TestClient(app_module.create_app())


def test_colored_stream_without_a_camera_keeps_the_plain_scan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = [camera_preview.PreviewState()]
    with _hub_app(monkeypatch, state) as client:
        with client.websocket_connect("/api/lidar/ws?points=5000&color=1") as ws:
            msg = _receive(ws, _status_with("state", "unavailable"))
            assert json.loads(msg["text"])["color"]["message"] == lidar_color.START_JOG
            frame = _receive(ws, lambda m: bool(m.get("bytes")))["bytes"]
            _, xyz, refl, rgb = decode_color_frame(frame)
            assert len(xyz) == 3 and rgb.shape == (0, 3)
        # A viewer that didn't ask for colors gets plain scans and no color status.
        with client.websocket_connect("/api/lidar/ws?points=5000") as ws:
            first = ws.receive_json()
            assert first["color"] is None
            frame = _receive(ws, lambda m: bool(m.get("bytes")))["bytes"]
            assert decode_frame(frame)[1].shape == (3, 3)


def test_colors_switch_on_and_off_over_the_socket(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _Source(_image())
    state = [camera_preview.PreviewState(camera_preview.READY, source)]
    with _hub_app(monkeypatch, state) as client:
        with client.websocket_connect("/api/lidar/ws?points=5000") as ws:
            _receive(ws, lambda m: bool(m.get("bytes")))
            ws.send_text(json.dumps({"type": "color", "on": True}))
            frame = _receive(
                ws, lambda m: bool(m.get("bytes")) and m["bytes"][:4] == b"LDC1"
            )["bytes"]
            _, xyz, _, rgb = decode_color_frame(frame)
            # The two points ahead come first, red then blue.
            np.testing.assert_allclose(xyz[:2], AHEAD[:2], atol=1e-3)
            assert rgb.tolist() == [[255, 0, 0], [0, 0, 255]]
            _receive(ws, _status_with("state", "live"))
            ws.send_text(json.dumps({"type": "color", "on": False}))
            _receive(ws, lambda m: bool(m.get("bytes")) and m["bytes"][:4] == b"LDR1")
            # The preview closes as soon as nobody wants colors.
            assert source.released >= 1
