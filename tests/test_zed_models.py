"""Which ZED camera is which, and which ones give the scene depth."""

from __future__ import annotations

import enum
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from almond_axol.zed import devices
from almond_axol.zed.models import (
    MOUNT_LINKS,
    camera_info,
    model_from_baseline,
    mount_link,
    normalize_model,
    read_stereo_calibration,
)


class _Model(enum.Enum):
    """Stands in for ``sl.MODEL`` (an enum whose ``name`` is the SDK key)."""

    ZED_XM = 5
    ZED_X = 4
    ZED_XONE_GS = 7


@pytest.mark.parametrize(
    "raw",
    ["ZED_XM", "MODEL.ZED_XM", "zed_xm", "ZED X Mini", "ZED-X Mini", _Model.ZED_XM],
)
def test_every_spelling_of_the_mini_is_the_mini(raw: Any) -> None:
    info = camera_info(raw, "stereo")
    assert info.name == "ZED X Mini"
    assert info.depth is True
    assert info.baseline_m == pytest.approx(0.050)


def test_normalize_model() -> None:
    assert normalize_model(None) == ""
    assert normalize_model("MODEL.ZED_X_NANO") == "ZED_X_NANO"
    assert normalize_model(_Model.ZED_XONE_GS) == "ZED_XONE_GS"
    assert normalize_model(" ZED X One S ") == "ZED_X_ONE_S"


@pytest.mark.parametrize(
    ("raw", "kind", "name", "depth"),
    [
        ("ZED_XM", "stereo", "ZED X Mini", True),
        ("ZED_X", "stereo", "ZED X", True),
        ("ZED_X_NANO", "stereo", "ZED X Nano", True),
        ("ZED X Nano", "stereo", "ZED X Nano", True),
        ("ZED_XONE_S", "mono", "ZED X One S", False),
        ("ZED X One S", "mono", "ZED X One S", False),
        ("ZED_XONE_GS", "mono", "ZED X One GS", False),
        ("ZED_XONE_UHD", "mono", "ZED X One 4K", False),
        ("ZED2i", "stereo", "ZED 2i", True),
    ],
)
def test_what_each_model_gives(raw: str, kind: str, name: str, depth: bool) -> None:
    info = camera_info(raw, kind)
    assert (info.name, info.depth) == (name, depth)
    if depth:
        assert info.min_depth_m is not None and info.max_depth_m is not None
        assert 0 < info.min_depth_m < info.max_depth_m
    else:
        assert info.min_depth_m is None and info.baseline_m is None


def test_the_nano_sees_close_and_the_mini_sees_the_room() -> None:
    nano = camera_info("ZED_X_NANO", "stereo")
    mini = camera_info("ZED_XM", "stereo")
    assert nano.min_depth_m < mini.min_depth_m
    assert nano.max_depth_m < mini.max_depth_m
    assert nano.baseline_m == pytest.approx(0.018)


def test_unknown_models_follow_the_sdk_list_they_came_from() -> None:
    stereo = camera_info("ZED_SOMETHING_NEW", "stereo")
    assert stereo.depth is True
    mono = camera_info("ZED_SOMETHING_NEW", "mono")
    assert mono.depth is False
    # A newer SDK's spellings still land on the right family.
    assert camera_info("ZED_X_NANO_HDR", "stereo").name == "ZED X Nano"
    assert camera_info("ZED_XONE_NEXT", "mono").depth is False
    assert camera_info(None, "stereo").depth is True
    assert camera_info(None, "mono").depth is False


def test_the_sdk_list_wins_over_the_model_table() -> None:
    # A mono-listed camera never gives depth, whatever its model says.
    assert camera_info("ZED_XM", "mono").depth is False
    # A stereo-listed camera always gives depth.
    assert camera_info("ZED_XONE_GS", "stereo").depth is True


def test_model_from_baseline() -> None:
    assert model_from_baseline(0.0181).name == "ZED X Nano"
    assert model_from_baseline(0.0497).name == "ZED X Mini"
    assert model_from_baseline(0.1203).name == "ZED X"
    assert model_from_baseline(0.3) is None
    assert model_from_baseline(None) is None
    assert model_from_baseline(0.0) is None


def test_mount_links() -> None:
    assert mount_link("overhead") == "head_camera_left_optical"
    assert mount_link("left_arm") == "left_wrist_camera_optical"
    assert mount_link("right_arm") == "right_wrist_camera_optical"
    assert mount_link("bogus") is None
    assert set(MOUNT_LINKS) == {"overhead", "left_arm", "right_arm"}


_CONF = """\
[LEFT_CAM_FHD1200]
fx=1100.5
fy=1101.5
cx=960.25
cy=600.75
k1=-0.01

[LEFT_CAM_SVGA]
fx=550.0
fy=551.0
cx=480.0
cy=300.0

[RIGHT_CAM_FHD1200]
fx=1099.0
fy=1100.0
cx=958.0
cy=601.0

[STEREO]
Baseline=49.8
TY=0.1
TZ=-0.2
"""


def test_read_stereo_calibration(tmp_path: Path) -> None:
    (tmp_path / "SN42.conf").write_text(_CONF)
    calib = read_stereo_calibration(42, "HD1200", tmp_path)
    assert calib is not None
    assert calib.baseline_m == pytest.approx(0.0498)
    assert (calib.width, calib.height) == (1920, 1200)
    assert calib.K_left == (1100.5, 1101.5, 960.25, 600.75)
    # Downscaled to the 640 x 400 pair: everything shrinks by 3.
    fx, fy, cx, cy = calib.scaled_K(640, 400)
    assert fx == pytest.approx(1100.5 / 3)
    assert fy == pytest.approx(1101.5 / 3)
    assert cx == pytest.approx(960.25 / 3)
    assert cy == pytest.approx(600.75 / 3)
    svga = read_stereo_calibration(42, "SVGA", tmp_path)
    assert svga is not None and svga.K_left[0] == 550.0
    # No HD1080 section, an unknown resolution, or no file: None.
    assert read_stereo_calibration(42, "HD1080", tmp_path) is None
    assert read_stereo_calibration(42, "4K", tmp_path) is None
    assert read_stereo_calibration(7, "HD1200", tmp_path) is None


def test_read_stereo_calibration_rejects_a_broken_file(tmp_path: Path) -> None:
    (tmp_path / "SN1.conf").write_text("[LEFT_CAM_FHD1200]\nfx=1\n")
    assert read_stereo_calibration(1, "HD1200", tmp_path) is None
    (tmp_path / "SN2.conf").write_text(
        "[STEREO]\nBaseline=50\n[LEFT_CAM_FHD1200]\nfx=1\nfy=x\ncx=1\ncy=1\n"
    )
    assert read_stereo_calibration(2, "HD1200", tmp_path) is None
    (tmp_path / "SN3.conf").write_text("not an ini file")
    assert read_stereo_calibration(3, "HD1200", tmp_path) is None


# -- enumeration ---------------------------------------------------------------


class _Dev:
    def __init__(self, serial: int, model: str) -> None:
        self.serial_number = serial
        self.camera_model = model


class _Sl:
    class CameraOne:
        @staticmethod
        def get_device_list() -> list[_Dev]:
            # A stereo ZED X can appear in the mono list too.
            return [_Dev(3, "ZED X One S"), _Dev(1, "ZED X Mini")]

    class Camera:
        @staticmethod
        def get_device_list() -> list[_Dev]:
            return [_Dev(1, "ZED X Mini"), _Dev(2, "ZED X Nano")]


def test_enumeration_names_cameras_and_says_which_give_depth() -> None:
    import sys
    import types

    pyzed = types.ModuleType("pyzed")
    pyzed.sl = _Sl  # type: ignore[attr-defined]
    with patch.dict(sys.modules, {"pyzed": pyzed, "pyzed.sl": _Sl}):
        found = devices.list_zed_devices_inproc()
    by_serial = {d["serial"]: d for d in found}
    assert [d["serial"] for d in found] == [1, 2, 3]
    assert by_serial[1]["kind"] == "stereo"
    assert by_serial[1]["name"] == "ZED X Mini" and by_serial[1]["depth"] is True
    assert by_serial[2]["name"] == "ZED X Nano" and by_serial[2]["depth"] is True
    assert by_serial[3]["kind"] == "mono"
    assert by_serial[3]["name"] == "ZED X One S" and by_serial[3]["depth"] is False
    assert by_serial[3]["model"] == "ZED X One S"


class _Conn:
    def __init__(self, payload: Any) -> None:
        self.payload = payload

    def poll(self, _timeout: float) -> bool:
        return True

    def recv(self) -> Any:
        return self.payload

    def close(self) -> None:
        pass


class _Proc:
    def __init__(self, *_: Any, **__: Any) -> None:
        pass

    def start(self) -> None:
        pass

    def join(self, timeout: float | None = None) -> None:
        pass

    def is_alive(self) -> bool:
        return False


def test_list_zed_devices_fills_in_names_and_remembers_them() -> None:
    import multiprocessing

    # An older worker (no name / depth keys) still gets them filled in.
    payload = ("ok", [{"serial": 9, "model": "ZED_XM", "kind": "stereo"}])

    class Ctx:
        Process = _Proc

        @staticmethod
        def Pipe() -> tuple[_Conn, _Conn]:
            return _Conn(payload), _Conn(None)

    try:
        with patch.object(multiprocessing, "get_context", lambda _m: Ctx):
            found = devices.list_zed_devices()
        assert found == [
            {
                "serial": 9,
                "model": "ZED_XM",
                "kind": "stereo",
                "name": "ZED X Mini",
                "depth": True,
            }
        ]
        assert devices.known_device(9)["name"] == "ZED X Mini"
        assert devices.known_device(10) is None
    finally:
        devices._remember([])
