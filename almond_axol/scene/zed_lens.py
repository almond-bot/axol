"""A ZED camera's factory lens calibration.

The ZED SDK keeps each camera's calibration in
``/usr/local/zed/settings/SN<serial>.conf``: per resolution and eye, the
pinhole intrinsics, and each eye's lens distortion (OpenCV's rational
model). The scene's live view (:mod:`.live`) reads it to place the head
camera's pixels.
"""

from __future__ import annotations

import configparser
import functools
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# ZED SDK calibration sections by the resolution names the camera settings use.
ZED_SECTIONS = {
    "HD1200": ("FHD1200", "HD1200"),
    "HD1080": ("FHD", "HD1080"),
    "SVGA": ("SVGA",),
}
ZED_DIMS = {"HD1200": (1920, 1200), "HD1080": (1920, 1080), "SVGA": (960, 600)}
ZED_SETTINGS_DIR = Path("/usr/local/zed/settings")


class CalibrationError(Exception):
    """The camera's calibration can't be read; ``str`` is the operator's line."""


@dataclass(frozen=True)
class CameraIntrinsics:
    """A pinhole camera with OpenCV's lens distortion (k1, k2, p1, p2, k3..k6).

    Pixel ``(0, 0)`` is the centre of the top-left pixel.
    """

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    dist: tuple[float, ...] = (0.0,) * 8

    def scaled(self, width: int, height: int) -> CameraIntrinsics:
        """The same lens on an image resized to ``width`` x ``height``."""
        sx, sy = width / self.width, height / self.height
        return CameraIntrinsics(
            width,
            height,
            self.fx * sx,
            self.fy * sy,
            (self.cx + 0.5) * sx - 0.5,
            (self.cy + 0.5) * sy - 0.5,
            self.dist,
        )


# OpenCV's order for the rational lens model the ZED SDK calibrates.
_DIST_KEYS = ("k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6")


def read_zed_intrinsics(
    serial: int,
    resolution: str,
    eye: str = "left",
    directory: Path | None = None,
) -> CameraIntrinsics:
    """The factory lens calibration of a ZED camera at a capture resolution."""
    path = (directory or ZED_SETTINGS_DIR) / f"SN{int(serial)}.conf"
    if not path.exists():
        raise CalibrationError(
            "No calibration file for the overhead camera. Open it once with ZED "
            "Explorer, then restart Teleop."
        )
    parser = configparser.ConfigParser()
    try:
        parser.read_string(path.read_text())
    except (OSError, configparser.Error) as exc:
        raise CalibrationError(
            "Can't read the overhead camera's calibration file. Run `sudo axol "
            "provision`, then restart Teleop."
        ) from exc
    side = "RIGHT" if eye == "right" else "LEFT"
    for name in ZED_SECTIONS.get(resolution, (resolution,)):
        section = f"{side}_CAM_{name}"
        if parser.has_section(section):
            values = parser[section]
            width, height = ZED_DIMS.get(resolution, (0, 0))
            # The SDK keeps each eye's distortion in its own section
            # ([LEFT_DISTO] / [RIGHT_DISTO], [DISTO] for a mono camera); a
            # resolution section may carry it too.
            terms = values
            if not any(k in values for k in _DIST_KEYS):
                for name in (f"{side}_DISTO", "DISTO"):
                    if parser.has_section(name):
                        terms = parser[name]
                        break
            try:
                dist = tuple(float(terms.get(k, "0")) for k in _DIST_KEYS)
                return CameraIntrinsics(
                    width,
                    height,
                    float(values["fx"]),
                    float(values["fy"]),
                    float(values["cx"]),
                    float(values["cy"]),
                    dist,
                )
            except (KeyError, ValueError) as exc:
                raise CalibrationError(
                    "The overhead camera's calibration file is incomplete."
                ) from exc
    raise CalibrationError(
        f"The overhead camera's calibration file has no {resolution} entry."
    )


def _radial(dist: tuple[float, ...], r2: np.ndarray) -> np.ndarray:
    k1, k2, _p1, _p2, k3, k4, k5, k6 = dist
    num = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
    den = 1 + r2 * (k4 + r2 * (k5 + r2 * k6))
    return num / den


@functools.lru_cache(maxsize=8)
def max_valid_r2(dist: tuple[float, ...]) -> float:
    """Largest squared normalized radius where the distortion still spreads out.

    Past it, a wide lens's polynomial folds back and would put points from
    far outside the view into the image.
    """
    r = np.linspace(0.0, 4.0, 4001)
    rd = r * _radial(dist, r * r)
    bad = np.nonzero((np.diff(rd) <= 0) | ~np.isfinite(rd[1:]))[0]
    limit = r[bad[0]] if len(bad) else r[-1]
    return float(limit * limit)
