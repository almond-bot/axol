"""Which ZED camera is which, and what it can give the 3D scene.

The SDK reports a camera's model as an ``sl.MODEL`` value. Depending on how it
is printed that reads ``ZED_XM``, ``MODEL.ZED_XM`` or ``ZED X Mini``, so
:func:`normalize_model` folds every spelling to one upper-case key before
:func:`camera_info` maps it to the product name and its depth facts.

Only stereo cameras give depth: the head ZED X Mini, a ZED X, and the ZED X
Nano a wrist can carry. A ZED X One (the Camera Kit's ZED X One S wrist
cameras) is mono, so it never feeds the scene. An unknown stereo model is
assumed to give depth, an unknown mono one never does.

The factory calibration file (``SN<serial>.conf``) also says which stereo
model a camera is: its ``[STEREO] Baseline`` (18 mm Nano, 50 mm Mini, 120 mm
ZED X). :func:`model_from_baseline` uses that when the SDK's model string is
not at hand (the gst capture path never imports the SDK).
"""

from __future__ import annotations

import configparser
import re
from dataclasses import dataclass
from pathlib import Path

from .calibration import SETTINGS_DIR


@dataclass(frozen=True, slots=True)
class CameraInfo:
    """What one ZED model is called and what depth it gives."""

    name: str
    """Product name shown to the operator ("ZED X Mini")."""

    depth: bool
    """True when the camera is stereo, so the scene can compute depth from it."""

    min_depth_m: float | None = None
    """Closest distance the scene trusts its depth at (m). None for mono."""

    max_depth_m: float | None = None
    """Farthest distance the scene fuses depth from (m). None for mono."""

    baseline_m: float | None = None
    """Nominal distance between the two lenses (m). None for mono. The factory
    calibration's measured baseline is preferred when it is readable."""


# Depth ranges are what the scene's stereo matcher (SGBM / VPI at 640 px per
# eye) gives usefully, not the SDK's neural depth range.
ZED_X_MINI = CameraInfo("ZED X Mini", True, 0.3, 4.0, 0.050)
ZED_X = CameraInfo("ZED X", True, 0.5, 6.0, 0.120)
ZED_X_NANO = CameraInfo("ZED X Nano", True, 0.1, 1.2, 0.018)
_ZED_STEREO_UNKNOWN = CameraInfo("ZED stereo camera", True, 0.3, 4.0, None)
_ZED_MONO_UNKNOWN = CameraInfo("ZED X One", False)

# Normalized SDK model key -> info. Keys are what normalize_model returns.
_MODELS: dict[str, CameraInfo] = {
    # GMSL stereo (ZED X family).
    "ZED_XM": ZED_X_MINI,
    "ZED_X_MINI": ZED_X_MINI,
    "ZED_X_HDR_MINI": CameraInfo("ZED X HDR Mini", True, 0.3, 4.0, 0.050),
    "ZED_X": ZED_X,
    "ZED_X_HDR": CameraInfo("ZED X HDR", True, 0.5, 6.0, 0.120),
    "ZED_X_HDR_MAX": CameraInfo("ZED X HDR Max", True, 0.5, 6.0, 0.120),
    "VIRTUAL_ZED_X": CameraInfo("Virtual ZED X", True, 0.5, 6.0, None),
    "ZED_X_NANO": ZED_X_NANO,
    "ZED_XN": ZED_X_NANO,
    # USB stereo.
    "ZED": CameraInfo("ZED", True, 0.5, 6.0, 0.120),
    "ZED_M": CameraInfo("ZED Mini", True, 0.3, 4.0, 0.063),
    "ZED_MINI": CameraInfo("ZED Mini", True, 0.3, 4.0, 0.063),
    "ZED2": CameraInfo("ZED 2", True, 0.5, 6.0, 0.120),
    "ZED_2": CameraInfo("ZED 2", True, 0.5, 6.0, 0.120),
    "ZED2I": CameraInfo("ZED 2i", True, 0.5, 6.0, 0.120),
    "ZED_2I": CameraInfo("ZED 2i", True, 0.5, 6.0, 0.120),
    # GMSL mono (ZED X One family): no depth.
    "ZED_XONE_S": CameraInfo("ZED X One S", False),
    "ZED_X_ONE_S": CameraInfo("ZED X One S", False),
    "ZED_XONE_GS": CameraInfo("ZED X One GS", False),
    "ZED_X_ONE_GS": CameraInfo("ZED X One GS", False),
    "ZED_XONE_UHD": CameraInfo("ZED X One 4K", False),
    "ZED_X_ONE_UHD": CameraInfo("ZED X One 4K", False),
    "ZED_X_ONE_4K": CameraInfo("ZED X One 4K", False),
    "ZED_XONE_HDR": CameraInfo("ZED X One HDR", False),
    "ZED_X_ONE_HDR": CameraInfo("ZED X One HDR", False),
}

# Stereo models told apart by their factory baseline (m), nearest first match.
_BASELINES: tuple[CameraInfo, ...] = (ZED_X_NANO, ZED_X_MINI, ZED_X)
# A measured baseline is within a few percent of nominal; 30 % separates the
# three (18 / 50 / 120 mm) with room to spare.
_BASELINE_TOLERANCE = 0.3

# Camera slot (as in the camera settings) -> URDF optical frame of its left
# lens. The wrist frames sit at the wrist camera's lens: the ZED X One S's,
# or on a Nano model (AxolConfig.wrist_camera = zed_x_nano) the Nano's left
# lens.
MOUNT_LINKS: dict[str, str] = {
    "overhead": "head_camera_left_optical",
    "left_arm": "left_wrist_camera_optical",
    "right_arm": "right_wrist_camera_optical",
}

# Capture resolution name -> calibration-file suffixes to try, and eye size.
_CALIB_SECTIONS: dict[str, tuple[str, ...]] = {
    "HD1200": ("FHD1200", "HD1200"),
    "HD1080": ("FHD", "HD1080"),
    "SVGA": ("SVGA",),
}
RESOLUTION_DIMS: dict[str, tuple[int, int]] = {
    "HD1200": (1920, 1200),
    "HD1080": (1920, 1080),
    "SVGA": (960, 600),
}


def normalize_model(model: object) -> str:
    """Fold an SDK model value or string to an upper-case ``A_B_C`` key.

    ``sl.MODEL.ZED_XM``, ``"MODEL.ZED_XM"``, ``"ZED_XM"`` and ``"ZED X Mini"``
    all normalize to a key :data:`_MODELS` knows. ``None`` gives ``""``.
    """
    if model is None:
        return ""
    name = getattr(model, "name", None)
    text = name if isinstance(name, str) else str(model)
    text = re.sub(r"[^A-Z0-9]+", "_", text.upper()).strip("_")
    if text.startswith("MODEL_"):
        text = text[len("MODEL_") :]
    return text


def camera_info(model: object, kind: str | None = None) -> CameraInfo:
    """Product name and depth facts for an SDK model.

    ``kind`` is the enumeration's ``"stereo"`` / ``"mono"`` (which SDK list
    the camera came from). It settles unknown models: an unknown stereo
    camera gives depth, an unknown mono camera does not. It also wins over
    the model table, since the SDK list a camera came from is what it is.
    """
    key = normalize_model(model)
    info = _MODELS.get(key) or _guess(key)
    if info is None:
        return _ZED_MONO_UNKNOWN if kind == "mono" else _ZED_STEREO_UNKNOWN
    if kind == "mono" and info.depth:
        return CameraInfo(info.name, False)
    if kind == "stereo" and not info.depth:
        return _ZED_STEREO_UNKNOWN
    return info


def _guess(key: str) -> CameraInfo | None:
    """Best match for a model key the table lacks (a newer SDK's spelling)."""
    if not key:
        return None
    if "XONE" in key or "X_ONE" in key:
        return _ZED_MONO_UNKNOWN
    if "NANO" in key:
        return ZED_X_NANO
    if key.startswith("ZED_X") and ("MINI" in key or key.startswith("ZED_XM")):
        return ZED_X_MINI
    if key.startswith("ZED_X"):
        return ZED_X
    return None


def model_from_baseline(baseline_m: float | None) -> CameraInfo | None:
    """The stereo ZED X model whose nominal baseline matches, or None."""
    if baseline_m is None or baseline_m <= 0:
        return None
    for info in _BASELINES:
        nominal = info.baseline_m or 0.0
        if abs(baseline_m - nominal) <= _BASELINE_TOLERANCE * nominal:
            return info
    return None


def mount_link(slot: str) -> str | None:
    """URDF optical frame of ``slot``'s left lens, or None for an unknown slot."""
    return MOUNT_LINKS.get(slot)


@dataclass(frozen=True, slots=True)
class StereoCalibration:
    """The factory calibration facts the capture side reports per camera."""

    baseline_m: float
    """Measured distance between the lenses (m)."""

    width: int
    """Eye width the intrinsics are for (px)."""

    height: int
    """Eye height the intrinsics are for (px)."""

    K_left: tuple[float, float, float, float]
    """Unrectified left-eye ``(fx, fy, cx, cy)`` at ``width`` x ``height``."""

    def scaled_K(self, width: int, height: int) -> tuple[float, float, float, float]:
        """``K_left`` for the eye downscaled to ``width`` x ``height``."""
        sx, sy = width / self.width, height / self.height
        fx, fy, cx, cy = self.K_left
        return (fx * sx, fy * sy, cx * sx, cy * sy)


def read_stereo_calibration(
    serial: int, resolution: str, directory: Path | None = None
) -> StereoCalibration | None:
    """Baseline and left intrinsics from ``SN<serial>.conf``, or None.

    Best effort: a missing, unreadable or incomplete file gives None. The full
    rectification (both eyes, rotation) is the scene worker's job; this only
    reads what the capture side reports with each depth source.
    """
    dims = RESOLUTION_DIMS.get(resolution)
    if dims is None:
        return None
    path = (directory or SETTINGS_DIR) / f"SN{int(serial)}.conf"
    parser = configparser.ConfigParser()
    try:
        parser.read_string(path.read_text())
        baseline_m = float(parser["STEREO"]["Baseline"]) / 1000.0
    except (OSError, configparser.Error, KeyError, ValueError):
        return None
    for suffix in _CALIB_SECTIONS.get(resolution, (resolution,)):
        section = f"LEFT_CAM_{suffix}"
        if not parser.has_section(section):
            continue
        values = parser[section]
        try:
            K = tuple(float(values[k]) for k in ("fx", "fy", "cx", "cy"))
        except (KeyError, ValueError):
            return None
        return StereoCalibration(baseline_m, dims[0], dims[1], K)  # type: ignore[arg-type]
    return None
