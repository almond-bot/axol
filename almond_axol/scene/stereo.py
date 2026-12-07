"""Depth from a ZED stereo pair: factory calibration, rectification, disparity.

The video relay shares each depth camera's unrectified pair, downscaled
(:mod:`almond_axol.video.depth_frames`). This module turns one pair into a
:class:`~almond_axol.scene.types.DepthFrame`:

1. :func:`read_zed_stereo` reads the factory calibration ``SN<serial>.conf``
   (both lenses plus the ``[STEREO]`` baseline and rotation) for the capture
   resolution.
2. :class:`Rectifier` scales it to the pair's size and builds OpenCV remap
   tables once. Rectification rotates the left eye slightly:
   :attr:`Rectifier.left_from_rect` is the 4x4 rotation from the rectified
   frame (the frame the depth is in) back to the left lens's optical frame.
3. A :class:`DepthBackend` computes disparity on the rectified pair. NVIDIA
   VPI (:class:`VpiBackend`, hardware stereo on Orin and Thor) is used when
   ``vpi`` imports and works; otherwise OpenCV semi-global matching
   (:class:`SgbmBackend`). :func:`make_backend` picks one at runtime.
4. :class:`StereoDepth` ties these together. It matches at ``scale`` of the
   pair's size (half by default: the scene uses about 160 x 100 rays, so full
   size only costs time) and returns depth with the rectified left color.

``SN<serial>.conf`` layout (ZED SDK)::

    [LEFT_CAM_FHD1200]  fx fy cx cy
    [LEFT_DISTO]        k1 k2 p1 p2 k3 k4 k5 k6 (OpenCV's rational model)
    [RIGHT_CAM_FHD1200] ...
    [STEREO]            Baseline (mm), TY TZ (mm, or TY_<res> TZ_<res>),
                        RX_<res> CV_<res> RZ_<res> (rad, a rotation vector)

``(Baseline, TY, TZ)`` is the right lens's position in the left lens's
frame and ``Rodrigues(RX, CV, RZ)`` turns left-lens coordinates into the
right lens's, so OpenCV's ``x_r = R x_l + T`` has ``R = Rodrigues(RX, CV,
RZ)`` and ``T = -R (Baseline, TY, TZ)``. Measured on a ZED X Mini, this
reading keeps the rectified rows within 0.3 px of each other; ignoring the
lens distortion bends a flat floor by several degrees.

:class:`StereoDepth` also cleans the depth before it leaves (see
:func:`clean_depth`): pixels on a depth edge (half on the near surface, half
on the far one, "flying pixels") and isolated specks are dropped, and with
``decimate=2`` each 2x2 block becomes one pixel only when its four depths
agree.
"""

from __future__ import annotations

import configparser
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from ..serve.lidar_color import (
    _ZED_DIMS,
    _ZED_SECTIONS,
    ZED_SETTINGS_DIR,
    CalibrationError,
    CameraIntrinsics,
    read_zed_intrinsics,
)
from .types import DepthFrame

_logger = logging.getLogger(__name__)

# Depth outside this range is dropped (metres).
MIN_DEPTH_M = 0.08
MAX_DEPTH_M = 6.0
# Matching is skipped near the image borders, where SGBM is unreliable.
DEFAULT_SCALE = 0.5
# A pixel whose 3x3 neighbourhood spans more than this fraction of its depth
# sits on a depth edge: stereo puts such pixels between the two surfaces.
EDGE_REL = 0.06
# Connected regions of fewer pixels than this (per 640x400 frame, scaled with
# the image) are specks of mismatched depth.
SPECK_PX = 40


@dataclass(frozen=True)
class StereoCalibration:
    """Both lenses of a stereo camera and the right eye's pose.

    ``R`` and ``T`` take a point from the left camera's frame to the right
    camera's (OpenCV's ``stereoRectify`` convention): ``x_r = R @ x_l + T``,
    with ``T`` in metres.
    """

    left: CameraIntrinsics
    right: CameraIntrinsics
    R: np.ndarray
    T: np.ndarray

    @property
    def baseline(self) -> float:
        return float(np.linalg.norm(self.T))

    @classmethod
    def ideal(
        cls,
        width: int,
        height: int,
        fx: float,
        baseline: float,
        fy: float | None = None,
        cx: float | None = None,
        cy: float | None = None,
    ) -> StereoCalibration:
        """A distortion-free, already rectified pair (simulated cameras)."""
        lens = CameraIntrinsics(
            width,
            height,
            fx,
            fx if fy is None else fy,
            (width - 1) / 2 if cx is None else cx,
            (height - 1) / 2 if cy is None else cy,
        )
        return cls(lens, lens, np.eye(3), np.array([-baseline, 0.0, 0.0]))


def parse_zed_stereo(
    text: str, resolution: str
) -> tuple[float, np.ndarray, np.ndarray]:
    """``(baseline_m, R, T)`` from an ``SN<serial>.conf`` text at a resolution.

    Missing rotation or offset keys are taken as zero (old files lack some).
    Raises :class:`CalibrationError` without a ``[STEREO]`` baseline.
    """
    parser = configparser.ConfigParser()
    try:
        parser.read_string(text)
    except configparser.Error as exc:
        raise CalibrationError(
            "The depth camera's calibration file is damaged."
        ) from exc
    if not parser.has_section("STEREO") or "baseline" not in parser["STEREO"]:
        raise CalibrationError(
            "The depth camera's calibration file has no stereo section."
        )
    st = parser["STEREO"]

    def get(key: str, bare: bool = False) -> float:
        names = [
            f"{key}_{name}" for name in _ZED_SECTIONS.get(resolution, (resolution,))
        ]
        if bare:
            names.append(key)
        for k in names:
            if k.lower() in st:
                return float(st[k.lower()])
        return 0.0

    try:
        baseline_mm = float(st["baseline"])
        rvec = np.array([get("RX"), get("CV"), get("RZ")], dtype=np.float64)
        # The right lens's position in the left lens's frame (mm).
        right_mm = np.array(
            [baseline_mm, get("TY", True), get("TZ", True)], dtype=np.float64
        )
    except ValueError as exc:
        raise CalibrationError(
            "The depth camera's calibration file is incomplete."
        ) from exc
    R, _ = cv2.Rodrigues(rvec)
    return baseline_mm / 1000.0, R, -(R @ right_mm) / 1000.0


def read_zed_stereo(
    serial: int, resolution: str, directory: Path | None = None
) -> StereoCalibration:
    """The factory stereo calibration of a ZED camera at a capture resolution.

    Raises :class:`CalibrationError` with a line for the operator.
    """
    folder = directory or ZED_SETTINGS_DIR
    try:
        left = read_zed_intrinsics(serial, resolution, "left", folder)
        right = read_zed_intrinsics(serial, resolution, "right", folder)
    except CalibrationError as exc:
        raise CalibrationError(
            f"Can't read the calibration of depth camera {int(serial)}: {exc}"
        ) from exc
    if not left.width:
        w, h = _ZED_DIMS.get(resolution, (0, 0))
        if not w:
            raise CalibrationError(
                f"Depth camera {int(serial)} runs at {resolution}, which the "
                "scene doesn't support. Pick HD1200, HD1080 or SVGA."
            )
    text = (folder / f"SN{int(serial)}.conf").read_text()
    _baseline, R, T = parse_zed_stereo(text, resolution)
    return StereoCalibration(left, right, R, T)


class Rectifier:
    """Rectification maps for a calibration scaled to ``width`` x ``height``.

    ``K`` is the rectified pinhole ``(fx, fy, cx, cy)`` shared by both eyes;
    ``baseline`` is in metres; :attr:`left_from_rect` rotates rectified-frame
    points into the left lens's optical frame.
    """

    def __init__(self, calib: StereoCalibration, width: int, height: int) -> None:
        self.width, self.height = int(width), int(height)
        left = calib.left.scaled(width, height)
        right = calib.right.scaled(width, height)
        k1, d1 = _cv_lens(left)
        k2, d2 = _cv_lens(right)
        size = (self.width, self.height)
        r1, r2, p1, p2, _q, _roi1, _roi2 = cv2.stereoRectify(
            k1,
            d1,
            k2,
            d2,
            size,
            calib.R,
            calib.T,
            flags=cv2.CALIB_ZERO_DISPARITY,
            alpha=0,
        )
        self.identity = (
            not any(left.dist)
            and not any(right.dist)
            and np.allclose(calib.R, np.eye(3))
            and abs(calib.T[1]) < 1e-9
            and abs(calib.T[2]) < 1e-9
            and left == right
        )
        if self.identity:
            self.K = (left.fx, left.fy, left.cx, left.cy)
            self._maps = None
            r1 = np.eye(3)
        else:
            self.K = (
                float(p1[0, 0]),
                float(p1[1, 1]),
                float(p1[0, 2]),
                float(p1[1, 2]),
            )
            self._maps = (
                cv2.initUndistortRectifyMap(k1, d1, r1, p1, size, cv2.CV_16SC2),
                cv2.initUndistortRectifyMap(k2, d2, r2, p2, size, cv2.CV_16SC2),
            )
        self.baseline = calib.baseline
        self.left_from_rect = np.eye(4)
        self.left_from_rect[:3, :3] = np.asarray(r1, dtype=np.float64).T

    def rectify(
        self, left: np.ndarray, right: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Rectified ``(left, right)`` (same dtypes and channels as given)."""
        if left.shape[:2] != (self.height, self.width) or right.shape[:2] != (
            self.height,
            self.width,
        ):
            raise ValueError(
                f"stereo pair is {left.shape[1]}x{left.shape[0]}, the rectifier "
                f"expects {self.width}x{self.height}"
            )
        if self._maps is None:
            return left, right
        (l1, l2), (r1, r2) = self._maps
        return (
            cv2.remap(left, l1, l2, cv2.INTER_LINEAR),
            cv2.remap(right, r1, r2, cv2.INTER_LINEAR),
        )


def _cv_lens(lens: CameraIntrinsics) -> tuple[np.ndarray, np.ndarray]:
    k = np.array(
        [[lens.fx, 0.0, lens.cx], [0.0, lens.fy, lens.cy], [0.0, 0.0, 1.0]], np.float64
    )
    return k, np.array(lens.dist, np.float64)


# -- disparity backends -------------------------------------------------------


class DepthBackend(Protocol):
    """Disparity on a rectified GRAY8 pair: ``float32`` pixels, ``<= 0`` = none."""

    name: str

    def disparity(self, left: np.ndarray, right: np.ndarray) -> np.ndarray: ...


def disparity_range(fx: float, baseline: float, min_depth: float) -> int:
    """Disparity search range (a multiple of 16) that reaches ``min_depth``."""
    d = fx * baseline / max(min_depth, 1e-3)
    return int(min(256, max(16, math.ceil(d / 16.0) * 16)))


class SgbmBackend:
    """OpenCV semi-global block matching (CPU)."""

    name = "sgbm"

    def __init__(self, num_disparities: int = 64, block: int = 5) -> None:
        self.num_disparities = int(num_disparities)
        self.block = int(block)
        self._sgbm = cv2.StereoSGBM_create(
            minDisparity=0,
            numDisparities=self.num_disparities,
            blockSize=self.block,
            P1=8 * self.block * self.block,
            P2=32 * self.block * self.block,
            disp12MaxDiff=1,
            uniquenessRatio=10,
            speckleWindowSize=60,
            speckleRange=2,
            preFilterCap=31,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
        )

    def disparity(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        raw = self._sgbm.compute(left, right)
        return raw.astype(np.float32) * (1.0 / 16.0)


class VpiBackend:
    """NVIDIA VPI stereo disparity (CUDA, or the OFA engine on Orin and Thor).

    VPI returns disparity in Q10.5 fixed point; values come back as pixels.
    Raises at construction when ``vpi`` is missing.
    """

    name = "vpi"

    def __init__(self, num_disparities: int = 64, block: int = 5) -> None:
        import vpi  # noqa: PLC0415 - only on Jetson

        self._vpi = vpi
        self.num_disparities = int(num_disparities)
        self.block = int(block)
        self._backend = vpi.Backend.CUDA

    def disparity(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        vpi = self._vpi
        with self._backend:
            vl = vpi.asimage(np.ascontiguousarray(left)).convert(vpi.Format.Y16_ER)
            vr = vpi.asimage(np.ascontiguousarray(right)).convert(vpi.Format.Y16_ER)
            out = vpi.stereodisp(
                vl, vr, window=self.block, maxdisp=self.num_disparities
            )
            raw = np.asarray(out.cpu())
        disp = raw.astype(np.float32) * (1.0 / 32.0)
        # Negative values and the 0x7fff fill mark pixels without a match.
        disp[(raw <= 0) | (raw >= 0x7FFF)] = 0.0
        return disp


def vpi_available() -> bool:
    try:
        import vpi  # noqa: F401, PLC0415

        return True
    except Exception:  # noqa: BLE001 - any import failure means no VPI
        return False


def make_backend(
    num_disparities: int, block: int = 5, prefer: str = "auto"
) -> DepthBackend:
    """VPI when ``prefer`` is ``"auto"``/``"vpi"`` and it imports, else SGBM."""
    if prefer in ("auto", "vpi") and vpi_available():
        try:
            return VpiBackend(num_disparities, block)
        except Exception as exc:  # noqa: BLE001 - fall back to the CPU
            _logger.info("scene: VPI stereo unavailable (%s); using SGBM", exc)
    return SgbmBackend(num_disparities, block)


# -- one pair to one depth frame ---------------------------------------------


class StereoDepth:
    """Rectify a pair and compute depth in the rectified left frame.

    ``scale`` < 1 matches on a downscaled pair (faster, but each pixel of
    disparity then spans more depth). Depth beyond ``[min_depth, max_depth]``
    becomes 0, and so do the pixels :func:`clean_depth` drops. ``decimate=2``
    returns half the matched size, each 2x2 block averaged when its depths
    agree (:func:`decimate_depth`); :attr:`K`, :attr:`out_w` and
    :attr:`out_h` describe the returned image. A backend that fails at
    runtime (a VPI error) is replaced by SGBM for the rest of the run.
    """

    def __init__(
        self,
        calib: StereoCalibration,
        width: int,
        height: int,
        *,
        scale: float = DEFAULT_SCALE,
        min_depth: float = 0.3,
        max_depth: float = MAX_DEPTH_M,
        backend: str = "auto",
        block: int = 5,
        decimate: int = 1,
        clean: bool = True,
    ) -> None:
        self.rectifier = Rectifier(calib, width, height)
        self.scale = float(scale)
        self.match_w = max(16, int(round(width * self.scale)))
        self.match_h = max(16, int(round(height * self.scale)))
        sx, sy = self.match_w / width, self.match_h / height
        fx, fy, cx, cy = self.rectifier.K
        self.match_K = (
            fx * sx,
            fy * sy,
            (cx + 0.5) * sx - 0.5,
            (cy + 0.5) * sy - 0.5,
        )
        self.decimate = 2 if decimate >= 2 else 1
        self.clean = bool(clean)
        self.out_w = self.match_w // self.decimate
        self.out_h = self.match_h // self.decimate
        d = self.decimate
        mfx, mfy, mcx, mcy = self.match_K
        self.K = (mfx / d, mfy / d, (mcx + 0.5) / d - 0.5, (mcy + 0.5) / d - 0.5)
        self.min_depth = max(float(min_depth), MIN_DEPTH_M)
        self.max_depth = float(max_depth)
        ndisp = disparity_range(
            self.match_K[0], self.rectifier.baseline, self.min_depth
        )
        self.backend = make_backend(ndisp, block, backend)
        self._block = block
        self._ndisp = ndisp

    @property
    def left_from_rect(self) -> np.ndarray:
        return self.rectifier.left_from_rect

    def compute(
        self, left: np.ndarray, right: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """``(depth f32[h, w] m, rgb u8[h, w, 3])`` at the output size."""
        rl, rr = self.rectifier.rectify(left, right)
        size = (self.match_w, self.match_h)
        if rl.shape[1] != self.match_w or rl.shape[0] != self.match_h:
            rl = cv2.resize(rl, size, interpolation=cv2.INTER_AREA)
            rr = cv2.resize(rr, size, interpolation=cv2.INTER_AREA)
        if rl.ndim == 3:
            rgb = np.ascontiguousarray(rl[..., :3])
            gl = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        else:
            gl = rl
            rgb = cv2.cvtColor(rl, cv2.COLOR_GRAY2RGB)
        gr = rr if rr.ndim == 2 else cv2.cvtColor(rr[..., :3], cv2.COLOR_RGB2GRAY)
        try:
            disp = self.backend.disparity(gl, gr)
        except Exception as exc:  # noqa: BLE001 - VPI failing at runtime
            if isinstance(self.backend, SgbmBackend):
                raise
            _logger.warning(
                "scene: %s stereo failed (%s); using SGBM", self.backend.name, exc
            )
            self.backend = SgbmBackend(self._ndisp, self._block)
            disp = self.backend.disparity(gl, gr)
        fb = self.match_K[0] * self.rectifier.baseline
        with np.errstate(divide="ignore", invalid="ignore"):
            depth = np.where(disp > 0.5, fb / disp, 0.0).astype(np.float32)
        depth[(depth < self.min_depth) | (depth > self.max_depth)] = 0.0
        if self.clean:
            depth = clean_depth(depth)
        if self.decimate == 2:
            depth = decimate_depth(depth)
            rgb = cv2.resize(
                rgb, (self.out_w, self.out_h), interpolation=cv2.INTER_AREA
            )
        return depth, rgb

    def frame(
        self, slot: str, t: float, left: np.ndarray, right: np.ndarray
    ) -> DepthFrame:
        depth, rgb = self.compute(left, right)
        return DepthFrame(
            slot=slot,
            t=float(t),
            depth=depth,
            rgb=rgb,
            K=self.K,
            w=self.out_w,
            h=self.out_h,
        )


# -- cleaning ------------------------------------------------------------------


def clean_depth(
    depth: np.ndarray, *, edge_rel: float = EDGE_REL, speck_px: int = SPECK_PX
) -> np.ndarray:
    """``depth`` with edge pixels and small specks set to 0 (a new array).

    * A pixel whose valid 3x3 neighbours span more than ``edge_rel`` of its
      depth is on a depth edge. Stereo gives such pixels a depth between the
      near and the far surface, which shows as a fringe of points floating
      off every object's outline.
    * A region of similar depth (neighbours within 4%) smaller than
      ``speck_px`` pixels, scaled to the image size, is a mismatch.
    """
    d = np.asarray(depth, np.float32)
    valid = d > 0
    if not valid.any():
        return d.copy()
    kernel = np.ones((3, 3), np.uint8)
    hi = cv2.dilate(d, kernel)
    lo = cv2.erode(np.where(valid, d, np.float32(np.inf)), kernel)
    out = np.where(valid & (hi - lo <= edge_rel * d), d, np.float32(0.0))
    area = speck_px * out.size / (640 * 400)
    if area >= 2:
        # Group pixels into regions of continuous depth on a quantized
        # inverse depth (disparity-like) image; drop the small ones.
        inv = np.zeros(out.shape, np.int16)
        ok = out > 0
        inv[ok] = np.clip(1000.0 / out[ok], 1, 32000).astype(np.int16)
        # filterSpeckles: newVal 0, maxSpeckleSize, maxDiff in inv units.
        # 1000/z units: 4% of depth at 1 m is 40, at 3 m 13.
        cv2.filterSpeckles(inv, 0, int(area), 12)
        out[inv == 0] = 0.0
    return out


def decimate_depth(depth: np.ndarray, *, agree_rel: float = 0.03) -> np.ndarray:
    """Half-size depth: each 2x2 block's mean where all four agree, else 0."""
    h, w = depth.shape[0] // 2 * 2, depth.shape[1] // 2 * 2
    blk = np.asarray(depth[:h, :w], np.float32).reshape(h // 2, 2, w // 2, 2)
    lo = blk.min(axis=(1, 3))
    hi = blk.max(axis=(1, 3))
    mean = blk.mean(axis=(1, 3))
    good = (lo > 0) & (hi - lo <= agree_rel * mean)
    return np.where(good, mean, np.float32(0.0)).astype(np.float32)
