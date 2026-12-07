"""Image helpers for the agent: pixel grids, color blobs, lidar pictures.

The model picks things in images by pixel coordinates. A light labelled grid
on the image it sees makes those coordinates accurate; the tools then turn a
pixel into a 3D point with the frame's depth (see
:meth:`~.robot.CameraFrame.point_in_torso`).
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from .robot import CameraFrame, LidarScan

# Named colors for the color finder: hue ranges (OpenCV hue 0-180).
COLOR_HUES: dict[str, list[tuple[int, int]]] = {
    "red": [(0, 8), (170, 180)],
    "orange": [(8, 20)],
    "yellow": [(20, 35)],
    "green": [(35, 85)],
    "cyan": [(85, 100)],
    "blue": [(100, 130)],
    "purple": [(130, 150)],
    "pink": [(150, 170)],
}


def grid_overlay(rgb: np.ndarray, step: int = 100) -> np.ndarray:
    """A copy of ``rgb`` with a thin labelled pixel grid every ``step`` px."""
    img = rgb.copy()
    h, w = img.shape[:2]
    color = (255, 255, 255)
    shadow = (0, 0, 0)
    for x in range(step, w, step):
        img[:, x] = (img[:, x].astype(np.int32) * 0.5 + 127).astype(np.uint8)
        cv2.putText(img, str(x), (x + 2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, shadow, 2)
        cv2.putText(img, str(x), (x + 2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)
    for y in range(step, h, step):
        img[y, :] = (img[y, :].astype(np.int32) * 0.5 + 127).astype(np.uint8)
        cv2.putText(img, str(y), (2, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.35, shadow, 2)
        cv2.putText(img, str(y), (2, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)
    return img


def mark_points(rgb: np.ndarray, points: list[tuple[float, float, str]]) -> np.ndarray:
    """A copy of ``rgb`` with labelled crosshairs at pixel ``(u, v, label)``."""
    img = rgb.copy()
    for u, v, label in points:
        c = (int(round(u)), int(round(v)))
        cv2.drawMarker(img, c, (0, 0, 0), cv2.MARKER_CROSS, 18, 4)
        cv2.drawMarker(img, c, (255, 230, 0), cv2.MARKER_CROSS, 18, 2)
        if label:
            cv2.putText(
                img,
                label,
                (c[0] + 8, c[1] - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 0, 0),
                3,
            )
            cv2.putText(
                img,
                label,
                (c[0] + 8, c[1] - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 230, 0),
                1,
            )
    return img


def encode_jpeg(rgb: np.ndarray, quality: int = 82, max_side: int = 1024) -> bytes:
    return CameraFrame("image", rgb, (1.0, 1.0, 0.0, 0.0)).jpeg(quality, max_side)


def find_color(
    frame: CameraFrame,
    color: str | None = None,
    rgb: tuple[int, int, int] | None = None,
    *,
    min_area: int = 40,
    max_blobs: int = 5,
) -> list[dict[str, Any]]:
    """Blobs of a named color (or near an RGB value), largest first.

    Each blob has its pixel centroid, bounding box, area, and the torso-frame
    point under the centroid when the frame has depth and a pose.
    """
    img = frame.rgb
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    if color is not None:
        ranges = COLOR_HUES.get(color.lower())
        if ranges is None:
            raise ValueError(
                f"Unknown color {color!r}. Use one of {', '.join(COLOR_HUES)}, or give rgb."
            )
        mask = np.zeros(img.shape[:2], np.uint8)
        for lo, hi in ranges:
            mask |= cv2.inRange(hsv, (lo, 90, 60), (hi, 255, 255))
    elif rgb is not None:
        target = np.array(rgb, np.float32)
        dist = np.linalg.norm(img.astype(np.float32) - target, axis=2)
        mask = (dist < 60).astype(np.uint8) * 255
    else:
        raise ValueError("Give a color name or an rgb value.")
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
    blobs = []
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x, y, w, h = (int(stats[i, k]) for k in (0, 1, 2, 3))
        u, v = (float(c) for c in centroids[i])
        blob: dict[str, Any] = {
            "pixel": [round(u, 1), round(v, 1)],
            "box": [x, y, x + w, y + h],
            "area": area,
        }
        if frame.depth is not None and frame.T_torso_cam is not None:
            sel = labels == i
            d = frame.depth[sel]
            d = d[np.isfinite(d) & (d > 0)]
            if d.size:
                z = float(np.median(d))
                fx, fy, cx, cy = frame.K
                p = np.array([(u - cx) / fx * z, (v - cy) / fy * z, z])
                pt = frame.T_torso_cam[:3, :3] @ p + frame.T_torso_cam[:3, 3]
                blob["pointTorso"] = [round(float(c), 4) for c in pt]
                # The blob's highest point (smallest torso z is lowest): the
                # top surface for a top-down grasp.
                vv, uu = np.nonzero(sel & np.isfinite(frame.depth) & (frame.depth > 0))
                if vv.size:
                    zz = frame.depth[vv, uu]
                    cam = np.stack([(uu - cx) / fx * zz, (vv - cy) / fy * zz, zz], 1)
                    pts = cam @ frame.T_torso_cam[:3, :3].T + frame.T_torso_cam[:3, 3]
                    blob["topZTorso"] = round(float(np.percentile(pts[:, 2], 95)), 4)
        blobs.append(blob)
    blobs.sort(key=lambda b: -b["area"])
    return blobs[:max_blobs]


def lidar_image(scan: LidarScan, size: int = 480, radius: float = 6.0) -> np.ndarray:
    """A top-down picture of a scan: robot at the centre, +x (forward) up.

    Points are colored by height; grid rings every metre.
    """
    img = np.full((size, size, 3), 18, np.uint8)
    c = size // 2
    scale = c / radius
    for r in range(1, int(radius) + 1):
        cv2.circle(img, (c, c), int(r * scale), (50, 50, 50), 1)
        cv2.putText(
            img,
            f"{r}m",
            (c + 3, c - int(r * scale) + 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (90, 90, 90),
            1,
        )
    pts = np.asarray(scan.points, float)
    if len(pts):
        keep = (pts[:, 2] > 0.05) & (pts[:, 2] < 2.0)
        pts = pts[keep]
        # Image up is +x, image left is +y.
        u = (c - pts[:, 1] * scale).astype(int)
        v = (c - pts[:, 0] * scale).astype(int)
        ok = (u >= 0) & (u < size) & (v >= 0) & (v < size)
        hue = np.clip(pts[ok, 2] / 2.0 * 120, 0, 120).astype(np.uint8)
        hsv = np.stack([hue, np.full_like(hue, 220), np.full_like(hue, 255)], 1)[None]
        colors = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)[0]
        img[v[ok], u[ok]] = colors
    # The robot: a triangle pointing forward.
    tri = np.array([[c, c - 10], [c - 7, c + 8], [c + 7, c + 8]], np.int32)
    cv2.fillPoly(img, [tri], (239, 244, 131))
    return img


def describe_frame(frame: CameraFrame) -> dict[str, Any]:
    w, h = frame.size
    fx, fy, cx, cy = frame.K
    out: dict[str, Any] = {
        "camera": frame.camera,
        "width": w,
        "height": h,
        "hfovDeg": round(math.degrees(2 * math.atan(w / (2 * fx))), 1),
        "depth": frame.depth is not None,
    }
    if frame.T_torso_cam is not None:
        out["cameraPositionTorso"] = [
            round(float(v), 3) for v in frame.T_torso_cam[:3, 3]
        ]
    return out
