"""Check the Teleop live view on a robot: video alignment and the stream.

Run on the robot with the axol venv's Python. Two modes:

``align`` opens the head camera with the ZED SDK, so run it only while the
robot is idle (no operation running), and always under ``timeout``. It grabs
one exposure as the SDK's rectified left image and as the raw left image,
then fits the rotation that maps the live view's UVs onto the SDK's
rectification (:func:`almond_axol.scene.live.fit_alignment`)::

    curl -sk https://localhost:8001/api/update/status   # "idle": true
    timeout 60 python live_view_check.py align --serial 51617969 --out /tmp/lv
    pgrep -af live_view_check                           # nothing left

    PASS: residual rotation <= 0.25 deg (<= 4.4 mm at 1 m) and the fit lowers
          the gray difference. Otherwise pass the printed rotation as
          ``EngineOptions.live_align``.

It saves ``rect.png`` (SDK), ``raw.png`` and ``warped.png`` (the raw image
through the live view's mapping, before the fit) in ``--out``; flick
between ``rect.png`` and ``warped.png`` to see any shift.

``stream`` reads the scene socket the way the control panel does, while
Teleop runs, and never opens a camera::

    timeout 60 python live_view_check.py stream --seconds 20

It prints the live frame rate, bytes per second, how old each frame is when
it arrives (the depth's age, which sets how far the surface slides while the
head moves), and the share of live points that land on a fused voxel.

    PASS: >= 5 frames/s, <= 600 KB/s of live view, median age <= 0.25 s,
          >= 90 % of live points within one 2 cm cell of a voxel.

When the installed package predates the live view, copy
``almond_axol/scene/live.py`` next to this script and pass ``--live-py``.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import ssl
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np


def _live(path: str | None) -> Any:
    if path:
        name = "almond_axol.scene.live"
        spec = importlib.util.spec_from_file_location(name, path)
        assert spec and spec.loader
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module
    from almond_axol.scene import live  # noqa: PLC0415

    return live


def align(args: argparse.Namespace) -> int:
    import cv2  # noqa: PLC0415
    import pyzed.sl as sl  # noqa: PLC0415

    live = _live(args.live_py)
    init = sl.InitParameters()
    init.camera_image_flip = sl.FLIP_MODE.OFF
    init.set_from_serial_number(int(args.serial))
    init.camera_resolution = getattr(sl.RESOLUTION, args.resolution)
    init.camera_fps = 30
    # The depth mode Teleop's head camera runs, so the SDK's self
    # calibration matches what the scene fuses.
    init.depth_mode = getattr(sl.DEPTH_MODE, args.depth_mode)
    cam = sl.Camera()
    err = cam.open(init)
    if err != sl.ERROR_CODE.SUCCESS:
        print(f"Can't open camera {args.serial}: {err}")
        return 2
    try:
        info = cam.get_camera_information()
        lc = info.camera_configuration.calibration_parameters.left_cam
        K_rect = (float(lc.fx), float(lc.fy), float(lc.cx), float(lc.cy))
        rect_mat, raw_mat = sl.Mat(), sl.Mat()
        runtime = sl.RuntimeParameters()
        for _ in range(args.settle):
            cam.grab(runtime)
        if cam.grab(runtime) != sl.ERROR_CODE.SUCCESS:
            print("No frame from the camera.")
            return 2
        cam.retrieve_image(rect_mat, sl.VIEW.LEFT)
        cam.retrieve_image(raw_mat, sl.VIEW.LEFT_UNRECTIFIED)
        rect = rect_mat.get_data()[..., :3].copy()
        raw = raw_mat.get_data()[..., :3].copy()
    finally:
        cam.close()

    lens, R = live.rectification_rotation(int(args.serial), args.resolution)
    rotvec, before, after = live.fit_alignment(rect, raw, K_rect, lens, R)
    deg = float(np.degrees(np.linalg.norm(rotvec)))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    h, w = rect.shape[:2]
    uv = live.raw_uv_map(K_rect, (w, h), lens, R)
    mx = (uv[..., 0] * raw.shape[1] - 0.5).astype(np.float32)
    my = (uv[..., 1] * raw.shape[0] - 0.5).astype(np.float32)
    warped = cv2.remap(raw, mx, my, cv2.INTER_LINEAR)
    cv2.imwrite(str(out / "rect.png"), rect)
    cv2.imwrite(str(out / "raw.png"), raw)
    cv2.imwrite(str(out / "warped.png"), warped)
    ok = deg <= 0.25 and after <= before
    print(
        json.dumps(
            {
                "serial": int(args.serial),
                "resolution": args.resolution,
                "size": [w, h],
                "K_rect": K_rect,
                "live_align": [round(float(v), 6) for v in rotvec],
                "rotation_deg": round(deg, 4),
                "offset_mm_at_1m": round(float(np.linalg.norm(rotvec)) * 1000, 2),
                "offset_px": round(float(np.linalg.norm(rotvec)) * K_rect[0], 2),
                "gray_diff_before": round(before, 2),
                "gray_diff_after": round(after, 2),
                "verdict": "PASS" if ok else "FAIL",
            }
        )
    )
    return 0 if ok else 1


def stream(args: argparse.Namespace) -> int:
    from websockets.sync.client import connect  # noqa: PLC0415

    from almond_axol.scene import protocol as scn  # noqa: PLC0415

    live = _live(args.live_py)
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    url = f"wss://localhost:{args.port}/api/scene/ws?live=1&lod=0"
    setup = None
    frames: list[Any] = []
    ages: list[float] = []
    live_bytes = 0
    other_bytes = 0
    chunks: dict[tuple[int, int, int], np.ndarray] = {}
    with connect(url, ssl=ctx, max_size=None, open_timeout=10) as ws:
        ws.send(
            json.dumps(
                {
                    "type": "view",
                    "lod": 0,
                    "budget": 4_000_000,
                    "focus": [0, 0, 0],
                    "live": True,
                }
            )
        )
        end = time.monotonic() + args.seconds
        while time.monotonic() < end:
            try:
                msg = ws.recv(timeout=max(0.05, end - time.monotonic()))
            except TimeoutError:
                break
            if isinstance(msg, str):
                other_bytes += len(msg)
                continue
            kind = live.message_kind(msg)
            if kind == "setup":
                live_bytes += len(msg)
                setup = live.decode_setup(msg)
            elif kind == "frame":
                live_bytes += len(msg)
                frame = live.decode_frame(msg)
                ages.append(time.perf_counter() - frame.t)
                frames.append(frame)
            elif scn.is_scene_chunk(msg):
                other_bytes += len(msg)
                c = scn.decode_chunk(msg)
                if c.lod == 0:
                    if c.n:
                        chunks[c.key] = scn.chunk_points(c)
                    else:
                        chunks.pop(c.key, None)
    result: dict[str, Any] = {
        "seconds": args.seconds,
        "live_frames": len(frames),
        "live_fps": round(len(frames) / args.seconds, 2),
        "live_kb_s": round(live_bytes / args.seconds / 1000, 1),
        "scene_kb_s": round(other_bytes / args.seconds / 1000, 1),
        "frame_kb": round(live_bytes / max(1, len(frames)) / 1000, 1),
        "age_s_median": round(float(np.median(ages)), 3) if ages else None,
        "age_s_p90": round(float(np.percentile(ages, 90)), 3) if ages else None,
    }
    on_voxel = None
    if setup is not None and frames and chunks:
        frame = frames[-1]
        fx, fy, cx, cy = setup.K
        v, u = np.nonzero(frame.depth > 0)
        z = frame.depth[v, u]
        cam = np.stack([(u - cx) / fx * z, (v - cy) / fy * z, z, np.ones_like(z)])
        with np.errstate(all="ignore"):  # macOS Accelerate's spurious matmul flags
            pts = (frame.T_scene_cam @ cam)[:3].T
        near = pts[z < 3.0][:: max(1, int(np.sum(z < 3.0)) // 4000)]
        keys = {
            tuple(k)
            for k in np.floor(np.concatenate(list(chunks.values())) / scn.VOXEL).astype(
                int
            )
        }
        cells = np.floor(near / scn.VOXEL).astype(int)
        hits = [
            any(
                (c[0] + dx, c[1] + dy, c[2] + dz) in keys
                for dx in (-1, 0, 1)
                for dy in (-1, 0, 1)
                for dz in (-1, 0, 1)
            )
            for c in cells
        ]
        on_voxel = round(float(np.mean(hits)), 3) if hits else None
    result["on_voxel"] = on_voxel
    ok = (
        result["live_fps"] >= 5
        and result["live_kb_s"] <= 600
        and ages
        and result["age_s_median"] <= 0.25
        and on_voxel is not None
        and on_voxel >= 0.9
    )
    result["verdict"] = "PASS" if ok else "FAIL"
    print(json.dumps(result))
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--live-py", help="a live.py to load instead of the installed one"
    )
    sub = parser.add_subparsers(dest="mode", required=True)
    a = sub.add_parser("align", help="fit the video alignment (opens the head camera)")
    a.add_argument("--serial", required=True)
    a.add_argument("--resolution", default="HD1200")
    a.add_argument("--depth-mode", default="NEURAL_LIGHT")
    a.add_argument("--settle", type=int, default=15, help="frames to skip first")
    a.add_argument("--out", default="/tmp/live_view_check")
    s = sub.add_parser("stream", help="read the live view off the scene socket")
    s.add_argument("--seconds", type=float, default=20.0)
    s.add_argument("--port", type=int, default=8001)
    args = parser.parse_args()
    return align(args) if args.mode == "align" else stream(args)


if __name__ == "__main__":
    sys.exit(main())
