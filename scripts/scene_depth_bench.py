"""What the ZED SDK's neural depth costs the head camera's headset stream.

Run on the robot, from a checkout or a copy of the package, while the robot is
idle. It opens the head camera the way the camera relay does (stream-type 7,
one side-by-side NVENC stream at 30 fps from a 60 fps capture) and stops when
an operation starts.

    # Each run is one mode. Compare sdk against base and pair.
    timeout 60 python scripts/scene_depth_bench.py run base 30 HD1200 out/base --serial S
    timeout 60 python scripts/scene_depth_bench.py run pair 30 HD1200 out/pair --serial S
    timeout 60 python scripts/scene_depth_bench.py run sdk 30 HD1200 out/sdk --serial S

    # Depth quality: SGBM on the saved pairs against the saved SDK maps.
    python scripts/scene_depth_bench.py quality out/pair out/sdk --serial S --res HD1200

Modes: ``base`` is the headset stream alone, ``pair`` adds the stereo-pair
branch the scene's SGBM reads, ``sdk`` adds zedsrc's depth-shm export. To test
a scratch build of the patched plugin, set ``GST_PLUGIN_PATH`` to its folder
and ``GST_REGISTRY_1_0`` to a scratch registry file.

``run`` prints one JSON line (and writes ``<out>.json``):

* ``src_missing_frames``: exposures the source skipped (PTS gaps at 60 fps);
* ``enc_fps``, ``enc_lat_ms_*``, ``enc_interval_ms_*``: the headset stream's
  frame rate, exposure-to-encoder latency and frame spacing;
* ``depth_fps_got``, ``depth_lat_ms_*``, ``compute_ms_*``: depth maps the
  reader got, their age when read, and zedsrc's time per depth map;
* ``proc_cpu_pct`` and ``gr3d_pct_*`` (GPU load: nvidia-smi where it reports
  the integrated GPU, as on Thor, else tegrastats' GR3D_FREQ).

``quality`` puts each depth map through the scene's own path (SGBM via
:class:`~almond_axol.scene.stereo.StereoDepth`, SDK maps via
:class:`~almond_axol.scene.sdk_depth.SdkDepth`), fits the floor plane in the
camera frame, and reports fill, points below the floor and floor flatness.
It needs no camera pose, so the two runs only need the same view.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import ssl
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

STATUS_URL = "https://localhost:8001/api/update/status"
SBS_FPS = 60


def robot_idle(url: str = STATUS_URL) -> bool:
    """True when the control panel reports no operation running."""
    ctx = ssl._create_unverified_context()  # noqa: S323 - the robot's own cert
    try:
        with urllib.request.urlopen(url, context=ctx, timeout=2) as r:  # noqa: S310
            return bool(json.load(r).get("idle"))
    except Exception:  # noqa: BLE001
        return False


# -- run ------------------------------------------------------------------------------


def summarize(
    src_pts: list[tuple[float, int]],
    enc: list[tuple[float, float]],
    depth_lat: list[float],
    compute: list[float],
    gr3d: list[float],
    *,
    warm: float,
    seconds: float,
    cpu_pct: float,
) -> dict[str, Any]:
    """The run's numbers from the probes' samples (perf_counter seconds)."""
    pts = np.array([p for t, p in src_pts if t > warm], dtype=np.int64)
    d = np.diff(pts) / 1e6
    frame_ms = 1000 / SBS_FPS
    e = np.array([(t, c) for t, c in enc if t > warm]).reshape(-1, 2)
    lat = (e[:, 0] - e[:, 1]) * 1e3 if len(e) else np.zeros(1)
    ei = np.diff(e[:, 0]) * 1e3 if len(e) > 1 else np.zeros(1)

    def pct(values: Any, q: float, scale: float = 1.0) -> float | None:
        return (
            round(float(np.percentile(values, q)) * scale, 1) if len(values) else None
        )

    return {
        "seconds": round(seconds, 1),
        "src_fps": round((len(pts) - 1) / max(1e-9, (pts[-1] - pts[0]) / 1e9), 2)
        if len(pts) > 1
        else 0,
        "src_gaps": int((d > 1.5 * frame_ms).sum()),
        "src_missing_frames": int(np.maximum(np.round(d / frame_ms) - 1, 0).sum()),
        "src_dt_max_ms": round(float(d.max()), 1) if len(d) else None,
        "enc_fps": round((len(e) - 1) / max(1e-9, e[-1, 0] - e[0, 0]), 2)
        if len(e) > 1
        else 0,
        "enc_lat_ms_p50": pct(lat, 50),
        "enc_lat_ms_p95": pct(lat, 95),
        "enc_lat_ms_p99": pct(lat, 99),
        "enc_lat_ms_max": round(float(lat.max()), 1),
        "enc_interval_ms_p99": pct(ei, 99),
        "enc_interval_ms_max": round(float(ei.max()), 1),
        "depth_frames": len(depth_lat),
        "depth_fps_got": round(len(depth_lat) / max(1e-9, seconds), 2),
        "depth_lat_ms_p50": pct(depth_lat, 50, 1e3),
        "depth_lat_ms_p95": pct(depth_lat, 95, 1e3),
        "compute_ms_p50": pct(compute, 50),
        "compute_ms_p95": pct(compute, 95),
        "proc_cpu_pct": round(cpu_pct, 1),
        "gr3d_pct_mean": round(float(np.mean(gr3d)), 1) if gr3d else None,
        "gr3d_pct_p95": pct(gr3d, 95),
    }


def gr3d_from_tegrastats(
    lines: list[tuple[float, str]], t0: float, t1: float
) -> list[float]:
    """GPU load samples (%) between ``t0`` and ``t1``.

    Reads tegrastats lines (``GR3D_FREQ 37%``) and nvidia-smi CSV lines
    (``37, 5.12``: utilization, then power).
    """
    out = []
    for t, line in lines:
        if not t0 <= t <= t1:
            continue
        try:
            if "GR3D_FREQ" in line:
                out.append(float(line.split("GR3D_FREQ")[1].split("%")[0].split()[0]))
            elif "," in line:
                out.append(float(line.split(",")[0]))
        except (IndexError, ValueError):
            pass
    return out


def gpu_sampler_cmd(seconds: float) -> list[str]:
    """A command printing GPU load every 250 ms for ``seconds`` (and a margin)."""
    limit = ["timeout", str(int(seconds) + 40)]
    smi = shutil.which("nvidia-smi")
    if smi:
        probe = subprocess.run(
            [smi, "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if probe.returncode == 0 and probe.stdout.strip().split(",")[0].isdigit():
            return limit + [
                smi,
                "--query-gpu=utilization.gpu,power.draw",
                "--format=csv,noheader,nounits",
                "-lms",
                "250",
            ]
    return limit + ["tegrastats", "--interval", "250"]


def run(args: argparse.Namespace) -> int:
    if not robot_idle():
        print("The robot is running an operation. Try again when it is idle.")
        return 2
    from almond_axol.video import gst_zed
    from almond_axol.video.depth_frames import (
        DepthMapReader,
        DepthMapWriter,
        StereoPairReader,
        StereoPairWriter,
    )
    from almond_axol.video.depth_specs import pair_dims

    out = args.out
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    dims = pair_dims(*gst_zed._RESOLUTION_DIMS[args.res])
    kw: dict[str, Any] = {}
    writer: Any = None
    if args.mode == "sdk":
        print("zedsrc exports depth:", gst_zed.zedsrc_exports_depth(), flush=True)
        writer = DepthMapWriter("overhead", *dims)
        kw = {
            "sdk_depth": writer,
            "sdk_depth_fps": args.depth_fps,
            "sdk_depth_mode": args.depth_mode,
        }
    elif args.mode == "pair":
        writer = StereoPairWriter("overhead", *dims)
        kw = {
            "depth_sink": writer.publish,
            "depth_dims": dims,
            "depth_fps": args.depth_fps,
        }

    tegra = subprocess.Popen(
        gpu_sampler_cmd(args.seconds),
        stdout=subprocess.PIPE,
        text=True,
    )
    tegra_lines: list[tuple[float, str]] = []

    def read_tegra() -> None:
        for line in tegra.stdout:  # type: ignore[union-attr]
            tegra_lines.append((time.perf_counter(), line))

    threading.Thread(target=read_tegra, daemon=True).start()

    t_open = time.perf_counter()
    cam = gst_zed.ZedGstStereoCamera(
        args.serial,
        args.res,
        SBS_FPS,
        want_encoded=True,
        want_raw=False,
        encoded_eyes=[],
        encoded_sbs=True,
        **kw,
    )
    stop = threading.Event()
    src_pts: list[tuple[float, int]] = []
    enc: list[tuple[float, float]] = []
    depth_lat: list[float] = []
    compute: list[float] = []
    saved: list[tuple[np.ndarray, np.ndarray, float]] = []
    aborted = False
    try:
        cam.connect()
        opened_s = time.perf_counter() - t_open
        print(f"opened in {opened_s:.1f}s depth_ready={cam.depth_ready}", flush=True)
        Gst = cam._gst

        def on_src(_pad: Any, info: Any) -> Any:
            buf = info.get_buffer()
            if buf is not None:
                src_pts.append((time.perf_counter(), buf.pts))
            return Gst.PadProbeReturn.OK

        def on_enc(_pad: Any, info: Any) -> Any:
            buf = info.get_buffer()
            if buf is not None:
                now = time.perf_counter()
                try:
                    enc.append((now, cam._cap_perf_from_pts(buf.pts, now)))
                except RuntimeError:
                    pass
            return Gst.PadProbeReturn.OK

        pipe = cam._pipeline
        pipe.get_by_name(gst_zed._SOURCE_ELEMENT_NAME).get_static_pad("src").add_probe(
            Gst.PadProbeType.BUFFER, on_src
        )
        pipe.get_by_name("enc_s").get_static_pad("sink").add_probe(
            Gst.PadProbeType.BUFFER, on_enc
        )

        # Drain the headset stream like the WebRTC sender does.
        q = cam.sbs_view.subscribe()

        def drain() -> None:
            while not stop.is_set():
                try:
                    q.get(timeout=0.2)
                except Exception:  # noqa: BLE001
                    pass

        threading.Thread(target=drain, daemon=True).start()

        def depth_reader() -> None:
            if writer is None:
                return
            reader = (DepthMapReader if args.mode == "sdk" else StereoPairReader)(
                writer.meta
            )
            last = 0
            while not stop.is_set():
                reader.request()
                seq = reader.latest_seq()
                if seq != last and seq > 0:
                    now = time.perf_counter()
                    try:
                        a, b, cap = reader.read_latest()
                    except RuntimeError:
                        continue
                    last = reader.seq
                    depth_lat.append(now - cap)
                    if args.mode == "sdk":
                        compute.append(reader.compute_ms)
                    if len(saved) < 12 and len(depth_lat) % 5 == 0:
                        saved.append((a.copy(), b.copy(), cap))
                time.sleep(0.002)
            if args.mode == "sdk":
                np.save(out + "_K.npy", np.array(reader.K or (0, 0, 0, 0)))

        reader_thread = threading.Thread(target=depth_reader, daemon=True)
        reader_thread.start()
        if args.mode == "pair":
            cam.set_depth_enabled(True)

        ru0 = os.times()
        t0 = time.perf_counter()
        next_idle = t0 + 1.0
        while time.perf_counter() - t0 < args.seconds:
            time.sleep(0.1)
            if time.perf_counter() >= next_idle:
                next_idle += 1.0
                if not robot_idle():
                    aborted = True
                    break
        el = time.perf_counter() - t0
        ru1 = os.times()
        stop.set()
        reader_thread.join(timeout=2)
    finally:
        stop.set()
        cam.disconnect()
        tegra.terminate()
        if writer is not None:
            time.sleep(0.2)
            writer.close()

    cpu = (ru1.user - ru0.user + ru1.system - ru0.system) / el * 100
    res = {"mode": args.mode, "res": args.res, "depth_fps": args.depth_fps}
    res["open_s"] = round(opened_s, 1)
    res["aborted"] = aborted
    res.update(
        summarize(
            src_pts,
            enc,
            depth_lat,
            compute,
            gr3d_from_tegrastats(tegra_lines, t0 + 2.0, t0 + el),
            warm=t0 + 2.0,
            seconds=el,
            cpu_pct=cpu,
        )
    )
    print(json.dumps(res), flush=True)
    with open(out + ".json", "w") as f:
        json.dump(res, f)
    if saved:
        np.savez_compressed(
            out + "_frames.npz",
            a=np.stack([s[0] for s in saved]),
            b=np.stack([s[1] for s in saved]),
            t=np.array([s[2] for s in saved]),
        )
    if aborted:
        print("Stopped: an operation started.")
        return 3
    return 0


# -- quality --------------------------------------------------------------------------


def back_project(
    depth: np.ndarray, K: tuple[float, ...], rows: slice | None = None
) -> np.ndarray:
    """Camera-frame points (x right, y down, z forward) of the valid pixels."""
    fx, fy, cx, cy = K
    h, w = depth.shape
    v, u = np.mgrid[0:h, 0:w]
    if rows is not None:
        depth, u, v = depth[rows], u[rows], v[rows]
    ok = depth > 0
    z = depth[ok].astype(np.float64)
    return np.stack([(u[ok] - cx) / fx * z, (v[ok] - cy) / fy * z, z], axis=1)


def _height(points: np.ndarray, n: np.ndarray, d: float) -> np.ndarray:
    return points[:, 0] * n[0] + points[:, 1] * n[1] + points[:, 2] * n[2] + d


def fit_floor(
    points: np.ndarray, *, iters: int = 300, tol: float = 0.02, seed: int = 0
) -> tuple[np.ndarray, float] | None:
    """``(n, d)`` with ``n @ p + d`` the height above the floor, camera side positive."""
    if len(points) < 50:
        return None
    rng = np.random.default_rng(seed)
    best, best_n = None, 0
    for _ in range(iters):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        n = np.cross(b - a, c - a)
        norm = np.linalg.norm(n)
        if norm < 1e-9:
            continue
        n /= norm
        d = -float(n @ a)
        count = int((np.abs(_height(points, n, d)) < tol).sum())
        if count > best_n:
            best, best_n = (n, d), count
    if best is None:
        return None
    n, d = best
    # Refine on the inliers (least squares), then face the camera.
    inl = points[np.abs(_height(points, n, d)) < tol]
    centroid = inl.mean(axis=0)
    n = np.linalg.svd(inl - centroid, full_matrices=False)[2][-1]
    d = -float(n @ centroid)
    if d < 0:  # the camera (origin) is on the positive side
        n, d = -n, -d
    return n, d


def depth_quality(depth: np.ndarray, K: tuple[float, ...]) -> dict[str, float] | None:
    """Fill, points below the floor and floor flatness of one depth map.

    The floor is the dominant plane in the lower third of the image.
    """
    h = depth.shape[0]
    plane = fit_floor(back_project(depth, K, slice(2 * h // 3, h)))
    if plane is None:
        return None
    n, d = plane
    pts = back_project(depth, K)
    height = _height(pts, n, d)
    floor = np.abs(height) < 0.05
    return {
        "fill": float((depth > 0).mean()),
        "fill_lower_half": float((depth[h // 2 :] > 0).mean()),
        "below_3cm_pct": float((height < -0.03).mean() * 100),
        "below_10cm_pct": float((height < -0.10).mean() * 100),
        "floor_rms_mm": float(np.sqrt(np.mean(height[floor] ** 2)) * 1e3),
    }


def _mean(rows: list[dict[str, float]]) -> dict[str, float]:
    return {k: round(float(np.mean([r[k] for r in rows])), 2) for k in rows[0]}


def quality(args: argparse.Namespace) -> int:
    from almond_axol.scene.sdk_depth import SdkDepth
    from almond_axol.scene.stereo import StereoDepth, read_zed_stereo
    from almond_axol.scene.worker import INSERT_W

    report: dict[str, Any] = {}
    pairs = np.load(args.pair + "_frames.npz")
    left, right = pairs["a"], pairs["b"]
    h, w = left.shape[1:3]
    stereo = StereoDepth(
        read_zed_stereo(args.serial, args.res),
        w,
        h,
        scale=args.scale,
        max_depth=args.max_depth,
        backend="sgbm",
        decimate=2 if args.scale * w >= 2 * INSERT_W else 1,
    )
    rows = [
        depth_quality(stereo.compute(a, b)[0], stereo.K) for a, b in zip(left, right)
    ]
    rows = [r for r in rows if r]
    report["sgbm"] = _mean(rows) if rows else None

    maps = np.load(args.sdk + "_frames.npz")
    K = tuple(float(v) for v in np.load(args.sdk + "_K.npy"))
    dw = maps["a"].shape[2]
    sdk = SdkDepth(max_depth=args.max_depth, decimate=2 if dw >= 2 * INSERT_W else 1)
    rows = []
    for depth, rgb in zip(maps["a"], maps["b"]):
        f = sdk.frame("overhead", 0.0, depth, rgb, K)
        rows.append(depth_quality(f.depth, f.K))
    rows = [r for r in rows if r]
    report["sdk"] = _mean(rows) if rows else None
    print(json.dumps(report, indent=1))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="Measure one mode on the head camera.")
    r.add_argument("mode", choices=("base", "pair", "sdk"))
    r.add_argument("seconds", type=float)
    r.add_argument("res", help="Capture resolution, such as HD1200 or SVGA.")
    r.add_argument("out", help="Output path prefix.")
    r.add_argument("--serial", type=int, required=True, help="Head camera serial.")
    r.add_argument("--depth-fps", type=int, default=10)
    r.add_argument("--depth-mode", default="NEURAL_LIGHT")
    r.set_defaults(func=run)
    q = sub.add_parser("quality", help="Compare SGBM and SDK depth from two runs.")
    q.add_argument("pair", help="Output prefix of a pair run.")
    q.add_argument("sdk", help="Output prefix of an sdk run.")
    q.add_argument("--serial", type=int, required=True)
    q.add_argument("--res", default="HD1200")
    q.add_argument("--scale", type=float, default=1.0, help="SGBM match scale.")
    q.add_argument("--max-depth", type=float, default=6.0)
    q.set_defaults(func=quality)
    args = p.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
