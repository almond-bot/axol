"""Measure how far apart the lidar, the head camera and the wrist cameras put
the same surfaces.

Connects to a running ``axol serve`` (Teleop running, so the cameras stream),
reads each depth camera's newest frames from the 3D scene and a few seconds
of lidar scans, and registers them pairwise (:mod:`almond_axol.scene.align`):
the head camera against the lidar, and each wrist camera against the head
camera. It only reads: nothing moves and no setting changes.

Point each wrist camera at something with edges in every direction (a shelf
with boxes, a table edge and the wall behind it) before running. A floor or
a single wall can't show where along it a camera sits, and the report says
so.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import ssl
import time
from pathlib import Path
from typing import Any

import numpy as np

_logger = logging.getLogger(__name__)

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8001
CAPTURE_TIMEOUT_S = 30.0


def _ssl() -> ssl.SSLContext:
    # The server's certificate is self-signed.
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    return ctx


async def capture_clouds(
    host: str, port: int, frames: int, timeout_s: float = CAPTURE_TIMEOUT_S
) -> dict[str, list[bytes]]:
    """Each depth camera's first ``frames`` live point clouds (``LPC1``)."""
    import websockets

    from ..scene.clouds import cloud_slot, is_cloud

    got: dict[str, list[bytes]] = {}
    url = f"wss://{host}:{port}/api/scene/ws?clouds=1"
    async with websockets.connect(
        url,
        ssl=_ssl(),
        max_size=None,
        origin=f"https://{host}:{port}",
        open_timeout=30,
    ) as ws:
        await ws.send(
            json.dumps({"type": "view", "lod": 1, "budget": 1000, "clouds": True})
        )
        start = time.monotonic()
        seen_slots: set[str] = set()
        while time.monotonic() - start < timeout_s:
            try:
                msg = await asyncio.wait_for(ws.recv(), 2.0)
            except TimeoutError:
                continue
            if not isinstance(msg, bytes) or not is_cloud(msg):
                continue
            await ws.send(json.dumps({"type": "ack", "bytes": len(msg)}))
            slot = cloud_slot(msg)
            seen_slots.add(slot)
            got.setdefault(slot, []).append(msg)
            # Every camera that has sent a frame has sent enough, and the
            # cameras have had a few seconds to show up.
            if time.monotonic() - start > 3.0 and all(
                len(got[s]) >= frames for s in seen_slots
            ):
                break
    return got


async def capture_lidar(
    host: str, port: int, seconds: float
) -> tuple[np.ndarray | None, str | None]:
    """The lidar's points over ``seconds``, in the scene frame (each scan
    placed by the map's pose of the base when it was taken), or (None, why)."""
    import websockets

    from ..serve.lidar_link import decode_frame

    scans: dict[int, np.ndarray] = {}
    poses: dict[int, np.ndarray] = {}
    url = f"wss://{host}:{port}/api/lidar/ws?map=1"
    try:
        async with websockets.connect(
            url,
            ssl=_ssl(),
            max_size=None,
            origin=f"https://{host}:{port}",
            open_timeout=30,
        ) as ws:
            start = time.monotonic()
            while time.monotonic() - start < seconds + 5.0:
                try:
                    msg = await asyncio.wait_for(ws.recv(), 2.0)
                except TimeoutError:
                    continue
                if isinstance(msg, bytes):
                    if msg[:4] == b"LDR1":
                        seq, xyz, _refl = decode_frame(msg)
                        scans[seq] = np.asarray(xyz, np.float64)
                    continue
                data = json.loads(msg)
                if data.get("type") == "pose" and data.get("m"):
                    T = np.eye(4)
                    T[:3, :4] = np.asarray(data["m"], np.float64).reshape(3, 4)
                    poses[int(data.get("seq", -1))] = T
                if time.monotonic() - start > seconds and len(poses) >= 5:
                    break
    except OSError as exc:
        return None, f"the lidar socket failed: {exc}"
    if not scans:
        return None, "no lidar scans"
    if not poses:
        return None, "the lidar map has no pose for the robot yet"
    placed = []
    for seq, xyz in scans.items():
        T = poses.get(seq)
        if T is None:
            continue
        placed.append(xyz @ T[:3, :3].T + T[:3, 3])
    if not placed:
        return None, "no lidar scan has a pose"
    moved = _base_travel(list(poses.values()))
    if moved > 0.02:
        _logger.warning(
            "The base moved %.0f mm during the lidar capture; the lidar fit "
            "is less exact.",
            moved * 1000,
        )
    return np.concatenate(placed), None


def _base_travel(poses: list[np.ndarray]) -> float:
    xyz = np.array([T[:3, 3] for T in poses])
    return float(np.linalg.norm(xyz.max(axis=0) - xyz.min(axis=0)))


def run(
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    frames: int = 3,
    lidar_s: float = 3.0,
    output: str | None = None,
    save_clouds: str | None = None,
) -> dict[str, Any]:
    """Capture, compare and print. Returns the report as a dict."""
    from ..scene.align import Capture, Fit, compare, report_lines
    from ..scene.clouds import decode_cloud

    print(f"Reading the 3D scene's cameras from {host}:{port} ...", flush=True)
    raw = asyncio.run(capture_clouds(host, port, frames))
    if not raw:
        raise SystemExit(
            "No camera frames came from the 3D scene. Start Teleop, then run "
            "this again."
        )
    print(
        "Cameras: "
        + ", ".join(
            f"{slot} ({len(msgs)} frames)" for slot, msgs in sorted(raw.items())
        ),
        flush=True,
    )
    lidar, note = (None, "skipped")
    if lidar_s > 0:
        print(f"Reading {lidar_s:g} s of lidar scans ...", flush=True)
        lidar, note = asyncio.run(capture_lidar(host, port, lidar_s))
    if save_clouds:
        import pickle

        with open(save_clouds, "wb") as fh:
            pickle.dump({"clouds": raw, "lidar": lidar, "lidar_note": note}, fh)
        print(f"Saved the captured data to {save_clouds}.")
    clouds = {slot: [decode_cloud(m) for m in msgs] for slot, msgs in raw.items()}
    results = compare(Capture(clouds, lidar, note))
    print()
    for line in report_lines(results):
        print(line)
    report = {
        "captured_at": time.time(),
        "host": host,
        "cameras": {slot: len(m) for slot, m in raw.items()},
        "lidar_points": None if lidar is None else int(len(lidar)),
        "pairs": {
            k: (v.as_dict() if isinstance(v, Fit) else {"not_measured": v})
            for k, v in results.items()
        },
    }
    if output:
        Path(output).write_text(json.dumps(report, indent=2))
        print(f"\nSaved the report to {output}.")
    return report


def _add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--host",
        default=DEFAULT_HOST,
        help="The robot running axol serve (default: this computer).",
    )
    parser.add_argument(
        "--port", type=int, default=DEFAULT_PORT, help="axol serve's port."
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=3,
        help="Frames to read from each camera (default: 3).",
    )
    parser.add_argument(
        "--lidar-s",
        type=float,
        default=3.0,
        help="Seconds of lidar scans to read; 0 skips the lidar (default: 3).",
    )
    parser.add_argument(
        "--output", default=None, help="Save the report as JSON to this file."
    )
    parser.add_argument(
        "--save-clouds",
        default=None,
        help="Also save the captured camera frames and lidar points to this "
        "file, to compare again later.",
    )


def add_parser(subparsers: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    """Register the ``diag.sensor-align`` subcommand (for serve introspection)."""
    p = subparsers.add_parser(
        "diag.sensor-align",
        help="Measure how far apart the lidar and the cameras put the same surfaces.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=__doc__,
    )
    _add_arguments(p)
    p.set_defaults(func=run_cli)


def run_cli(args: argparse.Namespace) -> None:
    run(
        host=args.host,
        port=args.port,
        frames=args.frames,
        lidar_s=args.lidar_s,
        output=args.output,
        save_clouds=args.save_clouds,
    )


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(
        description="Measure how far apart the lidar, the head camera and the "
        "wrist cameras put the same surfaces."
    )
    _add_arguments(parser)
    run_cli(parser.parse_args(argv))


if __name__ == "__main__":
    main()
