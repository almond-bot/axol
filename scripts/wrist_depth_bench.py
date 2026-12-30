"""How good the wrist cameras' depth of a surface is, from where the arms stand.

Read-only: nothing moves and nothing is written on the robot, unless
``--save`` asks for the frames. Run it on the robot with Teleop on and the 3D
scene shown, with one or both grippers parked still over a bare surface, pointing
down, 3 to 20 cm above it (``--part`` leaves out something between the
fingers)::

    python scripts/wrist_depth_bench.py
    python scripts/wrist_depth_bench.py --true left=93.0 --true right=51.5

``--true`` is what you measured yourself from the fingertips straight down to
the desk (mm), with a gauge or calipers. With open jaws take the finger that is
nearer. The bias is the depth's distance less yours.

For each wrist it prints one block:

* ``fingertips``: how far above the desk they are by the depth, with no
  learned correction, and one standard deviation of that;
* ``camera``: how far the camera is from the desk, straight down;
* ``valid``: the share of the image with depth, and the pixels on the desk;
* ``flat``: the pixels' robust spread about the plane;
* ``frames``: how much the height changes from frame to frame. The scene
  averages a still camera's frames, so one frame alone is about 2.4 times
  noisier (``alone``);
* ``shape``: flat, curved or uneven, how far round that holds, and its lean
  from level by the scene's pose, which has the arm's own error in it;
* ``sees``: the lowest the fingertips can be with the desk still in view.

``--frames DIR`` reads saved clouds (``*.bin``) instead of the robot.
"""

from __future__ import annotations

import argparse
import asyncio
import math
import ssl
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from almond_axol.agent import surface  # noqa: E402
from almond_axol.agent.measure import _mounts  # noqa: E402
from almond_axol.scene import clouds  # noqa: E402
from almond_axol.scene.live import STEADY_DEPTH_WEIGHT  # noqa: E402

PARALLEL_PAST_M = 0.005
"""How far the parallel gripper's fingertips are past its tip frame."""
ARMS = ("left", "right")


async def _live(port: int, count: int, seconds: float) -> dict[str, list[bytes]]:
    """``count`` clouds of each wrist camera from the scene's websocket."""
    import websockets  # noqa: PLC0415

    ctx = ssl.create_default_context()  # the robot's own certificate
    ctx.check_hostname, ctx.verify_mode = False, ssl.CERT_NONE
    got: dict[str, list[bytes]] = {f"{a}_arm": [] for a in ARMS}
    url = f"wss://localhost:{port}/api/scene/ws?clouds=1&lod=0"
    async with websockets.connect(
        url, ssl=ctx, max_size=None, origin=f"https://localhost:{port}"
    ) as ws:
        end = time.monotonic() + seconds
        while time.monotonic() < end and min(map(len, got.values())) < count:
            try:
                msg = await asyncio.wait_for(ws.recv(), end - time.monotonic())
            except TimeoutError:
                break
            if isinstance(msg, bytes) and clouds.is_cloud(msg):
                await ws.send('{"type": "ack", "bytes": %d}' % len(msg))
                mine = got.get(clouds.cloud_slot(msg))
                if mine is not None and len(mine) < count:
                    mine.append(msg)
    return got


def saved(folder: Path) -> dict[str, list[bytes]]:
    """The wrist clouds in ``folder`` (and below), in their order."""
    out: dict[str, list[bytes]] = {f"{a}_arm": [] for a in ARMS}
    for path in sorted(folder.rglob("*.bin")):
        msg = path.read_bytes()
        if clouds.is_cloud(msg) and clouds.cloud_slot(msg) in out:
            out[clouds.cloud_slot(msg)].append(msg)
    return out


def report(
    messages: list[bytes],
    mount: np.ndarray,
    *,
    gap: float,
    part: float = 0.0,
    true_mm: float | None = None,
) -> dict[str, Any]:
    """One wrist's numbers (see the module docs; millimetres)."""
    shots = [clouds.decode_cloud(m) for m in messages]
    up = (shots[-1].T_scene_cam[:3, :3] @ mount[:3, :3].T).T @ np.array([0, 0, 1.0])
    frames = [surface.Frame(s.depth, s.K, mount, s.seq) for s in shots]
    known = {"up": up, "past": PARALLEL_PAST_M, "gap": gap}
    if part > 0:
        known["part"] = (part, part)
    found = surface.measure(frames, **known)
    out: dict[str, Any] = {
        "frames": len(shots),
        "valid": float(np.mean([np.mean(s.depth > 0) for s in shots])),
        "pixels": found.pixels // max(1, len(shots)),
        "why": found.why,
    }
    if not math.isfinite(found.sigma):
        return out
    # Each frame by itself, with the one before it: a fit needs two.
    each = [
        surface.measure([a, b], **known).height * 1e3
        for a, b in zip(frames[::2], frames[1::2], strict=False)
    ]
    normal = np.asarray(found.normal)
    eye = surface.level_axes(up) @ (mount[:3, 3] + [0.0, 0.0, PARALLEL_PAST_M])
    sd = float(np.std(each)) * math.sqrt(2.0) if len(each) > 1 else math.nan
    w = STEADY_DEPTH_WEIGHT
    out.update(
        fingertips=found.height * 1e3,
        sigma=found.sigma * 1e3,
        camera=float((eye - [0.0, 0.0, float(found.at(0.0, 0.0))]) @ normal) * 1e3,
        flat=found.spread * 1e3,
        frame_sd=sd,
        frame_apart=found.frames_apart * 1e3,
        frame_alone=sd / math.sqrt(w / (2.0 - w)),
        lean=found.lean_deg,
        shape=f"{found.shape} within {found.reach * 100:.1f} cm",
        sees=surface.sees_from(
            mount, shots[-1].K, shots[-1].depth.shape[::-1], gap, PARALLEL_PAST_M
        )
        * 1e3,
    )
    if true_mm is not None:
        out["bias"] = out["fingertips"] - true_mm
    return out


def show(arm: str, r: dict[str, Any]) -> None:
    print(f"\n{arm} wrist, {r['frames']} frames")
    print(f"  valid       {r['valid']:.0%} of the image, {r['pixels']} pixels on it")
    if r["why"]:
        print(f"  NOT TRUSTED {r['why']}")
    if "fingertips" not in r:
        return
    print(
        f"  fingertips  {r['fingertips']:.2f} mm above the desk (sd {r['sigma']:.2f})"
    )
    print(f"  camera      {r['camera']:.1f} mm from the desk")
    print(f"  flat        {r['flat']:.2f} mm spread about the plane")
    print(
        f"  frames      sd {r['frame_sd']:.3f} mm, {r['frame_apart']:.3f} mm apart at "
        f"most, about {r['frame_alone']:.2f} mm for one alone"
    )
    print(f"  shape       {r['shape']}, leaning {r['lean']:.1f} degrees")
    print(f"  sees        the desk down to {r['sees']:.0f} mm")
    if "bias" in r:
        print(f"  BIAS        {r['bias']:+.2f} mm against the typed distance")


def _true(text: str) -> tuple[str, float]:
    arm, _, value = text.partition("=")
    if arm not in ARMS or not value:
        raise argparse.ArgumentTypeError("give it as left=93.0 or right=93.0")
    return arm, float(value)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Measure the wrist cameras' depth of a desk. Nothing moves."
    )
    parser.add_argument("--count", type=int, default=20, help="frames of each wrist")
    parser.add_argument("--seconds", type=float, default=20.0, help="longest to wait")
    parser.add_argument("--port", type=int, default=8001, help="axol serve's port")
    parser.add_argument("--gap", type=float, default=40.0, help="jaws apart (mm)")
    parser.add_argument("--part", type=float, default=0.0,
                        help="leave this much out between the fingers (mm)")  # fmt: skip
    parser.add_argument("--true", type=_true, action="append", default=[],
                        metavar="ARM=MM", help="fingertips to desk as you measured it")  # fmt: skip
    parser.add_argument("--frames", type=Path, help="read saved clouds from here")
    parser.add_argument("--save", type=Path, help="keep the clouds read here")
    parser.add_argument(
        "--urdf", type=Path, help="the robot model (default: as Teleop)"
    )
    args = parser.parse_args(argv)
    if args.frames is not None:
        got = saved(args.frames)
    else:
        got = asyncio.run(_live(args.port, args.count, args.seconds))
    if args.save is not None:
        args.save.mkdir(parents=True, exist_ok=True)
        for slot, messages in got.items():
            for i, msg in enumerate(messages):
                (args.save / f"{slot}_{i:02d}.bin").write_bytes(msg)
    urdf = args.urdf
    if urdf is None:
        from almond_axol.kinematics.calibrated import (  # noqa: PLC0415
            live_urdf,
            settings_urdf,
        )

        urdf = live_urdf(settings_urdf())
    print(f"model: {urdf}")
    true = dict(args.true)
    shown = 0
    for arm in ARMS:
        messages = got[f"{arm}_arm"]
        mounts = _mounts(str(urdf), arm)
        if len(messages) < surface.MIN_FRAMES or not mounts:
            why = "no depth came" if mounts else "the model has no camera there"
            print(f"\n{arm} wrist: {why}")
            continue
        shown += 1
        show(
            arm,
            report(
                messages,
                mounts[0],
                gap=args.gap / 1e3,
                part=args.part / 1e3,
                true_mm=true.get(arm),
            ),
        )
    return 0 if shown else 1


if __name__ == "__main__":
    raise SystemExit(main())
