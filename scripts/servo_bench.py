"""What one servo frame costs: SAM 3 (or another segmenter) on the head camera.

Opt-in, never run by the test suite. It needs the ``sam3`` extra::

    uv sync --extra sim --extra lerobot --extra sam3

It renders the sim Teleop table from Axol on Jelly v2's head camera (the
same world as ``axol teleop --sim``), at the size the 3D scene sends the
servo (960 x 600 for the ZED X Mini), prompts the red item by a pixel, and
tracks it for ``--frames`` frames while it slides 1 mm a frame. Each frame
goes through the servo's whole perception step
(:class:`~almond_axol.servo.tracker.Tracker`: segment, then place the target
from the mask and the depth), in this process.

    # The real weights (gated: accept the SAM License on Hugging Face, then
    # `hf auth login` or HF_TOKEN).
    python scripts/servo_bench.py --frames 60

    # Without access: the same network with random weights. The timing holds,
    # the masks mean nothing.
    python scripts/servo_bench.py --random-weights --frames 30

    # On Thor, alongside a running Teleop with the 3D scene on (the three
    # depth networks), to see what sharing the GPU costs.
    python scripts/servo_bench.py --device cuda --frames 200

It prints one JSON line: the device, the load time, per-frame milliseconds
(``segment_ms_*``: the segmenter alone, ``total_ms_*``: the whole step) as
p50 / p90 / max, the rate the median step allows (``hz``, rendering not
counted), the peak GPU memory, and, with real weights, how well the masks
match the rendered item (``iou_*``, percent).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from almond_axol.constants import urdf_path  # noqa: E402
from almond_axol.nav.geometry import planar_matrix  # noqa: E402
from almond_axol.nav.sim import TELEOP_START, teleop_world  # noqa: E402
from almond_axol.scene.urdf_chain import UrdfChain  # noqa: E402
from almond_axol.servo.sim import SimCamera  # noqa: E402
from almond_axol.servo.tracker import Tracker  # noqa: E402
from almond_axol.servo.types import Prompt  # noqa: E402

RED = 5  # the red item's box in teleop_world()


def _camera(width: int, height: int) -> SimCamera:
    chain = UrdfChain.load(
        urdf_path("mobile", gripper="parcel_v2", jelly="v2", wrist_camera="zed_x_nano")
    )
    T_floor_torso = chain.relative("root", "floor", {})
    T_torso_cam = chain.relative("head_camera_left_optical", "root", {})
    return SimCamera(
        teleop_world(),
        planar_matrix(*TELEOP_START) @ T_floor_torso,
        T_torso_cam,
        dims=(width, height),
        fps=1e9,
    )


class _Recording:
    """A segmenter that keeps its last mask (to compare with the truth)."""

    def __init__(self, inner) -> None:
        self.inner = inner
        self.name = inner.name
        self.mask: np.ndarray | None = None

    def start(self, frame, prompt):
        seg = self.inner.start(frame, prompt)
        self.mask = seg.mask
        return seg

    def track(self, frame):
        seg = self.inner.track(frame)
        self.mask = seg.mask
        return seg

    def close(self) -> None:
        self.inner.close()


def _stats(name: str, values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    a = np.asarray(values)
    return {
        f"{name}_p50": round(float(np.percentile(a, 50)), 1),
        f"{name}_p90": round(float(np.percentile(a, 90)), 1),
        f"{name}_max": round(float(a.max()), 1),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--backend", choices=("sam3", "colour"), default="sam3")
    parser.add_argument("--frames", type=int, default=30)
    parser.add_argument("--size", default="960x600", help="Image size, WxH.")
    parser.add_argument("--device", default=None, help="cuda, mps or cpu.")
    parser.add_argument("--random-weights", action="store_true")
    parser.add_argument("--warmup", type=int, default=2, help="Frames not timed.")
    args = parser.parse_args()
    width, height = (int(v) for v in args.size.lower().split("x"))

    if args.backend == "sam3":
        from almond_axol.servo.sam3 import Sam3Segmenter

        seg = Sam3Segmenter(device=args.device, random_weights=args.random_weights)
        seg.load()
        device, load_s = seg._device, seg.load_s  # noqa: SLF001
    else:
        from almond_axol.servo.segmenter import ColourSegmenter

        seg, device, load_s = ColourSegmenter(), "cpu", 0.0
    recorder = _Recording(seg)
    tracker = Tracker(recorder)  # type: ignore[arg-type]
    camera = _camera(width, height)
    up = np.array([0.0, 0.0, 1.0])

    frame = camera.render()
    prompt = Prompt(point=camera.pixel_of(camera.box_top(RED)))
    began = time.perf_counter()
    est = tracker.start(frame, prompt, up)
    first_ms = (time.perf_counter() - began) * 1000.0

    seg_ms: list[float] = []
    total_ms: list[float] = []
    ious: list[float] = []
    lost = 0
    for i in range(args.frames):
        camera.move_box(RED, 0.0, -0.001)
        frame = camera.render()
        began = time.perf_counter()
        est = tracker.update(frame)
        took = (time.perf_counter() - began) * 1000.0
        if i < args.warmup:
            continue
        total_ms.append(took)
        if est.segment_ms is not None:
            seg_ms.append(est.segment_ms)
        lost += 0 if est.found else 1
        mask = recorder.mask
        truth = camera.ids(frame.seq) == RED
        if mask is not None and truth.any() and mask.shape == truth.shape:
            ious.append(float((mask & truth).sum() / max(1, (mask | truth).sum())))

    out: dict[str, object] = {
        "backend": args.backend,
        "random_weights": bool(args.random_weights),
        "device": device,
        "size": [width, height],
        "load_s": None if load_s is None else round(load_s, 1),
        "first_frame_ms": round(first_ms, 1),
        "frames": len(total_ms),
        "not_found": lost,
        **_stats("segment_ms", seg_ms),
        **_stats("total_ms", total_ms),
        "hz": round(1000.0 / float(np.median(total_ms)), 1) if total_ms else None,
    }
    if ious and not args.random_weights:
        out.update(_stats("iou", [v * 100.0 for v in ious]))
    try:
        import torch

        if torch.cuda.is_available():
            out["gpu_peak_mb"] = round(torch.cuda.max_memory_allocated() / 2**20)
    except ImportError:
        pass
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
