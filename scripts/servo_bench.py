"""What one look costs: each vision model the chat can use, timed.

Opt-in, never run by the test suite. On a Thor it uses the servo's GPU
environment (``axol provision``), so run it with the Python Axol is
installed in. Elsewhere it needs the ``sam3`` extra::

    uv sync --extra sim --extra lerobot --extra sam3

**All the models, one command**, each in a process of its own so its load
time and memory are its own. Run it once with Teleop off, and once with
Teleop on and the 3D scene shown (three depth networks share the GPU)::

    python scripts/servo_bench.py --all --frames 100

It renders the sim Teleop table from Axol on Jelly v2's head camera (the
same world as ``axol teleop --sim``), at the size the 3D scene sends the
servo (1280 x 800), prompts the red item by a pixel, and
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

It prints one JSON line for each model: the device, the load time, per-frame milliseconds
(``segment_ms_*``: the segmenter alone, ``total_ms_*``: the whole step) as
p50 / p90 / max, the rate the median step allows (``hz``, rendering not
counted), what listing the things in one image takes
(:mod:`almond_axol.servo.things`, what a pick's centring and the checks by
sight wait for), each on a new image: ``words_ms_*`` for every instance of
three kinds in words (SAM 3 only), ``first_ms_*`` for those and the pixels
where things should be (a pick's first look), ``things_ms_*`` for pixels all
over it, and ``again_ms_*`` for all over it when the first look was at the
same image. Then the peak GPU memory, and, with real weights, how well the masks
match the rendered item (``iou_*``, percent). ``--all`` ends with a table.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from almond_axol.constants import urdf_path  # noqa: E402
from almond_axol.nav.geometry import planar_matrix  # noqa: E402
from almond_axol.nav.sim import TELEOP_START, teleop_world  # noqa: E402
from almond_axol.scene.urdf_chain import UrdfChain  # noqa: E402
from almond_axol.servo import gpu_env  # noqa: E402
from almond_axol.servo.sim import SimCamera  # noqa: E402
from almond_axol.servo.things import ThingsRequest, find_things  # noqa: E402
from almond_axol.servo.tracker import Tracker  # noqa: E402
from almond_axol.servo.types import Prompt  # noqa: E402

SMALL = ("sam2-small", "sam2-tiny")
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


class _Counting:
    """A segmenter's answers about one image, counting the pixels asked
    about. ``words`` off: as a segmenter that takes none."""

    def __init__(self, inner, words: bool) -> None:
        self.inner = inner
        self.points = 0
        self.knows_words = words and bool(getattr(inner, "knows_words", False))

    def everything(self, rgb, points, size):
        self.points = len(points)
        return self.inner.everything(rgb, points, size)

    def concept(self, rgb, words, size):
        return self.inner.concept(rgb, words, size)


def _time_things(seg, camera: SimCamera, runs: int) -> dict[str, object]:
    """How long each way of listing a frame's things takes, and whether the
    item is among them."""
    box = camera.world.boxes[RED]
    size = tuple(sorted((box.sx, box.sy)))
    kinds = ("red box", "blue box", "screw")
    out: dict[str, object] = {}
    counting = _Counting(seg, True)

    def ask(frame, **how) -> tuple[float, bool]:
        top = camera.box_top(RED)
        began = time.perf_counter()
        things = find_things(
            counting,
            frame,
            ThingsRequest(
                sizes=(size,),
                heights=(float(top[2]) - 0.1, float(top[2]) + 0.1),
                **how,
            ),
        )
        ms = (time.perf_counter() - began) * 1000.0
        return ms, any(np.linalg.norm(np.asarray(t.top) - top) < 0.02 for t in things)

    def new():
        camera.move_box(RED, 0.0, 0.001)
        return camera.render()

    times: dict[str, list[float]] = {}
    found = 0
    for i in range(runs + 1):
        frame = new()
        at = (camera.pixel_of(camera.box_top(RED)),)
        rows = {}
        if counting.knows_words:
            rows["words_ms"] = ask(frame, grid=False, words=kinds)[0]
            frame = new()
            at = (camera.pixel_of(camera.box_top(RED)),)
        rows["first_ms"] = ask(frame, grid=False, words=kinds, points=at)[0]
        rows["again_ms"] = ask(frame, words=kinds, points=at)[0]
        rows["things_ms"], there = ask(new())
        if i == 0:
            continue  # the first time is slower
        found += there
        for name, ms in rows.items():
            times.setdefault(name, []).append(ms)
    for name, values in times.items():
        out.update(_stats(name, values))
    return {**out, "things_points": counting.points, "things_found": f"{found}/{runs}"}


def _all(argv: list[str]) -> int:
    """Each model in a process of its own, then a table."""
    rows = []
    for name in ("sam3", *SMALL):
        command = [sys.executable, __file__, "--backend", name, *argv]
        if name in SMALL and "--random-weights" in command:
            command.remove("--random-weights")  # theirs aren't gated
        done = subprocess.run(command, stdout=subprocess.PIPE, text=True, check=False)
        line = done.stdout.strip().splitlines()[-1:] or [""]
        print(line[0], flush=True)
        try:
            rows.append(json.loads(line[0]))
        except ValueError:
            rows.append({"backend": name, "failed": done.returncode})
    keys = ("backend", "load_s", "segment_ms_p50", "segment_ms_p90", "hz",
            "words_ms_p50", "first_ms_p50", "things_ms_p50", "again_ms_p50", "iou_p50", "gpu_peak_mb")  # fmt: skip
    print("\n" + "  ".join(f"{k:>14}" for k in keys))
    for row in rows:
        print("  ".join(f"{row.get(k, 'failed' if 'failed' in row else '-')!s:>14}" for k in keys))  # fmt: skip
    return 0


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
    parser.add_argument("--backend", choices=(*SMALL, "sam3", "colour"), default="sam3")
    parser.add_argument("--all", action="store_true", help="Every model, then a table.")
    parser.add_argument("--things", type=int, default=20, help="Listings timed.")
    parser.add_argument("--frames", type=int, default=30)
    parser.add_argument("--size", default="1280x800", help="Image size, WxH.")
    parser.add_argument("--device", default=None, help="cuda, mps or cpu.")
    parser.add_argument("--random-weights", action="store_true")
    parser.add_argument("--warmup", type=int, default=2, help="Frames not timed.")
    args = parser.parse_args()
    width, height = (int(v) for v in args.size.lower().split("x"))
    if args.all:
        argv = ["--frames", str(args.frames), "--size", args.size,
                "--things", str(args.things), "--warmup", str(args.warmup)]  # fmt: skip
        if args.random_weights:
            argv.append("--random-weights")
        return _all(argv + (["--device", args.device] if args.device else []))
    # Before anything imports torch: the GPU environment, as the tracker
    # process does.
    gpu_env.activate()

    if args.backend in SMALL:
        from almond_axol.servo.small import SmallSegmenter

        seg = SmallSegmenter(args.backend, device=args.device)
        seg.load()
        device, load_s = seg._device, seg.load_s  # noqa: SLF001
    elif args.backend == "sam3":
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

    listing = {}
    if args.things:
        listing = _time_things(seg, camera, args.things)
    out: dict[str, object] = {
        "backend": args.backend,
        "random_weights": bool(args.random_weights),
        "device": device,
        "size": [width, height],
        "encoder": getattr(seg, "encoder", None),
        "load_s": None if load_s is None else round(load_s, 1),
        "first_frame_ms": round(first_ms, 1),
        "frames": len(total_ms),
        "not_found": lost,
        **_stats("segment_ms", seg_ms),
        **_stats("total_ms", total_ms),
        "hz": round(1000.0 / float(np.median(total_ms)), 1) if total_ms else None,
        **listing,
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
