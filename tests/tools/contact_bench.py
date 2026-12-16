"""How often the arm in the contact lab does each task by feel, over many seeds.

uv run --with mujoco==4.1.0 python -m tests.tools.contact_bench [case ...] [-n 20]
"""

from __future__ import annotations

import argparse
import time
import traceback

import numpy as np

from tests.contact_cases import CASES


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("cases", nargs="*", default=[])
    parser.add_argument("-n", type=int, default=20)
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("-v", action="store_true")
    args = parser.parse_args()
    for name in args.cases or list(CASES):
        good, took, errors, peaks, seconds = 0, time.time(), [], [], []
        for seed in range(args.first, args.first + args.n):
            try:
                ok, info = CASES[name](seed)
            except Exception as exc:  # noqa: BLE001 - counted as a failure
                traceback.print_exc()
                ok, info = False, {"ended": "error", "say": repr(exc)}
            good += ok
            if info.get("error") is not None:
                errors.append(abs(info["error"]))
            if "peak" in info:
                peaks.append(info["peak"])
                seconds.append(info["seconds"])
            if args.v or not ok:
                shown = {
                    k: round(v, 5) if isinstance(v, float) else v
                    for k, v in info.items()
                }
                print(
                    f"  {name} {seed}: {'ok' if ok else 'FAILED'} {shown}", flush=True
                )
        line = f"{name}: {good}/{args.n}"
        if errors:
            e = np.asarray(errors)
            line += f", error median {np.median(e):.5f} worst {e.max():.5f}"
        if peaks:
            line += f", peak {max(peaks):.1f}, {np.mean(seconds):.0f} s each"
        print(f"{line} ({time.time() - took:.0f} s of computing)", flush=True)


if __name__ == "__main__":
    main()
