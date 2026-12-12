"""Measure depth codecs for the live point clouds (``LPC1`` / ``LPC2``).

The repo has no recorded depth frames, so this renders a table scene the way
the head camera sees it (a table with boxes, cans, a bowl and a ball, the
floor and a wall behind), adds stereo depth noise and the holes stereo leaves
beside depth steps, and runs the cloud pipeline on it (grid, crack fill).
Each codec is timed on the result: bytes, Python encode, Python decode.

Browser decode times come from ``web/app/src/lib/scene-clouds.bench.ts``,
which reads the files this writes with ``--out``::

    uv run python scripts/cloud_codec_bench.py --out /tmp/cloud-bench
    cd web && CLOUD_BENCH_DIR=/tmp/cloud-bench \
        npx vitest bench --run app/src/lib/scene-clouds.bench.ts
"""

from __future__ import annotations

import argparse
import time
import zlib
from collections.abc import Callable
from pathlib import Path

import numpy as np

from almond_axol.scene import clouds
from almond_axol.scene.live import depth_to_mm, fill_cracks, gradient_encode

# -- the scene ------------------------------------------------------------------

TABLE_Z = 0.75


HEAD = ((0.05, -0.15, 1.42), 42.0, 102.0)
"""Head camera: where it is (m), how far it looks down (deg), its HFOV."""
WRIST = ((-0.15, 0.45, TABLE_Z + 0.38), 70.0, 102.0)
"""A wrist camera over the table, looking at the boxes from 0.3-0.4 m."""


def _camera(width: int, height: int, view=HEAD):
    at, pitch_deg, hfov_deg = view
    fx = width / 2 / np.tan(np.radians(hfov_deg) / 2)
    K = (fx, fx, (width - 1) / 2, (height - 1) / 2)
    pitch = np.radians(pitch_deg)
    # World: x right, y forward, z up. Optical: x right, y down, z forward.
    fwd = np.array([0.0, np.cos(pitch), -np.sin(pitch)])
    right = np.array([1.0, 0.0, 0.0])
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd], axis=1)
    return K, R, np.asarray(at, float)


def render_table(width: int, height: int, view=HEAD) -> tuple[np.ndarray, tuple]:
    """Depth (m) of the table scene, analytic, no noise."""
    K, R, o = _camera(width, height, view)
    fx, fy, cx, cy = K
    u, v = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height))
    ray_cam = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u)], -1)
    d = ray_cam @ R.T  # world direction with optical z = 1, so t is depth
    t = np.full(u.shape, np.inf)

    def plane(axis: int, value: float, lo=None, hi=None) -> None:
        with np.errstate(divide="ignore", invalid="ignore"):
            s = (value - o[axis]) / d[..., axis]
        p = o + s[..., None] * d
        ok = s > 0
        if lo is not None:
            ok &= np.all((p >= lo) & (p <= hi), axis=-1)
        np.minimum(t, np.where(ok, s, np.inf), out=t)

    def box(lo, hi) -> None:
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        with np.errstate(divide="ignore", invalid="ignore"):
            a = (lo - o) / d
            b = (hi - o) / d
        near = np.nanmax(np.minimum(a, b), axis=-1)
        far = np.nanmin(np.maximum(a, b), axis=-1)
        ok = (far >= near) & (near > 0)
        np.minimum(t, np.where(ok, near, np.inf), out=t)

    def cylinder(x, y, r, z0, z1) -> None:
        dx, dy = d[..., 0], d[..., 1]
        ox, oy = o[0] - x, o[1] - y
        a = dx * dx + dy * dy
        b = 2 * (ox * dx + oy * dy)
        c = ox * ox + oy * oy - r * r
        disc = b * b - 4 * a * c
        with np.errstate(invalid="ignore", divide="ignore"):
            s = (-b - np.sqrt(disc)) / (2 * a)
        z = o[2] + s * d[..., 2]
        ok = (disc > 0) & (s > 0) & (z >= z0) & (z <= z1)
        np.minimum(t, np.where(ok, s, np.inf), out=t)
        plane(2, z1, np.array([x - r, y - r, -9]), np.array([x + r, y + r, 9]))
        # (the cap's square corners are trimmed below)

    def sphere(cx_, cy_, cz, r) -> None:
        oc = o - np.array([cx_, cy_, cz])
        a = np.sum(d * d, -1)
        b = 2 * np.sum(d * oc, -1)
        c = oc @ oc - r * r
        disc = b * b - 4 * a * c
        with np.errstate(invalid="ignore"):
            s = (-b - np.sqrt(disc)) / (2 * a)
        np.minimum(t, np.where((disc > 0) & (s > 0), s, np.inf), out=t)

    plane(2, 0.0)  # floor
    plane(1, 2.6)  # back wall
    plane(0, -1.6)  # side walls
    plane(0, 1.7)
    box([-0.6, 0.35, TABLE_Z - 0.04], [0.6, 1.15, TABLE_Z])  # table top
    for x in (-0.55, 0.55):
        for y in (0.4, 1.1):
            box([x - 0.025, y - 0.025, 0.0], [x + 0.025, y + 0.025, TABLE_Z])
    box([-0.35, 0.55, TABLE_Z], [-0.17, 0.70, TABLE_Z + 0.12])  # boxes
    box([0.05, 0.80, TABLE_Z], [0.30, 0.95, TABLE_Z + 0.06])
    box([-0.10, 0.95, TABLE_Z], [-0.02, 1.03, TABLE_Z + 0.20])
    cylinder(0.25, 0.55, 0.04, TABLE_Z, TABLE_Z + 0.11)  # cans
    cylinder(-0.42, 0.95, 0.033, TABLE_Z, TABLE_Z + 0.12)
    sphere(0.0, 0.62, TABLE_Z + 0.035, 0.035)  # ball
    sphere(0.42, 0.9, TABLE_Z + 0.10, 0.09)  # a bowl's outside
    box([0.33, 0.81, TABLE_Z], [0.51, 0.99, TABLE_Z + 0.02])
    depth = np.where(np.isfinite(t) & (t < 6.0), t, 0.0)
    return depth.astype(np.float32), K


def stereo_noise(
    depth: np.ndarray,
    K: tuple,
    baseline: float = 0.05,
    sigma_px: float = 0.1,
    smooth_px: float = 0.25,
    seed: int = 0,
) -> np.ndarray:
    """``depth`` as stereo sees it: disparity noise (per pixel and in
    blobs), and holes beside depth steps where one eye can't see."""
    rng = np.random.default_rng(seed)
    h, w = depth.shape
    fx = K[0]
    with np.errstate(divide="ignore"):
        disp = np.where(depth > 0, fx * baseline / depth, 0.0)
    fine = rng.normal(0.0, sigma_px, depth.shape)
    coarse = rng.normal(0.0, 1.0, (h // 16 + 2, w // 16 + 2))
    ys = np.linspace(0, coarse.shape[0] - 1.001, h)
    xs = np.linspace(0, coarse.shape[1] - 1.001, w)
    y0, x0 = ys.astype(int), xs.astype(int)
    fy, fx_ = (ys - y0)[:, None], (xs - x0)[None, :]
    c = coarse
    blob = (
        c[y0][:, x0] * (1 - fy) * (1 - fx_)
        + c[y0 + 1][:, x0] * fy * (1 - fx_)
        + c[y0][:, x0 + 1] * (1 - fy) * fx_
        + c[y0 + 1][:, x0 + 1] * fy * fx_
    )
    noisy = disp + fine + smooth_px * blob
    with np.errstate(divide="ignore"):
        out = np.where((depth > 0) & (noisy > 0.5), fx * baseline / noisy, 0.0)
    # Occlusion: left of a step toward the camera the right eye sees nothing.
    jump = np.zeros_like(disp)
    jump[:, :-1] = disp[:, 1:] - disp[:, :-1]
    for y, x in zip(*np.nonzero(jump > 1.5), strict=True):
        out[y, max(0, x - int(jump[y, x])) : x + 1] = 0.0
    # A few speckle holes (reflections, no texture).
    out[rng.random(depth.shape) < 0.004] = 0.0
    return out.astype(np.float32)


# -- codecs ---------------------------------------------------------------------


def zigzag(r: np.ndarray) -> np.ndarray:
    r = r.astype(np.int32)
    return ((r << 1) ^ (r >> 31)).astype(np.uint16)


def split_bytes(z: np.ndarray) -> bytes:
    z = np.ascontiguousarray(z, "<u2")
    return (z & 0xFF).astype(np.uint8).tobytes() + (z >> 8).astype(np.uint8).tobytes()


def gradient_res(q: np.ndarray) -> np.ndarray:
    return gradient_encode(q).view(np.int16).astype(np.int32)


def med_res(q: np.ndarray) -> np.ndarray:
    """LOCO-I median edge detector residuals."""
    x = q.astype(np.int32)
    a = np.zeros_like(x)
    b = np.zeros_like(x)
    c = np.zeros_like(x)
    a[:, 1:] = x[:, :-1]
    b[1:, :] = x[:-1, :]
    c[1:, 1:] = x[:-1, :-1]
    mx, mn = np.maximum(a, b), np.minimum(a, b)
    p = np.where(c >= mx, mn, np.where(c <= mn, mx, a + b - c))
    return x - p


def steps(mm: np.ndarray) -> np.ndarray:
    """Millimetres to ``LPC2`` depth steps (:func:`clouds.quantize_depth`)."""
    return clouds.quantize_depth(mm.astype(np.float32) / 1000.0)


def _zl(level: int) -> Callable[[bytes], bytes]:
    return lambda b: zlib.compress(b, level)


def codecs() -> dict[str, Callable[[np.ndarray], bytes]]:
    import lz4.frame
    import zstandard

    z3 = zstandard.ZstdCompressor(level=3)
    out: dict[str, Callable[[np.ndarray], bytes]] = {
        "mm gradient zlib1 (LPC1)": lambda mm: zlib.compress(
            gradient_encode(mm).tobytes(), 1
        ),
        "mm gradient zlib6": lambda mm: zlib.compress(gradient_encode(mm).tobytes(), 6),
        "mm gradient split zlib1": lambda mm: _zl(1)(
            split_bytes(zigzag(gradient_res(mm)))
        ),
        "mm MED split zlib1": lambda mm: _zl(1)(split_bytes(zigzag(med_res(mm)))),
        "steps gradient zlib1": lambda mm: _zl(1)(gradient_encode(steps(mm)).tobytes()),
        "steps gradient split zlib1 (LPC2)": lambda mm: _zl(1)(
            split_bytes(zigzag(gradient_res(steps(mm))))
        ),
        "steps gradient split zlib6": lambda mm: _zl(6)(
            split_bytes(zigzag(gradient_res(steps(mm))))
        ),
        "steps MED split zlib1": lambda mm: _zl(1)(
            split_bytes(zigzag(med_res(steps(mm))))
        ),
        "steps gradient split zstd3 (Python only)": lambda mm: z3.compress(
            split_bytes(zigzag(gradient_res(steps(mm))))
        ),
        "steps gradient split lz4 (Python only)": lambda mm: lz4.frame.compress(
            split_bytes(zigzag(gradient_res(steps(mm))))
        ),
    }
    return out


def _time(fn: Callable[[], object], n: int = 5) -> float:
    best = np.inf
    for _ in range(n):
        start = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - start)
    return best * 1e3


def frames() -> dict[str, np.ndarray]:
    """Depth grids as the publisher sends them, in metres."""
    out = {}
    # The noise is set so the LPC1 code of a 480 x 300 head grid is about the
    # 75 KB measured on a real head-camera frame of a cluttered table
    # (neural depth: smooth, almost no per-pixel noise). "noisy" has the
    # per-pixel noise of plain block-matching stereo.
    for name, (w, h), view, sigma, smooth in (
        ("head 480x300", (480, 300), HEAD, 0.004, 0.25),
        ("head 960x600", (960, 600), HEAD, 0.004, 0.25),
        ("head 960x600 noisy", (960, 600), HEAD, 0.03, 0.25),
        ("wrist 960x600", (960, 600), WRIST, 0.004, 0.25),
        ("head 1920x1200", (1920, 1200), HEAD, 0.004, 0.25),
    ):
        clean, K = render_table(w, h, view)
        out[name] = fill_cracks(
            stereo_noise(clean, K, sigma_px=sigma, smooth_px=smooth)
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, help="write each frame's payloads here")
    args = ap.parse_args()
    for name, depth in frames().items():
        mm = depth_to_mm(depth)
        print(f"\n{name}: {np.count_nonzero(mm) / mm.size:.0%} of cells have depth")
        print(f"{'codec':42s} {'KB':>7s} {'enc ms':>7s}")
        for cname, enc in codecs().items():
            data = enc(mm)
            ms = _time(lambda enc=enc: enc(mm))
            print(f"{cname:42s} {len(data) / 1000:7.1f} {ms:7.1f}")
        enc_ms = _time(lambda depth=depth: clouds.encode_depth(depth))
        payload = clouds.encode_depth(depth)
        h, w = depth.shape
        dec_ms = _time(lambda: clouds.decode_depth(payload, w, h))
        back = clouds.decode_depth(payload, w, h)
        has = depth > 0
        err = np.abs(back[has] - depth[has]) / depth[has]
        print(
            f"LPC2 depth codec: {len(payload) / 1000:.1f} KB, encode {enc_ms:.1f} ms, "
            f"decode {dec_ms:.1f} ms (Python), worst error {err.max():.3%} of depth"
        )
        if args.out:
            args.out.mkdir(parents=True, exist_ok=True)
            stem = name.replace(" ", "_")
            (args.out / f"{stem}.lpc1").write_bytes(
                zlib.compress(gradient_encode(mm).tobytes(), 1)
            )
            (args.out / f"{stem}.lpc2").write_bytes(payload)
            (args.out / f"{stem}.json").write_text(f'{{"w": {w}, "h": {h}}}')


if __name__ == "__main__":
    main()
