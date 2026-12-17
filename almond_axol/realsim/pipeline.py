"""Scan to twin, and the twin's edits: what the agent's tools and the CLI run.

:func:`build` reconstructs a twin from a scan, polishes it and checks it
against the scan, in rounds: each round reconstructs with finer or coarser
settings (:data:`ROUNDS`), and the best check is kept. It stops at the first
round that passes, or when a round is no better than the best before.
The twin is saved with its MJCF, its randomization ranges and its check::

    <root>/twins/<name>/twin.json, scene.xml, randomize.json, check.json

:func:`edit` applies edits to a saved twin and checks it again; :func:`info`
reads one.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from . import export, polish, randomize, reconstruct, root, validate
from .model import Capture, Twin

# Each round's reconstruction settings: voxel (m), cluster cell (m), the
# fewest points of a piece.
ROUNDS: tuple[dict[str, Any], ...] = (
    {"voxel": 0.005, "cell": 0.01, "min_voxels": 40},
    {"voxel": 0.004, "cell": 0.008, "min_voxels": 60},
    {"voxel": 0.006, "cell": 0.012, "min_voxels": 30},
)


def capture_folder(name: str) -> Path:
    p = Path(name)
    if (p / "manifest.json").exists():
        return p
    return root() / "captures" / name


def twin_folder(name: str) -> Path:
    p = Path(name)
    if (p / "twin.json").exists():
        return p
    return root() / "twins" / name


def _summary(
    twin: Twin, report: dict[str, Any], folder: Path, took: dict[str, float]
) -> dict[str, Any]:
    return {
        "twin": twin.name,
        "folder": str(folder),
        "passed": report["passed"],
        "check": {k: v for k, v in report.items() if k not in ("objects", "passed")},
        "objects": [
            {**o_sum, **{k: v for k, v in r.items() if k != "name"}}
            for o_sum, r in zip(
                twin.summary()["objects"], report["objects"], strict=True
            )
        ],
        "planes": twin.summary()["planes"],
        "seconds": {k: round(v, 2) for k, v in took.items()},
        "simulator": f"python -m almond_axol.simlab start twin --set twin={twin.name}",
    }


def build(
    scan: str, *, twin: str | None = None, rounds: int = len(ROUNDS)
) -> dict[str, Any]:
    """Build and check a twin of the scan ``scan`` (module docs)."""
    t0 = time.monotonic()
    capture = Capture.load(capture_folder(scan))
    took = {"load": time.monotonic() - t0}
    best: tuple[float, Twin, dict[str, Any], list[str]] | None = None
    tried = []
    for settings in ROUNDS[:rounds]:
        t1 = time.monotonic()
        draft, _cloud = reconstruct.reconstruct(
            capture, name=twin or capture.name, **settings
        )
        t2 = time.monotonic()
        clean, log = polish.polish(draft)
        t3 = time.monotonic()
        report = validate.check(clean, capture)
        t4 = time.monotonic()
        took["reconstruct"] = took.get("reconstruct", 0.0) + t2 - t1
        took["polish"] = took.get("polish", 0.0) + t3 - t2
        took["check"] = took.get("check", 0.0) + t4 - t3
        s = validate.score(report)
        tried.append(
            {"settings": settings, "score": round(s, 3), "passed": report["passed"]}
        )
        # The lower score wins; a round that passes beats one that doesn't
        # only when it kept as many objects (leaving one out isn't a fix).
        free = sum(o.free for o in clean.objects)
        if (
            best is None
            or s < best[0]
            or (report["passed"] and not best[2]["passed"]
                and free >= sum(o.free for o in best[1].objects))
        ):  # fmt: skip
            best = (s, clean, report, log)
        elif not report["passed"]:
            break  # no better than the best: stop
        if report["passed"]:
            break
    assert best is not None
    _s, clean, report, log = best
    folder = twin_folder(clean.name)
    t5 = time.monotonic()
    clean.save(folder / "twin.json")
    export.write(clean, folder)
    randomize.Spec.for_robot().save(folder)
    (folder / "check.json").write_text(
        json.dumps({"check": report, "rounds": tried, "polish": log}, indent=1)
    )
    took["save"] = time.monotonic() - t5
    took["total"] = time.monotonic() - t0
    out = _summary(clean, report, folder, took)
    out["rounds"] = tried
    return out


def edit(name: str, edits: list[dict[str, Any]]) -> dict[str, Any]:
    """Apply ``edits`` (:func:`.polish.edit`) to the twin ``name``, check it
    again and save it."""
    folder = twin_folder(name)
    twin = Twin.load(folder / "twin.json")
    done = [polish.edit(twin, e) for e in edits]
    twin, _log = polish.polish(twin, ("stand", "under"))
    report = check_saved(twin)
    twin.save(folder / "twin.json")
    export.write(twin, folder)
    (folder / "check.json").write_text(
        json.dumps({"check": report, "edits": done}, indent=1)
    )
    out = _summary(twin, report, folder, {})
    out["done"] = done
    return out


def check_saved(twin: Twin) -> dict[str, Any]:
    if not twin.capture:
        return {
            "passed": False,
            "objects": [
                {"name": o.name, "iou": 0.0, "issues": []} for o in twin.objects
            ],
        }
    capture = Capture.load(capture_folder(twin.capture))
    return validate.check(twin, capture)


def info(name: str) -> dict[str, Any]:
    folder = twin_folder(name)
    twin = Twin.load(folder / "twin.json")
    out: dict[str, Any] = {"twin": twin.name, "scan": twin.capture, **twin.summary()}
    check = folder / "check.json"
    if check.exists():
        c = json.loads(check.read_text()).get("check", {})
        out["check"] = {k: v for k, v in c.items() if k != "objects"}
        out["issues"] = {
            o["name"]: o["issues"] for o in c.get("objects", []) if o.get("issues")
        }
    return out
