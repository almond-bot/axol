"""Check Teleop's 3D scene on a running robot: rate, cost and its effect on capture.

Run on the robot while Teleop is running with the head camera. It only reads:
the control panel's status endpoints, ``/proc``, the GPU load and the service
log. It opens no camera and changes nothing.

    timeout 90 python3 scripts/scene_live_check.py --seconds 30

Needs only the Python standard library (no venv). It stops early when an
update starts or Teleop stops. It prints one JSON line with the numbers and a
``checks`` dict of pass/fail results, and exits 0 when every check passes, 1
when one fails, and 2 when it could not measure.

Checks (defaults for a Thor; see the flags):

* ``scene_fps``: the head camera fuses at least ``--min-fps`` maps a second.
* ``step_ms``: the worker's median time per map is at most ``--max-step-ms``.
* ``worker_cpu``: the worker process (``axol-scene``) uses at most
  ``--max-cpu`` cores on average.
* ``worker_cores``: the worker runs only on its own cores, apart from the
  cores the camera capture runs on (reported; fails if it overlaps them).
* ``map_size``: the depth map is ``--map`` (960x600 at HD1200).
* ``skipped_exposures``: the camera source logged at most ``--max-skips``
  skipped exposures (sensor PTS gaps) during the run.
* ``gpu``: the mean GPU load is at most ``--max-gpu`` percent.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import ssl
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

PANEL = "https://localhost:8001"
WORKER_NAME = "axol-scene"


def get(path: str, timeout: float = 3.0) -> dict[str, Any] | None:
    """GET a control panel endpoint as JSON, or None."""
    ctx = ssl._create_unverified_context()  # noqa: S323 - the robot's own cert
    try:
        with urllib.request.urlopen(PANEL + path, context=ctx, timeout=timeout) as r:  # noqa: S310
            return json.load(r)
    except Exception:  # noqa: BLE001
        return None


def find_worker() -> int | None:
    """PID of the scene worker process, by its name."""
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            if (entry / "comm").read_text().strip() == WORKER_NAME:
                return int(entry.name)
        except OSError:
            continue
    return None


def cpu_seconds(pid: int) -> float | None:
    """User + system CPU seconds of ``pid`` (all its threads)."""
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except OSError:
        return None
    tick = os.sysconf("SC_CLK_TCK")
    return (int(fields[11]) + int(fields[12])) / tick


def proc_status(pid: int) -> dict[str, str]:
    out: dict[str, str] = {}
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            key, _, value = line.partition(":")
            out[key] = value.strip()
    except OSError:
        pass
    return out


def parse_cpus(text: str) -> set[int]:
    cpus: set[int] = set()
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        lo, _, hi = part.partition("-")
        cpus.update(range(int(lo), int(hi or lo) + 1))
    return cpus


def capture_cores() -> set[int]:
    """Cores the SCHED_FIFO threads may run on, apart from the CAN core's.

    The camera capture chain (the relay, the Argus daemon) runs SCHED_FIFO;
    so do the control loop and ``axol-rt``, on cores the scene never gets.
    """
    cores: set[int] = set()
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            if (entry / "comm").read_text().strip().startswith("axol-rt"):
                continue
            if not (entry / "cmdline").read_bytes():
                continue  # a kernel thread (one per core, like migration/N)
            tasks = list((entry / "task").iterdir())
        except OSError:
            continue
        for task in tasks:
            try:
                stat = (task / "stat").read_text().rsplit(")", 1)[1].split()
                if int(stat[38]) != 1:  # policy 1: SCHED_FIFO
                    continue
                status = (task / "status").read_text()
                for line in status.splitlines():
                    if line.startswith("Cpus_allowed_list:"):
                        cores |= parse_cpus(line.split(":", 1)[1])
            except (OSError, IndexError, ValueError):
                continue
    return cores


def gpu_sampler(seconds: float) -> list[str]:
    """A command printing the GPU load every 500 ms for about ``seconds``."""
    limit = ["timeout", str(int(seconds) + 5)]
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            probe = subprocess.run(
                [smi, "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if probe.returncode == 0 and probe.stdout.strip().split(",")[0].isdigit():
                return limit + [
                    smi,
                    "--query-gpu=utilization.gpu",
                    "--format=csv,noheader,nounits",
                    "-lms",
                    "500",
                ]
        except (OSError, subprocess.TimeoutExpired):
            pass
    if shutil.which("tegrastats"):
        return limit + ["tegrastats", "--interval", "500"]
    return []


def gpu_load(line: str) -> float | None:
    try:
        if "GR3D_FREQ" in line:
            return float(line.split("GR3D_FREQ")[1].split("%")[0].split()[0])
        value = line.strip().split(",")[0]
        return float(value) if value else None
    except (IndexError, ValueError):
        return None


def skipped_exposures(since: float) -> int | None:
    """Skipped-exposure warnings the camera source logged since ``since``."""
    for prefix in ([], ["sudo", "-n"]):
        for unit in ("axol", "axol.service"):
            cmd = prefix + [
                "journalctl",
                "-u",
                unit,
                "--since",
                f"@{int(since)}",
                "--no-pager",
                "-o",
                "cat",
            ]
            try:
                out = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
            except (OSError, subprocess.TimeoutExpired):
                continue
            if out.returncode == 0 and out.stdout:
                return out.stdout.count("skipped exposure")
    return None


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--seconds", type=float, default=30.0)
    p.add_argument("--slot", default="overhead", help="Depth camera to check.")
    p.add_argument("--min-fps", type=float, default=9.0)
    p.add_argument("--max-step-ms", type=float, default=80.0)
    p.add_argument("--max-cpu", type=float, default=1.2, help="Cores.")
    p.add_argument("--map", default="960x600", help="Expected depth map size.")
    p.add_argument("--max-skips", type=int, default=0)
    p.add_argument("--max-gpu", type=float, default=85.0, help="Percent.")
    args = p.parse_args(argv)

    # Never outlive the run by much, even if an endpoint hangs.
    signal.alarm(int(args.seconds) + 45)

    update = get("/api/update/status")
    if update is None:
        print("The control panel isn't answering on https://localhost:8001.")
        return 2
    if update.get("state") == "updating":
        print("An update is running. Try again when it finishes.")
        return 2
    if update.get("idle"):
        print("No operation is running. Start Teleop with the head camera first.")
        return 2
    scene = get("/api/scene/status")
    if not scene or scene.get("state") in (None, "off"):
        print("The 3D scene is off. Start Teleop with the head camera first.")
        return 2

    pid = find_worker()
    cpu0 = cpu_seconds(pid) if pid else None
    worker = proc_status(pid) if pid else {}
    gpu_cmd = gpu_sampler(args.seconds)
    gpu: list[float] = []
    sampler = None
    if gpu_cmd:
        sampler = subprocess.Popen(gpu_cmd, stdout=subprocess.PIPE, text=True)

        def read_gpu() -> None:
            for line in sampler.stdout:  # type: ignore[union-attr]
                value = gpu_load(line)
                if value is not None:
                    gpu.append(value)

        threading.Thread(target=read_gpu, daemon=True).start()

    wall0, t0 = time.time(), time.monotonic()
    fps: list[float] = []
    step: list[float] = []
    frame: list[float] = []
    skipped0: dict[str, int] | None = None
    skipped1: dict[str, int] = {}
    map_size = None
    states: dict[str, int] = {}
    stopped = None
    while time.monotonic() - t0 < args.seconds:
        time.sleep(1.0)
        scene = get("/api/scene/status")
        if not scene or scene.get("state") in (None, "off"):
            stopped = "the scene stopped"
            break
        states[scene["state"]] = states.get(scene["state"], 0) + 1
        cam = next(
            (c for c in scene.get("cameras", []) if c.get("slot") == args.slot), None
        )
        if cam is not None:
            if cam.get("state") == "live":
                fps.append(float(cam.get("fps") or 0.0))
            skipped1 = dict(cam.get("skipped") or {})
            if skipped0 is None:
                skipped0 = skipped1
            map_size = cam.get("mapSize") or map_size
        if scene.get("stepMs"):
            step.append(float(scene["stepMs"]))
        if scene.get("frameMs"):
            frame.append(float(scene["frameMs"]))
        if (get("/api/update/status") or {}).get("state") == "updating":
            stopped = "an update started"
            break
    elapsed = time.monotonic() - t0
    cpu1 = cpu_seconds(pid) if pid else None
    if sampler is not None:
        sampler.terminate()
    skips = skipped_exposures(wall0)

    cores = parse_cpus(worker.get("Cpus_allowed_list", "")) if worker else set()
    camera = capture_cores()
    cpu = (cpu1 - cpu0) / elapsed if cpu0 is not None and cpu1 is not None else None
    median = statistics.median
    result: dict[str, Any] = {
        "seconds": round(elapsed, 1),
        "stopped": stopped,
        "states": states,
        "backend": scene.get("backend") if scene else None,
        "scene_fps_median": round(median(fps), 2) if fps else None,
        "step_ms_median": round(median(step), 1) if step else None,
        "step_ms_max": round(max(step), 1) if step else None,
        "frame_ms_median": round(median(frame), 1) if frame else None,
        "map_size": map_size,
        "dropped_frames": {
            k: skipped1.get(k, 0) - (skipped0 or {}).get(k, 0) for k in skipped1
        },
        "worker_pid": pid,
        "worker_cpu_cores": round(cpu, 2) if cpu is not None else None,
        "worker_threads": int(worker.get("Threads", 0) or 0) if worker else None,
        "worker_cores": sorted(cores),
        "camera_fifo_cores": sorted(camera),
        "skipped_exposures": skips,
        "gpu_pct_mean": round(statistics.mean(gpu), 1) if gpu else None,
        "gpu_pct_max": round(max(gpu), 1) if gpu else None,
    }
    want_w, want_h = (int(v) for v in args.map.lower().split("x"))
    checks = {
        "scene_fps": bool(fps) and median(fps) >= args.min_fps,
        "step_ms": bool(step) and median(step) <= args.max_step_ms,
        "worker_cpu": cpu is not None and cpu <= args.max_cpu,
        "worker_cores": bool(cores) and not (cores & camera),
        "map_size": map_size == [want_w, want_h],
        "skipped_exposures": skips is not None and skips <= args.max_skips,
        "gpu": bool(gpu) and statistics.mean(gpu) <= args.max_gpu,
    }
    result["checks"] = checks
    result["pass"] = all(checks.values()) and stopped is None
    print(json.dumps(result))
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
