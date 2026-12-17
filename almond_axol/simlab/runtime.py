"""The MuJoCo the simulator runs on.

The robot's own code is pinned to the MuJoCo its arm solver's reference was
made with (``pyproject.toml``). The simulator needs a newer one, for its
``discrete`` integrator (stiff motors and wires at 2 ms) and its elastic rods
(a wire is one). So it has its own copy of :data:`MUJOCO` in a folder that only
the simulator's processes put before the environment's packages.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

MUJOCO = "4.1.0"
PARTS = ("mujoco", "mujoco-core", "mujoco-studio")


class RuntimeMissing(RuntimeError):
    """The simulator's MuJoCo isn't there and couldn't be installed."""


def folder() -> Path:
    base = os.environ.get("AXOL_SIMLAB_MUJOCO")
    if base:
        return Path(base)
    # One per Python version: the bindings are built for the interpreter that
    # installed them, so a copy from another Python can't load.
    python = f"py{sys.version_info[0]}{sys.version_info[1]}"
    return Path(tempfile.gettempdir()) / "axol-simlab-mujoco" / f"{MUJOCO}-{python}"


def installed() -> bool:
    return (folder() / f"mujoco_core-{MUJOCO}.dist-info").is_dir()


def ensure() -> Path:
    """The folder with :data:`MUJOCO`, installed on first use."""
    at = folder()
    if installed():
        return at
    uv = shutil.which("uv")
    by_hand = (
        f"uv pip install --target {at} --no-deps "
        + " ".join(f"{p}=={MUJOCO}" for p in PARTS)
    )  # fmt: skip
    if uv is None:
        raise RuntimeMissing(
            f"The simulator needs MuJoCo {MUJOCO} beside the robot's own, and uv "
            f"isn't on the PATH to install it. Run: {by_hand}"
        )
    at.parent.mkdir(parents=True, exist_ok=True)
    new = Path(tempfile.mkdtemp(dir=at.parent, prefix="new-"))
    done = subprocess.run(
        [uv, "pip", "install", "--target", str(new), "--no-deps", "--python",
         sys.executable, *(f"{p}=={MUJOCO}" for p in PARTS)],
        capture_output=True, text=True, check=False,
    )  # fmt: skip
    if done.returncode != 0:
        shutil.rmtree(new, ignore_errors=True)
        raise RuntimeMissing(
            f"Installing MuJoCo {MUJOCO} for the simulator failed: "
            f"{done.stderr.strip()[-400:]} Try: {by_hand}"
        )
    try:
        new.rename(at)
    except OSError:  # another simulator installed it meanwhile
        shutil.rmtree(new, ignore_errors=True)
    return at


def environment() -> dict[str, str]:
    """What a process of the simulator's needs in its environment."""
    path = os.environ.get("PYTHONPATH")
    return {
        "PYTHONPATH": str(ensure()) + (os.pathsep + path if path else ""),
        "MUJOCO_GL": os.environ.get("MUJOCO_GL", "egl"),
        "LP_NUM_THREADS": os.environ.get("LP_NUM_THREADS", "2"),
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
    }


def check() -> None:
    """Raise unless this process runs on :data:`MUJOCO`."""
    import mujoco  # noqa: PLC0415

    if mujoco.__version__ != MUJOCO:
        raise RuntimeMissing(
            f"The simulator runs on MuJoCo {MUJOCO}, and this process has "
            f"{mujoco.__version__}. Start it with `python -m almond_axol.simlab "
            "start ...`, which sets that up, or put "
            f"{folder()} first in PYTHONPATH."
        )
