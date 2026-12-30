"""The servo's own GPU environment: CUDA torch and SAM 3 off ``axol serve``.

``axol serve`` runs the ZED camera pipelines in its own process, on the
CUDA, cuDNN and TensorRT that JetPack ships, and imports torch there too
(``/api/commands``). PyTorch's CUDA build brings its own copies of those
libraries (cuDNN 9.15 against JetPack's), and two copies under one soname in
one process is how the self-built jaxlib crashed the IK worker (AGENTS.md).
So serve keeps the CPU torch its tool environment resolves, and the servo's
tracker process (:mod:`.worker`, already a process of its own) takes torch
and transformers from a separate environment, :data:`GPU_ENV`, which ``axol
provision`` builds on a Jetson Thor (:mod:`almond_axol.cli.servo_gpu`).

:func:`activate` puts that environment's ``site-packages`` first on the
tracker process's path, before anything imports torch. Everything else (this
package, numpy at the same version, OpenCV) still comes from the tool
environment the process was spawned from.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Where `axol provision` builds the servo's GPU environment, and the
# variable that moves it (tests, a dev checkout).
GPU_ENV = Path("/opt/axol/servo-gpu")
GPU_ENV_VAR = "AXOL_SERVO_GPU_ENV"


def root() -> Path:
    """The GPU environment's directory (it may not exist)."""
    override = os.environ.get(GPU_ENV_VAR, "").strip()
    return Path(override) if override else GPU_ENV


def site_packages() -> Path | None:
    """The GPU environment's ``site-packages`` when it holds torch and
    transformers for this Python, else None."""
    version = f"python{sys.version_info.major}.{sys.version_info.minor}"
    path = root() / "lib" / version / "site-packages"
    if (path / "torch").is_dir() and (path / "transformers").is_dir():
        return path
    return None


def activate() -> bool:
    """Put the GPU environment first on ``sys.path`` (the tracker process
    only, before torch loads). True when it did."""
    path = site_packages()
    if path is None or "torch" in sys.modules:
        return False
    entry = str(path)
    if entry in sys.path:
        sys.path.remove(entry)
    sys.path.insert(0, entry)
    return True
