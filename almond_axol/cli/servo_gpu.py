"""The ``servo.gpu`` step of ``axol provision``.

Builds the visual servo's GPU environment on a Jetson Thor: PyTorch's CUDA 13
build and Hugging Face Transformers (SAM 3, SAM 2.1), in their own environment at
:data:`~almond_axol.servo.gpu_env.GPU_ENV` that only the servo's tracker
process uses (see :mod:`almond_axol.servo.gpu_env` for why it isn't the tool
environment).

* Only on a Jetson Thor, the one board it is built and tested on. Another
  Jetson on JetPack 7 (L4T R38 or later, whose CUDA 13 is the server (SBSA)
  kind that PyTorch's ``cu130`` aarch64 wheels target) gets it only when
  ``AXOL_SERVO_GPU=1`` asks for it; ``AXOL_SERVO_GPU=0`` skips it anywhere.
  Elsewhere it says so and does nothing.
* torch and torchvision are the versions the tool environment has, as their
  ``+cu130`` builds. Every other package the two share is held at the tool
  environment's version (a constraints file from ``uv pip freeze``), so the
  tracker process loads one numpy, one huggingface-hub, and so on.
* Idempotent: an environment that already has those versions, with CUDA
  working, is left alone. ``axol provision`` runs it after every update.
* The weights that run when SAM 3 can't load (SAM 2.1 small, 184 MB, Apache
  2.0, not gated) download here too, so the robot has them when it needs
  them. A failed download is only a warning.
* SAM 3's image encoder is then built for TensorRT (:mod:`almond_axol.servo.trt`),
  which makes it about twice as fast: two minutes the first time and whenever
  JetPack or the weights changed. Without it SAM 3 runs in PyTorch, so a build
  that fails is only a warning.
* The vision models' packages go in too (:mod:`almond_axol.vision`: OCR
  through RapidOCR on ONNX Runtime with CUDA, and RF-DETR), at
  :data:`VISION`, with their weights (PP-OCR's and RF-DETR Medium's COCO
  checkpoint). Without them ``read_text`` and ``detect`` can't run, so a
  failed install is only a warning.
* Skipped for an offline bundle: the wheels come from the internet.
"""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version
from pathlib import Path

from ..offline_bundle import ENV as OFFLINE_ENV
from ..servo import gpu_env, trt
from ..servo.sam3 import Sam3Segmenter
from ..utils.jetson import host_model
from ..utils.shared_install import share_tree

_TEGRA_RELEASE = Path("/etc/nv_tegra_release")
# JetPack 7 (the Thor's) is L4T R38 and later.
_MIN_L4T = 38
# "1" builds the environment on any JetPack 7 Jetson, "0" never builds it.
REQUEST_ENV = "AXOL_SERVO_GPU"
_CUDA_INDEX = "https://download.pytorch.org/whl/cu130"
_CUDA_LOCAL = "cu130"
_PYPI = "https://pypi.org/simple"
_TRANSFORMERS = "transformers>=5.0,<6"
# Packages the GPU environment takes its own builds of, not the tool
# environment's.
_OWN = re.compile(r"^(torch|torchvision|triton|nvidia-.*|cuda-.*|almond-axol)$")
_INSTALL_TIMEOUT_S = 30 * 60.0
_CHECK_TIMEOUT_S = 120.0
_FETCH_TIMEOUT_S = 5 * 60.0
_ENGINE_TIMEOUT_S = 30 * 60.0
# What exports the encoder. TensorRT's bindings come at JetPack's version.
_EXPORT = ("onnx", "onnxscript")
# The vision models' packages (almond_axol.vision), at versions run on a
# Jetson Thor. All Apache 2.0, ONNX Runtime MIT. RF-DETR goes in without its
# dependencies (the rest of them are here): through torch they would pull
# torch's CUDA libraries in again, from PyPI's wheels in place of the ones
# installed (uv takes the installed cuSPARSELt's sbsa tag for another platform).
VISION = (
    "rapidocr==3.10.1",
    "onnxruntime-gpu==1.32.0",
    "supervision==0.34.0",
    "pydeprecate==0.16.0",
)
VISION_NO_DEPS = ("rfdetr==1.13.2",)
_VISION_TIMEOUT_S = 15 * 60.0
FALLBACK = str(Sam3Segmenter.fallback)


def l4t_major(release: Path = _TEGRA_RELEASE) -> int | None:
    """The L4T major release (``# R39 (release), ...``), or None off a Jetson."""
    try:
        first = release.read_text().splitlines()[0]
    except (OSError, IndexError):
        return None
    match = re.search(r"\bR(\d+)\b", first)
    return int(match.group(1)) if match else None


def supported() -> str | None:
    """Why this host gets no GPU environment, or None when it does."""
    if sys.platform != "linux" or platform.machine() not in ("aarch64", "arm64"):
        return "not a Jetson"
    major = l4t_major()
    if major is None:
        return "not a Jetson"
    if major < _MIN_L4T:
        return (
            f"JetPack older than 7 (L4T R{major}): PyTorch has no CUDA 13 build for it"
        )
    request = os.environ.get(REQUEST_ENV, "").strip()
    if request == "0":
        return f"turned off with {REQUEST_ENV}=0"
    if request != "1" and not is_thor():
        return f"not a Jetson Thor, set {REQUEST_ENV}=1 to build it anyway"
    if os.environ.get(OFFLINE_ENV):
        return "installing from an offline bundle"
    return None


def is_thor() -> bool:
    """Whether this board is a Jetson Thor (its device-tree model says so)."""
    return "thor" in (host_model() or "").lower()


def wanted() -> tuple[str, str] | None:
    """The torch and torchvision versions to install (``+cu130``), from
    the tool environment's, or None when it has no torch."""
    try:
        torch = _pkg_version("torch").split("+")[0]
    except PackageNotFoundError:
        return None
    try:
        vision = _pkg_version("torchvision").split("+")[0]
    except PackageNotFoundError:
        return None
    return f"{torch}+{_CUDA_LOCAL}", f"{vision}+{_CUDA_LOCAL}"


def _python(env: Path) -> Path:
    return env / "bin" / "python"


def current(env: Path, torch: str) -> bool:
    """Whether ``env`` has ``torch`` and transformers, with CUDA working.

    The env must also run this interpreter's Python version: the servo finds
    its packages under ``lib/python{major}.{minor}`` (``gpu_env``), so an env
    left from another Python is rebuilt instead of silently unused.
    """
    python = _python(env)
    if not python.exists():
        return False
    major, minor = sys.version_info[:2]
    check = (
        "import sys; "
        f"assert sys.version_info[:2] == ({major}, {minor}), sys.version; "
        "import torch, transformers; "
        f"assert torch.__version__ == {torch!r}, torch.__version__; "
        "assert torch.cuda.is_available(), 'no CUDA'"
    )
    try:
        result = subprocess.run(
            [str(python), "-c", check],
            capture_output=True,
            text=True,
            timeout=_CHECK_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0


def constraints(python: str | None = None, *, own: bool = False) -> str:
    """The tool environment's packages, pinned, less the ones the GPU
    environment takes its own builds of. With ``python`` (an environment's
    interpreter) and ``own``, that environment's packages instead, all of
    them, so an install keeps them as they are."""
    result = subprocess.run(
        ["uv", "pip", "freeze", "--python", python or sys.executable],
        capture_output=True,
        text=True,
        timeout=_CHECK_TIMEOUT_S,
        check=True,
    )
    lines = []
    for line in result.stdout.splitlines():
        line = line.strip()
        if (
            not line
            or line.startswith(("#", "-e"))
            or " @ " in line
            or "==" not in line
        ):
            continue
        name = line.split("==", 1)[0].strip().lower().replace("_", "-")
        if own or not _OWN.match(name):
            lines.append(line)
    return "\n".join(lines) + "\n"


def install_commands(env: Path, torch: str, vision: str, pins: Path) -> list[list[str]]:
    """The commands that (re)build the GPU environment at ``env``."""
    python = str(_python(env))
    return [
        ["uv", "venv", "--clear", "--python", sys.executable, str(env)],
        [
            "uv", "pip", "install", "--python", python,
            "--index-url", _CUDA_INDEX, "--extra-index-url", _PYPI,
            "--index-strategy", "unsafe-best-match",
            "-c", str(pins),
            f"torch=={torch}", f"torchvision=={vision}", _TRANSFORMERS,
        ],
    ]  # fmt: skip


def fetch_weights(env: Path) -> None:
    """Download the weights that run when SAM 3 can't load, unless they are
    there. Never raises."""
    from ..servo.small import MODELS  # noqa: PLC0415

    code = f"from huggingface_hub import snapshot_download as d; d({MODELS[FALLBACK]!r})"  # fmt: skip
    try:
        result = subprocess.run(
            [str(_python(env)), "-c", code],
            capture_output=True,
            text=True,
            timeout=_FETCH_TIMEOUT_S,
            check=False,
        )
        failed = result.returncode != 0
    except (OSError, subprocess.TimeoutExpired):
        failed = True
    if failed:
        print(
            "Servo GPU environment: SAM 2.1 small's weights didn't download. "
            "Without them and without SAM 3 the chat can't find objects."
        )


def build_engine(env: Path) -> None:
    """Build SAM 3's image encoder for TensorRT, unless it is current. A
    process of its own, so a crash in there ends neither this nor the
    update. Never raises."""
    found = trt.version()
    if found is None:
        return
    bindings = f"tensorrt-cu13-bindings=={'.'.join(found.split('.')[:2])}.*"
    try:
        with tempfile.TemporaryDirectory() as tmp:
            pins = Path(tmp) / "constraints.txt"
            pins.write_text(constraints())
            # Nothing to do when they are there.
            subprocess.run(
                ["uv", "pip", "install", "-q", "--python", str(_python(env)),
                 "-c", str(pins), *_EXPORT, bindings],
                timeout=_INSTALL_TIMEOUT_S, check=True,
            )  # fmt: skip
        subprocess.run(
            [sys.executable, "-m", "almond_axol.servo.trt"],
            timeout=_ENGINE_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"SAM 3 on TensorRT: not built, so it runs slower. {exc}")
    share_tree(env)


def _name(line: str) -> str:
    return line.split("==", 1)[0].strip().lower().replace("_", "-")


def _without_names(pins: str, have: str) -> str:
    """``pins`` less the packages ``have`` pins (both ``name==version``
    lines)."""
    taken = {_name(line) for line in have.splitlines() if "==" in line}
    kept = [line for line in pins.splitlines() if line and _name(line) not in taken]
    return "\n".join(kept) + "\n"


def install_vision(env: Path) -> None:
    """Install the vision models' packages (:data:`VISION`) and fetch their
    weights, unless they are there. A process of its own for the fetch, so a
    crash in a model's loader ends neither this nor the update. Never raises."""
    python = str(_python(env))
    try:
        with tempfile.TemporaryDirectory() as tmp:
            # What the environment has stays as it is (torch, SAM 3's packages),
            # and the tool's pins cover only what it doesn't have yet: an
            # environment built beside an earlier tool can hold other versions.
            mine = constraints(python, own=True)
            own = Path(tmp) / "own.txt"
            own.write_text(mine)
            pins = Path(tmp) / "constraints.txt"
            pins.write_text(_without_names(constraints(), mine))
            # Nothing to do when they are there.
            subprocess.run(
                ["uv", "pip", "install", "-q", "--python", python,
                 "-c", str(pins), "-c", str(own), *VISION],
                timeout=_INSTALL_TIMEOUT_S, check=True,
            )  # fmt: skip
            subprocess.run(
                ["uv", "pip", "install", "-q", "--no-deps", "--python", python,
                 *VISION_NO_DEPS],
                timeout=_INSTALL_TIMEOUT_S, check=True,
            )  # fmt: skip
        subprocess.run(
            [sys.executable, "-m", "almond_axol.vision.fetch"],
            timeout=_VISION_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"Vision models: not installed, so read_text and detect can't run. {exc}")
    share_tree(env)


def run() -> None:
    """Build or check the servo's GPU environment (see the module docs)."""
    why = supported()
    if why is not None:
        print(f"Servo GPU environment: skipped ({why}).")
        return
    versions = wanted()
    if versions is None:
        print("Servo GPU environment: skipped (no torch in the tool environment).")
        return
    torch, vision = versions
    env = gpu_env.root()
    if current(env, torch):
        # Readable by every login, so `axol` run by hand uses it too.
        share_tree(env)
        fetch_weights(env)
        build_engine(env)
        install_vision(env)
        print(f"Servo GPU environment: current (torch {torch}) at {env}.")
        return
    if shutil.which("uv") is None:
        raise RuntimeError(
            "uv isn't on PATH, so the servo GPU environment can't be built"
        )
    print(f"Servo GPU environment: installing torch {torch} and SAM 3 at {env}...")
    with tempfile.TemporaryDirectory() as tmp:
        pins = Path(tmp) / "constraints.txt"
        pins.write_text(constraints())
        for command in install_commands(env, torch, vision, pins):
            subprocess.run(command, timeout=_INSTALL_TIMEOUT_S, check=True)
    share_tree(env)
    if not current(env, torch):
        raise RuntimeError(
            f"The servo GPU environment at {env} was installed, but torch "
            "can't use the GPU there"
        )
    fetch_weights(env)
    build_engine(env)
    install_vision(env)
    print(f"Servo GPU environment: ready (torch {torch}).")
