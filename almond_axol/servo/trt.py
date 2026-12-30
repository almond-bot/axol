"""SAM 3's image encoder on TensorRT, built on the robot.

The encoder is most of what SAM 3 costs. On a Thor with its GPU free it takes
187 ms an image in PyTorch and 87 ms on TensorRT (bfloat16), which brings
following an object from 242 to 146 ms a frame. Only the encoder runs there:
the rest of SAM 3 is a small share, and its tracker keeps a memory of earlier
frames.

**Building it** (:func:`build`, ``python -m almond_axol.servo.trt``, run by
``axol provision``, :mod:`almond_axol.cli.servo_gpu`). The encoder is exported
to ONNX and JetPack's ``trtexec`` makes an engine of it, about two minutes and
0.9 GB in all. An engine runs only on the TensorRT, GPU and weights it was
made with, so :func:`key` names those beside it and another key means build
again. Before it is kept, its answer for a test image is compared with
PyTorch's in full precision (:data:`ALIKE`).

**Running it** (:func:`load`). The engine is used when its key fits and it
answers a first image. Otherwise :func:`load` returns None, the log says why,
and SAM 3 runs in PyTorch as without it. :data:`OFF_ENV` set to 0 turns it
off.

The Python bindings come from PyPI (``tensorrt-cu13-bindings``) into the
servo's GPU environment. The library itself is JetPack's, the one the ZED SDK
uses, so nothing large is installed twice.
"""

from __future__ import annotations

import ctypes
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from . import gpu_env

_logger = logging.getLogger(__name__)

# Set to 0 in the tracker process's environment to run SAM 3 without it.
OFF_ENV = "AXOL_SERVO_TENSORRT"
LIB_DIR = Path("/usr/lib/aarch64-linux-gnu")
_LIBS = ("libnvinfer.so", "libnvinfer_plugin.so")
# Raise when the export or the build below changes what the engine is.
EXPORT = 1
PRECISION = "bf16"
INPUT, OUTPUT = "pixels", "features"
# The cosine between the engine's answer and PyTorch's float32 one must be at
# least this. PyTorch's own bfloat16 gives 0.995 to 0.998 on camera images.
ALIKE = 0.98
_BUILD_TIMEOUT_S = 20 * 60.0


def library() -> Path | None:
    """JetPack's TensorRT library (``libnvinfer.so.10.16.2``), or None."""
    path = LIB_DIR / _LIBS[0]
    return path.resolve() if path.exists() else None


def version() -> str | None:
    """JetPack's TensorRT version (``10.16.2``), or None without one."""
    lib = library()
    if lib is None:
        return None
    found = lib.name.partition(".so.")[2]
    return found if found.count(".") >= 2 else None


def _weights(model_id: str) -> str | None:
    """The commit of ``model_id``'s downloaded weights, or None."""
    from huggingface_hub.constants import HF_HUB_CACHE  # noqa: PLC0415

    ref = Path(HF_HUB_CACHE) / f"models--{model_id.replace('/', '--')}/refs/main"
    try:
        return ref.read_text().strip() or None
    except OSError:
        return None


def key(model_id: str) -> dict[str, Any]:
    """What an engine made here and now would be good for."""
    import torch  # noqa: PLC0415
    import transformers  # noqa: PLC0415

    return {
        "export": EXPORT,
        "precision": PRECISION,
        "tensorrt": version(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "model": model_id,
        "weights": _weights(model_id),
        "transformers": transformers.__version__,
    }


def _paths() -> tuple[Path, Path]:
    root = gpu_env.root() / "tensorrt"
    return root / "sam3-encoder.engine", root / "sam3-encoder.json"


def _kept() -> dict[str, Any] | None:
    engine, about = _paths()
    try:
        return json.loads(about.read_text()) if engine.exists() else None
    except (OSError, ValueError):
        return None


def _bindings() -> Any:
    """TensorRT's Python bindings, on JetPack's library."""
    for name in _LIBS:
        ctypes.CDLL(str((LIB_DIR / name).resolve()), mode=ctypes.RTLD_GLOBAL)
    import tensorrt_bindings  # noqa: PLC0415

    return tensorrt_bindings


class _Engine:
    """An engine file, run on torch tensors on torch's own CUDA stream."""

    def __init__(self, path: Path) -> None:
        import torch  # noqa: PLC0415

        trt = _bindings()
        runtime = trt.Runtime(trt.Logger(trt.Logger.ERROR))
        self._engine = runtime.deserialize_cuda_engine(path.read_bytes())
        if self._engine is None:
            raise RuntimeError("TensorRT can't read the engine")
        self._context = self._engine.create_execution_context()
        self._shapes = [
            tuple(self._engine.get_tensor_shape(name)) for name in (INPUT, OUTPUT)
        ]
        self._torch = torch
        self._input: Any = None

    def __call__(self, pixels: Any) -> Any:
        """``features`` (float32) of ``pixels``, both on the GPU."""
        torch = self._torch
        if tuple(pixels.shape) != self._shapes[0]:
            raise ValueError(f"the engine takes {self._shapes[0]} images")
        # Kept until the next call: the engine reads it after this returns.
        self._input = pixels.float().contiguous()
        out = torch.empty(self._shapes[1], device=pixels.device, dtype=torch.float32)
        self._context.set_tensor_address(INPUT, self._input.data_ptr())
        self._context.set_tensor_address(OUTPUT, out.data_ptr())
        stream = torch.cuda.current_stream(pixels.device).cuda_stream
        if not self._context.execute_async_v3(stream):
            raise RuntimeError("TensorRT couldn't run the engine")
        return out


def load(encoder: Any, model_id: str, size: int) -> Any | None:
    """``encoder`` (SAM 3's image encoder in PyTorch) on TensorRT, for
    ``size`` x ``size`` images: a module to put in its place. None when there
    is no engine that fits (see the module docs)."""
    if os.environ.get(OFF_ENV, "").strip() == "0":
        return None
    kept = _kept()
    if kept is None:
        _logger.info("servo: no TensorRT engine here, so SAM 3 runs in PyTorch")
        return None
    try:
        import torch  # noqa: PLC0415
        from transformers.modeling_outputs import BaseModelOutput  # noqa: PLC0415

        wanted = key(model_id)
        if kept.get("key") != wanted:
            _logger.warning(
                "servo: the TensorRT engine was made for something else, so SAM 3 "
                "runs in PyTorch until `axol provision` builds it again"
            )
            return None
        engine = _Engine(_paths()[0])
        with torch.inference_mode():
            first = engine(torch.zeros((1, 3, size, size), device="cuda"))
            if not bool(torch.isfinite(first).all()):
                raise RuntimeError("the engine's answer isn't finite")
    except Exception:  # noqa: BLE001 - slower without it, the same answers
        _logger.warning(
            "servo: the TensorRT engine doesn't run, so SAM 3 runs in PyTorch",
            exc_info=True,
        )
        return None

    embeddings = encoder.get_input_embeddings()

    class Encoder(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embeddings = embeddings

        def get_input_embeddings(self) -> Any:
            return self.embeddings

        def forward(self, pixel_values: Any, **_how: Any) -> Any:
            out = engine(pixel_values)
            return BaseModelOutput(last_hidden_state=out.to(pixel_values.dtype))

    _logger.info("servo: SAM 3's image encoder runs on TensorRT %s", wanted["tensorrt"])
    return Encoder()


# -- building ------------------------------------------------------------------


def _test_image(size: int) -> Any:
    """A picture with edges, shades and texture, as the encoder takes it."""
    import torch  # noqa: PLC0415

    torch.manual_seed(0)
    ramp = torch.linspace(-0.6, 0.8, size)
    image = (ramp[None, :] * 0.5 + ramp[:, None] * 0.5).repeat(3, 1, 1)
    for i in range(24):
        y, x = (int(v) for v in torch.randint(0, size - 160, (2,)))
        h, w = (int(v) for v in torch.randint(24, 160, (2,)))
        image[:, y : y + h, x : x + w] = torch.rand(3, 1, 1) * 2 - 1
    return (image + torch.randn_like(image) * 0.03).clamp(-1, 1)[None].cuda()


def build(model_id: str) -> str:
    """Make the engine, unless the one here fits. Returns what happened, for
    the operator. Raises when it can't be made; an earlier one that doesn't
    fit is gone then."""
    trtexec = shutil.which("trtexec")
    if version() is None or trtexec is None:
        return "skipped (this JetPack has no TensorRT)"
    if _weights(model_id) is None:
        return "skipped (SAM 3's weights aren't on this robot)"
    wanted = key(model_id)
    engine_path, about = _paths()
    kept = _kept()
    if kept is not None and kept.get("key") == wanted:
        return f"current (TensorRT {wanted['tensorrt']})"
    import torch  # noqa: PLC0415
    from transformers import Sam3Model  # noqa: PLC0415

    began = time.monotonic()
    about.unlink(missing_ok=True)
    engine_path.unlink(missing_ok=True)
    engine_path.parent.mkdir(parents=True, exist_ok=True)

    class Features(torch.nn.Module):
        def __init__(self, encoder: Any) -> None:
            super().__init__()
            self.encoder = encoder

        def forward(self, pixels: Any) -> Any:
            return self.encoder(pixels).last_hidden_state

    # Plain attention: it exports to what TensorRT fuses itself.
    model = Sam3Model.from_pretrained(model_id, attn_implementation="eager")
    size = int(model.config.vision_config.backbone_config.image_size)
    encoder = Features(model.vision_encoder.backbone).cuda().eval()
    del model
    image = _test_image(size)
    with tempfile.TemporaryDirectory(dir=engine_path.parent) as tmp:
        onnx, made = Path(tmp) / "encoder.onnx", Path(tmp) / "encoder.engine"
        with torch.no_grad():
            want = encoder(image)
            torch.onnx.export(
                encoder, (image,), str(onnx), input_names=[INPUT],
                output_names=[OUTPUT], opset_version=18, dynamo=True,
                external_data=True,
            )  # fmt: skip
        del encoder
        torch.cuda.empty_cache()
        done = subprocess.run(
            [trtexec, f"--onnx={onnx}", f"--{PRECISION}", f"--saveEngine={made}",
             "--skipInference"],
            capture_output=True, text=True, timeout=_BUILD_TIMEOUT_S, check=False,
        )  # fmt: skip
        if done.returncode != 0 or not made.exists():
            raise RuntimeError(f"trtexec failed: {(done.stdout + done.stderr)[-800:]}")
        with torch.inference_mode():
            got = _Engine(made)(image)
            alike = float(
                torch.nn.functional.cosine_similarity(
                    got.flatten().double(), want.flatten().double(), dim=0
                )
            )
        if not alike >= ALIKE:
            raise RuntimeError(
                f"the engine's answer differs from PyTorch's ({alike:.4f})"
            )
        made.replace(engine_path)
    about.write_text(json.dumps({"key": wanted, "alike": round(alike, 5)}))
    return (
        f"built in {time.monotonic() - began:.0f} s (TensorRT {wanted['tensorrt']}, "
        f"{alike:.4f} alike)"
    )


def main() -> int:
    """Build the engine from a Python that has Axol installed."""
    if not gpu_env.activate():
        print("SAM 3 on TensorRT: skipped (no servo GPU environment).")
        return 0
    from .sam3 import MODEL_ID  # noqa: PLC0415

    try:
        print(f"SAM 3 on TensorRT: {build(MODEL_ID)}.")
    except Exception as exc:  # noqa: BLE001 - SAM 3 runs in PyTorch without it
        print(f"SAM 3 on TensorRT: not built, so it runs slower. {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
