"""SAM 3's image encoder on TensorRT (almond_axol/servo/trt.py): when the
engine is used, when it is built, and that SAM 3 goes on without it."""

from __future__ import annotations

import json
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from almond_axol.cli import servo_gpu
from almond_axol.servo import gpu_env, trt

torch = pytest.importorskip("torch")
KEY = {"export": trt.EXPORT, "tensorrt": "10.16.2", "weights": "abc"}


class _Encoder(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embeddings = torch.nn.Linear(2, 2)

    def get_input_embeddings(self) -> Any:
        return self.embeddings


@pytest.fixture
def engine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An engine on this robot that fits it, which answers with ones."""
    # Transformers is only in the GPU environment.
    outputs = types.ModuleType("transformers.modeling_outputs")
    outputs.BaseModelOutput = types.SimpleNamespace  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", types.ModuleType("transformers"))
    monkeypatch.setitem(sys.modules, "transformers.modeling_outputs", outputs)
    monkeypatch.setenv(gpu_env.GPU_ENV_VAR, str(tmp_path))
    monkeypatch.delenv(trt.OFF_ENV, raising=False)
    monkeypatch.setattr(trt, "key", lambda model_id: dict(KEY))
    monkeypatch.setattr(
        trt, "_Engine", lambda path: lambda pixels: torch.ones((1, 4, 2))
    )
    zeros = torch.zeros
    monkeypatch.setattr(torch, "zeros", lambda shape, device=None: zeros(shape))
    path, about = trt._paths()  # noqa: SLF001
    path.parent.mkdir(parents=True)
    path.write_bytes(b"engine")
    about.write_text(json.dumps({"key": KEY}))
    return path


def test_an_engine_that_fits_takes_the_encoders_place(engine: Path) -> None:
    first = _Encoder()
    faster = trt.load(first, "facebook/sam3", 8)
    assert faster is not None
    assert faster.get_input_embeddings() is first.embeddings
    out = faster(torch.rand((1, 3, 8, 8), dtype=torch.bfloat16), output_attentions=None)
    assert out.last_hidden_state.dtype == torch.bfloat16
    assert out.last_hidden_state.shape == (1, 4, 2)


def test_sam3_runs_in_pytorch_without_an_engine_that_fits(
    engine: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def load() -> Any:
        return trt.load(_Encoder(), "facebook/sam3", 8)

    monkeypatch.setenv(trt.OFF_ENV, "0")
    assert load() is None
    monkeypatch.delenv(trt.OFF_ENV)
    # JetPack or the weights changed.
    monkeypatch.setattr(trt, "key", lambda model_id: {**KEY, "tensorrt": "10.17.0"})
    assert load() is None
    monkeypatch.setattr(trt, "key", lambda model_id: dict(KEY))
    assert load() is not None

    def broken(path: Path) -> Any:
        raise RuntimeError("no GPU memory")

    monkeypatch.setattr(trt, "_Engine", broken)
    assert load() is None
    nan = torch.full((1, 4, 2), float("nan"))
    monkeypatch.setattr(trt, "_Engine", lambda path: lambda pixels: nan)
    assert load() is None
    trt._paths()[1].write_text("{")  # noqa: SLF001 - a build cut short
    assert load() is None
    engine.unlink()
    assert load() is None


def test_the_engine_is_built_only_when_it_has_to_be(
    engine: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(trt, "version", lambda: None)
    assert "no TensorRT" in trt.build("facebook/sam3")
    monkeypatch.setattr(trt, "version", lambda: "10.16.2")
    monkeypatch.setattr(trt.shutil, "which", lambda name: "/usr/bin/trtexec")
    monkeypatch.setattr(trt, "_weights", lambda model_id: None)
    assert "weights aren't on this robot" in trt.build("facebook/sam3")
    monkeypatch.setattr(trt, "_weights", lambda model_id: "abc")
    assert trt.build("facebook/sam3").startswith("current")
    assert engine.exists()


def test_provision_installs_the_bindings_of_jetpacks_tensorrt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    ran: list[list[str]] = []
    monkeypatch.setattr(servo_gpu, "constraints", lambda: "numpy==2.2.6\n")
    monkeypatch.setattr(servo_gpu, "share_tree", lambda env: 0)

    def run(command: list[str], **kw: Any) -> Any:
        ran.append(command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(servo_gpu.subprocess, "run", run)
    monkeypatch.setattr(trt, "version", lambda: None)
    servo_gpu.build_engine(tmp_path)
    assert ran == []
    monkeypatch.setattr(trt, "version", lambda: "10.16.2")
    servo_gpu.build_engine(tmp_path)
    install, build = ran
    assert "tensorrt-cu13-bindings==10.16.*" in install and "onnx" in install
    assert build[1:] == ["-m", "almond_axol.servo.trt"]

    # The update goes on when it can't be built.
    def fails(command: list[str], **kw: Any) -> Any:
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(servo_gpu.subprocess, "run", fails)
    servo_gpu.build_engine(tmp_path)
    assert "runs slower" in capsys.readouterr().out


def test_gpu_env_from_another_python_is_not_current(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # An env built for another Python keeps its packages under another
    # lib/pythonX.Y, which the servo doesn't look in: provision must rebuild it.
    python = tmp_path / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.touch()
    checks: list[str] = []

    def run(command: list[str], **kw: Any) -> Any:
        checks.append(command[-1])
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(servo_gpu.subprocess, "run", run)
    assert servo_gpu.current(tmp_path, "2.10.0")
    (check,) = checks

    # Run the check here with stand-in torch and transformers.
    torch = types.SimpleNamespace(
        __version__="2.10.0", cuda=types.SimpleNamespace(is_available=lambda: True)
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", types.ModuleType("transformers"))
    exec(check, {})  # noqa: S102 - same interpreter version: passes
    major, minor = sys.version_info[:2]
    monkeypatch.setattr(sys, "version_info", (major, minor + 1, 0))
    with pytest.raises(AssertionError):
        exec(check, {})  # noqa: S102 - another Python: not current
