"""The models behind :mod:`.text` and :mod:`.detect`: OCR and RF-DETR.

They run in the vision process (:mod:`.worker`), which takes torch and the
models' packages from the servo's GPU environment when the robot has one
(:mod:`almond_axol.servo.gpu_env`). Each loads on its first use and stays
loaded.

**OCR** is PaddleOCR's PP-OCR models (Apache 2.0) through RapidOCR (Apache
2.0), on ONNX Runtime with CUDA (MIT). On a Jetson Thor that took 150 ms for
a 1280 x 800 image with the medium models (PP-OCRv6 detection, the PP-OCRv5
English recogniser), against 570 ms on its CPU and 90 ms through RapidOCR's
torch engine with the small models. PaddleOCR's own framework has no build
for CUDA 13 on ARM. The thresholds are lower than RapidOCR's defaults so
handwritten labels are found (they read poorly, see :mod:`.text`).

**Detection** is RF-DETR (Apache 2.0 for the package and the Nano, Small,
Medium and Large checkpoints; the ``plus`` sizes are under another license
and never load here). ``coco`` is RF-DETR Medium on its COCO weights (30 ms,
190 MB of GPU memory on the Thor). A task's own model is a folder under
:data:`MODELS_DIR` holding ``model.json``::

    {"size": "medium", "weights": "checkpoint.pth",
     "classes": ["cafe jelly estop box", "blue parts box"]}

which a fine-tune writes (the weights path is relative to the folder).
"""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .text import TextLine

_logger = logging.getLogger(__name__)

MODELS_DIR = Path.home() / ".almond" / "vision" / "models"
# The sizes that load: Apache 2.0 checkpoints only.
SIZES = ("nano", "small", "medium", "large")
COCO = "coco"
COCO_SIZE = "medium"
# OCR settings (RapidOCR's names), tuned on a shelf of hand-labelled boxes.
OCR_PARAMS: dict[str, Any] = {
    "Global.log_level": "error",
    "Global.text_score": 0.3,
    "Det.thresh": 0.2,
    "Det.box_thresh": 0.3,
    "Det.limit_side_len": 1280,
    "Det.limit_type": "max",
}


@dataclass(frozen=True)
class Detection:
    label: str
    box: tuple[float, float, float, float]
    score: float

    @property
    def pixel(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.box
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "box": [round(v, 1) for v in self.box],
            "pixel": [round(v, 1) for v in self.pixel],
            "score": round(self.score, 3),
        }


class Ocr:
    """RapidOCR on the GPU when ONNX Runtime has CUDA, else on the CPU."""

    def __init__(self) -> None:
        self._ocr: Any = None
        self._lock = threading.Lock()
        self.device = "?"

    def _load(self) -> Any:
        from rapidocr import (  # noqa: PLC0415
            EngineType,
            LangRec,
            ModelType,
            OCRVersion,
            RapidOCR,
        )

        cuda = False
        try:
            import onnxruntime  # noqa: PLC0415

            cuda = "CUDAExecutionProvider" in onnxruntime.get_available_providers()
        except ImportError:
            pass
        params = dict(OCR_PARAMS)
        for stage in ("Det", "Cls", "Rec"):
            params[f"{stage}.engine_type"] = EngineType.ONNXRUNTIME
        params["EngineConfig.onnxruntime.use_cuda"] = cuda
        params["Det.model_type"] = ModelType("medium")
        params["Det.ocr_version"] = OCRVersion.PPOCRV6
        params["Rec.model_type"] = ModelType.MOBILE
        params["Rec.ocr_version"] = OCRVersion.PPOCRV5
        params["Rec.lang_type"] = LangRec.EN
        self.device = "cuda" if cuda else "cpu"
        return RapidOCR(params=params)

    def __call__(self, rgb: np.ndarray) -> list[TextLine]:
        with self._lock:
            if self._ocr is None:
                self._ocr = self._load()
            out = self._ocr(np.ascontiguousarray(rgb[:, :, ::-1]))
        boxes = getattr(out, "boxes", None)
        texts = getattr(out, "txts", None) or ()
        scores = getattr(out, "scores", None) or ()
        if boxes is None:
            return []
        lines: list[TextLine] = []
        for quad, text, score in zip(boxes, texts, scores):
            q = np.asarray(quad, np.float64).reshape(-1, 2)
            lines.append(
                TextLine(
                    text=str(text),
                    box=(
                        float(q[:, 0].min()),
                        float(q[:, 1].min()),
                        float(q[:, 0].max()),
                        float(q[:, 1].max()),
                    ),
                    score=float(score),
                )
            )
        return lines


def model_spec(name: str, root: Path | None = None) -> dict[str, Any]:
    """What loads for detector ``name``: its size, weights (None: the COCO
    weights) and class names. Raises ValueError for an unknown name."""
    if name == COCO:
        return {"size": COCO_SIZE, "weights": None, "classes": None}
    root = MODELS_DIR if root is None else root
    folder = root / name
    if not name or "/" in name or name.startswith(".") or not folder.is_dir():
        known = (
            sorted(p.name for p in root.iterdir() if p.is_dir())
            if root.is_dir()
            else []
        )
        raise ValueError(
            f"No detector {name!r}. Detectors: {', '.join([COCO, *known])}."
        )
    spec = json.loads((folder / "model.json").read_text())
    size = str(spec.get("size", "medium")).lower()
    if size not in SIZES:
        raise ValueError(
            f"Detector {name!r} has size {size!r}; sizes: {', '.join(SIZES)}."
        )
    classes = spec.get("classes")
    if not isinstance(classes, list) or not classes:
        raise ValueError(f"Detector {name!r} lists no classes in model.json.")
    return {
        "size": size,
        "weights": str(folder / str(spec.get("weights", "checkpoint.pth"))),
        "classes": [str(c) for c in classes],
    }


class Detector:
    """RF-DETR detectors by name, each loaded on its first use."""

    def __init__(self, root: Path | None = None) -> None:
        self._root = root
        self._models: dict[str, tuple[Any, list[str] | dict[int, str]]] = {}
        self._lock = threading.Lock()

    def _load(self, name: str) -> tuple[Any, list[str] | dict[int, str]]:
        import rfdetr  # noqa: PLC0415

        spec = model_spec(name, self._root)
        cls = {
            "nano": rfdetr.RFDETRNano,
            "small": rfdetr.RFDETRSmall,
            "medium": rfdetr.RFDETRMedium,
            "large": rfdetr.RFDETRLarge,
        }[spec["size"]]
        if spec["weights"] is None:
            from rfdetr.assets.coco_classes import COCO_CLASSES  # noqa: PLC0415

            return cls(), dict(COCO_CLASSES)
        model = cls(pretrain_weights=spec["weights"], num_classes=len(spec["classes"]))
        return model, spec["classes"]

    def __call__(
        self, rgb: np.ndarray, name: str = COCO, threshold: float = 0.5
    ) -> list[Detection]:
        with self._lock:
            if name not in self._models:
                self._models[name] = self._load(name)
            model, classes = self._models[name]
            from PIL import Image  # noqa: PLC0415

            found = model.predict(
                Image.fromarray(np.ascontiguousarray(rgb)), threshold=threshold
            )
        out: list[Detection] = []
        for box, score, cid in zip(found.xyxy, found.confidence, found.class_id):
            k = int(cid)
            label = (
                classes.get(k, str(k))
                if isinstance(classes, dict)
                else (classes[k] if 0 <= k < len(classes) else str(k))
            )
            out.append(
                Detection(
                    label=str(label),
                    box=tuple(float(v) for v in box),  # type: ignore[arg-type]
                    score=float(score),
                )
            )
        out.sort(key=lambda d: -d.score)
        return out
