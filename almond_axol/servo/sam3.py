"""SAM 3 as the servo's segmenter, through Hugging Face transformers.

SAM 3 (Meta's Segment Anything 3, ``facebook/sam3``) segments what a point,
a box or a short text names, and follows it from frame to frame:

- A point or a box goes straight to SAM 3's tracker
  (``Sam3TrackerVideoModel``) in streaming mode: each frame is fed as it
  comes, and the tracker keeps a memory of the last few masks.
- A text prompt first runs SAM 3's detector (``Sam3Model``) on the first
  frame, takes its best match's box, and starts the tracker with that box.
  The detector loads only when a text prompt comes.

The model loads on the first :meth:`Sam3Segmenter.start`, in the tracker
process (:mod:`.worker`), never in ``axol serve``. It runs on CUDA when
there is a GPU (bfloat16), else on Apple's MPS or the CPU (float32).

Install with the ``sam3`` extra (transformers 5). The weights are gated:
accept the SAM License on the model's Hugging Face page, then sign in on the
robot with an access token (``hf auth login``, or ``HF_TOKEN`` in the
service's environment). ``random_weights=True`` builds the same network with
random weights instead, which times it without access (``scripts/
servo_bench.py``): its masks mean nothing.

A streaming session keeps every frame and every mask it was fed, so this
drops frames and masks older than the tracker's memory after each frame.
"""

from __future__ import annotations

import logging
import math
import time
from typing import Any

import numpy as np

from .types import Prompt, Segmentation, ServoFrame

_logger = logging.getLogger(__name__)

MODEL_ID = "facebook/sam3"
# The detector's lowest score for a text match.
TEXT_THRESHOLD = 0.4


def pick_device() -> tuple[str, Any]:
    """``(device, dtype)``: CUDA in bfloat16, else MPS or the CPU in float32."""
    import torch  # noqa: PLC0415

    if torch.cuda.is_available():
        return "cuda", torch.bfloat16
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps", torch.float32
    return "cpu", torch.float32


class Sam3Segmenter:
    """SAM 3's tracker (and detector, for text) behind the servo's
    :class:`~.segmenter.Segmenter` calls. See the module docs."""

    name = "sam3"

    def __init__(
        self,
        model_id: str = MODEL_ID,
        *,
        device: str | None = None,
        random_weights: bool = False,
    ) -> None:
        self.model_id = model_id
        self.random_weights = random_weights
        self._device_name = device
        self._device: str | None = None
        self._dtype: Any = None
        self._model: Any = None
        self._processor: Any = None
        self._detector: Any = None
        self._detector_processor: Any = None
        self._session: Any = None
        self._index = 0
        self.load_s: float | None = None

    # -- loading -----------------------------------------------------------------

    def load(self) -> None:
        """Load the tracker (a few seconds; downloads the weights the first time)."""
        if self._model is not None:
            return
        import torch  # noqa: PLC0415
        from transformers import (  # noqa: PLC0415
            Sam3TrackerVideoModel,
            Sam3TrackerVideoProcessor,
        )

        started = time.perf_counter()
        device, dtype = pick_device()
        if self._device_name is not None:
            device = self._device_name
            dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        if self.random_weights:
            from transformers import (  # noqa: PLC0415
                Sam2VideoVideoProcessor,
                Sam3ImageProcessor,
                Sam3TrackerVideoConfig,
            )

            torch.manual_seed(0)
            model = Sam3TrackerVideoModel(Sam3TrackerVideoConfig())
            processor = Sam3TrackerVideoProcessor(
                image_processor=Sam3ImageProcessor(),
                video_processor=Sam2VideoVideoProcessor(),
            )
        else:
            model = Sam3TrackerVideoModel.from_pretrained(self.model_id)
            processor = Sam3TrackerVideoProcessor.from_pretrained(self.model_id)
        self._model = model.to(device=device, dtype=dtype).eval()
        self._processor = processor
        self._device, self._dtype = device, dtype
        self.load_s = time.perf_counter() - started
        _logger.info(
            "servo: SAM 3 tracker on %s (%s) in %.1f s", device, dtype, self.load_s
        )

    def _load_detector(self) -> None:
        if self._detector is not None:
            return
        from transformers import Sam3Model, Sam3Processor  # noqa: PLC0415

        if self.random_weights:
            raise RuntimeError("Text prompts need SAM 3's real weights.")
        model = Sam3Model.from_pretrained(self.model_id)
        self._detector = model.to(device=self._device, dtype=self._dtype).eval()
        self._detector_processor = Sam3Processor.from_pretrained(self.model_id)

    # -- the segmenter calls ---------------------------------------------------------

    def start(self, frame: ServoFrame, prompt: Prompt) -> Segmentation:
        import torch  # noqa: PLC0415

        self.load()
        if prompt.text is not None:
            box = self._detect(frame, prompt.text)
            if box is None:
                self._session = None
                return Segmentation(None, 0.0)
            prompt = Prompt(box=box)
        processor = self._processor
        self._session = processor.init_video_session(
            inference_device=self._device, dtype=self._dtype
        )
        self._index = 0
        with torch.inference_mode():
            inputs = processor(
                images=frame.rgb, device=self._device, return_tensors="pt"
            )
            kwargs: dict[str, Any] = {}
            if prompt.point is not None:
                kwargs["input_points"] = [[[[float(v) for v in prompt.point]]]]
                kwargs["input_labels"] = [[[1]]]
            else:
                assert prompt.box is not None
                kwargs["input_boxes"] = [[[float(v) for v in prompt.box]]]
            processor.add_inputs_to_inference_session(
                inference_session=self._session,
                frame_idx=0,
                obj_ids=1,
                original_size=inputs.original_sizes[0],
                **kwargs,
            )
            return self._step(inputs)

    def track(self, frame: ServoFrame) -> Segmentation:
        import torch  # noqa: PLC0415

        if self._session is None:
            return Segmentation(None, 0.0)
        with torch.inference_mode():
            inputs = self._processor(
                images=frame.rgb, device=self._device, return_tensors="pt"
            )
            return self._step(inputs)

    def close(self) -> None:
        self._session = None
        self._model = self._processor = None
        self._detector = self._detector_processor = None
        try:
            import torch  # noqa: PLC0415

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001 - freeing memory is best effort
            pass

    # -- internals -----------------------------------------------------------------

    def _step(self, inputs: Any) -> Segmentation:
        pixels = inputs.pixel_values[0].to(dtype=self._dtype)
        out = self._model(inference_session=self._session, frame=pixels)
        masks = self._processor.post_process_masks(
            [out.pred_masks], original_sizes=inputs.original_sizes, binarize=False
        )[0]
        logits = masks[0, 0].float().cpu().numpy()
        mask = logits > 0.0
        score = 1.0
        if out.object_score_logits is not None:
            z = float(out.object_score_logits.flatten()[0].float().cpu())
            score = 1.0 / (1.0 + math.exp(-z))
        self._prune()
        self._index += 1
        if not mask.any():
            return Segmentation(None, score)
        return Segmentation(mask, score)

    def _prune(self) -> None:
        """Drop frames and masks the tracker's memory no longer reaches."""
        session = self._session
        keep = int(getattr(self._model.config, "num_maskmem", 7)) + 1
        try:
            frames = session.processed_frames
            if isinstance(frames, dict):
                for k in list(frames):
                    if k < self._index and frames[k] is not None:
                        frames[k] = None
            for outputs in session.output_dict_per_obj.values():
                old = outputs.get("non_cond_frame_outputs", {})
                for k in [k for k in old if k < self._index - keep]:
                    del old[k]
        except Exception:  # noqa: BLE001 - only memory, never the answer
            _logger.debug("servo: pruning the SAM 3 session failed", exc_info=True)

    def _detect(self, frame: ServoFrame, text: str) -> tuple[float, ...] | None:
        """The box of SAM 3's best match for ``text`` in ``frame``, or None."""
        import torch  # noqa: PLC0415

        self._load_detector()
        processor = self._detector_processor
        with torch.inference_mode():
            inputs = processor(images=frame.rgb, text=text, return_tensors="pt").to(
                self._device
            )
            if "pixel_values" in inputs:
                inputs["pixel_values"] = inputs["pixel_values"].to(dtype=self._dtype)
            outputs = self._detector(**inputs)
            results = processor.post_process_instance_segmentation(
                outputs,
                threshold=TEXT_THRESHOLD,
                mask_threshold=0.5,
                target_sizes=inputs.get("original_sizes").tolist(),
            )[0]
        scores = results.get("scores")
        boxes = results.get("boxes")
        if scores is None or boxes is None or len(scores) == 0:
            return None
        best = int(np.argmax(np.asarray(scores.float().cpu())))
        return tuple(float(v) for v in boxes[best].float().cpu().tolist())
