"""SAM 3 as the servo's segmenter, through Hugging Face transformers.

SAM 3 (Meta's Segment Anything 3, ``facebook/sam3``) segments what a point,
a box or a short text names, and follows it from frame to frame:

- A point or a box goes straight to SAM 3's tracker
  (``Sam3TrackerVideoModel``) in streaming mode: each frame is fed as it
  comes, and the tracker keeps a memory of the last few masks.
- A text prompt first runs SAM 3's detector (``Sam3Model``) on the first
  frame, takes its best match's box, and starts the tracker with that box.
- One image's things (:meth:`Sam3Segmenter.everything` for some pixels,
  :meth:`Sam3Segmenter.concept` for every instance of some words) come from
  the tracker's image model (``Sam3TrackerModel``) and the detector.

**One image encoder.** All three networks begin with the same large image
encoder, with the same weights, and it is most of the work: on a Thor with
its GPU free, 187 ms an image, against 42 ms for each phrase asked of an
encoded image. So it is loaded once and shared, and one image is encoded
once however many pixels and phrases are asked about it. Following one
object takes 242 ms a frame there, and eight at once 635 ms, so only what a
gripper goes for is followed. On TensorRT (:mod:`.trt`) the encoder takes 87
ms and following one object 146 ms a frame.

**Words.** A phrase that says what a thing looks like finds it ("screw",
"black metal part"), a trade name often finds nothing ("resistor", "heat
sink"). Below a score of 0.5 a phrase's finds include things that aren't it,
and above it some half-hidden ones are missing, so :data:`TEXT_THRESHOLD`
is lower and the caller checks size and place.

The models load together, before the first frame, in the tracker
process (:mod:`.worker`), never in ``axol serve``. It runs on CUDA when
there is a GPU (bfloat16), else on Apple's MPS or the CPU (float32).

Install with the ``sam3`` extra (transformers 5). The weights are gated:
accept the SAM License on the model's Hugging Face page, then sign in on the
robot with an access token (``hf auth login``, or ``HF_TOKEN`` in the
service's environment). When they can't load, the tracker process runs
:attr:`Sam3Segmenter.fallback` instead (:mod:`.worker`).
``random_weights=True`` builds the same network with
random weights instead, which times it without access (``scripts/
servo_bench.py``): its masks mean nothing.

A streaming session keeps every frame and every mask it was fed, so this
drops frames and masks older than the tracker's memory after each frame.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Sequence
from typing import Any

import numpy as np

from .types import Prompt, Segmentation, ServoFrame

_logger = logging.getLogger(__name__)

MODEL_ID = "facebook/sam3"
# The detector's lowest score for a text match.
TEXT_THRESHOLD = 0.4
# Pixels the image model decodes in one step.
POINTS_AT_ONCE = 64
# A mask counts when the model scores it above this, and when its area
# changes less than this with its threshold (the share that stays).
MASK_SCORE = 0.6
MASK_STABLE = 0.8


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
    # What runs when this can't load (no weights, no access).
    fallback: str | None = "sam2-small"
    # The image model's input (pixels a side) and its pixels' scale.
    input_size = 1008
    pixel_mean = (0.5, 0.5, 0.5)
    pixel_std = (0.5, 0.5, 0.5)
    _image_class = "Sam3TrackerModel"
    words_model_id: str | None = None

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
        self._image_model: Any = None
        # The last image as the encoder takes it, and what came of it.
        self._image: tuple[np.ndarray, Any] | None = None
        self._encoded: tuple[Any, Any] | None = None
        self._seen: tuple[Any, Any] | None = None
        self._texts: dict[str, tuple[Any, Any]] = {}
        self._asked: dict[tuple[str, tuple[int, int]], Any] = {}
        self._session: Any = None
        self._index = 0
        self.load_s: float | None = None
        self.encoder = "PyTorch"
        """What runs the image encoder: PyTorch or TensorRT."""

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
        # All of it now: nothing loads in the middle of a pick.
        self._load_image_model()
        self._load_detector()
        try:
            self._share_encoder()
        except Exception:  # noqa: BLE001 - slower and larger, the same answers
            _logger.warning("servo: SAM 3's image encoder isn't shared", exc_info=True)
        self.load_s = time.perf_counter() - started
        _logger.info("servo: SAM 3 on %s (%s) in %.1f s", device, dtype, self.load_s)

    def _load_detector(self) -> None:
        if self._detector is not None:
            return
        from transformers import (  # noqa: PLC0415
            Sam3Config,
            Sam3ImageProcessor,
            Sam3Model,
            Sam3Processor,
        )

        if self.random_weights:
            # No tokenizer without access: any words are the same few tokens.
            model = Sam3Model(Sam3Config())
            self._detector = model.to(device=self._device, dtype=self._dtype).eval()
            self._detector_processor = Sam3ImageProcessor()
            return
        words = self.words_model_id or self.model_id
        model = Sam3Model.from_pretrained(words)
        self._detector = model.to(device=self._device, dtype=self._dtype).eval()
        self._detector_processor = Sam3Processor.from_pretrained(words)

    def _share_encoder(self) -> None:
        """Make the three networks use one image encoder, and encode an
        image once. Weights that aren't the same stay apart. The shared one
        runs on TensorRT where the robot has built it (:mod:`.trt`)."""
        import torch  # noqa: PLC0415

        from . import trt  # noqa: PLC0415

        first = self._model.vision_encoder.backbone
        own = next(iter(first.parameters()))
        faster = None
        # The engine is made from SAM 3's own weights.
        if self.model_id == MODEL_ID and not self.random_weights:
            if str(self._device).startswith("cuda"):
                faster = trt.load(first, self.model_id, self.input_size)
        self.encoder = "PyTorch" if faster is None else "TensorRT"
        shared = _once(first if faster is None else faster)
        self._model.vision_encoder.backbone = shared
        for model in (self._image_model, self._detector):
            theirs = next(iter(model.vision_encoder.backbone.parameters()))
            if not self.random_weights and not torch.equal(own, theirs):
                _logger.warning("servo: SAM 3's image encoders differ, keeping each")
                model.vision_encoder.backbone = _once(model.vision_encoder.backbone)
                continue
            model.vision_encoder.backbone = shared
        if str(self._device).startswith("cuda"):
            torch.cuda.empty_cache()

    def _load_image_model(self) -> None:
        if self._image_model is not None:
            return
        import transformers  # noqa: PLC0415

        cls = getattr(transformers, self._image_class)
        if self.random_weights:
            model = cls(cls.config_class())
        else:
            model = cls.from_pretrained(self.model_id)
        self._image_model = model.to(device=self._device, dtype=self._dtype).eval()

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
        self._image_model = None
        self._image = self._encoded = self._seen = None
        self._texts, self._asked = {}, {}
        try:
            import torch  # noqa: PLC0415

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001 - freeing memory is best effort
            pass

    def everything(
        self,
        rgb: np.ndarray,
        points: Sequence[tuple[float, float]],
        size: tuple[int, int],
    ) -> list[tuple[int, np.ndarray, float]]:
        """The things under ``points`` (pixels of ``rgb``) in one image:
        ``(point's index, mask, score)`` for each mask that is sure of its
        outline, ``size`` (width, height) large. A point gives up to three
        masks: a part, the thing and the thing with what it touches. The
        image is encoded once, whatever the number of points. What
        :meth:`start` follows isn't touched."""
        import torch  # noqa: PLC0415
        import torch.nn.functional as F  # noqa: PLC0415

        self.load()
        self._load_image_model()
        model, side = self._image_model, self.input_size
        h, w = rgb.shape[:2]
        if not len(points):
            return []
        out: list[tuple[int, np.ndarray, float]] = []
        with torch.inference_mode():
            pixels = self._pixels(rgb)
            if self._encoded is None or self._encoded[0] is not pixels:
                self._encoded = (pixels, model.get_image_embeddings(pixels))
            encoded = self._encoded[1]
            at = torch.tensor(
                [[(x + 0.5) * side / w, (y + 0.5) * side / h] for x, y in points],
                device=self._device,
                dtype=self._dtype,
            )
            for first in range(0, len(points), POINTS_AT_ONCE):
                part = at[first : first + POINTS_AT_ONCE]
                answer = model(
                    image_embeddings=encoded,
                    input_points=part[None, :, None, :],
                    input_labels=torch.ones(
                        (1, len(part), 1), dtype=torch.long, device=self._device
                    ),
                    multimask_output=True,
                )
                scores = answer.iou_scores[0].float()
                logits = answer.pred_masks[0].float()
                # How little the mask changes when its threshold does: a
                # thing has a sharp outline, a patch of desk doesn't.
                stable = (logits > 1.0).sum((-1, -2)) / (logits > -1.0).sum(
                    (-1, -2)
                ).clamp(min=1)
                good = (scores > MASK_SCORE) & (stable > MASK_STABLE)
                which = good.nonzero()
                if not len(which):
                    continue
                masks = (
                    F.interpolate(
                        logits[good][:, None],
                        (size[1], size[0]),
                        mode="bilinear",
                    )[:, 0]
                    > 0.0
                )
                masks, sure = masks.cpu().numpy(), scores[good].cpu().numpy()
                for (i, _k), mask, score in zip(which.tolist(), masks, sure):
                    out.append((first + i, mask, float(score)))
        return out

    @property
    def knows_words(self) -> bool:
        """Whether :meth:`concept` answers without loading anything."""
        return self._detector is not None

    def concept(
        self, rgb: np.ndarray, words: str, size: tuple[int, int]
    ) -> list[tuple[np.ndarray, float]]:
        """Everything ``words`` describes in one image: each one's mask
        (``size`` (width, height) large) and score."""
        self.load()
        self._pixels(rgb)
        known = self._asked.get((words, size))
        if known is not None:
            return known
        found = self._instances(rgb, words, size)
        if found.get("masks") is None or not len(found["masks"]):
            self._asked[(words, size)] = []
            return []
        masks = found["masks"].bool().cpu().numpy()
        scores = found["scores"].float().cpu().numpy()
        answer = [(m, float(s)) for m, s in zip(masks, scores)]
        self._asked[(words, size)] = answer
        return answer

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

    def _pixels(self, rgb: np.ndarray) -> Any:
        """``rgb`` as the image encoder takes it. The same image again is
        the same tensor, which is how its encoding is found again."""
        import torch  # noqa: PLC0415
        import torch.nn.functional as F  # noqa: PLC0415

        if self._image is not None and np.array_equal(self._image[0], rgb):
            return self._image[1]
        side = self.input_size
        pixels = torch.from_numpy(np.ascontiguousarray(rgb)).to(self._device)
        pixels = pixels.permute(2, 0, 1)[None].float() / 255.0
        pixels = F.interpolate(pixels, (side, side), mode="bilinear", antialias=True)
        mean = torch.tensor(self.pixel_mean, device=self._device)[:, None, None]
        std = torch.tensor(self.pixel_std, device=self._device)[:, None, None]
        pixels = ((pixels - mean) / std).to(self._dtype)
        self._image = (np.array(rgb), pixels)
        self._asked = {}
        return pixels

    def _text(self, text: str) -> tuple[Any, Any]:
        """``text`` as the detector takes it, kept: a task asks for the same
        few words again and again."""
        import torch  # noqa: PLC0415

        kept = self._texts.get(text)
        if kept is None:
            if self.random_weights:
                ids = torch.full((1, 32), 1, dtype=torch.long, device=self._device)
                tokens = {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
            else:
                tokens = self._detector_processor(text=text, return_tensors="pt").to(
                    self._device
                )
            mask = tokens["attention_mask"]
            kept = (
                self._detector.get_text_features(
                    input_ids=tokens["input_ids"], attention_mask=mask
                ),
                mask,
            )
            self._texts[text] = kept
        return kept

    def _instances(
        self, rgb: np.ndarray, text: str, size: tuple[int, int]
    ) -> dict[str, Any]:
        """SAM 3's detector's answer for ``text`` in one image, its masks
        and boxes in an image of ``size`` (width, height)."""
        import torch  # noqa: PLC0415

        self._load_detector()
        with torch.inference_mode():
            pixels = self._pixels(rgb)
            if self._seen is None or self._seen[0] is not pixels:
                self._seen = (pixels, self._detector.get_vision_features(pixels))
            embeds, mask = self._text(text)
            outputs = self._detector(
                vision_embeds=self._seen[1], text_embeds=embeds, attention_mask=mask
            )
            return self._detector_processor.post_process_instance_segmentation(
                outputs,
                threshold=TEXT_THRESHOLD,
                mask_threshold=0.5,
                target_sizes=[(size[1], size[0])],
            )[0]

    def _detect(self, frame: ServoFrame, text: str) -> tuple[float, ...] | None:
        """The box of SAM 3's best match for ``text`` in ``frame``, or None."""
        results = self._instances(frame.rgb, text, frame.image_size)
        scores = results.get("scores")
        boxes = results.get("boxes")
        if scores is None or boxes is None or len(scores) == 0:
            return None
        best = int(np.argmax(np.asarray(scores.float().cpu())))
        return tuple(float(v) for v in boxes[best].float().cpu().tolist())


def _once(encoder: Any) -> Any:
    """``encoder`` that answers the same input (the same tensor, not an
    equal one) from what it gave the last time."""
    import torch  # noqa: PLC0415

    class Once(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = encoder
            self._last: tuple[Any, Any] | None = None

        def get_input_embeddings(self) -> Any:
            return self.encoder.get_input_embeddings()

        def forward(self, pixel_values: Any, **how: Any) -> Any:
            if self._last is None or self._last[0] is not pixel_values:
                self._last = (pixel_values, self.encoder(pixel_values, **how))
            return self._last[1]

    return Once()
