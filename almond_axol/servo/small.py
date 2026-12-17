"""Faster segmenters: SAM 2.1 small and tiny.

SAM 3 (:mod:`.sam3`) is an 860 million parameter model and takes about 240
ms to follow an object into one more frame on a Thor. These take the same pixels and boxes, through the same
Hugging Face transformers, with far fewer:

=============  ======================================  ==========  ===========
backend        weights                                 parameters  licence
=============  ======================================  ==========  ===========
``sam2-small`` ``facebook/sam2.1-hiera-small``         46.1 M      Apache 2.0
``sam2-tiny``  ``facebook/sam2.1-hiera-tiny``          39.0 M      Apache 2.0
=============  ======================================  ==========  ===========

Neither is gated: the weights download the first time one loads. ``sam2-
small`` is also what runs when SAM 3 can't load (:mod:`.worker`).

Two networks load, with the same weights: the **video** model follows one
object from frame to frame, and the **image** model cuts one frame into
things (:meth:`~.sam3.Sam3Segmenter.everything`): the image is encoded once,
then every prompted pixel costs a small decoder step, 64 at a time.

They take no words. With the weights' access there, a text prompt still goes
to SAM 3's detector, which loads only then.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np

from .sam3 import MODEL_ID as WORDS_MODEL_ID
from .sam3 import Sam3Segmenter, pick_device

_logger = logging.getLogger(__name__)

# Each backend's weights.
MODELS: dict[str, str] = {
    "sam2-small": "facebook/sam2.1-hiera-small",
    "sam2-tiny": "facebook/sam2.1-hiera-tiny",
}
NO_WORDS = (
    "Finding an object by words needs SAM 3, which couldn't load on this "
    "robot. Give a pixel on it or a box round it instead."
)


class SmallSegmenter(Sam3Segmenter):
    """One of :data:`MODELS` behind the servo's segmenter calls (see the
    module docs)."""

    fallback = None
    input_size = 1024
    # What the image encoder expects (ImageNet's mean and deviation).
    pixel_mean = (0.485, 0.456, 0.406)
    pixel_std = (0.229, 0.224, 0.225)
    _image_class = "Sam2Model"

    def __init__(self, name: str, *, device: str | None = None) -> None:
        super().__init__(MODELS[name], device=device)
        self.name = name
        self.words_model_id = WORDS_MODEL_ID
        # Set when this runs because SAM 3 couldn't load: words would only
        # try that again.
        self.no_words = False

    def load(self) -> None:
        if self._model is not None:
            return
        import torch  # noqa: PLC0415
        from transformers import Sam2VideoModel, Sam2VideoProcessor  # noqa: PLC0415

        started = time.perf_counter()
        device, dtype = pick_device()
        if self._device_name is not None:
            device = self._device_name
            dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        model = Sam2VideoModel.from_pretrained(self.model_id)
        self._model = model.to(device=device, dtype=dtype).eval()
        self._processor = Sam2VideoProcessor.from_pretrained(self.model_id)
        self._device, self._dtype = device, dtype
        # The first look of a task needs the image model, so it loads here
        # too rather than in the middle of a pick.
        self._load_image_model()
        if device.startswith("cuda"):
            # The first frame on a GPU is slow: here, not at a pick.
            self.everything(np.zeros((64, 64, 3), np.uint8), [(32.0, 32.0)], (64, 64))
        self.load_s = time.perf_counter() - started
        _logger.info(
            "servo: %s on %s (%s) in %.1f s", self.name, device, dtype, self.load_s
        )

    def _load_detector(self) -> None:
        if self.no_words:
            raise RuntimeError(NO_WORDS)
        super()._load_detector()

    def _instances(self, rgb: np.ndarray, text: str, size: tuple[int, int]) -> Any:
        # The detector's image encoder is SAM 3's: its input size and scale.
        mine = self._image
        self._image = None
        self.input_size = Sam3Segmenter.input_size
        self.pixel_mean = self.pixel_std = Sam3Segmenter.pixel_mean
        try:
            return super()._instances(rgb, text, size)
        finally:
            del self.input_size, self.pixel_mean, self.pixel_std
            self._image = mine
            self._seen = None
