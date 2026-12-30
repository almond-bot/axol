"""Fetch the vision models' weights: ``python -m almond_axol.vision.fetch``.

``axol provision`` runs it (:func:`almond_axol.cli.servo_gpu.install_vision`)
so the robot has PP-OCR's weights and RF-DETR's COCO checkpoint before the
first ``read_text`` or ``detect``. Each model loads once on a blank image in
the servo's GPU environment, which downloads what it lacks. Prints what it
did; a model that can't load is only reported.
"""

from __future__ import annotations

import time

import numpy as np


def main() -> None:
    from ..servo import gpu_env  # noqa: PLC0415

    gpu_env.activate()
    from .models import COCO, Detector, Ocr  # noqa: PLC0415

    blank = np.full((256, 256, 3), 255, np.uint8)
    for name, run in (
        ("OCR (PP-OCR)", lambda: Ocr()(blank)),
        ("RF-DETR COCO", lambda: Detector()(blank, COCO)),
    ):
        began = time.perf_counter()
        try:
            run()
        except Exception as exc:  # noqa: BLE001 - reported, provision goes on
            print(f"Vision models: {name} didn't load: {type(exc).__name__}: {exc}")
            continue
        print(f"Vision models: {name} ready ({time.perf_counter() - began:.0f} s).")


if __name__ == "__main__":
    main()
