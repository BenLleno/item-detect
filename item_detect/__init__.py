"""Top‑level package for item‑detect.

The :mod:`item_detect` package exposes the public API through convenient imports.
Consumers can access the :class:`item_detect.yolo.YOLO` class and the ``predict_image``
function directly from the package root.
"""

from .yolo import YOLO, predict_image

__all__ = ["YOLO", "predict_image"]
