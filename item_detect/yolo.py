"""YOLO inference utilities for the item-detect library.

This module provides a lightweight wrapper around a YOLO model (currently based on the
`ultralytics/yolov5` PyTorch Hub model).  The wrapper automatically loads the
configured model weight file and exposes a simple ``predict`` method that returns
bounding boxes in the format ``[x1, y1, x2, y2, confidence, class_id]``.

The module reads configuration constants from :mod:`item_detect.config`.
"""

from __future__ import annotations

import cv2
import torch

from .config import YOLO_WEIGHTS, CONF_THRESHOLD, NMS_IOU_THRESHOLD, DEVICE


class YOLO:
    """A lightweight wrapper around a YOLO model.

    Parameters
    ----------
    weights : str, optional
        Path to the YOLO weights file.  Defaults to :data:`config.YOLO_WEIGHTS`.
    device : str, optional
        Device on which to run inference.  Defaults to :data:`config.DEVICE`.
    """

    def __init__(self, weights: str = YOLO_WEIGHTS, device: str = DEVICE):
        # Load the model from PyTorch Hub.  The "custom" tag allows loading
        # arbitrary YOLO weights.
        self.model = torch.hub.load(
            "ultralytics/yolov5", "custom", path=weights, device=device
        )
        self.model.conf = CONF_THRESHOLD
        self.model.iou = NMS_IOU_THRESHOLD

    def predict(self, image: cv2.Mat) -> list[float]:
        """Run inference on a single image.

        Parameters
        ----------
        image : cv2.Mat
            Image in BGR format as typically returned by ``cv2.imread``.

        Returns
        -------
        list[float]
            Numpy array with shape ``(N, 6)`` where each row is ``[x1, y1, x2, y2, conf, cls_id]``.
        """
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.model(rgb, size=640)
        # results.xyxy[0] is a Tensor on GPU/CPU with shape (N, 6)
        return results.xyxy[0].cpu().numpy().tolist()

    def __call__(self, image: cv2.Mat) -> list[float]:
        return self.predict(image)


def predict_image(
    image_path: str,
    weights: str = YOLO_WEIGHTS,
    device: str = DEVICE,
) -> list[float]:
    """Convenience helper to load an image and return predictions.

    Parameters
    ----------
    image_path : str
        Path to the image file.
    weights : str, optional
        Path to YOLO weights. Default to the configured weights.
    device : str, optional
        Device to run inference on. Default to the configured device.

    Returns
    -------
    list[float]
        Same as :meth:`YOLO.predict`.
    """
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Image file not found: {image_path}")
    yolo = YOLO(weights, device)
    return yolo(image)


__all__ = ["YOLO", "predict_image"]
