"""
Convenience wrapper that runs the YOLO predict function on an image while
automatically choosing a compute device if none is supplied.
"""

from typing import List, Dict, Any, Optional
import torch
import numpy as np

# Import the original predict function.
# NOTE: This assumes the existence of `item_detect.yolo.predict`.
# The function signature must accept ``device`` as an optional argument.
from ..yolo import predict as yolo_predict
from .device import get_device


def predict_auto(
    image: np.ndarray,
    model_path: str,
    classes: Optional[List[str]] = None,
    device: Optional[torch.device] = None,
) -> List[Dict[str, Any]]:
    """Run YOLO inference on *image* with automatic device selection.

    Parameters
    ----------
    image : np.ndarray
        Input image array.
    model_path : str
        Path to the model weights.
    classes : Optional[List[str]]
        Class names to filter predictions. ``None`` keeps all classes.
    device : Optional[torch.device]
        The device to run the inference on. If omitted, the device is
        chosen based on the ``DEVICE`` environment variable or CUDA
        availability.

    Returns
    -------
    List[Dict[str, Any]]
        The list of prediction dictionaries returned by the underlying
        YOLO predict implementation.
    """
    if device is None:
        device = get_device()
    return yolo_predict(
        image=image,
        model_path=model_path,
        classes=classes,
        device=device,
    )
