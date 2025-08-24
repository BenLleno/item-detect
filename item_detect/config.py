"""Default configuration for item-detect library.

This module defines a lightweight dataclass that encapsulates the most
commonly used settings for YOLO inference and post-processing.
"""

from dataclasses import dataclass
import os


@dataclass
class Config:
    """Configuration parameters for the item-detect package.

    Parameters
    ----------
    weights_path : str
        Path to the YOLO weight file. Can be overridden with the
        :envvar:`YOLO_WEIGHTS_PATH` environment variable.
    conf_threshold : float
        Confidence threshold used when filtering detections.
    iou_threshold : float
        Intersection‑over‑Union (IoU) threshold for non‑maximum suppression.
    max_det : int
        Maximum number of detections per image.
    nms_threads : int
        Number of threads to use for NMS. Defaults to the number of CPU
        cores available.
    """

    weights_path: str = os.getenv("YOLO_WEIGHTS_PATH", "yolov8n.pt")
    conf_threshold: float = 0.25
    iou_threshold: float = 0.45
    max_det: int = 100
    nms_threads: int = os.cpu_count() or 1


def get_default_config() -> Config:
    """Return a fresh instance of the default configuration.

    Returns
    -------
    Config
        A new :class:`Config` object populated with the default values.
    """
    return Config()
