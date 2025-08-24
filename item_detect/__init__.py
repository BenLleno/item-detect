"""Top-level package for item-detect.

This package exposes key classes and utilities for inference and
batch processing of items in images.
"""

from .yolo import YOLO26
from .batch import BatchInference, run_batch_inference

__all__ = [
    "YOLO26",
    "BatchInference",
    "run_batch_inference",
]
