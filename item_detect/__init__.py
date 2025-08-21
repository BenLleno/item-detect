# item_detect package

"""A lightweight interface for YOLO26-based item detection.

This package provides a simple wrapper around the YOLO26 inference engine and utilities
for data annotation conversion.
"""

from .yolo import YOLO26Detector
from .utils import annotation

__all__ = ["YOLO26Detector", "annotation"]