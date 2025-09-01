# -*- coding: utf-8 -*-
"""
Utility module providing minimal image I/O helpers used across the package.

This file implements small wrappers around OpenCV to load images from disk and
convert them to a format consumable by the YOLO inference engine.
"""

from __future__ import annotations

import pathlib
from typing import Tuple, Union

import cv2
import numpy as np

__all__ = [
    "load_image",
    "cv2_to_pil",
    "save_image",
]


def load_image(
    source: Union[str, pathlib.Path],
    *,
    color: bool = True,
    resize: Tuple[int, int] | None = None,
) -> np.ndarray:
    """Load an image from a path or URL.

    Parameters
    ----------
    source:
        Path to the image file.  Currently URLs are treated the same as paths and
        should be downloaded prior to use.
    color:
        If ``True`` load in BGR format (default)
        If ``False`` load in grayscale.
    resize:
        Optional (width, height) tuple to resize the image to. This accepts the
        native OpenCV size order.

    Returns
    -------
    np.ndarray
        The loaded image as a NumPy array.
    """
    if isinstance(source, pathlib.Path):
        source = str(source)

    flag = cv2.IMREAD_COLOR if color else cv2.IMREAD_GRAYSCALE
    img = cv2.imread(source, flag)
    if img is None:
        raise FileNotFoundError(f"Unable to load image from {source}")
    if resize is not None:
        img = cv2.resize(img, resize)
    return img


def cv2_to_pil(img: np.ndarray):
    """Convert a NumPy image (BGR) to a :class:`PIL.Image.Image`.

    Parameters
    ----------
    img:
        OpenCV image array.

    Returns
    -------
    PIL.Image.Image
    """
    import PIL.Image

    if img.ndim == 2:  # grayscale
        return PIL.Image.fromarray(img)
    if img.ndim == 3 and img.shape[2] == 3:  # BGR
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return PIL.Image.fromarray(rgb)
    raise ValueError("Unsupported image shape for conversion.")


def save_image(path: Union[str, pathlib.Path], img: np.ndarray, *, color: bool = True) -> None:
    """Save a NumPy image to disk.

    Parameters
    ----------
    path:
        Destination file path.
    img:
        Image array to write.
    color:
        ``True`` writes with the original color channel order.
    """
    if isinstance(path, pathlib.Path):
        path = str(path)
    flag = cv2.IMWRITE_JPEG_QUALITY if path.lower().endswith(".jpg") else cv2.IMWRITE_PNG_COMPRESSION
    cv2.imwrite(path, img, [flag, 95])
}