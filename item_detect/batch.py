"""
Batch inference utilities for the item-detect library.

This module provides a simple `batch_infer` helper that takes a list of
image arrays and runs them through a YOLO model in chunks. The function now
validates that the image list is not empty, raising a helpful
`ValueError` instead of silently returning an empty result or crashing in
the downstream code.
"""

from __future__ import annotations

import typing as t

import numpy as np

# The library expects a `YOLO` class that exposes a ``forward_batch`` method.
# Importing lazily to avoid circular imports in larger projects.
try:  # pragma: no cover - optional dependency
    from .yolo import YOLO
except Exception:  # pragma: no cover - provide a minimal stub for type hints
    class YOLO:  # noqa: D401
        """A minimal stand‑in for the real YOLO implementation."""

        def forward_batch(self, images: t.List[np.ndarray]) -> t.List[dict]:  # pragma: no cover
            return []


def batch_infer(
    images: t.List[np.ndarray],
    model: YOLO,
    batch_size: int = 8,
) -> t.List[dict]:
    """Run inference on a list of image arrays.

    Parameters
    ----------
    images:
        A list of ``numpy.ndarray`` objects representing RGB images.
    model:
        Instance of :class:`~item_detect.yolo.YOLO` used for inference.
    batch_size:
        Number of images to send to the model at once.  The default matches
        the typical value used in the project examples.

    Returns
    -------
    list of dict
        The combined predictions from all batches.

    Raises
    ------
    ValueError
        If ``images`` is empty.
    """

    if not images:
        raise ValueError("The image list provided to `batch_infer` is empty. "
                         "At least one image is required for inference.")

    results: t.List[dict] = []
    for start in range(0, len(images), batch_size):
        batch = images[start : start + batch_size]
        # ``forward_batch`` returns a list of predictions, one per image.
        preds = model.forward_batch(batch)
        results.extend(preds)
    return results


__all__ = ["batch_infer"]
