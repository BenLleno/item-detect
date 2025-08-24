"""
Batch inference utility for Item Detect.

This module provides a simple interface to perform model inference
on multiple image paths in batches.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Tuple

import numpy as np

from .yolo import YOLO26
from .utils.annotation import process_annotations

class BatchInference:
    """Run inference on a batch of image paths.

    Parameters
    ----------
    model : YOLO26
        Instance of the YOLO26 inference engine.
    batch_size : int, default=8
        Number of images processed per batch.  A larger batch size
        may speed up GPU processing but consumes more memory.
    """

    def __init__(self, model: YOLO26, batch_size: int = 8):
        self.model = model
        self.batch_size = batch_size

    def infer(self, image_paths: Iterable[str]) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Perform batch inference.

        Parameters
        ----------
        image_paths : Iterable[str]
            Iterable of image file paths.

        Returns
        -------
        List[Tuple[np.ndarray, np.ndarray, np.ndarray]]
            A list where each element corresponds to the output of
            ``model.predict()`` for an image.  Each element is a tuple of
            ``(boxes, scores, class_ids)``.
        """
        results = []
        batch = []
        for path in image_paths:
            batch.append(Path(path).read_bytes())
            if len(batch) == self.batch_size:
                batch_results = self._process_batch(batch)
                results.extend(batch_results)
                batch = []
        if batch:
            batch_results = self._process_batch(batch)
            results.extend(batch_results)
        return results

    def _process_batch(self, batch: List[bytes]):
        """Internal helper to process a single batch.

        Parameters
        ----------
        batch : List[bytes]
            Image data in binary form.

        Returns
        -------
        List[Tuple[np.ndarray, np.ndarray, np.ndarray]]
            Prediction results for the batch.
        """
        # Convert bytes to numpy arrays using the YOLO loader
        images = [self.model._load_image_from_bytes(img_bytes) for img_bytes in batch]
        raw_outputs = self.model.predict_batch(images)
        # ``raw_outputs`` is expected to be a list of tuples per image
        outputs = []
        for boxes, scores, class_ids in raw_outputs:
            outputs.append((boxes, scores, class_ids))
        return outputs

# Simple convenience function

def run_batch_inference(model: YOLO26, image_paths: Iterable[str], batch_size: int = 8):
    """Convenience wrapper around :class:`BatchInference`.

    Returns the predictions for all images in ``image_paths``.
    """
    batcher = BatchInference(model, batch_size)
    return batcher.infer(image_paths)
