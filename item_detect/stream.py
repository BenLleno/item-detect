import cv2
import numpy as np
from typing import List, Iterator

from .yolo import YOLO
from .batch import batch_inference

class VideoStream:
    """Simple wrapper for real‑time inference on a video source.

    The class opens a given ``source`` (camera index, file path or stream
    URL) and yields batches of predictions from the underlying YOLO model.
    Each call to ``next()`` returns a list of dictionaries – one per frame –
    containing the detection results produced by :func:`batch_inference`.

    Parameters
    ----------
    source
        Video source. Integer for a camera index, string for a file path or
        stream URL.
    batch_size : int, default 8
        Number of frames to process per batch.
    device : str, default "cpu"
        Device on which to run the YOLO model.
    max_frames : int, optional
        Maximum number of frames to read from the source. If ``None``, the
        stream is read until it ends.
    """

    def __init__(
        self,
        source: int | str,
        batch_size: int = 8,
        device: str = "cpu",
        max_frames: int | None = None,
    ):
        self.source = source
        self.batch_size = batch_size
        self.device = device
        self.max_frames = max_frames
        self.cap = cv2.VideoCapture(self.source)
        if not self.cap.isOpened():
            raise ValueError(f"Unable to open video source: {self.source}")
        self.model = YOLO(device=self.device)
        self._frame_count = 0

    def __iter__(self) -> Iterator[List[dict]]:
        return self

    def __next__(self) -> List[dict]:
        frames: List[np.ndarray] = []
        while len(frames) < self.batch_size:
            if self.max_frames is not None and self._frame_count >= self.max_frames:
                self.cap.release()
                raise StopIteration
            ret, frame = self.cap.read()
            if not ret:
                self.cap.release()
                raise StopIteration
            frames.append(frame)
            self._frame_count += 1

        # Perform batch inference
        predictions = batch_inference(self.model, frames, conf=0.5, iou=0.45)
        return predictions

    def release(self):
        """Release the video capture resource."""
        self.cap.release()
