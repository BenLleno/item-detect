"""Simple wrapper around YOLO26 for inference.

The class wraps the `ultralytics.YOLO` interface, providing a convenient
`predict` method that takes a path to an image and returns the detected
objects.

Note: This file relies on the `ultralytics` package being installed.  The
wrapper is intentionally lightweight to keep the library dependency‑free
for the rest of the codebase.
"""

from __future__ import annotations

from pathlib import Path
from typing import Union, List

try:
    from ultralytics import YOLO
except Exception as exc:  # pragma: no cover
    raise ImportError("The 'ultralytics' package is required for YOLO26 inference.") from exc


class YOLO26Detector:
    """A minimal YOLO26 inference wrapper.

    Parameters
    ----------
    weights_path: str | Path | None
        Path to the YOLO weights.  If ``None``, a default pretrained weights
        file is used.
    device: str | None
        Device to run inference on (e.g., ``"cpu"`` or ``"cuda"``).  Defaults to CPU.
    """

    def __init__(self, weights_path: Union[str, Path] | None = None, device: str | None = None):
        self.device = device or "cpu"
        self.model = self._load_model(weights_path)

    def _load_model(self, weights_path: Union[str, Path] | None):
        if weights_path is None:
            # Fallback to a light-weight pretrained model shipped with the library.
            weights_path = Path(__file__).parent / "weights" / "yolo26.pt"
            if not weights_path.exists():
                raise FileNotFoundError(
                    f"YOLO26 weights not found at {weights_path}. Provide a valid path."
                )
        return YOLO(str(weights_path), device=self.device)

    def predict(
        self,
        image_path: Union[str, Path],
        conf_thres: float = 0.25,
        iou_thres: float = 0.45,
    ) -> List[dict]:
        """Run inference on a single image.

        Parameters
        ----------
        image_path: str | Path
            Path to the image file.
        conf_thres: float
            Minimum confidence for detections.
        iou_thres: float
            IoU threshold for non‑maximum suppression.

        Returns
        -------
        List[dict]
            List of detections, each represented as a dictionary with keys:
            ``bbox``, ``confidence``, ``class_id``, ``class_name``.
        """
        results = self.model(str(image_path), conf=conf_thres, iou=iou_thres)
        # `results` is a list of `ultralytics.engine.results.Results`; we take the first
        detections.  We convert them into a JSON‑serialisable format.
        detections = []
        for det in results[0]:
            detections.append(
                {
                    "bbox": det.boxes.xyxy[0].tolist(),
                    "confidence": float(det.boxes.conf[0]),
                    "class_id": int(det.boxes.cls[0]),
                    "class_name": det.names[det.boxes.cls[0]],
                }
            )
        return detections