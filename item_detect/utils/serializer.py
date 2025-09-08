"""Utility for serializing YOLO detection results.

This module provides helper functions to convert detection objects
returned by the inference engine into a JSON-serialisable format.
"""

from typing import Iterable, List, Dict, Any


def serialize_detections(detections: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Convert an iterable of detection dictionaries into a list suitable for JSON output.

    Each detection dictionary should contain at least the following keys:
        - label (str)
        - confidence (float)
        - bbox (tuple or list of 4 floats)
        - (optional) image_id (str or int)

    Parameters
    ----------
    detections : Iterable[Dict[str, Any]]
        An iterable of individual detection dictionaries.

    Returns
    -------
    List[Dict[str, Any]]
        A list of sanitized detection dictionaries.
    """
    result = []
    for det in detections:
        # Basic validation and normalization
        det_copy = {
            "label": str(det.get("label", "")),
            "confidence": float(det.get("confidence", 0.0)),
            "bbox": list(map(float, det.get("bbox", [0, 0, 0, 0]))),
        }
        if "image_id" in det:
            det_copy["image_id"] = det["image_id"]
        result.append(det_copy)
    return result
