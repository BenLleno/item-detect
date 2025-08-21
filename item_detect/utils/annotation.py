"""Utility functions for converting YOLO annotation formats.

The standard YOLO format consists of lines with:
```
class_id x_center y_center width height
```
where the coordinates are normalized to the image dimensions.

This module provides simple helpers to convert such annotations into a COCO‑like
dictionary which can be serialised to JSON.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, List, Dict, Union


def load_yolo_annotation(file_path: Union[str, Path]) -> List[List[str]]:
    """Load YOLO annotations from a text file.

    Each line in the file should contain five columns:
    ``class_id x_center y_center width height``.
    """
    annotations: List[List[str]] = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                annotations.append(line.split())
    return annotations


def yolo_to_coco(
    yolo_file: Union[str, Path], image_width: int, image_height: int
) -> List[Dict]:
    """Convert YOLO annotations into COCO‑style bbox dictionaries.

    Parameters
    ----------
    yolo_file
        Path to the YOLO annotation file.
    image_width, image_height
        Dimensions of the image the annotations belong to.

    Returns
    -------
    List[Dict]
        A list of COCO‑style annotation dictionaries.
    """
    annotations = load_yolo_annotation(yolo_file)
    coco_annotations: List[Dict] = []
    for ann in annotations:
        class_id_str, x_center_str, y_center_str, w_str, h_str = ann
        class_id = int(class_id_str)
        x_center = float(x_center_str)
        y_center = float(y_center_str)
        w = float(w_str)
        h = float(h_str)

        # Convert to absolute coordinates
        x = (x_center - w / 2.0) * image_width
        y = (y_center - h / 2.0) * image_height
        width = w * image_width
        height = h * image_height

        coco_annotations.append(
            {
                "category_id": class_id,
                "bbox": [x, y, width, height],
                "area": width * height,
                "iscrowd": 0,
            }
        )
    return coco_annotations


def save_coco(annotations: Iterable[Dict], output_file: Union[str, Path]) -> None:
    """Persist a list of COCO annotations to a JSON file.

    Parameters
    ----------
    annotations
        Iterable of COCO annotation dictionaries.
    output_file
        Destination file path.
    """
    coco_format = {"annotations": list(annotations)}
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(coco_format, f, indent=4)
