# item_detect/utils/annotation.py
"""Utility functions for annotation conversion.

This module provides helper functions that convert annotation data from a
legacy format (``[x, y, width, height]`` in pixel coordinates) into the
YOLO format required by the YOLO26 inference engine.  The original
implementation performed a straight copy of the incoming bounding box
values, which caused incorrect predictions because YOLO expects
normalised coordinates relative to the image size.

The bug was especially problematic when running batch inference on
high‑resolution images – the model would interpret extremely large
``width`` and ``height`` values as coordinates outside the image
bounds, leading to a massive drop in recall.

The updated implementation now scales the bbox values according to the
image dimensions so that the returned coordinates are in the range
``[0, 1]`` and centered correctly.  The function performs type
validation and provides clear error messages if the input data is
malformed.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Tuple

__all__ = ["convert_to_yolo"]


+def _validate_bbox(bbox: List[float] | Tuple[float, float, float, float]) -> List[float]:
+    """Validate that *bbox* contains four numeric values.
+
+    Parameters
+    ----------
+    bbox:
+        Iterable representing ``[x, y, width, height]``.
+    """
+    if len(bbox) != 4:
+        raise ValueError(
+            f"bbox must be a four‑element list or tuple, got {bbox!r}"
+        )
+    try:
+        return [float(v) for v in bbox]
+    except Exception as exc:  # pragma: no cover – defensive
+        raise TypeError("bbox coordinates must be convertible to float") from exc
+

+def convert_to_yolo(
+    annotations: Iterable[Dict[str, object]],
+    image_shape: Tuple[int, int],
+    bbox_key: str = "bbox",
+    label_key: str = "category",
+):
+    """Convert annotations to YOLO format.
+
+    Parameters
+    ----------
+    annotations:
+        Iterable of annotation dictionaries. Each dictionary must contain
+        a bounding box and a label. The default key names are ``"bbox"``
+        and ``"category"`` but can be overridden via *bbox_key* and
+        *label_key*.
+    image_shape:
+        Tuple ``(height, width)`` indicating the size of the image in
+        pixels. These values are used to normalise the bounding box
+        coordinates.
+    bbox_key, label_key:
+        Optional keys used to fetch the bounding box and label from each
+        annotation dictionary.
+
+    Returns
+    -------
+    list[dict]
+        A list of converted annotations where each annotation has the
+        following structure:
+
+        ``{"class": <label>, "bbox": [x_center, y_center, w, h]}``
+
+        ``x_center, y_center, w, h`` are normalised to the interval
+        ``[0, 1]``.
+    """
+
+    img_h, img_w = image_shape
+    if img_h <= 0 or img_w <= 0:  # pragma: no cover – defensive
+        raise ValueError(f"image_shape must contain positive dimensions, got {image_shape}")
+
+    yolo_annotations: List[Dict[str, object]] = []
+    for idx, ann in enumerate(annotations):
+        try:
+            bbox_raw = ann[bbox_key]
+            label = ann[label_key]
+        except KeyError as exc:  # pragma: no cover – defensive
+            raise KeyError(
+                f"annotation at index {idx} is missing required key: {exc.args[0]}"
+            ) from exc
+
+        bbox = _validate_bbox(bbox_raw)
+        x, y, w, h = bbox
+        # Normalise centre coordinates and width/height
+        x_center = (x + w * 0.5) / img_w
+        y_center = (y + h * 0.5) / img_h
+        w_norm = w / img_w
+        h_norm = h / img_h
+        yolo_annotations.append(
+            {
+                "class": label,
+                "bbox": [x_center, y_center, w_norm, h_norm],
+            }
+        )
+    return yolo_annotations
+
*** End of File ***