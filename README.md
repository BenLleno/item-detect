# item-detect
A lightweight Python library that uses YOLO26 for real‑time item identification in images and video streams.

## Installation
```bash
pip install -e .
```

## Usage
```python
from item_detect import YOLO26Detector

detector = YOLO26Detector()
results = detector.detect_image("sample.jpg")
print(results)
```

For video streaming:
```python
streamer = detector.create_streamer()
for frame in streamer:
    detections = detector.detect_frame(frame)
    # process detections
```
