# item-detect

Lightweight Python library for real‑time item identification using YOLO26.

## Installation

```bash
pip install item-detect
```

## Quick Start

```python
from item_detect import yolo

model = yolo.YOLO26("path/to/model.pt")
# Perform detection on a single image
results = model.detect("image.jpg")
print(results)
```

## Batch Inference

```python
from item_detect.batch import BatchProcessor

# Create a batch processor with the loaded model
batch = BatchProcessor(model)
# Process a list of image paths
batch_results = batch.process(["img1.jpg", "img2.jpg"])
print(batch_results)
```

## Streaming API

```python
from item_detect.stream import StreamProcessor

# Create a stream processor
stream = StreamProcessor(model)
# Iterate over frames from a video file
for frame in stream.from_video("video.mp4"):
    detections = stream.process(frame)
    # Process detections (e.g., draw boxes, send to downstream system, etc.)
```

Refer to the [API docs](docs/api.md) for more details.

