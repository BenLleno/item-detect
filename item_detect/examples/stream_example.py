"""
Stream Example
==============

Demonstrates how to use the ``StreamProcessor`` to perform real-time item detection on a video file.
"""

import cv2
from item_detect import yolo
from item_detect.stream import StreamProcessor


def main():
    # Load YOLO model
    model = yolo.YOLO26("path/to/model.pt")

    # Create stream processor
    stream = StreamProcessor(model)

    # Open video file
    cap = cv2.VideoCapture("input.mp4")
    if not cap.isOpened():
        print("Failed to open video file.")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Detect items
        detections = stream.process(frame)

        # Visualize results (simple example)
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, det["label"], (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        cv2.imshow("Stream Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
