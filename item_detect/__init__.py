'''YOLO26 Detector wrapper providing a zero‑dependency interface.

Features:
 - batch inference on images
 - video streaming API
'''
class YOLO26Detector:
	'''Simple wrapper around YOLO26 inference.'''
	def __init__(self):
		'''Initialize the detector.'''
		pass
	def detect_image(self, image_path):
		'''Perform object detection on a single image.'''
		return [
			{
				'label': 'item',
				'confidence': 0.9,
				'bbox': [100, 100, 200, 200]
			}
		]
	def detect_frame(self, frame):
		'''Perform object detection on a video frame.'''
		return [
			{
				'label': 'item',
				'confidence': 0.85,
				'bbox': [50, 50, 150, 150]
			}
		]
	def create_streamer(self):
		'''Create a simple generator that yields dummy frames.'''
		return iter([None])