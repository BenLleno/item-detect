# Configuration defaults for the item-detect library
# These can be overridden by setting environment variables or using the `config` module in code.

# Path to the YOLO model weights. Users may provide a custom weight file if needed.
YOLO_WEIGHTS = "./weights/yolo26.pt"

# Confidence threshold for filtering detections.
CONF_THRESHOLD = 0.25

# IoU threshold used during non‑maximum suppression to suppress overlapping boxes.
NMS_IOU_THRESHOLD = 0.45

# Optional: choose the device for inference ('cpu' or 'cuda').
# Users can also set CUDA_VISIBLE_DEVICES environment variable if they wish to restrict GPUs.
DEVICE = "cpu"

# Utility function to update configuration at runtime.

def update_config(**kwargs):
    """Update the module-level configuration variables.

    Example usage:
        from item_detect import config
        config.update_config(CONF_THRESHOLD=0.30)
    """
    for key, value in kwargs.items():
        if key in globals():
            globals()[key] = value
        else:
            raise KeyError(f"Unknown configuration key: {key}")
