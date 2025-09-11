"""
Utility for selecting computation device.

Provides a `get_device` helper that chooses a torch device based on the
`DEVICE` environment variable or defaults to CUDA if available.
"""

import os
import torch


def get_device() -> torch.device:
    """Return a torch device.

    The ``DEVICE`` environment variable can be set to ``cpu``, ``cuda`` or a
    specific CUDA device index. If not set, the function falls back to CUDA
    if available, otherwise CPU.
    """
    dev = os.getenv("DEVICE", "").lower()
    if dev == "cpu":
        return torch.device("cpu")
    if dev == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if dev.isdigit() and torch.cuda.is_available():
        idx = int(dev)
        if idx < torch.cuda.device_count():
            return torch.device(f"cuda:{idx}")
    # Fallback
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
