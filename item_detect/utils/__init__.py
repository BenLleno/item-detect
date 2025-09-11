"""
Utility package for the item_detect library.

No explicit public interface is defined here; importing submodules directly
is the preferred usage.  The following helpers are exposed for convenience.
"""

# Expose device helper
from .device import get_device
# Expose auto YOLO inference wrapper
from .auto_yolo import predict_auto
