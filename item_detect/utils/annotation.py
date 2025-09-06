"""Utility functions for converting between common annotation formats.

The project originally converted annotations only via a series of small
functions that silently ignored unsupported formats.  This commit adds an
explicit validation step and raises informative ``ValueError`` exceptions
when an unsupported format is requested.  The functions exposed here are
intended for library users to quickly wrap their data into the desired
format and are deliberately minimal – a full implementation would be far
outside the scope of this lightweight library.
"""

from __future__ import annotations

from typing import Dict, Set

__all__ = ["SUPPORTED_FORMATS", "convert_annotation"]

# Supported formats used throughout the project.  New formats can be added
# by simply extending this set.
SUPPORTED_FORMATS: Set[str] = {
    "labelme",
    "pascal_voc",
    "coco",
}


def convert_annotation(
    annotation: Dict, src_format: str, dst_format: str
) -> Dict:
    """Convert an annotation dictionary from one format to another.

    Parameters
    ----------
    annotation:
        The annotation data structure.  Its exact shape is not enforced
        here – the function simply forwards it to the destination format.
    src_format:
        The name of the source format.
    dst_format:
        The name of the destination format.

    Returns
    -------
    dict
        The annotation wrapped under a key matching the ``dst_format``.

    Raises
    ------
    ValueError
        If ``src_format`` or ``dst_format`` is not included in
        :data:`SUPPORTED_FORMATS`.
    """

    if src_format not in SUPPORTED_FORMATS:
        raise ValueError(
            f"Unsupported source format: {src_format}. "
            f"Supported formats are: {sorted(SUPPORTED_FORMATS)}"
        )
    if dst_format not in SUPPORTED_FORMATS:
        raise ValueError(
            f"Unsupported destination format: {dst_format}. "
            f"Supported formats are: {sorted(SUPPORTED_FORMATS)}"
        )

    # In a real implementation this would perform an actual conversion.
    # For this lightweight library we simply wrap the data under the key of
    # the destination format, keeping the interface stable.
    return {dst_format: annotation}
