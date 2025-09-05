"""Utility functions for exporting detection results.

This module provides a simple helper to write detection results to a CSV file.
The format is flexible: results should be a list of dictionaries, each
representing a single detection instance. Keys across dictionaries are
combined to form the CSV header.

Example usage:
    from item_detect.utils.export import export_results
    export_results(detections, "output.csv")
"""

import csv
from typing import List, Dict, Any


def export_results(results: List[Dict[str, Any]], output_path: str) -> None:
    """Export a list of detection result dictionaries to a CSV file.

    Parameters
    ----------
    results:
        A list of dictionaries where each dictionary contains detection
        attributes (e.g., bounding box, confidence, class). All keys in
        the dictionaries are treated as CSV field names.
    output_path:
        Destination file path for the CSV output.

    Raises
    ------
    ValueError
        If the ``results`` list is empty.
    """
    if not results:
        raise ValueError("No results to export.")

    # Determine all fieldnames from the union of keys in all result dicts.
    fieldnames = sorted({k for res in results for k in res.keys()})

    with open(output_path, "w", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for res in results:
            # Ensure each dict contains all keys (missing keys = empty string)
            row = {k: res.get(k, "") for k in fieldnames}
            writer.writerow(row)

__all__ = ["export_results"]
