"""Utility functions for I/O operations.

The original implementation was functional but lacked type hints,
documentation, and robust error handling. This patch adds
comprehensive type annotations, clearer docstrings, and a simple
input validation helper.
"""

from __future__ import annotations

import os
import pathlib
from typing import Iterable, Iterator, Optional, Tuple

__all__ = ["list_files", "read_text_file", "iter_lines"]


+def _validate_path(path: str | pathlib.Path) -> pathlib.Path:
+    """Validate and normalize a file system path.
+
+    Parameters
+    ----------
+    path:
+        The path to validate.
+
+    Returns
+    -------
+    pathlib.Path
+        Normalized absolute path.
+
+    Raises
+    ------
+    FileNotFoundError
+        If the path does not exist.
+    """
+    p = pathlib.Path(path).expanduser().resolve()
+    if not p.exists():
+        raise FileNotFoundError(f"Path does not exist: {p}")
+    return p
+
+
+def list_files(directory: str | pathlib.Path, pattern: str = "*", recursive: bool = False) -> Iterable[pathlib.Path]:
+    """Yield files matching *pattern* in *directory*.
+
+    Parameters
+    ----------
+    directory:
+        Directory to search.
+    pattern:
+        Glob pattern to match filenames. Default is ``*``.
+    recursive:
+        If ``True``, perform a recursive search.
+
+    Yields
+    ------
+    pathlib.Path
+        Paths to matching files.
+    """
+    dir_path = _validate_path(directory)
+    glob_pattern = os.path.join(str(dir_path), pattern)
+    if recursive:
+        glob_pattern = os.path.join(str(dir_path), "**", pattern)
+    for path in pathlib.Path(glob_pattern).glob("**/*") if recursive else pathlib.Path(glob_pattern).glob("*"):
+        if path.is_file():
+            yield path
+
+
+def read_text_file(filepath: str | pathlib.Path, encoding: str = "utf-8") -> str:
+    """Read a text file and return its contents.
+
+    Parameters
+    ----------
+    filepath:
+        Path to the text file.
+    encoding:
+        Text encoding to use. Defaults to ``utf-8``.
+    """
+    file_path = _validate_path(filepath)
+    with file_path.open("r", encoding=encoding) as f:
+        return f.read()
+
+
+def iter_lines(
+    filepaths: Iterable[str | pathlib.Path],
+    encoding: str = "utf-8",
+    chunk_size: int = 1024,
+    skip_empty: bool = True,
+    keep_newlines: bool = False,
+):
+    """Yield lines from multiple files.
+
+    Parameters
+    ----------
+    filepaths:
+        Iterable of file paths.
+    encoding:
+        Text encoding. Defaults to ``utf-8``.
+    chunk_size:
+        Number of characters to read at a time.
+    skip_empty:
+        If ``True`` omits empty lines.
+    keep_newlines:
+        If ``False`` strips trailing newlines.
+
+    Yields
+    ------
+    str
+        Next line from the current file.
+    """
+    for fp in filepaths:
+        full_path = _validate_path(fp)
+        with full_path.open("r", encoding=encoding) as f:
+            while True:
+                chunk = f.read(chunk_size)
+                if not chunk:
+                    break
+                for line in chunk.splitlines(True):
+                    if not keep_newlines:
+                        line = line.rstrip("\n\r")
+                    if skip_empty and not line.strip():
+                        continue
+                    yield line
+"""
