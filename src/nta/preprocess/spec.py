"""
src/nta/preprocess/spec.py
--------------------------
Utilities to persist and load preprocessing specifications as JSON files.

What it does:
  - Saves the dictionary of preprocessing parameters, feature column lists,
    label mappings, and dropped columns to a JSON file on disk.
  - Loads the specification dictionary from a JSON file for use during
    model training, inference, and dashboard execution.

Why this matters:
  A machine learning pipeline must maintain a strict contract between
  training time and inference time. By persisting the exact feature ordering
  and configuration in a specification file, we prevent feature drift,
  missing columns, and silent mismatches when users upload new CSV files.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from nta.logger import get_logger

logger = get_logger(__name__)


def save_spec(spec: dict[str, Any], path: str | Path) -> Path:
    """
    Save the preprocessing specification dictionary to a formatted JSON file.

    Args:
        spec: Dictionary containing feature columns, dropped columns, label mappings, etc.
        path: Destination file path (created if parent directories do not exist).

    Returns:
        The resolved Path of the written JSON file.
    """
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8") as fh:
        json.dump(spec, fh, indent=2)
    logger.info("Saved preprocessing specification to '%s'", dest)
    return dest


def load_spec(path: str | Path) -> dict[str, Any]:
    """
    Load a preprocessing specification dictionary from a JSON file.

    Args:
        path: Path to the JSON specification file.

    Returns:
        The loaded specification dictionary.

    Raises:
        FileNotFoundError: If the specification file does not exist.
        json.JSONDecodeError: If the file contains invalid JSON.
    """
    src = Path(path)
    if not src.exists():
        raise FileNotFoundError(f"Preprocessing specification not found at: {src}")

    with src.open("r", encoding="utf-8") as fh:
        spec = json.load(fh)
    logger.info("Loaded preprocessing specification from '%s'", src)
    return spec
