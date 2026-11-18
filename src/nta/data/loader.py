"""
src/nta/data/loader.py
----------------------
Utilities for discovering, reading, and validating network traffic dataset files.

What it does:
  - Locates CSV dataset files on disk recursively in the data/raw directory.
  - Robustly reads CSV files, attempting UTF-8 first and gracefully falling back to
    latin-1 if non-UTF-8 characters (like special hyphens or bytes) are present.
  - Cleans messy CSV column headers by stripping outer whitespace and collapsing
    multiple spaces into single spaces, without altering case or wording.
  - Validates that required schema columns exist in a dataset.
  - Streams large dataset files in chunks of rows so system memory is never overwhelmed.

Why this matters:
  Real-world network datasets like CIC-IDS2017 are several gigabytes in size and
  contain formatting quirks, inconsistent encodings, and spaces in column names.
  Having modular, tested ingestion helpers ensures every future pipeline step
  can reliably access the raw data without crashing or leaking memory.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Iterable, Iterator

import pandas as pd

from nta.config import get_path
from nta.logger import get_logger

logger = get_logger(__name__)


def list_dataset_files(raw_dir: str | Path | None = None) -> list[Path]:
    """
    Return a sorted list of all CSV file paths found under raw_dir (recursively).

    Args:
        raw_dir: Root directory to search. If None, resolves 'raw_data_dir' from config.

    Returns:
        Sorted list of absolute or relative pathlib.Path objects for all .csv files found.
    """
    if raw_dir is None:
        target_dir = get_path("raw_data_dir")
    else:
        target_dir = Path(raw_dir)

    if not target_dir.exists():
        logger.warning("Dataset directory '%s' does not exist.", target_dir)
        return []

    csv_paths = [p for p in target_dir.rglob("*.csv") if p.is_file()]
    # Sort deterministically by path string
    csv_paths.sort(key=lambda p: str(p))
    return csv_paths


def clean_column_names(columns: Iterable[Any]) -> list[str]:
    """
    Clean column names by stripping leading/trailing whitespace and collapsing
    repeated internal whitespace to a single space.

    Preserves original capitalization and words.

    Args:
        columns: Iterable of column headers (strings or objects convertible to str).

    Returns:
        List of cleaned column name strings.

    Example:
        >>> clean_column_names([" Flow ID ", "  Source   IP  ", "Label"])
        ['Flow ID', 'Source IP', 'Label']
    """
    cleaned: list[str] = []
    for col in columns:
        cleaned_col = re.sub(r"\s+", " ", str(col).strip())
        cleaned.append(cleaned_col)
    return cleaned


def validate_schema(columns: Iterable[str], required: Iterable[str]) -> tuple[bool, list[str]]:
    """
    Verify whether all required columns are present in the provided columns.

    This is a pure validation function that performs no I/O or printing.

    Args:
        columns: The set or list of columns present in the dataset.
        required: The columns that are expected to exist.

    Returns:
        A tuple of (ok, missing) where:
          - ok: bool indicating whether all required columns are present.
          - missing: list of column names from 'required' that were not found in 'columns'.
    """
    existing_set = set(columns)
    missing = [req for req in required if req not in existing_set]
    ok = len(missing) == 0
    return ok, missing


def read_csv_robust(path: Union[str, Path, Any], **kwargs: Any) -> Any:
    """
    Read a CSV file into a pandas DataFrame (or chunk generator if chunksize is passed),
    trying utf-8 first and falling back to latin-1 on UnicodeDecodeError.

    Passes kwargs (such as chunksize, nrows, usecols) to pandas.read_csv with low_memory=False.
    Logs which encoding was used.

    Args:
        path: Path to the CSV file or a readable file-like buffer.
        **kwargs: Additional keyword arguments passed to pd.read_csv.

    Returns:
        pd.DataFrame or TextFileReader/generator of DataFrames if chunksize was passed.
    """
    if isinstance(path, (str, Path)):
        csv_target: Any = Path(path)
        display_name = csv_target.name
    else:
        csv_target = path
        display_name = getattr(path, "name", "buffer")

    call_kwargs = dict(kwargs)
    # Ensure low_memory=False as specified
    call_kwargs.setdefault("low_memory", False)

    # If encoding is already explicitly requested, honor it directly
    if "encoding" in call_kwargs:
        return pd.read_csv(csv_target, **call_kwargs)

    # Handle chunked read with robust fallback
    if "chunksize" in call_kwargs:
        def _robust_chunk_generator() -> Iterator[pd.DataFrame]:
            try:
                if hasattr(csv_target, "seek"):
                    csv_target.seek(0)
                reader = pd.read_csv(csv_target, encoding="utf-8", **call_kwargs)
                first = True
                for chunk in reader:
                    if first:
                        logger.info("Successfully started reading '%s' with utf-8 encoding.", display_name)
                        first = False
                    yield chunk
            except UnicodeDecodeError:
                logger.warning(
                    "UTF-8 decoding failed for '%s'. Falling back to 'latin-1' encoding.",
                    display_name,
                )
                if hasattr(csv_target, "seek"):
                    csv_target.seek(0)
                reader = pd.read_csv(csv_target, encoding="latin-1", **call_kwargs)
                first = True
                for chunk in reader:
                    if first:
                        logger.info("Successfully started reading '%s' with latin-1 encoding.", display_name)
                        first = False
                    yield chunk

        return _robust_chunk_generator()

    # Non-chunked read
    try:
        if hasattr(csv_target, "seek"):
            csv_target.seek(0)
        df = pd.read_csv(csv_target, encoding="utf-8", **call_kwargs)
        logger.info("Successfully read '%s' using utf-8 encoding.", display_name)
        return df
    except (UnicodeDecodeError, Exception) as e:
        if isinstance(e, UnicodeDecodeError) or "utf" in str(e).lower() or "decode" in str(e).lower():
            logger.warning(
                "UTF-8 decoding failed for '%s'. Falling back to 'latin-1' encoding.",
                display_name,
            )
            if hasattr(csv_target, "seek"):
                csv_target.seek(0)
            df = pd.read_csv(csv_target, encoding="latin-1", **call_kwargs)
            logger.info("Successfully read '%s' using latin-1 encoding.", display_name)
            return df
        raise


def iter_chunks(path: str | Path, chunksize: int = 200_000, **kwargs: Any) -> Iterator[pd.DataFrame]:
    """
    Generator yielding pandas DataFrames with cleaned column names in chunks.

    Reads the CSV robustly using utf-8, falling back to latin-1 on decode error.
    Does not modify any data values.

    Args:
        path: Path to the CSV file.
        chunksize: Number of rows per chunk (default: 200,000).
        **kwargs: Extra parameters passed to pd.read_csv (e.g. usecols, nrows).

    Yields:
        pd.DataFrame instances with cleaned column names.
    """
    csv_path = Path(path)
    call_kwargs = dict(kwargs)
    call_kwargs["chunksize"] = chunksize
    call_kwargs.setdefault("low_memory", False)

    try:
        reader = pd.read_csv(csv_path, encoding="utf-8", **call_kwargs)
        first_chunk = True
        for chunk in reader:
            if first_chunk:
                logger.info("Streaming '%s' in chunks of %d using utf-8.", csv_path.name, chunksize)
                first_chunk = False
            chunk.columns = clean_column_names(chunk.columns)
            yield chunk
    except UnicodeDecodeError:
        logger.warning(
            "UTF-8 decoding failed for '%s'. Falling back to latin-1 for chunk iteration.",
            csv_path.name,
        )
        reader = pd.read_csv(csv_path, encoding="latin-1", **call_kwargs)
        first_chunk = True
        for chunk in reader:
            if first_chunk:
                logger.info("Streaming '%s' in chunks of %d using latin-1.", csv_path.name, chunksize)
                first_chunk = False
            chunk.columns = clean_column_names(chunk.columns)
            yield chunk
