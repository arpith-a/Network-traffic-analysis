"""
src/nta/data/__init__.py
------------------------
This sub-package contains data loading, cleaning, and preprocessing utilities
for the Network Traffic Analyzer project.

What it does:
  Exposes key loader functions so other modules can import them conveniently:
  from nta.data import list_dataset_files, read_csv_robust, clean_column_names, ...

Why this matters:
  A clean public interface at the package level makes data ingestion functions
  easy to discover and import across the pipeline.
"""

from nta.data.loader import (
    clean_column_names,
    iter_chunks,
    list_dataset_files,
    read_csv_robust,
    validate_schema,
)

__all__ = [
    "clean_column_names",
    "iter_chunks",
    "list_dataset_files",
    "read_csv_robust",
    "validate_schema",
]
