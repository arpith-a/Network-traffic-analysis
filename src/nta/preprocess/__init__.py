"""
src/nta/preprocess/__init__.py
------------------------------
Data preprocessing, cleaning, feature standardization, and leakage-safe splitting.

What it does:
  Exposes the preprocessing pipeline functions and specification persistence helpers.
"""

from nta.preprocess.cleaning import (
    add_is_attack,
    drop_invalid_rows,
    normalize_labels,
    parse_timestamps,
    prepare_features_for_inference,
    standardize_flows,
)
from nta.preprocess.spec import load_spec, save_spec
from nta.preprocess.splitting import (
    chronological_split,
    dedupe_keep_first,
    random_split,
    split_report,
)

__all__ = [
    "add_is_attack",
    "chronological_split",
    "dedupe_keep_first",
    "drop_invalid_rows",
    "load_spec",
    "normalize_labels",
    "parse_timestamps",
    "prepare_features_for_inference",
    "random_split",
    "save_spec",
    "split_report",
    "standardize_flows",
]
