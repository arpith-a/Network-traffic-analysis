"""
src/nta/preprocess/cleaning.py
------------------------------
Data cleaning, label normalization, timestamp parsing, and standardization utilities.

What it does:
  - Normalizes label strings by standardizing dash variants and stripping whitespace.
  - Parses timestamps across mixed datetime formats and applies the PM threshold correction.
  - Standardizes network flow DataFrames into float32 feature matrices without dropping rows.
  - Removes trailing corrupt rows, blank labels, and negative flow durations during training.
  - Prepares unseen raw DataFrames for inference against a persisted feature specification.

Why this matters:
  Raw network flow captures contain artifacts like Windows-1252 dashes in attack names,
  12-hour timestamps without AM/PM tags, duplicate header renames, and counter overflow
  negatives. Clean and deterministic preprocessing ensures models train on valid numeric
  representations and production inference behaves identically.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

from nta.data.loader import clean_column_names
from nta.logger import get_logger

logger = get_logger(__name__)

# Standard identifier column names
IDENTIFIER_COLUMNS: list[str] = [
    "Flow ID",
    "Source IP",
    "Destination IP",
    "Source Port",
    "Timestamp",
]


def normalize_labels(series: pd.Series) -> pd.Series:
    """
    Normalize attack and benign label strings into clean category values.

    Strips whitespace, replaces dash variants ('\\x96', en-dash U+2013,
    replacement character U+FFFD) with standard hyphen '-', and collapses
    repeated whitespace. Does not hardcode allowed classes.

    Args:
        series: Pandas Series containing raw label strings.

    Returns:
        Categorical Pandas Series with normalized labels.
    """
    def _clean_str(val: Any) -> Any:
        if pd.isna(val):
            return val
        s = str(val).strip()
        # Replace non-standard dash characters with standard '-'
        s = re.sub(r"[\x96\u2013\ufffd]", "-", s)
        # Collapse multiple internal whitespace to a single space
        s = re.sub(r"\s+", " ", s)
        return s

    cleaned = series.apply(_clean_str)
    return cleaned.astype("category")


def parse_timestamps(
    series: pd.Series,
    formats: list[str] | None = None,
    pm_hour_threshold: int = 8,
) -> tuple[pd.Series, dict[str, int]]:
    """
    Parse timestamp strings using specified formats, shifting afternoon hours
    (< pm_hour_threshold) forward by +12 hours.

    Args:
        series: Raw timestamp string Series.
        formats: List of datetime format strings to attempt in order.
                 Defaults to ["%d/%m/%Y %H:%M:%S", "%d/%m/%Y %H:%M"].
        pm_hour_threshold: Cut-off hour below which hours are shifted +12 hours (default: 8).

    Returns:
        Tuple of (parsed_datetime_series, stats_dict)
    """
    if formats is None:
        formats = ["%d/%m/%Y %H:%M:%S", "%d/%m/%Y %H:%M"]

    clean_s = series.astype(str).str.strip()
    result = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")

    # Identify non-empty values
    active_mask = series.notna() & (clean_s != "") & (clean_s != "nan") & (clean_s != "NaT")

    # Try each format in order
    unparsed_mask = active_mask.copy()
    for fmt in formats:
        if not unparsed_mask.any():
            break
        parsed_batch = pd.to_datetime(clean_s[unparsed_mask], format=fmt, errors="coerce")
        success = parsed_batch.notna()
        if success.any():
            result.loc[success[success].index] = parsed_batch[success]
            unparsed_mask = unparsed_mask & (~success)

    # Fallback to general parsing if any remains unparsed
    if unparsed_mask.any():
        fallback_batch = pd.to_datetime(clean_s[unparsed_mask], errors="coerce", dayfirst=True)
        success = fallback_batch.notna()
        if success.any():
            result.loc[success[success].index] = fallback_batch[success]
            unparsed_mask = unparsed_mask & (~success)

    # Apply PM hour threshold rule
    valid_mask = result.notna()
    shift_mask = valid_mask & (result.dt.hour < pm_hour_threshold)
    pm_shifted_count = int(shift_mask.sum())
    if pm_shifted_count > 0:
        result.loc[shift_mask] = result.loc[shift_mask] + pd.Timedelta(hours=12)

    unparsed_count = int(series.notna().sum() - valid_mask.sum())
    stats = {
        "unparsed": max(0, unparsed_count),
        "pm_shifted": pm_shifted_count,
    }
    return result, stats


def standardize_flows(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """
    Standardize flow features for training and inference without dropping rows.

    - Cleans column names using clean_column_names.
    - Drops duplicate header columns (named '<base>.<number>' when '<base>' exists).
    - Converts non-identifier and non-label columns to numeric float32.
    - Converts +inf/-inf (including 'Infinity' strings) to NaN.

    Args:
        df: Input DataFrame.

    Returns:
        Tuple of (standardized_df, stats_dict).
    """
    out = df.copy()
    out.columns = clean_column_names(out.columns)

    # Drop duplicate-header renamed columns (e.g. Fwd Header Length.1 when Fwd Header Length exists)
    cols_to_drop = []
    col_set = set(out.columns)
    for col in out.columns:
        m = re.match(r"^(.+)\.\d+$", col)
        if m and m.group(1) in col_set:
            cols_to_drop.append(col)

    if cols_to_drop:
        out = out.drop(columns=cols_to_drop)

    non_feature_cols = set(IDENTIFIER_COLUMNS) | {"Label", "is_attack", "source_file", "file_row", "row_id"}
    feature_cols = [c for c in out.columns if c not in non_feature_cols]

    total_pos_inf = 0
    total_neg_inf = 0
    initial_nan = 0
    final_nan = 0

    for col in feature_cols:
        series = out[col]
        initial_nan += int(np.sum(np.asarray(series.isna())))

        # Count string representations of infinity
        if getattr(series, "dtype", None) == "object":
            str_series = series.astype(str).str.strip().str.lower()
            pos_str = str_series.isin(["infinity", "+infinity", "inf", "+inf"])
            neg_str = str_series.isin(["-infinity", "-inf"])
            total_pos_inf += int(np.sum(np.asarray(pos_str)))
            total_neg_inf += int(np.sum(np.asarray(neg_str)))
            # Replace string infs with NaN before to_numeric
            if pos_str.any() or neg_str.any():
                series = series.copy()
                series.loc[pos_str | neg_str] = np.nan

        # Convert to numeric
        numeric_series = pd.to_numeric(series, errors="coerce")

        # Count numeric infs
        if np.issubdtype(numeric_series.dtype, np.floating):
            pos_num = int(np.sum(np.isposinf(numeric_series)))
            neg_num = int(np.sum(np.isneginf(numeric_series)))
            total_pos_inf += pos_num
            total_neg_inf += neg_num
            if pos_num > 0 or neg_num > 0:
                numeric_series = numeric_series.replace([np.inf, -np.inf], np.nan)

        # Cast to float32
        out[col] = numeric_series.astype("float32")
        final_nan += int(np.sum(np.asarray(out[col].isna())))

    nan_coerced_new = final_nan - (initial_nan + total_pos_inf + total_neg_inf)
    stats = {
        "pos_inf": total_pos_inf,
        "neg_inf": total_neg_inf,
        "nan_initial": initial_nan,
        "nan_after_coercion": final_nan,
        "nan_coerced_new": max(0, nan_coerced_new),
    }

    if nan_coerced_new > 0:
        logger.warning("Coercion introduced %d unexpected NaN values beyond inf/NaN.", nan_coerced_new)

    return out, stats


def drop_invalid_rows(df: pd.DataFrame, label_col: str = "Label") -> tuple[pd.DataFrame, dict[str, int]]:
    """
    Remove invalid rows for training:
    - Missing or empty label.
    - All feature columns are NaN (e.g. trailing comma rows).
    - Flow Duration < 0.

    Does NOT drop zero-duration flows or rows with NaN/inf in rate columns.

    Args:
        df: Input DataFrame.
        label_col: Name of the label column.

    Returns:
        Tuple of (kept_df, removal_counts_dict).
    """
    initial_rows = len(df)
    non_feature_cols = set(IDENTIFIER_COLUMNS) | {label_col, "is_attack", "source_file", "file_row", "row_id"}
    feature_cols = [c for c in df.columns if c not in non_feature_cols]

    # Rule 1: Missing or blank label
    if label_col in df.columns:
        lbl_series = df[label_col].astype(str).str.strip()
        missing_label_mask = df[label_col].isna() | lbl_series.isin(["", "nan", "NaN", "None"])
    else:
        missing_label_mask = pd.Series(False, index=df.index)

    # Rule 2: All feature columns NaN
    if feature_cols:
        all_features_nan_mask = df[feature_cols].isna().all(axis=1)
    else:
        all_features_nan_mask = pd.Series(False, index=df.index)

    # Rule 3: Negative Flow Duration
    if "Flow Duration" in df.columns:
        duration_numeric = pd.to_numeric(df["Flow Duration"], errors="coerce")
        negative_duration_mask = duration_numeric < 0
    else:
        negative_duration_mask = pd.Series(False, index=df.index)

    drop_mask = missing_label_mask | all_features_nan_mask | negative_duration_mask
    kept_df = df.loc[~drop_mask].copy()

    counts = {
        "missing_label": int(missing_label_mask.sum()),
        "all_features_nan": int(all_features_nan_mask.sum()),
        "negative_duration": int(negative_duration_mask.sum()),
        "total_dropped": int(drop_mask.sum()),
        "kept_rows": len(kept_df),
        "initial_rows": initial_rows,
    }
    return kept_df, counts


def add_is_attack(labels: pd.Series, benign_label: str = "BENIGN") -> pd.Series:
    """
    Generate an int8 binary attack indicator Series (0 for benign, 1 for attack).

    Args:
        labels: Label Series.
        benign_label: String indicating normal traffic.

    Returns:
        Series of int8 flags (0 or 1).
    """
    norm_labels = labels.astype(str).str.strip()
    is_attack = (norm_labels != str(benign_label).strip()) & labels.notna()
    return is_attack.astype("int8")


def prepare_features_for_inference(
    df_raw: pd.DataFrame,
    spec: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Prepare raw uploaded flow DataFrame for inference against a persisted spec.

    Standardizes columns, verifies all required features exist, formats features
    in exact specification order, and returns metadata without dropping rows.

    Args:
        df_raw: Uploaded raw DataFrame.
        spec: Preprocessing specification dictionary loaded from preprocess_spec.json.

    Returns:
        Tuple of (X_float32, meta_df).

    Raises:
        ValueError: If any required feature columns are missing.
    """
    df_std, _ = standardize_flows(df_raw)
    feature_columns: list[str] = spec.get("feature_columns", [])

    missing_features = [col for col in feature_columns if col not in df_std.columns]
    if missing_features:
        raise ValueError(
            f"Uploaded data is missing {len(missing_features)} required feature columns: "
            f"{missing_features[:10]}{'...' if len(missing_features) > 10 else ''}"
        )

    # Extract X strictly in spec feature order
    X = df_std[feature_columns].astype("float32")

    # Extract metadata frame
    meta_cols = [c for c in IDENTIFIER_COLUMNS if c in df_std.columns]
    meta = df_std[meta_cols].copy()

    if "Timestamp" in meta.columns:
        fmts = spec.get("timestamp_formats", ["%d/%m/%Y %H:%M:%S", "%d/%m/%Y %H:%M"])
        threshold = spec.get("pm_hour_threshold", 8)
        parsed_ts, _ = parse_timestamps(meta["Timestamp"], formats=fmts, pm_hour_threshold=threshold)
        meta["Timestamp"] = parsed_ts

    if "Label" in df_std.columns:
        meta["Label"] = df_std["Label"]

    return X, meta
