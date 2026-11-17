"""
src/nta/preprocess/splitting.py
-------------------------------
Leakage-safe deduplication and dataset splitting algorithms.

What it does:
  - Exact row deduplication keeping the earliest occurrence by timestamp.
  - Chronological splitting per (file, label) group with safety buffers (purges)
    around split boundaries to prevent temporal leakage.
  - Stratified random splitting per class for optimistic baseline comparison.
  - Generates cross-tabulated split reports per class.

Why this matters:
  Standard random train/test splits severely contaminate evaluation metrics in
  network intrusion detection because repeated attack sessions and burst traffic
  leak across splits. Enforcing chronological order per flow source and purging
  boundary windows prevents models from memorizing transient packet sequences.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any

import numpy as np
import pandas as pd

from nta.logger import get_logger

logger = get_logger(__name__)


def dedupe_keep_first(
    features: pd.DataFrame,
    labels: pd.Series,
    order_key: pd.Series,
) -> tuple[pd.Series, dict[str, int], dict[str, Any]]:
    """
    Identify and mark exact duplicates over (features + label), keeping the earliest row.

    Also detects and reports feature vectors that appear with more than one distinct label
    (label conflicts).

    Args:
        features: Float32 feature DataFrame.
        labels: Label Series.
        order_key: Sortable key Series (e.g. timestamp or composite tuple of (ts, file_row)).

    Returns:
        Tuple of (keep_mask, removed_counts_per_label, conflict_stats_dict)
    """
    initial_rows = len(features)

    # 1. Detect label conflicts over features alone
    feature_hash = pd.util.hash_pandas_object(features, index=False)
    conflict_df = pd.DataFrame({"feat_h": feature_hash, "label": labels.astype(str)})
    unique_labels_per_feat = conflict_df.groupby("feat_h", sort=False)["label"].nunique()
    conflict_hashes = set(unique_labels_per_feat[unique_labels_per_feat > 1].index)
    conflict_rows_count = int(conflict_df["feat_h"].isin(conflict_hashes).sum())

    conflict_stats = {
        "distinct_conflicting_feature_vectors": len(conflict_hashes),
        "total_rows_with_conflicting_labels": conflict_rows_count,
    }

    # 2. Hash features + label together for exact row deduplication
    hash_df = features.copy()
    hash_df["__label_for_hash__"] = labels.astype(str)
    row_hash = pd.util.hash_pandas_object(hash_df, index=False)

    # Order rows by order_key to keep the earliest
    sorted_order_indices = order_key.sort_values().index
    sorted_hashes = row_hash.loc[sorted_order_indices]
    duplicate_mask_sorted = sorted_hashes.duplicated(keep="first")

    # Restore original index order
    duplicate_mask = duplicate_mask_sorted.loc[features.index]
    keep_mask = ~duplicate_mask

    # Per-label breakdown of removed duplicates
    removed_labels = labels.loc[duplicate_mask]
    removed_counts = dict(Counter(removed_labels.astype(str).tolist()))

    logger.info(
        "Deduplication: kept %d / %d rows (%d removed). Conflicting feature vectors: %d",
        int(keep_mask.sum()),
        initial_rows,
        int(duplicate_mask.sum()),
        len(conflict_hashes),
    )

    return keep_mask, removed_counts, conflict_stats


def chronological_split(
    meta: pd.DataFrame,
    group_cols: list[str] | None = None,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    purge_seconds: int = 120,
    max_purge_fraction: float = 0.25,
    min_group_size_for_purge: int = 500,
) -> tuple[pd.Series, list[dict[str, Any]]]:
    """
    Perform a chronological train/val/test split with time-based boundary purging.

    Executed independently per (source_file, Label) group.
    Ensures that identical timestamps do not cross split boundaries.

    Args:
        meta: Metadata DataFrame containing 'timestamp', 'file_row', 'source_file', 'Label'.
        group_cols: Columns defining groups (default: ['source_file', 'Label']).
        train_frac: Fraction of flows allocated to train (default: 0.70).
        val_frac: Fraction of flows allocated to validation (default: 0.15).
        purge_seconds: Boundary buffer in seconds (default: 120).
        max_purge_fraction: Cap on fraction of rows purged per group (default: 0.25).
        min_group_size_for_purge: Minimum rows in group required to enable purging (default: 500).

    Returns:
        Tuple of (split_series, fallback_groups_list).
    """
    if group_cols is None:
        group_cols = ["source_file", "Label"]

    splits = pd.Series("unassigned", index=meta.index, dtype="object")
    fallback_groups: list[dict[str, Any]] = []
    purge_delta = pd.Timedelta(seconds=purge_seconds)

    # Group meta
    grouped = meta.groupby(group_cols, sort=False)

    for group_key, group_df in grouped:
        n = len(group_df)
        group_desc = {col: str(val) for col, val in zip(group_cols, group_key if isinstance(group_key, tuple) else (group_key,))}

        # Sort group chronologically by timestamp, breaking ties with original file row
        sort_cols = [c for c in ["timestamp", "file_row"] if c in group_df.columns]
        sorted_group = group_df.sort_values(by=sort_cols)
        indices = sorted_group.index.to_numpy()

        # Rule (iii): tiny groups (< 3 rows) cannot satisfy 3 splits
        if n < 3:
            splits.loc[indices] = "train"
            fallback_groups.append({
                "group": group_desc,
                "size": n,
                "reason": "group size < 3; assigned entirely to train",
            })
            continue

        # Target index boundaries (using round to prevent floating-point floor artifacts like 0.7*700=489.999)
        c1 = int(math.floor(round(train_frac * n, 6)))
        c2 = int(math.floor(round((train_frac + val_frac) * n, 6)))

        # Ensure at least 1 row in each split if n >= 3
        c1 = max(1, min(c1, n - 2))
        c2 = max(c1 + 1, min(c2, n - 1))

        # Check if purging should be bypassed (group too small)
        if n < min_group_size_for_purge:
            splits.loc[indices[:c1]] = "train"
            splits.loc[indices[c1:c2]] = "val"
            splits.loc[indices[c2:]] = "test"
            fallback_groups.append({
                "group": group_desc,
                "size": n,
                "reason": f"group size < {min_group_size_for_purge}; plain index cut without purge",
            })
            continue

        # Timestamps at boundaries
        ts_sorted = sorted_group["timestamp"]
        t1 = ts_sorted.iloc[c1]
        t2 = ts_sorted.iloc[c2]

        # Calculate purge masks around boundaries +/- purge_delta
        train_mask = ts_sorted < (t1 - purge_delta)
        purge_1_mask = (ts_sorted >= (t1 - purge_delta)) & (ts_sorted <= (t1 + purge_delta))
        val_mask = (ts_sorted > (t1 + purge_delta)) & (ts_sorted < (t2 - purge_delta))
        purge_2_mask = (ts_sorted >= (t2 - purge_delta)) & (ts_sorted <= (t2 + purge_delta))
        test_mask = ts_sorted > (t2 + purge_delta)

        purge_mask = purge_1_mask | purge_2_mask
        total_purged = int(purge_mask.sum())

        # Check if purge exceeds max_purge_fraction or leaves any split partition empty
        if (
            total_purged > (max_purge_fraction * n)
            or not train_mask.any()
            or not val_mask.any()
            or not test_mask.any()
        ):
            # Fallback to plain index cut
            splits.loc[indices[:c1]] = "train"
            splits.loc[indices[c1:c2]] = "val"
            splits.loc[indices[c2:]] = "test"
            fallback_groups.append({
                "group": group_desc,
                "size": n,
                "reason": (
                    f"purging {total_purged}/{n} ({total_purged/n:.1%}) exceeds max "
                    f"{max_purge_fraction:.1%} or would leave split empty; plain index cut"
                ),
            })
            continue

        # Assign with purge windows
        group_splits = pd.Series("purged", index=sorted_group.index)
        group_splits.loc[train_mask] = "train"
        group_splits.loc[val_mask] = "val"
        group_splits.loc[test_mask] = "test"

        splits.loc[group_splits.index] = group_splits

    return splits, fallback_groups


def random_split(
    labels: pd.Series,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    seed: int = 42,
) -> pd.Series:
    """
    Perform a stratified random split per label.

    Used as an optimistic baseline comparison.

    Args:
        labels: Label Series.
        train_frac: Fraction for training (default: 0.70).
        val_frac: Fraction for validation (default: 0.15).
        seed: Random seed for reproducibility.

    Returns:
        Series of split names ('train', 'val', 'test') indexed like labels.
    """
    rng = np.random.default_rng(seed)
    splits = pd.Series("unassigned", index=labels.index, dtype="object")

    for lbl, group_idx in labels.groupby(labels, sort=False).groups.items():
        n = len(group_idx)
        perm = rng.permutation(group_idx)

        if n < 3:
            splits.loc[perm] = "train"
            continue

        c1 = max(1, min(int(math.floor(round(train_frac * n, 6))), n - 2))
        c2 = max(c1 + 1, min(int(math.floor(round((train_frac + val_frac) * n, 6))), n - 1))

        splits.loc[perm[:c1]] = "train"
        splits.loc[perm[c1:c2]] = "val"
        splits.loc[perm[c2:]] = "test"

    return splits


def split_report(meta: pd.DataFrame, split_col: str) -> pd.DataFrame:
    """
    Generate a summary cross-tabulation table of flow counts per label across splits.

    Args:
        meta: Metadata DataFrame containing 'Label' and the split column.
        split_col: Name of the split column (e.g. 'chrono_split' or 'random_split').

    Returns:
        DataFrame showing row counts and totals per split.
    """
    ct = pd.crosstab(
        meta["Label"].astype(str),
        meta[split_col],
        margins=True,
        margins_name="Total",
    )
    return ct
