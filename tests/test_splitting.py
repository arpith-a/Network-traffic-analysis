"""
tests/test_splitting.py
-----------------------
Unit tests for exact deduplication, chronological purging splits, and stratified random splits.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nta.preprocess.splitting import (
    chronological_split,
    dedupe_keep_first,
    random_split,
    split_report,
)


def test_dedupe_keep_first_behavior() -> None:
    """Test (f): dedupe_keep_first retains earliest exact duplicate and detects label conflicts."""
    features = pd.DataFrame({
        "feat1": [1.0, 1.0, 2.0, 1.0],
        "feat2": [10.0, 10.0, 20.0, 10.0],
    })
    labels = pd.Series(["BENIGN", "BENIGN", "DDoS", "PortScan"])
    # Row 0 and 1 are identical features and identical labels (exact duplicates).
    # Row 3 has identical features as rows 0 & 1, but a DIFFERENT label ("PortScan" vs "BENIGN") -> label conflict!
    order_key = pd.Series([pd.Timestamp("2017-07-07 10:00:00"),
                           pd.Timestamp("2017-07-07 10:05:00"),
                           pd.Timestamp("2017-07-07 10:10:00"),
                           pd.Timestamp("2017-07-07 10:15:00")])

    keep_mask, removed_counts, conflict_stats = dedupe_keep_first(features, labels, order_key)

    # Row 1 must be removed as exact duplicate of row 0
    assert keep_mask.tolist() == [True, False, True, True]
    assert removed_counts.get("BENIGN") == 1

    # Conflict detected on feat (1.0, 10.0) having both BENIGN and PortScan
    assert conflict_stats["distinct_conflicting_feature_vectors"] == 1
    assert conflict_stats["total_rows_with_conflicting_labels"] == 3


def test_chronological_split_invariants() -> None:
    """Test (g): chronological_split assigns every row, separates timestamps with purge buffer, and handles edge groups."""
    # 1. Large group with purging (>500 rows)
    timestamps = [pd.Timestamp("2017-07-07 09:00:00") + pd.Timedelta(seconds=i * 10) for i in range(600)]
    meta_large = pd.DataFrame({
        "timestamp": timestamps,
        "file_row": list(range(600)),
        "source_file": ["file1.csv"] * 600,
        "Label": ["BENIGN"] * 600,
    })

    splits, fallback = chronological_split(
        meta_large,
        train_frac=0.70,
        val_frac=0.15,
        purge_seconds=60,
        max_purge_fraction=0.25,
        min_group_size_for_purge=500,
    )

    # Every row assigned
    assert set(splits.unique()).issubset({"train", "val", "test", "purged"})
    assert not (splits == "unassigned").any()

    # Time boundaries check
    train_max_ts = meta_large.loc[splits == "train", "timestamp"].max()
    val_min_ts = meta_large.loc[splits == "val", "timestamp"].min()
    val_max_ts = meta_large.loc[splits == "val", "timestamp"].max()
    test_min_ts = meta_large.loc[splits == "test", "timestamp"].min()

    assert train_max_ts < val_min_ts
    assert (val_min_ts - train_max_ts) >= pd.Timedelta(seconds=60)
    assert val_max_ts < test_min_ts
    assert (test_min_ts - val_max_ts) >= pd.Timedelta(seconds=60)

    # 2. Small group (< 500 rows) triggers fallback plain index cut without purge
    meta_small = pd.DataFrame({
        "timestamp": [pd.Timestamp("2017-07-07 09:00:00") + pd.Timedelta(seconds=i) for i in range(50)],
        "file_row": list(range(50)),
        "source_file": ["file2.csv"] * 50,
        "Label": ["Infiltration"] * 50,
    })

    splits_small, fallback_small = chronological_split(
        meta_small,
        min_group_size_for_purge=500,
    )
    assert len(fallback_small) == 1
    assert "size < 500" in fallback_small[0]["reason"]
    assert "purged" not in splits_small.values
    assert (splits_small == "train").sum() > 0
    assert (splits_small == "val").sum() > 0
    assert (splits_small == "test").sum() > 0

    # 3. Tiny group (< 3 rows) goes entirely to train
    meta_tiny = pd.DataFrame({
        "timestamp": [pd.Timestamp("2017-07-07 09:00:00"), pd.Timestamp("2017-07-07 09:01:00")],
        "file_row": [0, 1],
        "source_file": ["file3.csv"] * 2,
        "Label": ["Heartbleed"] * 2,
    })
    splits_tiny, fallback_tiny = chronological_split(meta_tiny)
    assert len(fallback_tiny) == 1
    assert (splits_tiny == "train").all()


def test_random_split_stratified_and_reproducible() -> None:
    """Test (h): random_split is stratified, disjoint, and reproducible with seed."""
    labels = pd.Series(["BENIGN"] * 700 + ["DDoS"] * 200 + ["RareAttack"] * 10)

    split1 = random_split(labels, train_frac=0.70, val_frac=0.15, seed=42)
    split2 = random_split(labels, train_frac=0.70, val_frac=0.15, seed=42)
    split3 = random_split(labels, train_frac=0.70, val_frac=0.15, seed=999)

    # Reproducibility
    assert (split1 == split2).all()
    # Different seed yields different shuffle
    assert not (split1 == split3).all()

    # Disjointness and completeness
    assert set(split1.unique()) == {"train", "val", "test"}
    assert len(split1) == len(labels)

    # Stratified proportions
    report = split_report(pd.DataFrame({"Label": labels, "split": split1}), "split")
    assert report.loc["BENIGN", "train"] == 490  # 70% of 700
    assert report.loc["DDoS", "train"] == 140    # 70% of 200
