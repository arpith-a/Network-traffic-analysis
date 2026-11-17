"""
tests/test_cleaning.py
----------------------
Unit tests for data cleaning, label normalization, timestamp parsing, and feature standardization.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nta.preprocess.cleaning import (
    add_is_attack,
    drop_invalid_rows,
    normalize_labels,
    parse_timestamps,
    prepare_features_for_inference,
    standardize_flows,
)


def test_normalize_labels_handles_dash_variants() -> None:
    """Test (a): normalize_labels standardizes dash variants and preserves BENIGN."""
    raw_labels = pd.Series([
        "Web Attack \x96 Brute Force",
        "Web Attack \u2013 Brute Force",
        "Web Attack \ufffd Brute Force",
        "BENIGN",
        "  BENIGN  ",
        "FTP-Patator",
    ])
    normalized = normalize_labels(raw_labels)

    expected = [
        "Web Attack - Brute Force",
        "Web Attack - Brute Force",
        "Web Attack - Brute Force",
        "BENIGN",
        "BENIGN",
        "FTP-Patator",
    ]
    assert list(normalized) == expected
    assert normalized.dtype.name == "category"


def test_parse_timestamps_formats_and_pm_shift() -> None:
    """Test (b): parse_timestamps handles multi-formats, PM hour shifting, and failure stats."""
    raw_ts = pd.Series([
        "03/07/2017 08:55:58",  # morning 8:55 with seconds
        "7/7/2017 11:30",        # morning 11:30 without seconds
        "7/7/2017 12:15",        # noon 12:15 (stays 12)
        "7/7/2017 1:00",         # afternoon 1:00 -> 13:00
        "7/7/2017 5:45",         # afternoon 5:45 -> 17:45
        "invalid_timestamp",     # unparsed failure
    ])

    formats = ["%d/%m/%Y %H:%M:%S", "%d/%m/%Y %H:%M"]
    parsed, stats = parse_timestamps(raw_ts, formats=formats, pm_hour_threshold=8)

    assert stats["unparsed"] == 1
    assert stats["pm_shifted"] == 2  # 1:00 and 5:45

    assert parsed.iloc[0] == pd.Timestamp("2017-07-03 08:55:58")
    assert parsed.iloc[1] == pd.Timestamp("2017-07-07 11:30:00")
    assert parsed.iloc[2] == pd.Timestamp("2017-07-07 12:15:00")
    assert parsed.iloc[3] == pd.Timestamp("2017-07-07 13:00:00")
    assert parsed.iloc[4] == pd.Timestamp("2017-07-07 17:45:00")
    assert pd.isna(parsed.iloc[5])


def test_standardize_flows_drops_duplicates_and_casts_float32() -> None:
    """Test (c): standardize_flows drops duplicate headers, converts infs to NaN, and casts to float32."""
    df_raw = pd.DataFrame({
        " Flow ID ": ["id1", "id2", "id3"],
        " Source IP ": ["10.0.0.1", "10.0.0.2", "10.0.0.3"],
        " Flow Duration ": ["1000", "2000", "3000"],
        " Flow Bytes/s ": ["10.5", "Infinity", "-Infinity"],
        " Flow Packets/s ": [np.inf, -np.inf, 4.0],
        " Fwd Header Length ": [20, 20, 20],
        " Fwd Header Length.1 ": [20, 20, 20],  # Duplicate header rename
        " Label ": ["BENIGN", "BENIGN", "DDoS"],
    })

    initial_rows = len(df_raw)
    df_std, stats = standardize_flows(df_raw)

    # Must never drop rows
    assert len(df_std) == initial_rows

    # Duplicate column dropped
    assert "Fwd Header Length.1" not in df_std.columns
    assert "Fwd Header Length" in df_std.columns

    # Columns cleaned
    assert "Flow Duration" in df_std.columns
    assert "Flow Bytes/s" in df_std.columns

    # Infs converted to NaN
    assert np.isnan(df_std["Flow Bytes/s"].iloc[1])
    assert np.isnan(df_std["Flow Bytes/s"].iloc[2])
    assert np.isnan(df_std["Flow Packets/s"].iloc[0])
    assert np.isnan(df_std["Flow Packets/s"].iloc[1])

    # Float32 dtypes for features
    assert df_std["Flow Duration"].dtype == np.float32
    assert df_std["Flow Bytes/s"].dtype == np.float32
    assert df_std["Flow Packets/s"].dtype == np.float32

    # Stats accurate
    assert stats["pos_inf"] >= 2
    assert stats["neg_inf"] >= 2


def test_drop_invalid_rows_rules() -> None:
    """Test (d): drop_invalid_rows removes all-NaN, blank label, and negative duration rows."""
    df = pd.DataFrame({
        "Flow ID": ["1", "2", "3", "4", "5"],
        "Flow Duration": [100.0, 0.0, -15.0, 50.0, np.nan],
        "Feature1": [1.0, 2.0, 3.0, np.nan, np.nan],
        "Label": ["BENIGN", "BENIGN", "BENIGN", "  ", np.nan],
    })

    kept, counts = drop_invalid_rows(df, label_col="Label")

    # Row 0: valid -> kept
    # Row 1: Flow Duration 0.0 -> KEPT (zero duration is preserved)
    # Row 2: Flow Duration -15.0 -> dropped
    # Row 3: Blank label -> dropped
    # Row 4: Label NaN & Feature NaN -> dropped

    assert len(kept) == 2
    assert list(kept["Flow ID"]) == ["1", "2"]
    assert counts["negative_duration"] == 1
    assert counts["missing_label"] >= 2


def test_prepare_features_for_inference_contract() -> None:
    """Test (e): prepare_features_for_inference enforces spec feature contract and never drops rows."""
    spec = {
        "feature_columns": ["Flow Duration", "Packet Length Mean"],
        "timestamp_formats": ["%d/%m/%Y %H:%M"],
        "pm_hour_threshold": 8,
    }

    # 1. Missing required features raises ValueError
    df_missing = pd.DataFrame({
        "Flow Duration": [100],
        "Timestamp": ["7/7/2017 1:00"],
    })
    with pytest.raises(ValueError, match="missing 1 required feature columns"):
        prepare_features_for_inference(df_missing, spec)

    # 2. Complete features without Label
    df_valid = pd.DataFrame({
        " Flow Duration ": [100, 200],
        " Packet Length Mean ": [50.0, 60.0],
        " Extra Unknown Column ": [999, 888],
        " Source IP ": ["1.1.1.1", "2.2.2.2"],
        " Timestamp ": ["7/7/2017 1:00", "7/7/2017 9:00"],
    })

    X, meta = prepare_features_for_inference(df_valid, spec)

    assert len(X) == 2
    assert list(X.columns) == ["Flow Duration", "Packet Length Mean"]
    assert X["Flow Duration"].dtype == np.float32
    assert "Extra Unknown Column" not in X.columns

    assert len(meta) == 2
    assert "Source IP" in meta.columns
    assert meta["Timestamp"].iloc[0] == pd.Timestamp("2017-07-07 13:00:00")
