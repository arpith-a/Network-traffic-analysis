"""
tests/test_inference.py
-----------------------
Unit tests for the production inference engine (src/nta/models/inference.py).

Tests:
1. Unlabeled flow inference: correct output columns, probabilities, and evaluation is None.
2. Labeled flow inference: normalization of dash variants and evaluation populated.
3. Corrupt/empty row isolation: all-NaN and negative Flow Duration rows marked INVALID_ROW.
4. Schema validation: missing required feature columns raise clear descriptive ValueError.
5. Threshold override: custom thresholds update summary and maintain monotonic counts.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import pytest

from nta.config import get_path
from nta.models.inference import (
    predict_flows,
    run_inference_on_file,
    validate_and_prepare_upload,
)
from nta.models.pipeline import load_model_bundle
from nta.preprocess.spec import load_spec


@pytest.fixture(scope="module")
def model_and_spec() -> Dict[str, Any]:
    """Load production pipeline and preprocessing specification once for tests."""
    pipeline, metadata = load_model_bundle()
    spec_path = get_path("processed_data_dir") / "preprocess_spec.json"
    spec = load_spec(spec_path)
    return {
        "pipeline": pipeline,
        "metadata": metadata,
        "spec": spec,
        "feature_columns": spec["feature_columns"],
    }


def make_synthetic_flow_df(
    feature_columns: list[str],
    n_rows: int = 20,
    include_identifiers: bool = True,
    include_labels: bool = False,
) -> pd.DataFrame:
    """Create a realistic synthetic flow DataFrame matching the full feature schema."""
    np.random.seed(42)
    data: Dict[str, Any] = {}

    if include_identifiers:
        data["Flow ID"] = [f"192.168.1.100-10.0.0.1-5000-80-6_{i}" for i in range(n_rows)]
        data["Source IP"] = ["192.168.1.100"] * n_rows
        data["Destination IP"] = ["10.0.0.1"] * n_rows
        data["Source Port"] = [5000 + i for i in range(n_rows)]
        data["Timestamp"] = ["07/07/2017 10:00:00"] * n_rows

    for col in feature_columns:
        if col == "Destination Port":
            data[col] = [80] * n_rows
        elif col == "Protocol":
            data[col] = [6] * n_rows
        elif col == "Flow Duration":
            data[col] = np.random.uniform(100, 50000, size=n_rows).astype("float32")
        else:
            data[col] = np.random.uniform(0, 1000, size=n_rows).astype("float32")

    if include_labels:
        # Alternating labels with non-standard dash
        labels = []
        for i in range(n_rows):
            if i % 3 == 0:
                labels.append("BENIGN")
            elif i % 3 == 1:
                labels.append("DoS Hulk")
            else:
                labels.append("Web Attack \x96 Brute Force")
        data["Label"] = labels

    return pd.DataFrame(data)


def test_unlabeled_flow_inference(model_and_spec: Dict[str, Any]) -> None:
    """Test (a): Unlabeled CSV inference produces valid probabilities and evaluation is None."""
    spec = model_and_spec["spec"]
    pipeline = model_and_spec["pipeline"]
    metadata = model_and_spec["metadata"]
    feature_cols = model_and_spec["feature_columns"]

    df = make_synthetic_flow_df(feature_cols, n_rows=15, include_labels=False)

    result = predict_flows(df, pipeline=pipeline, metadata=metadata, spec=spec)

    assert result.evaluation is None, "Evaluation must be None when no Label column exists"
    assert len(result.predictions_df) == 15, "Output rows must match input rows"

    # Verify output columns exist
    expected_cols = ["prob_attack", "pred_is_attack", "predicted_label", "risk_level"]
    for col in expected_cols:
        assert col in result.predictions_df.columns, f"Missing output column: {col}"

    probs = result.predictions_df["prob_attack"].dropna()
    assert (probs >= 0.0).all() and (probs <= 1.0).all(), "Probabilities must be within [0.0, 1.0]"
    assert result.summary["valid_flows_count"] == 15
    assert result.summary["invalid_rows_count"] == 0


def test_labeled_flow_inference(model_and_spec: Dict[str, Any]) -> None:
    """Test (b): Labeled CSV inference normalizes labels and populates evaluation dict."""
    spec = model_and_spec["spec"]
    pipeline = model_and_spec["pipeline"]
    metadata = model_and_spec["metadata"]
    feature_cols = model_and_spec["feature_columns"]

    df = make_synthetic_flow_df(feature_cols, n_rows=18, include_labels=True)

    result = predict_flows(df, pipeline=pipeline, metadata=metadata, spec=spec)

    assert result.evaluation is not None, "Evaluation must be populated when Label column exists"
    assert "binary_metrics" in result.evaluation
    assert "per_attack_recall" in result.evaluation

    # Check that dash was normalized in ground truth label
    norm_labels = result.predictions_df["ground_truth_label"].unique()
    assert "Web Attack - Brute Force" in norm_labels
    assert "Web Attack \x96 Brute Force" not in norm_labels

    bm = result.evaluation["binary_metrics"]
    assert "accuracy" in bm
    assert "f1" in bm
    assert "confusion_matrix" in bm


def test_corrupt_and_empty_rows_handling(model_and_spec: Dict[str, Any]) -> None:
    """Test (c): Corrupt and negative duration rows marked INVALID_ROW without shifting indices."""
    spec = model_and_spec["spec"]
    pipeline = model_and_spec["pipeline"]
    metadata = model_and_spec["metadata"]
    feature_cols = model_and_spec["feature_columns"]

    df = make_synthetic_flow_df(feature_cols, n_rows=10, include_labels=False)

    # Invalidate row 3: all feature columns NaN
    for col in feature_cols:
        df.loc[3, col] = np.nan

    # Invalidate row 7: negative Flow Duration
    df.loc[7, "Flow Duration"] = -100.0

    result = predict_flows(df, pipeline=pipeline, metadata=metadata, spec=spec)

    assert len(result.predictions_df) == 10, "Row count must remain 10 (no rows dropped)"
    assert result.summary["valid_flows_count"] == 8
    assert result.summary["invalid_rows_count"] == 2

    # Row 3 checks
    assert result.predictions_df.loc[3, "pred_is_attack"] == -1
    assert result.predictions_df.loc[3, "predicted_label"] == "INVALID_ROW"
    assert result.predictions_df.loc[3, "risk_level"] == "INVALID"
    assert np.isnan(result.predictions_df.loc[3, "prob_attack"])

    # Row 7 checks
    assert result.predictions_df.loc[7, "pred_is_attack"] == -1
    assert result.predictions_df.loc[7, "predicted_label"] == "INVALID_ROW"
    assert result.predictions_df.loc[7, "risk_level"] == "INVALID"

    # Valid rows checks
    assert result.predictions_df.loc[0, "pred_is_attack"] in (0, 1)


def test_missing_feature_columns_raises_descriptive_error(model_and_spec: Dict[str, Any]) -> None:
    """Test (d): Missing required feature columns raises ValueError naming the missing features."""
    spec = model_and_spec["spec"]
    pipeline = model_and_spec["pipeline"]
    metadata = model_and_spec["metadata"]
    feature_cols = model_and_spec["feature_columns"]

    df = make_synthetic_flow_df(feature_cols, n_rows=5)

    # Drop two columns
    drop_cols = ["Destination Port", "Packet Length Variance"]
    df_missing = df.drop(columns=drop_cols)

    with pytest.raises(ValueError) as exc_info:
        predict_flows(df_missing, pipeline=pipeline, metadata=metadata, spec=spec)

    err_msg = str(exc_info.value)
    assert "Destination Port" in err_msg
    assert "Packet Length Variance" in err_msg
    assert "missing" in err_msg.lower()


def test_threshold_override_and_monotonicity(model_and_spec: Dict[str, Any]) -> None:
    """Test (e): Threshold overrides update summary and satisfy attack count monotonicity."""
    spec = model_and_spec["spec"]
    pipeline = model_and_spec["pipeline"]
    metadata = model_and_spec["metadata"]
    feature_cols = model_and_spec["feature_columns"]

    df = make_synthetic_flow_df(feature_cols, n_rows=30, include_labels=False)

    # Low threshold: sensitive, more attacks
    res_low = predict_flows(df, pipeline=pipeline, metadata=metadata, spec=spec, threshold=0.10)
    assert res_low.summary["threshold_used"] == 0.10

    # High threshold: conservative, fewer attacks
    res_high = predict_flows(df, pipeline=pipeline, metadata=metadata, spec=spec, threshold=0.90)
    assert res_high.summary["threshold_used"] == 0.90

    # Monotonicity rule: attack count at 0.10 must be >= attack count at 0.90
    attacks_low = res_low.summary["predicted_attack_count"]
    attacks_high = res_high.summary["predicted_attack_count"]
    assert attacks_low >= attacks_high, (
        f"Attacks at th=0.10 ({attacks_low}) must be >= attacks at th=0.90 ({attacks_high})"
    )


def test_run_inference_on_file_roundtrip(tmp_path: Path, model_and_spec: Dict[str, Any]) -> None:
    """Test file-based inference execution and output CSV persistence."""
    feature_cols = model_and_spec["feature_columns"]
    df = make_synthetic_flow_df(feature_cols, n_rows=10, include_labels=True)

    input_csv = tmp_path / "test_input.csv"
    output_csv = tmp_path / "test_output.csv"

    df.to_csv(input_csv, index=False)

    result = run_inference_on_file(
        csv_path=input_csv,
        output_csv_path=output_csv,
        threshold=0.30,
    )

    assert output_csv.exists()
    assert output_csv.stat().st_size > 0
    assert result.summary["total_rows_uploaded"] == 10
    assert result.summary["threshold_used"] == 0.30

    # Verify loaded predictions match
    saved_df = pd.read_csv(output_csv)
    assert len(saved_df) == 10
    assert "predicted_label" in saved_df.columns
    assert "prob_attack" in saved_df.columns
