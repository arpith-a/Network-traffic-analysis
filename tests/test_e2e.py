"""
tests/test_e2e.py
-----------------
End-to-End (E2E) integration tests for the NTA Intrusion Detection System (MVP Step M7).

This module verifies cross-module consistency, edge-case safety, and prediction stability
across the entire pipeline (loader -> cleaner -> spec -> model pipeline -> analysis -> dashboard exports):
1. test_e2e_labeled_unlabeled_parity: Ensures prediction probabilities, binary verdicts,
   string labels, and risk levels are 100% identical whether a ground-truth Label column
   is present or stripped (simulating real-world unlabeled production feeds).
2. test_e2e_edge_case_and_csv_export_integrity: Tests pipeline resilience against corrupt/empty
   lines and negative durations, confirms invalid row isolation, and verifies that exported CSVs
   match API predictions and traffic analysis KPIs.
3. test_e2e_threshold_monotonicity: Verifies that sweeping the detection decision threshold
   (0.10 -> 0.25 -> 0.50 -> 0.75 -> 0.90) strictly decreases or preserves attack counts
   without altering total valid flow counts.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import pytest

from nta.analysis.traffic import analyze_traffic
from nta.config import get_path
from nta.dashboard.helpers import prepare_download_csv
from nta.data.loader import read_csv_robust
from nta.models.inference import predict_flows
from nta.models.pipeline import load_model_bundle
from nta.preprocess.spec import load_spec


@pytest.fixture(scope="module")
def app_bundle() -> Dict[str, Any]:
    """Load the trained model pipeline and preprocessing specification once for tests."""
    pipeline, metadata = load_model_bundle()
    spec_path = get_path("processed_data_dir") / "preprocess_spec.json"
    spec = load_spec(spec_path)
    return {
        "pipeline": pipeline,
        "metadata": metadata,
        "spec": spec,
    }


@pytest.fixture(scope="module")
def sample_csv_path() -> Path:
    """Path to the built-in unseen evaluation sample CSV."""
    sample_path = get_path("samples_dir") / "sample_unseen_flows.csv"
    assert sample_path.exists(), f"Sample file not found: {sample_path}"
    return sample_path


def test_e2e_labeled_unlabeled_parity(
    app_bundle: Dict[str, Any],
    sample_csv_path: Path,
) -> None:
    """
    Verify 100% numerical and categorical prediction parity between labeled and unlabeled data.

    In production, network traffic does not have ground-truth labels. The model must score
    unlabeled rows with exact numerical fidelity, while gracefully suppressing ground-truth
    metrics (evaluation is None) without leaking or crashing.
    """
    pipeline = app_bundle["pipeline"]
    spec = app_bundle["spec"]

    # 1. Read labeled sample flows
    labeled_df = read_csv_robust(sample_csv_path, nrows=500)
    label_col = [c for c in labeled_df.columns if c.strip() == "Label"][0]

    # 2. Create an unlabeled replica by removing the Label column
    unlabeled_df = labeled_df.drop(columns=[label_col])

    # 3. Predict on labeled DataFrame
    res_labeled = predict_flows(
        labeled_df,
        pipeline=pipeline,
        spec=spec,
        threshold=0.50,
    )

    # 4. Predict on unlabeled replica
    res_unlabeled = predict_flows(
        unlabeled_df,
        pipeline=pipeline,
        spec=spec,
        threshold=0.50,
    )

    # 5. Verify ground-truth metric presence / absence
    assert res_labeled["evaluation"] is not None, "Labeled data must yield evaluation metrics"
    assert res_unlabeled["evaluation"] is None, "Unlabeled data must yield evaluation=None (no leakage)"

    # 6. Verify exact parity of predictions, probabilities, and risk levels
    preds_lab = res_labeled["predictions_df"]
    preds_unlab = res_unlabeled["predictions_df"]

    assert len(preds_lab) == len(preds_unlab) == 500

    np.testing.assert_allclose(
        preds_lab["prob_attack"].to_numpy(),
        preds_unlab["prob_attack"].to_numpy(),
        atol=1e-6,
        err_msg="Attack probabilities differ between labeled and unlabeled runs",
    )

    assert (preds_lab["pred_is_attack"] == preds_unlab["pred_is_attack"]).all(), (
        "Binary predictions differ between labeled and unlabeled runs"
    )
    assert (preds_lab["predicted_label"] == preds_unlab["predicted_label"]).all(), (
        "Predicted string labels differ between labeled and unlabeled runs"
    )
    assert (preds_lab["risk_level"] == preds_unlab["risk_level"]).all(), (
        "Risk level classifications differ between labeled and unlabeled runs"
    )


def test_e2e_edge_case_and_csv_export_integrity(
    app_bundle: Dict[str, Any],
    sample_csv_path: Path,
    tmp_path: Path,
) -> None:
    """
    Verify pipeline resilience against corrupt rows and confirm CSV export round-trip fidelity.

    Tests that:
    1. Empty comma lines and negative Flow Durations are quarantined into INVALID_ROW status.
    2. The traffic analysis module strictly ignores INVALID_ROW rows when aggregating KPIs.
    3. The exported CSV contains all rows and can be parsed back into pandas with identical values.
    """
    pipeline = app_bundle["pipeline"]
    spec = app_bundle["spec"]

    # Read 30 clean rows from sample
    base_df = read_csv_robust(sample_csv_path, nrows=30)
    edge_csv_path = tmp_path / "edge_cases.csv"
    base_df.to_csv(edge_csv_path, index=False)

    # Append edge-case lines directly to the CSV file
    with open(edge_csv_path, "a", encoding="utf-8") as f:
        # All-empty comma row
        f.write(",,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,\n")
        # Row with negative duration
        corrupt_row = ["0"] * len(base_df.columns)
        duration_idx = [i for i, c in enumerate(base_df.columns) if c.strip() == "Flow Duration"][0]
        corrupt_row[duration_idx] = "-9999"
        f.write(",".join(corrupt_row) + "\n")

    # Read back contaminated DataFrame
    contaminated_df = read_csv_robust(edge_csv_path)

    # Run inference on the contaminated DataFrame
    res = predict_flows(
        contaminated_df,
        pipeline=pipeline,
        spec=spec,
        threshold=0.50,
    )

    summary = res["summary"]
    preds_df = res["predictions_df"]

    # Total rows = 30 base + 2 corrupt = 32
    assert summary["total_rows_uploaded"] == 32
    assert summary["invalid_rows_count"] == 2
    assert summary["valid_flows_count"] == 30

    # Ensure invalid rows carry status INVALID_ROW and NaN prob_attack
    invalid_mask = preds_df["predicted_label"] == "INVALID_ROW"
    assert invalid_mask.sum() == 2
    assert preds_df.loc[invalid_mask, "prob_attack"].isna().all()

    # Run traffic analysis on the contaminated output
    traffic_summary = analyze_traffic(preds_df)
    assert traffic_summary["kpis"]["total_valid_flows"] == 30
    assert traffic_summary["kpis"]["invalid_rows"] == 2

    # Verify CSV export round-trip
    csv_bytes = prepare_download_csv(preds_df)
    exported_df = pd.read_csv(io.BytesIO(csv_bytes))
    assert len(exported_df) == 32

    # Check that valid flow probabilities round-trip identically
    valid_orig = preds_df.loc[~invalid_mask, "prob_attack"].to_numpy()
    valid_exported = exported_df.loc[~invalid_mask, "prob_attack"].to_numpy()
    np.testing.assert_allclose(valid_orig, valid_exported, atol=1e-6)


def test_e2e_threshold_monotonicity(
    app_bundle: Dict[str, Any],
    sample_csv_path: Path,
) -> None:
    """
    Verify that increasing detection thresholds monotonically decreases (or maintains) attack counts.

    When the confidence threshold increases from liberal (0.10) to conservative (0.90),
    the model requires higher certainty to declare an attack. Therefore:
    - Attack count must never increase.
    - Benign count must never decrease.
    - Valid flow count must remain constant.
    """
    pipeline = app_bundle["pipeline"]
    spec = app_bundle["spec"]

    raw_df = read_csv_robust(sample_csv_path, nrows=1000)
    thresholds = [0.10, 0.25, 0.50, 0.75, 0.90]
    attack_counts: list[int] = []
    benign_counts: list[int] = []
    valid_counts: list[int] = []

    for th in thresholds:
        res = predict_flows(
            raw_df,
            pipeline=pipeline,
            spec=spec,
            threshold=th,
        )
        summary = res["summary"]
        attack_counts.append(summary["predicted_attack_count"])
        benign_counts.append(summary["predicted_benign_count"])
        valid_counts.append(summary["valid_flows_count"])

    # 1. Total valid flows must be identical across all thresholds
    assert len(set(valid_counts)) == 1, "Valid flow count changed across threshold sweeps"

    # 2. Attack counts must be monotonically non-increasing
    for i in range(len(attack_counts) - 1):
        assert attack_counts[i] >= attack_counts[i + 1], (
            f"Attack count increased when threshold rose from {thresholds[i]} ({attack_counts[i]}) "
            f"to {thresholds[i+1]} ({attack_counts[i+1]})"
        )

    # 3. Benign counts must be monotonically non-decreasing
    for i in range(len(benign_counts) - 1):
        assert benign_counts[i] <= benign_counts[i + 1], (
            f"Benign count decreased when threshold rose from {thresholds[i]} ({benign_counts[i]}) "
            f"to {thresholds[i+1]} ({benign_counts[i+1]})"
        )
