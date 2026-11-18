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



def test_e2e_single_class_benign_evaluation(
    app_bundle: Dict[str, Any],
) -> None:
    """
    Verify that predict_flows does NOT crash when ground-truth labels are 100% BENIGN.

    This simulates uploading Monday-WorkingHours.pcap_ISCX.csv (which contains zero
    attacks). The critical guard is in compute_binary_metrics: roc_auc_score and
    average_precision_score raise ValueError when y_true has only one class. The
    system must return roc_auc=None and pr_auc=None gracefully.
    """
    pipeline = app_bundle["pipeline"]
    spec = app_bundle["spec"]

    # Build a small synthetic all-benign DataFrame with the required feature columns
    feature_cols = spec["feature_columns"]
    n_rows = 50
    rng = np.random.RandomState(42)
    data = {col: rng.rand(n_rows).astype("float32") for col in feature_cols}
    # Add a Label column that is 100% BENIGN
    data["Label"] = "BENIGN"
    df_benign = pd.DataFrame(data)

    res = predict_flows(df_benign, pipeline=pipeline, spec=spec, threshold=0.50)

    # Must not crash — evaluation must exist since Label column was provided
    assert res["evaluation"] is not None, "Evaluation should be populated for labeled data"

    bm = res["evaluation"]["binary_metrics"]

    # ROC-AUC and PR-AUC must be None (not a crash) for single-class y_true
    assert bm["roc_auc"] is None, "roc_auc must be None for single-class ground truth"
    assert bm["pr_auc"] is None, "pr_auc must be None for single-class ground truth"

    # Accuracy must be meaningful (all correctly classified as benign or some false alarms)
    assert 0.0 <= bm["accuracy"] <= 1.0

    # Confusion matrix values must be non-negative integers
    cm = bm["confusion_matrix"]
    assert cm["tn"] + cm["fp"] == n_rows, "All rows should be counted in TN + FP"
    assert cm["fn"] == 0 and cm["tp"] == 0, "No true attacks exist"


def test_e2e_empty_filter_returns_gracefully(
    app_bundle: Dict[str, Any],
    sample_csv_path: Path,
) -> None:
    """
    Verify that filter_predictions_df returns an empty DataFrame (not crash)
    when filter criteria match zero rows, and that prepare_download_csv handles it.
    """
    from nta.dashboard.helpers import filter_predictions_df

    pipeline = app_bundle["pipeline"]
    spec = app_bundle["spec"]

    raw_df = read_csv_robust(sample_csv_path, nrows=100)
    res = predict_flows(raw_df, pipeline=pipeline, spec=spec, threshold=0.50)
    preds_df = res["predictions_df"]

    # Filter with an impossible Source IP query
    filtered = filter_predictions_df(
        preds_df,
        source_ip_query="999.999.999.999",
    )

    assert isinstance(filtered, pd.DataFrame)
    assert len(filtered) == 0, "No flows should match an impossible IP"

    # prepare_download_csv must handle empty DataFrame without crash
    csv_bytes = prepare_download_csv(filtered)
    assert isinstance(csv_bytes, bytes)
    assert len(csv_bytes) > 0, "Even empty DataFrame should produce header-only CSV bytes"

    # Round-trip parse should give 0 rows
    parsed_back = pd.read_csv(io.BytesIO(csv_bytes))
    assert len(parsed_back) == 0


def test_e2e_buffer_reuse_across_threshold_changes(
    app_bundle: Dict[str, Any],
    sample_csv_path: Path,
) -> None:
    """
    Verify that the same raw DataFrame can be scored multiple times at different
    thresholds (simulating Streamlit slider reruns) without buffer exhaustion
    or stale-state errors.
    """
    pipeline = app_bundle["pipeline"]
    spec = app_bundle["spec"]

    # Read once, predict multiple times (simulating Streamlit caching + slider changes)
    raw_df = read_csv_robust(sample_csv_path, nrows=200)

    results = []
    for th in [0.10, 0.25, 0.50, 0.75]:
        res = predict_flows(raw_df, pipeline=pipeline, spec=spec, threshold=th)
        results.append(res)

    # All results must have the same row count
    row_counts = [len(r["predictions_df"]) for r in results]
    assert len(set(row_counts)) == 1, "Row count must not change across threshold reruns"

    # Probabilities must be identical across all runs (threshold only changes the label)
    probs_first = results[0]["predictions_df"]["prob_attack"].to_numpy()
    for r in results[1:]:
        np.testing.assert_allclose(
            probs_first,
            r["predictions_df"]["prob_attack"].to_numpy(),
            atol=1e-9,
            err_msg="Probabilities changed between threshold reruns — buffer corruption!",
        )
