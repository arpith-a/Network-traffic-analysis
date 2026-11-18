"""
tests/test_models.py
--------------------
Unit tests for model pipeline construction, leakage-free median imputation,
evaluation metrics, and model bundle serialization.

All tests operate strictly on synthetic in-memory DataFrames and tmp_path.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import pytest
from sklearn.tree import DecisionTreeClassifier

from nta.models.evaluate import (
    compute_binary_metrics,
    compute_per_attack_recall,
    measure_inference_latency,
    tune_threshold_on_val,
)
from nta.models.pipeline import (
    build_ids_pipeline,
    load_model_bundle,
    save_model_bundle,
)


@pytest.fixture
def synthetic_data() -> Dict[str, Any]:
    """Generate synthetic train/test data with injected NaNs and multi-class labels."""
    np.random.seed(42)
    n_train = 200
    n_test = 50
    n_features = 5
    feature_names = [f"feat_{i}" for i in range(n_features)]

    # Generate train data
    X_train_raw = np.random.randn(n_train, n_features).astype(np.float32)
    # Inject known medians: make column 0 have known median 10.0
    X_train_raw[:100, 0] = 5.0
    X_train_raw[100:, 0] = 15.0  # median = 10.0
    # Inject NaNs into column 1
    X_train_raw[10:20, 1] = np.nan
    y_train = (X_train_raw[:, 0] > 10.0).astype(int)

    # Generate test data with completely different values (e.g. median = 100.0)
    X_test_raw = np.random.randn(n_test, n_features).astype(np.float32) + 100.0
    X_test_raw[5:10, 1] = np.nan
    y_test = np.ones(n_test, dtype=int)

    X_train = pd.DataFrame(X_train_raw, columns=feature_names)
    X_test = pd.DataFrame(X_test_raw, columns=feature_names)

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_test": X_test,
        "y_test": y_test,
        "feature_names": feature_names,
    }


def test_build_ids_pipeline_fits_and_predicts_with_nans(synthetic_data: Dict[str, Any]) -> None:
    """Test (a): pipeline fits on NaN-containing train data and predicts on NaN test data."""
    X_train = synthetic_data["X_train"]
    y_train = synthetic_data["y_train"]
    X_test = synthetic_data["X_test"]

    clf = DecisionTreeClassifier(max_depth=3, random_state=42)
    pipeline = build_ids_pipeline(clf, feature_columns=synthetic_data["feature_names"])

    # Fit pipeline
    pipeline.fit(X_train, y_train)

    # Predict on test data containing NaNs
    preds = pipeline.predict(X_test)
    probs = pipeline.predict_proba(X_test)

    assert len(preds) == len(X_test), "Prediction output length must match input test rows"
    assert probs.shape == (len(X_test), 2), "Probability matrix must have 2 columns for binary classification"
    assert not np.isnan(preds).any(), "Predictions must not contain NaNs"
    assert not np.isnan(probs).any(), "Probabilities must not contain NaNs"


def test_no_leakage_imputer_medians_from_train_only(synthetic_data: Dict[str, Any]) -> None:
    """Test (b): verify SimpleImputer statistics_ match train set medians, not test set."""
    X_train = synthetic_data["X_train"]
    y_train = synthetic_data["y_train"]
    X_test = synthetic_data["X_test"]

    clf = DecisionTreeClassifier(max_depth=3, random_state=42)
    pipeline = build_ids_pipeline(clf)
    pipeline.fit(X_train, y_train)

    imputer = pipeline.named_steps["imputer"]
    imputer_medians = imputer.statistics_

    # Compute expected training medians
    expected_train_medians = np.nanmedian(X_train.to_numpy(), axis=0)
    test_medians = np.nanmedian(X_test.to_numpy(), axis=0)

    # Imputer statistics must strictly match train medians
    np.testing.assert_allclose(
        imputer_medians,
        expected_train_medians,
        rtol=1e-5,
        err_msg="Imputer statistics must match training set medians exactly",
    )

    # Imputer statistics must NOT match test set medians
    assert not np.allclose(imputer_medians, test_medians), (
        "Imputer statistics must not be influenced by test set (leakage check)"
    )


def test_evaluation_metrics_and_per_attack_recall() -> None:
    """Test (c): compute_binary_metrics and compute_per_attack_recall return exact counts."""
    # Crafted scenario: 10 flows (6 Benign, 4 Attacks)
    y_true = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1])
    y_pred = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 0])
    y_prob = np.array([0.1, 0.2, 0.2, 0.3, 0.7, 0.8, 0.9, 0.95, 0.6, 0.4])

    metrics = compute_binary_metrics(y_true, y_pred, y_prob)

    # TN=4, FP=2, FN=1, TP=3
    assert metrics["confusion_matrix"]["tn"] == 4
    assert metrics["confusion_matrix"]["fp"] == 2
    assert metrics["confusion_matrix"]["fn"] == 1
    assert metrics["confusion_matrix"]["tp"] == 3

    assert metrics["accuracy"] == 7 / 10
    assert metrics["precision"] == 3 / 5  # TP / (TP + FP) = 3 / 5 = 0.60
    assert metrics["recall"] == 3 / 4     # TP / (TP + FN) = 3 / 4 = 0.75
    assert metrics["false_positive_rate"] == 2 / 6  # FP / (FP + TN) = 2 / 6 = 0.3333...
    assert metrics["roc_auc"] is not None
    assert metrics["pr_auc"] is not None

    # Multi-class attack breakdown
    labels = [
        "BENIGN", "BENIGN", "BENIGN", "BENIGN", "BENIGN", "BENIGN",
        "DDoS", "DDoS",
        "PortScan", "PortScan",
    ]
    attack_report = compute_per_attack_recall(labels, y_pred, benign_label="BENIGN")

    # BENIGN: 6 total, 2 false alarms, 4 correct -> Detection Rate (Specificity) = 66.67%
    benign_row = attack_report.loc["BENIGN"]
    assert benign_row["Total Flows"] == 6
    assert benign_row["Detected as Attack"] == 2
    assert benign_row["Missed / Benign"] == 4

    # DDoS: 2 total, y_pred=[1, 1] -> 2 detected, 0 missed, Recall=100.0%
    ddos_row = attack_report.loc["DDoS"]
    assert ddos_row["Total Flows"] == 2
    assert ddos_row["Detected as Attack"] == 2
    assert ddos_row["Missed / Benign"] == 0
    assert ddos_row["Detection Rate (%)"] == 100.0

    # PortScan: 2 total, y_pred=[1, 0] -> 1 detected, 1 missed, Recall=50.0%
    portscan_row = attack_report.loc["PortScan"]
    assert portscan_row["Total Flows"] == 2
    assert portscan_row["Detected as Attack"] == 1
    assert portscan_row["Missed / Benign"] == 1
    assert portscan_row["Detection Rate (%)"] == 50.0


def test_save_and_load_model_bundle_roundtrip(tmp_path: Path, synthetic_data: Dict[str, Any]) -> None:
    """Test (d): save_model_bundle and load_model_bundle preserve pipeline and predictions."""
    X_train = synthetic_data["X_train"]
    y_train = synthetic_data["y_train"]
    X_test = synthetic_data["X_test"]

    clf = DecisionTreeClassifier(max_depth=3, random_state=42)
    pipeline = build_ids_pipeline(clf, feature_columns=synthetic_data["feature_names"])
    pipeline.fit(X_train, y_train)

    original_preds = pipeline.predict(X_test)
    original_probs = pipeline.predict_proba(X_test)

    metadata = {
        "model_name": "test_dt",
        "target_name": "is_attack",
        "feature_columns": synthetic_data["feature_names"],
        "hyperparams": {"max_depth": 3},
        "test_metrics": {"f1": 0.88},
    }

    model_file, meta_file = save_model_bundle(pipeline, metadata, model_dir=tmp_path)
    assert model_file.exists()
    assert meta_file.exists()

    loaded_pipeline, loaded_metadata = load_model_bundle(model_dir=tmp_path)

    loaded_preds = loaded_pipeline.predict(X_test)
    loaded_probs = loaded_pipeline.predict_proba(X_test)

    # Verify identical predictions
    np.testing.assert_array_equal(original_preds, loaded_preds)
    np.testing.assert_allclose(original_probs, loaded_probs, rtol=1e-6)

    # Verify metadata fields preserved
    assert loaded_metadata["model_name"] == "test_dt"
    assert loaded_metadata["target_name"] == "is_attack"
    assert loaded_metadata["test_metrics"]["f1"] == 0.88
    assert "library_versions" in loaded_metadata


def test_measure_latency_and_threshold_tuning() -> None:
    """Test inference latency measurement and threshold calibration routines."""
    y_val = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.3, 0.7, 0.4, 0.6, 0.8, 0.9])

    tuning = tune_threshold_on_val(y_val, y_prob, min_threshold=0.30, max_threshold=0.70, step=0.10)
    assert "optimal_threshold" in tuning
    assert "optimal_f1" in tuning
    assert "default_metrics" in tuning
    assert "threshold_sweep" in tuning
    assert len(tuning["threshold_sweep"]) > 0

    # Latency check on dummy pipeline
    X_dummy = pd.DataFrame(np.random.randn(100, 3).astype(np.float32))
    clf = DecisionTreeClassifier(max_depth=2, random_state=42)
    pipe = build_ids_pipeline(clf)
    pipe.fit(X_dummy, np.random.randint(0, 2, 100))

    lat = measure_inference_latency(pipe, X_dummy, n_runs=2)
    assert lat["sample_size"] == 100
    assert lat["us_per_flow"] > 0
    assert lat["flows_per_second"] > 0
