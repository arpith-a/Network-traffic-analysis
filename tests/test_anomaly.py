"""
tests/test_anomaly.py
---------------------
Unit and calibration tests for the unsupervised Isolation Forest
anomaly detection module and threshold calibration (Phase 4).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from nta.config import get_path
from nta.models.anomaly import (
    build_iforest_pipeline,
    calibrate_anomaly_threshold,
    compute_anomaly_scores,
    load_anomaly_bundle,
    save_anomaly_bundle,
)


def test_iforest_pipeline_handles_nans_and_separates_outliers() -> None:
    """
    Test (a): build_iforest_pipeline fits on data containing NaNs and
    compute_anomaly_scores assigns strictly higher anomaly scores to outliers than normal rows.
    """
    rng = np.random.RandomState(42)
    cols = [f"feat_{i}" for i in range(5)]

    # Clustered normal rows around 0.0
    normal_data = rng.normal(0.0, 1.0, size=(200, 5)).astype(np.float32)
    # Inject scattered NaNs (to test SimpleImputer handling)
    normal_data[0, 1] = np.nan
    normal_data[15, 3] = np.nan
    df_normal = pd.DataFrame(normal_data, columns=cols)

    # Distant outliers around +15.0
    outlier_data = rng.normal(15.0, 1.0, size=(25, 5)).astype(np.float32)
    df_outliers = pd.DataFrame(outlier_data, columns=cols)

    pipe = build_iforest_pipeline(
        n_estimators=30,
        max_samples=64,
        random_state=42,
        n_jobs=1,
        feature_columns=cols,
    )

    # Fit strictly on normal data
    pipe.fit(df_normal)

    scores_normal = compute_anomaly_scores(pipe, df_normal)
    scores_outliers = compute_anomaly_scores(pipe, df_outliers)

    # Assert no NaNs in computed scores
    assert not np.any(np.isnan(scores_normal))
    assert not np.any(np.isnan(scores_outliers))

    # Anomaly scores on outliers must be strictly higher on average
    assert np.mean(scores_outliers) > np.mean(scores_normal)
    # More than 90% of outliers should have higher score than normal median
    median_normal = np.median(scores_normal)
    assert np.mean(scores_outliers > median_normal) >= 0.90


def test_calibrate_anomaly_threshold_accuracy() -> None:
    """
    Test (b): calibrate_anomaly_threshold produces valid thresholds where the
    FPR-calibrated threshold satisfies the target benign false alarm rate.
    """
    rng = np.random.RandomState(42)
    n_benign = 1000
    n_attack = 200

    # Synthetic scores: normal around 0.35, attack around 0.70
    benign_scores = rng.normal(0.35, 0.05, size=n_benign).astype(float)
    attack_scores = rng.normal(0.70, 0.05, size=n_attack).astype(float)

    y_val = np.array([0] * n_benign + [1] * n_attack)
    val_scores = np.concatenate([benign_scores, attack_scores])

    target_fpr = 0.05
    calib = calibrate_anomaly_threshold(
        y_val=y_val,
        val_scores=val_scores,
        target_fpr=target_fpr,
        n_quantiles=30,
    )

    assert "fpr_calibrated_threshold" in calib
    assert "f1_optimal_threshold" in calib

    fpr_th = calib["fpr_calibrated_threshold"]
    fpr_metrics = calib["fpr_metrics"]

    # Benign validation FPR must be close to target_fpr (within ± 0.02)
    actual_benign_fpr = fpr_metrics["false_positive_rate"]
    assert abs(actual_benign_fpr - target_fpr) <= 0.02

    # F1 optimal metrics must yield high F1 on this well-separated distribution
    f1_metrics = calib["f1_optimal_metrics"]
    assert f1_metrics["f1"] >= 0.85
    assert f1_metrics["precision"] >= 0.85


def test_save_and_load_anomaly_bundle_roundtrip(tmp_path: Path) -> None:
    """
    Test (c): save_anomaly_bundle and load_anomaly_bundle persist and reload
    the pipeline and metadata, producing identical predictions before and after.
    """
    cols = ["col_a", "col_b", "col_c"]
    X = pd.DataFrame(np.random.RandomState(42).randn(60, 3).astype(np.float32), columns=cols)
    pipe = build_iforest_pipeline(n_estimators=15, max_samples=32, random_state=42, feature_columns=cols)
    pipe.fit(X)

    metadata = {
        "model_name": "test_iforest",
        "threshold": 0.55,
        "feature_columns": cols,
    }

    model_path, meta_path = save_anomaly_bundle(
        pipeline=pipe,
        metadata=metadata,
        model_dir=tmp_path,
        filename="test_iforest.joblib",
        metadata_filename="test_iforest.json",
    )

    assert model_path.exists()
    assert meta_path.exists()

    loaded_pipe, loaded_meta = load_anomaly_bundle(
        model_dir=tmp_path,
        filename="test_iforest.joblib",
        metadata_filename="test_iforest.json",
    )

    assert loaded_meta["model_name"] == "test_iforest"
    assert loaded_meta["threshold"] == 0.55
    assert loaded_pipe.feature_columns_ == cols

    scores_orig = compute_anomaly_scores(pipe, X)
    scores_loaded = compute_anomaly_scores(loaded_pipe, X)

    np.testing.assert_allclose(scores_orig, scores_loaded, rtol=1e-5)


def test_production_anomaly_model_if_exists() -> None:
    """
    Test (d): Verify production iforest_live_pipeline.joblib and live_feature_spec.json
    score synthetic 20-feature inputs cleanly when present.
    """
    models_dir = get_path("models_dir")
    model_path = models_dir / "iforest_live_pipeline.joblib"
    spec_path = models_dir / "live_feature_spec.json"

    if model_path.exists() and spec_path.exists():
        with open(spec_path, "r", encoding="utf-8") as f:
            spec = json.load(f)
        feature_cols = spec["feature_order"]

        loaded_pipe, meta = load_anomaly_bundle(model_dir=models_dir)
        assert len(feature_cols) == 20

        # Create synthetic test rows
        synth_df = pd.DataFrame({
            c: np.random.uniform(0.0, 100.0, size=15).astype(np.float32)
            for c in feature_cols
        })

        scores = compute_anomaly_scores(loaded_pipe, synth_df)
        assert len(scores) == 15
        assert not np.any(np.isnan(scores))
