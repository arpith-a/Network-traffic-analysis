"""
tests/test_features.py
----------------------
Unit and contract tests for live-compatible feature selection,
correlation filtering, and live feature specifications (Phase 3).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from nta.config import get_path
from nta.features.selection import (
    LIVE_CANDIDATE_FEATURES,
    build_live_feature_contract,
    compute_correlation_filter,
    select_live_features,
)
from nta.models.pipeline import build_ids_pipeline


def test_compute_correlation_filter_detects_and_drops_redundant_pair() -> None:
    """
    Test (a): compute_correlation_filter drops one feature from a collinear
    pair (r >= 0.99) while preserving independent features and respecting importances.
    """
    rng = np.random.RandomState(42)
    n_rows = 200

    col_indep = rng.randn(n_rows).astype(np.float32)
    col_x = np.linspace(1.0, 100.0, n_rows, dtype=np.float32)
    # Perfectly correlated pair: col_y = 3 * col_x + 5
    col_y = (3.0 * col_x + 5.0).astype(np.float32)

    df = pd.DataFrame({
        "col_x": col_x,
        "col_y": col_y,
        "col_indep": col_indep,
    })

    # Case 1: Without importances (default fallback drops second column col_y)
    kept, dropped = compute_correlation_filter(
        X_train=df,
        candidate_cols=["col_x", "col_y", "col_indep"],
        threshold=0.95,
        feature_importances=None,
    )

    assert "col_indep" in kept
    assert len(kept) == 2
    assert len(dropped) == 1
    assert dropped[0]["correlation"] >= 0.99
    assert dropped[0]["feature_dropped"] == "col_y"
    assert dropped[0]["feature_kept"] == "col_x"

    # Case 2: With importances favoring col_y over col_x
    importances = {"col_x": 0.10, "col_y": 0.85, "col_indep": 0.50}
    kept_imp, dropped_imp = compute_correlation_filter(
        X_train=df,
        candidate_cols=["col_x", "col_y", "col_indep"],
        threshold=0.95,
        feature_importances=importances,
    )

    assert "col_indep" in kept_imp
    assert "col_y" in kept_imp
    assert "col_x" not in kept_imp
    assert dropped_imp[0]["feature_dropped"] == "col_x"
    assert dropped_imp[0]["feature_kept"] == "col_y"


def test_select_live_features_returns_bounded_deterministic_subset() -> None:
    """
    Test (b): select_live_features returns <= top_k unique features from candidate_cols
    with deterministic ordering when given a fixed random_state.
    """
    rng = np.random.RandomState(42)
    n_rows = 500
    candidate_cols = [f"feat_{i}" for i in range(12)]

    data = {c: rng.randn(n_rows).astype(np.float32) for c in candidate_cols}
    # Add strong signal to feat_0 and feat_1
    y = ((data["feat_0"] + data["feat_1"]) > 0).astype(int)
    df = pd.DataFrame(data)

    res_1 = select_live_features(
        X_train=df,
        y_train=y,
        candidate_cols=candidate_cols,
        corr_threshold=0.95,
        top_k=5,
        random_state=42,
        n_jobs=1,
    )

    res_2 = select_live_features(
        X_train=df,
        y_train=y,
        candidate_cols=candidate_cols,
        corr_threshold=0.95,
        top_k=5,
        random_state=42,
        n_jobs=1,
    )

    final_1 = res_1["final_features"]
    final_2 = res_2["final_features"]

    assert len(final_1) == 5
    assert all(f in candidate_cols for f in final_1)
    # Determinism across identical runs
    assert final_1 == final_2
    assert isinstance(res_1["dropped_correlated"], list)
    assert not res_1["importance_table"].empty


def test_build_live_feature_contract_contains_units_dtypes_formulas() -> None:
    """
    Test (c): build_live_feature_contract produces a valid dictionary
    documenting dtype, unit, direction, and formula for all requested features.
    """
    sample_features = [
        "Destination Port",
        "Flow Duration",
        "Average Packet Size",
        "Flow IAT Mean",
        "ACK Flag Count",
    ]

    contract = build_live_feature_contract(sample_features)

    assert contract["total_features"] == len(sample_features)
    assert contract["feature_order"] == sample_features
    assert "conventions" in contract
    assert "direction_rule" in contract["conventions"]
    assert "units" in contract["conventions"]

    for feat in sample_features:
        assert feat in contract["features"]
        spec = contract["features"][feat]
        assert spec["dtype"] == "float32"
        assert "unit" in spec and len(spec["unit"]) > 0
        assert "direction" in spec and len(spec["direction"]) > 0
        assert "formula" in spec and len(spec["formula"]) > 0


def test_live_feature_spec_and_pipeline_parity(tmp_path: Path) -> None:
    """
    Test (d): Verify live_feature_spec.json and rf_live_pipeline.joblib have
    matching feature columns and predict cleanly on synthetic float32 data.
    """
    models_dir = get_path("models_dir")
    live_model_path = models_dir / "rf_live_pipeline.joblib"
    live_spec_path = models_dir / "live_feature_spec.json"

    # If the production live model has already been trained, verify real artifacts
    if live_model_path.exists() and live_spec_path.exists():
        with open(live_spec_path, "r", encoding="utf-8") as f:
            spec = json.load(f)
        pipeline = joblib.load(live_model_path)

        spec_features = spec["feature_order"]
        pipe_features = getattr(pipeline, "feature_columns_", None)

        assert pipe_features is not None, "Pipeline is missing feature_columns_ attribute!"
        assert spec_features == pipe_features, "Spec features and pipeline features mismatch!"

        # Synthetic prediction test
        synth_data = {
            col: np.random.uniform(0.0, 100.0, size=20).astype(np.float32)
            for col in pipe_features
        }
        df_synth = pd.DataFrame(synth_data)
        probs = pipeline.predict_proba(df_synth)

        assert probs.shape == (20, 2)
        assert np.all(probs >= 0.0) and np.all(probs <= 1.0)
    else:
        # Otherwise verify synthetic pipeline + contract generation roundtrip in tmp_path
        features = ["Destination Port", "Flow Duration", "Average Packet Size"]
        contract = build_live_feature_contract(features)

        spec_file = tmp_path / "live_feature_spec.json"
        with open(spec_file, "w", encoding="utf-8") as f:
            json.dump(contract, f, indent=2)

        clf = RandomForestClassifier(n_estimators=5, random_state=42)
        pipe = build_ids_pipeline(estimator=clf, feature_columns=features)

        synth_train = pd.DataFrame({
            c: np.random.randn(50).astype(np.float32) for c in features
        })
        y_train = np.random.randint(0, 2, size=50)
        pipe.fit(synth_train, y_train)

        pipe_file = tmp_path / "rf_live_pipeline.joblib"
        joblib.dump(pipe, pipe_file)

        loaded_pipe = joblib.load(pipe_file)
        with open(spec_file, "r", encoding="utf-8") as f:
            loaded_spec = json.load(f)

        assert loaded_pipe.feature_columns_ == loaded_spec["feature_order"]
        synth_test = pd.DataFrame({
            c: np.random.randn(10).astype(np.float32) for c in features
        })
        preds = loaded_pipe.predict(synth_test)
        assert len(preds) == 10
