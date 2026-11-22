"""
src/nta/models/inference.py
---------------------------
Production inference module for the Network Traffic Analyzer (NTA).

This module provides end-to-end classification for uploaded CIC-IDS2017 network
flow CSV files (both unlabeled and labeled):
1. Validates schema against the persisted preprocessing specification.
2. Identifies and isolates corrupt or empty rows (such as all-NaN trailing comma lines
   or negative Flow Duration flows) without crashing or shifting row indices.
3. Generates attack probabilities and binary predictions using the production
   Random Forest pipeline with validation-tuned decision thresholds.
4. Categorizes flows into human-readable risk levels (BENIGN, LOW, MEDIUM, HIGH).
5. Produces comprehensive summary statistics and, when ground truth labels are
   present, computes full binary metrics and per-attack detection rates.

This module serves both the CLI predictor (scripts/predict.py) and the interactive
Streamlit dashboard.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from nta.config import get_path
from nta.data.loader import read_csv_robust
from nta.logger import get_logger
from nta.models.evaluate import (
    compute_binary_metrics,
    compute_per_attack_recall,
)
from nta.models.pipeline import load_model_bundle
from nta.preprocess.cleaning import (
    IDENTIFIER_COLUMNS,
    add_is_attack,
    clean_column_names,
    normalize_labels,
    parse_timestamps,
    prepare_features_for_inference,
    standardize_flows,
)
from nta.preprocess.spec import load_spec

logger = get_logger("nta.models.inference")


@dataclass
class InferenceResult:
    """Structured container for model inference outputs."""

    predictions_df: pd.DataFrame
    summary: Dict[str, Any]
    evaluation: Optional[Dict[str, Any]] = None

    def __getitem__(self, key: str) -> Any:
        """Provide dictionary-like access for backwards compatibility."""
        if hasattr(self, key):
            return getattr(self, key)
        raise KeyError(f"InferenceResult has no attribute or key '{key}'")

    def get(self, key: str, default: Any = None) -> Any:
        """Dictionary-like get method."""
        return getattr(self, key, default)


def validate_and_prepare_upload(
    df_raw: pd.DataFrame,
    spec: Dict[str, Any],
) -> Tuple[pd.Series, pd.DataFrame, pd.DataFrame]:
    """
    Validate and extract features and metadata from an uploaded raw DataFrame.

    Detects completely empty/corrupt rows (all feature columns NaN) and invalid
    negative Flow Duration rows. Returns a boolean `valid_mask` so downstream
    prediction can score valid flows while maintaining 1-to-1 row alignment with
    the original uploaded file.

    Args:
        df_raw: Raw DataFrame as uploaded by the user.
        spec: Preprocessing specification dictionary loaded from preprocess_spec.json.

    Returns:
        Tuple of:
          - valid_mask: Boolean Series (True for valid flows, False for corrupt rows).
          - X: float32 DataFrame in exact spec feature order.
          - meta: DataFrame with identifiers, timestamp, flow coordinates, and optional ground truth.

    Raises:
        ValueError: If required feature columns from spec are missing.
    """
    # Standardize column headers and types
    df_std, _ = standardize_flows(df_raw)
    feature_columns: List[str] = spec.get("feature_columns", [])

    # Check for missing feature columns
    missing_features = [col for col in feature_columns if col not in df_std.columns]
    if missing_features:
        raise ValueError(
            f"Uploaded data is missing {len(missing_features)} required feature columns: "
            f"{missing_features}"
        )

    if df_raw.empty:
        valid_mask = pd.Series(dtype=bool, index=df_raw.index)
        X = pd.DataFrame(columns=feature_columns, dtype="float32", index=df_raw.index)
        meta = pd.DataFrame(index=df_raw.index)
        for col in IDENTIFIER_COLUMNS:
            if col in df_std.columns:
                meta[col] = df_std[col]
        for coord in ["Destination Port", "Protocol"]:
            if coord in df_std.columns and coord not in meta.columns:
                meta[coord] = df_std[coord]
        if "Label" in df_std.columns:
            meta["ground_truth_label"] = pd.Series(dtype=str, index=df_raw.index)
            meta["ground_truth_is_attack"] = pd.Series(dtype=int, index=df_raw.index)
        return valid_mask, X, meta

    # Extract X strictly in spec feature ordering as float32
    X = df_std[feature_columns].astype("float32")

    # Detect corrupt/empty rows:
    # 1. All features are NaN (e.g., trailing comma lines in raw CSVs)
    all_nan_mask = X.isna().all(axis=1)

    # 2. Flow Duration < 0 (known 32-bit counter roll-over bug in CICFlowMeter)
    if "Flow Duration" in X.columns:
        neg_duration_mask = (X["Flow Duration"] < 0) & X["Flow Duration"].notna()
    else:
        neg_duration_mask = pd.Series(False, index=X.index)

    invalid_mask = all_nan_mask | neg_duration_mask
    valid_mask = ~invalid_mask

    # Extract metadata columns (identifiers + flow coordinates)
    meta = pd.DataFrame(index=df_std.index)

    # 1. Standard identifiers
    for col in IDENTIFIER_COLUMNS:
        if col in df_std.columns:
            if col == "Timestamp":
                fmts = spec.get("timestamp_rule", {}).get("formats", ["%d/%m/%Y %H:%M:%S", "%d/%m/%Y %H:%M"])
                threshold = spec.get("timestamp_rule", {}).get("pm_hour_threshold", 8)
                parsed_ts, _ = parse_timestamps(df_std["Timestamp"], formats=fmts, pm_hour_threshold=threshold)
                meta["Timestamp"] = parsed_ts
            else:
                meta[col] = df_std[col]

    # 2. Flow coordinates for user context
    for coord in ["Destination Port", "Protocol"]:
        if coord in df_std.columns and coord not in meta.columns:
            meta[coord] = df_std[coord]

    # 3. Ground-truth labels if present in uploaded file
    if "Label" in df_std.columns:
        norm_labels = normalize_labels(df_std["Label"])
        meta["ground_truth_label"] = norm_labels
        meta["ground_truth_is_attack"] = add_is_attack(norm_labels)

    return valid_mask, X, meta


def _assign_risk_level(prob: float, threshold: float) -> str:
    """Categorize prediction probability into a human-readable risk tier."""
    if np.isnan(prob):
        return "INVALID"
    if prob < threshold:
        return "BENIGN"
    if prob < 0.50:
        return "LOW"
    if prob < 0.80:
        return "MEDIUM"
    return "HIGH"


def predict_flows(
    df_raw: pd.DataFrame,
    pipeline: Optional[Any] = None,
    metadata: Optional[Dict[str, Any]] = None,
    spec: Optional[Dict[str, Any]] = None,
    threshold: Optional[float] = None,
) -> InferenceResult:
    """
    Score arbitrary network flows using the production Random Forest pipeline.

    Handles both labeled and unlabeled CSV uploads, invalid rows, and custom
    probability thresholds.

    Args:
        df_raw: Raw uploaded flow DataFrame.
        pipeline: Trained scikit-learn pipeline (loaded from disk if None).
        metadata: Model metadata dictionary (loaded from disk if None).
        spec: Preprocessing specification dictionary (loaded from disk if None).
        threshold: Decision threshold for attack classification (defaults to
                   metadata['decision_threshold'] or 0.25).

    Returns:
        InferenceResult containing predictions DataFrame, summary statistics,
        and optional ground-truth evaluation metrics.
    """
    # Load model bundle if not provided
    if pipeline is None or metadata is None:
        pipeline, metadata = load_model_bundle()

    # Load specification if not provided
    if spec is None:
        spec_path = get_path("processed_data_dir") / "preprocess_spec.json"
        spec = load_spec(spec_path)

    # Determine decision threshold
    if threshold is None:
        threshold = float(metadata.get("decision_threshold", 0.25))
    else:
        threshold = float(threshold)

    # Validate schema and separate valid flows
    valid_mask, X, meta = validate_and_prepare_upload(df_raw, spec)

    total_rows = len(df_raw)
    valid_count = int(valid_mask.sum())
    invalid_count = total_rows - valid_count

    # Pre-allocate prediction arrays (maintains 1-to-1 row index alignment)
    prob_attack = np.full(total_rows, np.nan, dtype=float)
    pred_is_attack = np.full(total_rows, -1, dtype=int)
    predicted_label = pd.Series(["INVALID_ROW"] * total_rows, index=df_raw.index, dtype=object)
    risk_level = pd.Series(["INVALID"] * total_rows, index=df_raw.index, dtype=object)

    t0 = time.perf_counter()

    if valid_count > 0:
        X_valid = X.loc[valid_mask]
        probs_valid = pipeline.predict_proba(X_valid)[:, 1]
        preds_valid = (probs_valid >= threshold).astype(int)

        # Place back into full array
        prob_attack[valid_mask.to_numpy()] = probs_valid
        pred_is_attack[valid_mask.to_numpy()] = preds_valid
        predicted_label.loc[valid_mask] = np.where(preds_valid == 1, "ATTACK", "BENIGN")

        # Assign risk tier
        risk_level.loc[valid_mask] = [
            _assign_risk_level(p, threshold) for p in probs_valid
        ]

    t_elapsed = time.perf_counter() - t0
    flows_per_sec = float(valid_count / t_elapsed) if t_elapsed > 0 else 0.0

    # Build predictions_df
    predictions_df = meta.copy()

    # Include key flow context features for human review if present in X
    context_columns = [
        "Destination Port",
        "Protocol",
        "Flow Duration",
        "Total Fwd Packets",
        "Total Backward Packets",
        "Total Length of Fwd Packets",
        "Total Length of Bwd Packets",
        "Flow Bytes/s",
        "Flow Packets/s",
    ]
    for col in context_columns:
        if col in X.columns and col not in predictions_df.columns:
            predictions_df[col] = X[col]

    # Computed volume columns on valid rows for traffic analysis (MVP M5):
    # - total_packets = Total Fwd Packets + Total Backward Packets
    # - total_bytes = Total Length of Fwd Packets + Total Length of Bwd Packets
    if "Total Fwd Packets" in predictions_df.columns and "Total Backward Packets" in predictions_df.columns:
        total_pkts = pd.Series(np.nan, index=predictions_df.index, dtype=float)
        if valid_count > 0:
            total_pkts.loc[valid_mask] = (
                predictions_df.loc[valid_mask, "Total Fwd Packets"]
                + predictions_df.loc[valid_mask, "Total Backward Packets"]
            )
        predictions_df["total_packets"] = total_pkts

    if "Total Length of Fwd Packets" in predictions_df.columns and "Total Length of Bwd Packets" in predictions_df.columns:
        total_b = pd.Series(np.nan, index=predictions_df.index, dtype=float)
        if valid_count > 0:
            total_b.loc[valid_mask] = (
                predictions_df.loc[valid_mask, "Total Length of Fwd Packets"]
                + predictions_df.loc[valid_mask, "Total Length of Bwd Packets"]
            )
        predictions_df["total_bytes"] = total_b

    predictions_df["prob_attack"] = prob_attack
    predictions_df["pred_is_attack"] = pred_is_attack
    predictions_df["predicted_label"] = predicted_label
    predictions_df["risk_level"] = risk_level

    # Compile summary metrics
    pred_attack_count = int((pred_is_attack == 1).sum())
    pred_benign_count = int((pred_is_attack == 0).sum())
    attack_pct = (pred_attack_count / valid_count * 100.0) if valid_count > 0 else 0.0

    risk_counts = predictions_df["risk_level"].value_counts().to_dict()

    summary: Dict[str, Any] = {
        "total_rows_uploaded": total_rows,
        "valid_flows_count": valid_count,
        "invalid_rows_count": invalid_count,
        "predicted_benign_count": pred_benign_count,
        "predicted_attack_count": pred_attack_count,
        "attack_percentage": round(attack_pct, 2),
        "threshold_used": threshold,
        "inference_time_sec": round(t_elapsed, 4),
        "flows_per_sec": round(flows_per_sec, 1),
        "risk_level_counts": risk_counts,
    }

    # Evaluate ground truth if labels were present in uploaded CSV
    evaluation: Optional[Dict[str, Any]] = None
    if "ground_truth_label" in meta.columns and valid_count > 0:
        valid_indices = valid_mask.to_numpy()
        y_true = meta.loc[valid_mask, "ground_truth_is_attack"].to_numpy(dtype=int)
        y_pred = pred_is_attack[valid_indices]
        y_prob = prob_attack[valid_indices]
        true_labels = meta.loc[valid_mask, "ground_truth_label"]

        binary_metrics = compute_binary_metrics(y_true, y_pred, y_prob)
        attack_recall_df = compute_per_attack_recall(true_labels, y_pred, benign_label="BENIGN")

        evaluation = {
            "binary_metrics": binary_metrics,
            "per_attack_recall": attack_recall_df.to_dict(orient="index"),
            "per_attack_df": attack_recall_df,
        }

    return InferenceResult(
        predictions_df=predictions_df,
        summary=summary,
        evaluation=evaluation,
    )


def run_inference_on_file(
    csv_path: Union[str, Path],
    output_csv_path: Optional[Union[str, Path]] = None,
    threshold: Optional[float] = None,
    nrows: Optional[int] = None,
    pipeline: Optional[Any] = None,
    metadata: Optional[Dict[str, Any]] = None,
    spec: Optional[Dict[str, Any]] = None,
) -> InferenceResult:
    """
    Load a CSV file from disk, score it with the production pipeline, and save outputs.

    Args:
        csv_path: Path to the input flow CSV file.
        output_csv_path: Optional destination path to write predictions CSV.
        threshold: Optional classification threshold override.
        nrows: Optional row limit for quick inspection.
        pipeline: Optional pre-loaded pipeline.
        metadata: Optional pre-loaded metadata.
        spec: Optional pre-loaded specification.

    Returns:
        InferenceResult object.
    """
    in_path = Path(csv_path)
    if not in_path.exists():
        raise FileNotFoundError(f"Input flow CSV file not found at '{in_path}'.")

    logger.info("Reading input flow CSV from %s (nrows=%s)", in_path, nrows)
    df_raw = read_csv_robust(in_path, nrows=nrows)

    logger.info("Executing flow prediction on %d raw rows...", len(df_raw))
    result = predict_flows(
        df_raw=df_raw,
        pipeline=pipeline,
        metadata=metadata,
        spec=spec,
        threshold=threshold,
    )

    if output_csv_path is not None:
        out_path = Path(output_csv_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        logger.info("Writing predictions to %s", out_path)
        result.predictions_df.to_csv(out_path, index=False)
        result.summary["output_csv_path"] = str(out_path)
        result.summary["output_file_size_bytes"] = out_path.stat().st_size

    return result
