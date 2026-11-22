"""
src/nta/models/anomaly.py
-------------------------
Unsupervised anomaly detection pipeline, anomaly scoring, and threshold
calibration using Isolation Forests (Post-MVP Phase 4).

This module wraps scikit-learn's Isolation Forest with median imputation into
self-contained pipelines. Because anomaly detectors in zero-day threat contexts
are trained exclusively on benign traffic, this module defines continuous
anomaly scoring (-score_samples) where higher scores indicate higher anomaly,
and provides threshold calibration methods on validation data for both fixed
False Positive Rate (FPR) guarantees and F1 maximization.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from nta.config import get_path
from nta.logger import get_logger
from nta.models.evaluate import compute_binary_metrics

logger = get_logger("nta.models.anomaly")


def build_iforest_pipeline(
    n_estimators: int = 200,
    max_samples: Union[int, float] = 256,
    max_features: float = 1.0,
    random_state: int = 42,
    n_jobs: int = 4,
    feature_columns: Optional[List[str]] = None,
) -> Pipeline:
    """
    Construct a scikit-learn Pipeline for unsupervised Isolation Forest anomaly detection.

    Consists of:
    1. SimpleImputer(strategy='median', keep_empty_features=True) to handle missing/infinite values.
    2. IsolationForest with bounded max_samples for rapid, memory-safe isolation trees.

    Args:
        n_estimators: Number of isolation trees (default: 200).
        max_samples: Number of samples drawn to train each tree (default: 256).
        max_features: Proportion of features drawn per tree (default: 1.0).
        random_state: Random seed for reproducibility.
        n_jobs: Number of CPU worker threads.
        feature_columns: Optional list of feature names tracked on the pipeline.

    Returns:
        Configured scikit-learn Pipeline instance.
    """
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    iforest = IsolationForest(
        n_estimators=n_estimators,
        max_samples=max_samples,
        max_features=max_features,
        contamination="auto",
        random_state=random_state,
        n_jobs=n_jobs,
    )

    pipeline = Pipeline(
        steps=[
            ("imputer", imputer),
            ("iforest", iforest),
        ]
    )

    if feature_columns is not None:
        pipeline.feature_columns_ = list(feature_columns)

    return pipeline


def compute_anomaly_scores(
    pipeline: Pipeline,
    X: Union[pd.DataFrame, np.ndarray],
) -> np.ndarray:
    """
    Compute continuous anomaly scores for flow feature vectors.

    Defined as `-pipeline.score_samples(X)`. In scikit-learn, `score_samples` returns
    the opposite of the anomaly score (lower numbers = more anomalous). Inverting
    the sign ensures HIGHER scores strictly mean MORE ANOMALOUS, aligning with
    standard probability directions for ROC-AUC, PR-AUC, and decision thresholding.

    Args:
        pipeline: Trained Isolation Forest pipeline.
        X: Feature matrix DataFrame or numpy array.

    Returns:
        1D numpy array of float anomaly scores.
    """
    # In scikit-learn pipeline, score_samples is forwarded to the final estimator
    raw_scores = pipeline.score_samples(X)
    anomaly_scores = -raw_scores
    return np.asarray(anomaly_scores, dtype=float)


def calibrate_anomaly_threshold(
    y_val: Union[pd.Series, np.ndarray],
    val_scores: Union[pd.Series, np.ndarray],
    target_fpr: float = 0.05,
    n_quantiles: int = 40,
) -> Dict[str, Any]:
    """
    Calibrate decision thresholds on validation anomaly scores.

    Computes two calibrated thresholds:
    1. 'fpr_calibrated_threshold': (1 - target_fpr) quantile of scores on BENIGN flows,
       guaranteeing ~target_fpr false alarm rate on benign validation traffic.
    2. 'f1_optimal_threshold': Quantile sweep across validation scores that maximizes F1.

    Args:
        y_val: Ground truth binary validation labels (0=BENIGN, 1=ATTACK).
        val_scores: Continuous anomaly scores on validation set (-score_samples).
        target_fpr: Target false positive rate on benign validation traffic (default: 0.05).
        n_quantiles: Number of candidate quantiles for F1 search (default: 40).

    Returns:
        Dictionary containing thresholds and their respective validation metrics.
    """
    y_val_arr = np.asarray(y_val, dtype=int)
    scores_arr = np.asarray(val_scores, dtype=float)

    # 1. FPR-calibrated threshold: Quantile on strictly benign validation flows
    benign_scores = scores_arr[y_val_arr == 0]
    if len(benign_scores) > 0:
        fpr_th = float(np.quantile(benign_scores, 1.0 - target_fpr))
    else:
        fpr_th = float(np.median(scores_arr))

    preds_fpr = (scores_arr >= fpr_th).astype(int)
    fpr_metrics = compute_binary_metrics(y_val_arr, preds_fpr, scores_arr)

    # 2. F1-optimal threshold: Quantile sweep across scores
    quantiles = np.linspace(0.02, 0.98, n_quantiles)
    candidate_thresholds = np.unique(np.quantile(scores_arr, quantiles))

    best_f1 = -1.0
    best_th = fpr_th
    best_f1_metrics = fpr_metrics

    for th in candidate_thresholds:
        preds = (scores_arr >= th).astype(int)
        metrics = compute_binary_metrics(y_val_arr, preds, scores_arr)
        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            best_th = float(th)
            best_f1_metrics = metrics
        elif abs(metrics["f1"] - best_f1) < 1e-4 and metrics["recall"] > best_f1_metrics["recall"]:
            best_th = float(th)
            best_f1_metrics = metrics

    return {
        "target_fpr": target_fpr,
        "fpr_calibrated_threshold": round(fpr_th, 4),
        "fpr_metrics": fpr_metrics,
        "f1_optimal_threshold": round(best_th, 4),
        "f1_optimal_metrics": best_f1_metrics,
    }


def save_anomaly_bundle(
    pipeline: Pipeline,
    metadata: Dict[str, Any],
    model_dir: Optional[Path] = None,
    filename: str = "iforest_live_pipeline.joblib",
    metadata_filename: str = "iforest_live_metadata.json",
) -> Tuple[Path, Path]:
    """
    Persist a trained Isolation Forest pipeline and accompanying JSON metadata.

    Args:
        pipeline: Trained scikit-learn Pipeline.
        metadata: Anomaly metadata dictionary.
        model_dir: Destination directory.
        filename: Pipeline binary filename.
        metadata_filename: Metadata JSON filename.

    Returns:
        Tuple of (model_file_path, metadata_file_path).
    """
    if model_dir is None:
        model_dir = get_path("models_dir")
    else:
        model_dir = Path(model_dir)

    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / filename
    metadata_path = model_dir / metadata_filename

    meta_to_save = dict(metadata)
    if "library_versions" not in meta_to_save:
        meta_to_save["library_versions"] = {
            "scikit-learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "joblib": joblib.__version__,
        }

    logger.info("Saving Isolation Forest pipeline to %s (compress=3)", model_path)
    joblib.dump(pipeline, model_path, compress=3)

    logger.info("Saving Isolation Forest metadata to %s", metadata_path)
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(meta_to_save, f, indent=2, default=str)

    return model_path, metadata_path


def load_anomaly_bundle(
    model_dir: Optional[Path] = None,
    filename: str = "iforest_live_pipeline.joblib",
    metadata_filename: str = "iforest_live_metadata.json",
) -> Tuple[Pipeline, Dict[str, Any]]:
    """
    Load an Isolation Forest pipeline and its metadata from disk.

    Args:
        model_dir: Directory where artifacts reside.
        filename: Pipeline binary filename.
        metadata_filename: Metadata JSON filename.

    Returns:
        Tuple of (loaded_pipeline, loaded_metadata_dict).
    """
    if model_dir is None:
        model_dir = get_path("models_dir")
    else:
        model_dir = Path(model_dir)

    model_path = model_dir / filename
    metadata_path = model_dir / metadata_filename

    if not model_path.exists():
        raise FileNotFoundError(
            f"Isolation Forest model pipeline not found at '{model_path}'. "
            "Please run 'python scripts/train_anomaly_model.py' first."
        )

    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Isolation Forest metadata JSON not found at '{metadata_path}'. "
            "Please run 'python scripts/train_anomaly_model.py' first."
        )

    logger.info("Loading Isolation Forest pipeline from %s", model_path)
    pipeline: Pipeline = joblib.load(model_path)

    logger.info("Loading Isolation Forest metadata from %s", metadata_path)
    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata: Dict[str, Any] = json.load(f)

    return pipeline, metadata
