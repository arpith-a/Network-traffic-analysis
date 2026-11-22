"""
src/nta/models/pipeline.py
--------------------------
Defines scikit-learn pipeline construction and model bundle serialization
for the Network Traffic Analyzer (NTA).

This module bundles numerical preprocessing (median imputation strictly fitted
on training data) and tree-based classifiers (Decision Trees and Random Forests)
into self-contained pipelines. Because decision tree models split on feature
thresholds monotonically, feature scaling (e.g., StandardScaler) is intentionally
omitted to prevent distortion from extreme outliers in flow rate metrics.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from nta.config import get_path
from nta.logger import get_logger

logger = get_logger("nta.models.pipeline")


def build_ids_pipeline(
    estimator: BaseEstimator,
    feature_columns: Optional[List[str]] = None,
) -> Pipeline:
    """
    Construct a scikit-learn Pipeline for intrusion detection classification.

    The pipeline consists of:
    1. SimpleImputer(strategy="median", keep_empty_features=True):
       Fills missing values (which stem from +inf / -inf rates coerced in M2).
       This imputer is fitted strictly on X_train to prevent data leakage.
    2. Classifier estimator (DecisionTreeClassifier or RandomForestClassifier).

    Note: StandardScaler is intentionally omitted because tree-based models
    are scale-invariant, and skipping scaling avoids distortion from extreme
    outliers in flow-rate metrics (such as Flow Bytes/s).

    Args:
        estimator: The scikit-learn classifier to wrap.
        feature_columns: Optional list of feature column names to track.

    Returns:
        Configured scikit-learn Pipeline instance.
    """
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    pipe = Pipeline(
        steps=[
            ("imputer", imputer),
            ("classifier", estimator),
        ]
    )

    if feature_columns is not None:
        pipe.feature_columns_ = list(feature_columns)

    return pipe


def save_model_bundle(
    pipeline: Pipeline,
    metadata: Dict[str, Any],
    model_dir: Optional[Path] = None,
    filename: str = "rf_ids_pipeline.joblib",
    metadata_filename: str = "model_metadata.json",
) -> Tuple[Path, Path]:
    """
    Persist a trained model pipeline and accompanying JSON metadata.

    Args:
        pipeline: Trained scikit-learn Pipeline.
        metadata: Dictionary containing training parameters, metrics, and schema.
        model_dir: Directory where artifacts will be saved (defaults to models_dir).
        filename: Name of the joblib model file (default: "rf_ids_pipeline.joblib").
        metadata_filename: Name of the metadata file (default: "model_metadata.json").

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

    # Ensure required library versions are recorded in metadata
    meta_to_save = dict(metadata)
    if "library_versions" not in meta_to_save:
        meta_to_save["library_versions"] = {
            "scikit-learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "joblib": joblib.__version__,
        }

    # Save compressed pipeline binary
    logger.info("Saving model pipeline to %s (compress=3)", model_path)
    joblib.dump(pipeline, model_path, compress=3)

    # Save human-readable JSON metadata
    logger.info("Saving model metadata to %s", metadata_path)
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(meta_to_save, f, indent=2, default=str)

    return model_path, metadata_path


def load_model_bundle(
    model_dir: Optional[Path] = None,
    filename: str = "rf_ids_pipeline.joblib",
    metadata_filename: str = "model_metadata.json",
) -> Tuple[Pipeline, Dict[str, Any]]:
    """
    Load a saved model pipeline and its corresponding JSON metadata.

    Args:
        model_dir: Directory where artifacts reside (defaults to models_dir).
        filename: Name of the joblib model file (default: "rf_ids_pipeline.joblib").
        metadata_filename: Name of the metadata file (default: "model_metadata.json").

    Returns:
        Tuple of (loaded_pipeline, loaded_metadata_dict).

    Raises:
        FileNotFoundError: If either the model binary or metadata file is missing.
    """
    if model_dir is None:
        model_dir = get_path("models_dir")
    else:
        model_dir = Path(model_dir)

    model_path = model_dir / filename
    metadata_path = model_dir / metadata_filename

    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model pipeline not found at '{model_path}'. "
            "Please run 'python scripts/train.py' first."
        )

    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Model metadata JSON not found at '{metadata_path}'. "
            "Please run 'python scripts/train.py' first."
        )

    logger.info("Loading model pipeline from %s", model_path)
    pipeline: Pipeline = joblib.load(model_path)

    logger.info("Loading model metadata from %s", metadata_path)
    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata: Dict[str, Any] = json.load(f)

    return pipeline, metadata
