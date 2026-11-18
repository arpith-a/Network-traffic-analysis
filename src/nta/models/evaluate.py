"""
src/nta/models/evaluate.py
--------------------------
Evaluation metrics, diagnostic analysis, and threshold calibration
for binary intrusion detection models.

This module provides standard classification metrics (Precision, Recall, F1,
ROC-AUC, PR-AUC, False Positive Rate), detailed multi-class breakdown of binary
detections per individual attack family, inference latency profiling, and
probability threshold optimization on the validation set.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from nta.logger import get_logger

logger = get_logger("nta.models.evaluate")


def compute_binary_metrics(
    y_true: Union[np.ndarray, pd.Series],
    y_pred: Union[np.ndarray, pd.Series],
    y_prob: Optional[Union[np.ndarray, pd.Series]] = None,
) -> Dict[str, Any]:
    """
    Calculate comprehensive evaluation metrics for binary classification.

    Args:
        y_true: Ground truth binary labels (0 = BENIGN, 1 = ATTACK).
        y_pred: Predicted binary labels (0 or 1).
        y_prob: Optional predicted probabilities of the positive class (1).

    Returns:
        Dictionary of accuracy, precision, recall, f1, roc_auc, pr_auc,
        confusion matrix breakdown, and false positive rate.
    """
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)

    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    prec = float(precision_score(y_true_arr, y_pred_arr, zero_division=0))
    rec = float(recall_score(y_true_arr, y_pred_arr, zero_division=0))
    f1 = float(f1_score(y_true_arr, y_pred_arr, zero_division=0))

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1])
    tn, fp, fn, tp = map(int, cm.ravel())

    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    roc_auc: Optional[float] = None
    pr_auc: Optional[float] = None

    if y_prob is not None:
        y_prob_arr = np.asarray(y_prob, dtype=float)
        # Verify both classes exist in y_true before computing AUC
        if len(np.unique(y_true_arr)) > 1:
            roc_auc = float(roc_auc_score(y_true_arr, y_prob_arr))
            pr_auc = float(average_precision_score(y_true_arr, y_prob_arr))

    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "confusion_matrix": {
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        },
        "false_positive_rate": fpr,
    }


def compute_per_attack_recall(
    y_true_labels: Union[pd.Series, np.ndarray, List[str]],
    y_pred_binary: Union[pd.Series, np.ndarray, List[int]],
    benign_label: str = "BENIGN",
) -> pd.DataFrame:
    """
    Evaluate binary model performance broken down by each specific attack label.

    For benign flows, this reports false alarms and false alarm rate (FPR).
    For attack categories, this reports total count, detected count, missed count,
    and recall percentage (detection rate).

    Args:
        y_true_labels: Multi-class label series or array.
        y_pred_binary: Binary model predictions (0 = BENIGN, 1 = ATTACK).
        benign_label: String identifier for benign network flows.

    Returns:
        DataFrame index-sorted by label name with detailed counts and rates.
    """
    labels_series = pd.Series(y_true_labels).reset_index(drop=True)
    preds_series = pd.Series(y_pred_binary).reset_index(drop=True)

    records: List[Dict[str, Any]] = []

    unique_labels = sorted(labels_series.unique())

    for lbl in unique_labels:
        mask = labels_series == lbl
        total = int(mask.sum())
        preds_for_label = preds_series[mask]

        if lbl == benign_label:
            false_alarms = int((preds_for_label == 1).sum())
            correct = int((preds_for_label == 0).sum())
            far = float(false_alarms / total) if total > 0 else 0.0
            records.append({
                "Label": lbl,
                "Type": "Normal",
                "Total Flows": total,
                "Detected as Attack": false_alarms,
                "Missed / Benign": correct,
                "Detection Rate (%)": round((1.0 - far) * 100, 2),  # Specificity for Benign
                "Metric Note": f"False Alarm Rate: {far * 100:.2f}%",
            })
        else:
            detected = int((preds_for_label == 1).sum())
            missed = int((preds_for_label == 0).sum())
            rec = float(detected / total) if total > 0 else 0.0
            records.append({
                "Label": lbl,
                "Type": "Attack",
                "Total Flows": total,
                "Detected as Attack": detected,
                "Missed / Benign": missed,
                "Detection Rate (%)": round(rec * 100, 2),
                "Metric Note": f"Recall: {rec * 100:.2f}%",
            })

    report_df = pd.DataFrame(records)
    report_df = report_df.set_index("Label")
    return report_df


def measure_inference_latency(
    pipeline: Any,
    X_sample: Union[pd.DataFrame, np.ndarray],
    n_runs: int = 3,
) -> Dict[str, Any]:
    """
    Measure inference execution speed and throughput on a representative sample.

    Args:
        pipeline: Trained scikit-learn Pipeline or model.
        X_sample: Feature DataFrame or array for throughput measurement.
        n_runs: Number of consecutive prediction iterations to average.

    Returns:
        Dictionary with sample size, average latency per flow in microseconds,
        and flows scored per second.
    """
    sample_size = len(X_sample)
    if sample_size == 0:
        return {
            "sample_size": 0,
            "total_time_seconds": 0.0,
            "us_per_flow": 0.0,
            "flows_per_second": 0.0,
        }

    durations: List[float] = []

    # Warm-up run (not timed)
    _ = pipeline.predict(X_sample[: min(100, sample_size)])

    for _ in range(n_runs):
        t0 = time.perf_counter()
        _ = pipeline.predict(X_sample)
        t1 = time.perf_counter()
        durations.append(t1 - t0)

    avg_time = float(np.mean(durations))
    us_per_flow = float((avg_time / sample_size) * 1_000_000)
    flows_per_sec = float(sample_size / avg_time) if avg_time > 0 else 0.0

    return {
        "sample_size": sample_size,
        "n_runs": n_runs,
        "total_time_seconds": avg_time,
        "us_per_flow": round(us_per_flow, 2),
        "flows_per_second": round(flows_per_sec, 1),
    }


def tune_threshold_on_val(
    y_val: Union[np.ndarray, pd.Series],
    y_val_prob: Union[np.ndarray, pd.Series],
    min_threshold: float = 0.20,
    max_threshold: float = 0.80,
    step: float = 0.05,
) -> Dict[str, Any]:
    """
    Calibrate the decision threshold on validation probabilities to maximize F1.

    Args:
        y_val: True binary validation labels (0 or 1).
        y_val_prob: Predicted positive-class probabilities on validation set.
        min_threshold: Starting probability threshold (default: 0.20).
        max_threshold: Ending probability threshold (default: 0.80).
        step: Grid search step increment (default: 0.05).

    Returns:
        Dictionary containing the optimal threshold, optimal F1, default threshold
        metrics (0.50), optimal threshold metrics, and full threshold sweep table.
    """
    y_val_arr = np.asarray(y_val, dtype=int)
    y_val_prob_arr = np.asarray(y_val_prob, dtype=float)

    thresholds = np.arange(min_threshold, max_threshold + (step / 2.0), step)
    sweep_results: List[Dict[str, Any]] = []

    best_th = 0.50
    best_f1 = -1.0
    default_metrics: Optional[Dict[str, Any]] = None

    for th in thresholds:
        th_val = round(float(th), 3)
        y_pred = (y_val_prob_arr >= th_val).astype(int)

        prec = float(precision_score(y_val_arr, y_pred, zero_division=0))
        rec = float(recall_score(y_val_arr, y_pred, zero_division=0))
        f1 = float(f1_score(y_val_arr, y_pred, zero_division=0))

        cm = confusion_matrix(y_val_arr, y_pred, labels=[0, 1])
        tn, fp, fn, tp = map(int, cm.ravel())
        fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

        entry = {
            "threshold": th_val,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "false_positive_rate": round(fpr, 5),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
        }
        sweep_results.append(entry)

        if abs(th_val - 0.50) < 1e-4:
            default_metrics = entry

        # Track optimal threshold (maximize F1; on tie, prefer higher recall)
        if f1 > best_f1:
            best_f1 = f1
            best_th = th_val
        elif abs(f1 - best_f1) < 1e-4 and rec > (default_metrics["recall"] if default_metrics else 0):
            best_th = th_val

    # If default 0.50 was not explicitly visited, compute it
    if default_metrics is None:
        y_pred_def = (y_val_prob_arr >= 0.50).astype(int)
        cm_def = confusion_matrix(y_val_arr, y_pred_def, labels=[0, 1])
        tn_d, fp_d, fn_d, tp_d = map(int, cm_def.ravel())
        default_metrics = {
            "threshold": 0.50,
            "precision": round(float(precision_score(y_val_arr, y_pred_def, zero_division=0)), 4),
            "recall": round(float(recall_score(y_val_arr, y_pred_def, zero_division=0)), 4),
            "f1": round(float(f1_score(y_val_arr, y_pred_def, zero_division=0)), 4),
            "false_positive_rate": round(float(fp_d / (fp_d + tn_d)), 5) if (fp_d + tn_d) > 0 else 0.0,
            "tp": tp_d,
            "fp": fp_d,
            "fn": fn_d,
            "tn": tn_d,
        }

    optimal_entry = next((e for e in sweep_results if abs(e["threshold"] - best_th) < 1e-4), default_metrics)

    return {
        "optimal_threshold": best_th,
        "optimal_f1": round(best_f1, 4),
        "default_metrics": default_metrics,
        "optimal_metrics": optimal_entry,
        "threshold_sweep": sweep_results,
    }
