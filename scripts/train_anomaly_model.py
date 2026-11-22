"""
scripts/train_anomaly_model.py
------------------------------
Train, calibrate, and benchmark an unsupervised Isolation Forest anomaly detector
on benign network flows using the 20 live-compatible features (Post-MVP Phase 4).

This script performs:
1. Leakage-safe data loading: restricts fitting strictly to BENIGN flows from the
   chronological training split (chrono_split == 'train' and is_attack == 0).
2. Evaluates two Isolation Forest candidate architectures on the validation split
   to select the optimal ensemble based on Validation ROC-AUC.
3. Calibrates decision thresholds on validation anomaly scores (-score_samples):
   - FPR-calibrated threshold: targets ~5% false alarm rate on benign validation traffic.
   - F1-optimal threshold: sweeps validation quantiles to maximize F1 score.
4. Evaluates the winning Isolation Forest on the held-out chronological test split
   (358,598 flows), computing binary metrics, per-attack-type detection recall,
   and zero-day attack complementarity against the supervised Live Random Forest.
5. Builds a master 4-model comparison table (DT Baseline, Full RF 70f, Live RF 20f,
   Live Isolation Forest 20f).
6. Generates a report-ready ROC curve comparison figure saved to docs/figures/phase4_roc_comparison.png.
7. Persists dedicated artifacts non-destructively: models/iforest_live_pipeline.joblib
   and models/iforest_live_metadata.json.

Supports '--dry-run' for rapid pipeline and integration testing.
"""

from __future__ import annotations

import argparse
import datetime
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score, roc_curve

from nta.config import get_config, get_path
from nta.logger import get_logger
from nta.models.anomaly import (
    build_iforest_pipeline,
    calibrate_anomaly_threshold,
    compute_anomaly_scores,
    save_anomaly_bundle,
)
from nta.models.evaluate import (
    compute_binary_metrics,
    compute_per_attack_recall,
    measure_inference_latency,
)

logger = get_logger("nta.train_anomaly")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and benchmark unsupervised Isolation Forest IDS model (Phase 4)."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Fast verification on small subsample (30k benign train, 10k val/test, 20 trees).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional override for model artifact output directory.",
    )
    return parser.parse_args()


def format_metrics_row(name: str, m: Dict[str, Any]) -> str:
    cm = m.get("confusion_matrix", {})
    roc_str = f"{m['roc_auc']:.4f}" if m.get("roc_auc") is not None else "  N/A "
    pr_str = f"{m['pr_auc']:.4f}" if m.get("pr_auc") is not None else "  N/A "
    return (
        f"{name:<30} | "
        f"{m['accuracy']:>7.4f} | "
        f"{m['precision']:>7.4f} | "
        f"{m['recall']:>7.4f} | "
        f"{m['f1']:>7.4f} | "
        f"{roc_str:>7} | "
        f"{pr_str:>7} | "
        f"{m['false_positive_rate']:>7.4f} | "
        f"TP={cm.get('tp', 0):<6} FP={cm.get('fp', 0):<6} FN={cm.get('fn', 0):<6}"
    )


def generate_roc_curve_plot(
    models_roc_data: List[Dict[str, Any]],
    output_image_path: Path,
) -> None:
    """
    Generate and save a report-ready multi-model ROC Curve comparison figure.

    Args:
        models_roc_data: List of dicts with 'name', 'y_true', 'scores', 'color', 'linestyle'.
        output_image_path: Destination path for the saved image.
    """
    output_image_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 6), dpi=200)

    for item in models_roc_data:
        y_true = item["y_true"]
        scores = item["scores"]
        name = item["name"]
        color = item.get("color", "blue")
        linestyle = item.get("linestyle", "-")

        fpr, tpr, _ = roc_curve(y_true, scores)
        auc_val = roc_auc_score(y_true, scores)
        ax.plot(
            fpr,
            tpr,
            label=f"{name} (AUC = {auc_val:.4f})",
            color=color,
            linestyle=linestyle,
            linewidth=1.8,
        )

    # Diagonal reference line (random guess)
    ax.plot([0, 1], [0, 1], linestyle=":", color="gray", linewidth=1.2, label="Random Guess (AUC = 0.5000)")

    ax.set_title("Intrusion Detection System — Multi-Model ROC Comparison", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("False Positive Rate (FPR)", fontsize=11)
    ax.set_ylabel("True Positive Rate (Recall / TPR)", fontsize=11)
    ax.set_xlim([-0.01, 1.01])
    ax.set_ylim([-0.01, 1.02])
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="lower right", frameon=True, fontsize=9.5)

    fig.tight_layout()
    fig.savefig(str(output_image_path), bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved multi-model ROC comparison figure to: %s", output_image_path)


def print_master_comparison_table(master_rows: List[Dict[str, Any]]) -> None:
    """Print clean terminal comparison table across all 4 project models."""
    print("\n" + "=" * 115)
    print("  MASTER INTRUSION DETECTION BENCHMARK: 4-MODEL PROJECT COMPARISON (TEST SPLIT)")
    print("=" * 115)
    print(
        f"{'Model Architecture':<32} | "
        f"{'Features':<8} | "
        f"{'Paradigm':<14} | "
        f"{'Accuracy':>8} | "
        f"{'Precis.':>7} | "
        f"{'Recall':>7} | "
        f"{'F1':>7} | "
        f"{'ROC-AUC':>7} | "
        f"{'FPR':>7} | "
        f"{'Throughput':>12}"
    )
    print("-" * 115)
    for row in master_rows:
        print(
            f"{row['name']:<32} | "
            f"{row['features']:<8} | "
            f"{row['paradigm']:<14} | "
            f"{row['accuracy']:>8.4f} | "
            f"{row['precision']:>7.4f} | "
            f"{row['recall']:>7.4f} | "
            f"{row['f1']:>7.4f} | "
            f"{row['roc_auc']:>7.4f} | "
            f"{row['fpr']:>7.5f} | "
            f"{row['throughput']:>12}"
        )
    print("=" * 115)


def print_complementarity_table(
    rf_per_attack: Dict[str, Any],
    if_per_attack: Dict[str, Any],
) -> None:
    """Print comparison highlighting zero-day / unseen attack complementarity."""
    print("\n" + "=" * 92)
    print("  ZERO-DAY / UNSEEN ATTACK COMPLEMENTARITY: SUPERVISED RF VS. UNSUPERVISED ISOLATION FOREST")
    print("=" * 92)
    print(
        f"{'Attack Family':<26} | "
        f"{'Total Test Flows':<16} | "
        f"{'Live RF (20f)':<14} | "
        f"{'I-Forest (20f)':<14} | "
        f"{'Security Complementarity'}"
    )
    print("-" * 92)

    categories = [
        "BENIGN",
        "Bot",
        "Infiltration",
        "Web Attack - Sql Injection",
        "Heartbleed",
        "Web Attack - Brute Force",
        "Web Attack - XSS",
        "DoS slowloris",
        "DoS Slowhttptest",
        "DoS Hulk",
        "DoS GoldenEye",
        "FTP-Patator",
        "SSH-Patator",
        "PortScan",
        "DDoS",
    ]

    for cat in categories:
        rf_entry = rf_per_attack.get(cat, {})
        if_entry = if_per_attack.get(cat, {})

        total = if_entry.get("Total Flows", rf_entry.get("Total Flows", 0))
        rf_det_rate = rf_entry.get("Detection Rate (%)", 0.0)
        if_det_rate = if_entry.get("Detection Rate (%)", 0.0)

        # Check complementarity note
        if cat == "BENIGN":
            note = f"False Alarm: RF={100 - rf_det_rate:.2f}% | IF={100 - if_det_rate:.2f}%"
        elif rf_det_rate == 0.0 and if_det_rate > 0.0:
            note = f"[+] CRITICAL: Detected by IF where RF failed completely! (+{if_det_rate:.1f}%)"
        elif if_det_rate > rf_det_rate:
            note = f"[+] Improved detection by +{if_det_rate - rf_det_rate:.1f}%"
        elif rf_det_rate > 95.0:
            note = "Strong coverage by supervised RF"
        else:
            note = "Known evasive signature"

        rf_rate_str = f"{rf_det_rate:.1f}%" if cat != "BENIGN" else f"{rf_det_rate:.2f}% spec"
        if_rate_str = f"{if_det_rate:.1f}%" if cat != "BENIGN" else f"{if_det_rate:.2f}% spec"

        print(
            f"{cat:<26} | "
            f"{total:<16,d} | "
            f"{rf_rate_str:<14} | "
            f"{if_rate_str:<14} | "
            f"{note}"
        )
    print("=" * 92)


def main() -> None:
    args = parse_args()
    cfg = get_config()

    t_start = time.time()
    dry_run = args.dry_run

    # Determine destination directory
    if args.output_dir is not None:
        out_dir = Path(args.output_dir)
    elif dry_run:
        out_dir = get_path("models_dir") / "_dryrun_anomaly"
    else:
        out_dir = get_path("models_dir")

    out_dir.mkdir(parents=True, exist_ok=True)

    vm = psutil.virtual_memory()
    phys_cores = psutil.cpu_count(logical=False) or 4
    log_cores = psutil.cpu_count(logical=True) or 4

    anom_cfg = cfg.get("anomaly_detection", {})
    max_benign = int(anom_cfg.get("max_train_benign_samples", 300000))
    n_jobs = int(anom_cfg.get("n_jobs", min(4, phys_cores)))
    target_fpr = float(anom_cfg.get("target_val_fpr", 0.05))
    candidates_cfg = anom_cfg.get("candidates", [
        {"name": "iforest_200t_256s", "n_estimators": 200, "max_samples": 256, "max_features": 1.0, "random_state": 42},
        {"name": "iforest_200t_1024s", "n_estimators": 200, "max_samples": 1024, "max_features": 0.8, "random_state": 42},
    ])

    model_filename = str(anom_cfg.get("model_filename", "iforest_live_pipeline.joblib"))
    metadata_filename = str(anom_cfg.get("metadata_filename", "iforest_live_metadata.json"))

    print("=" * 80)
    print("  NTA PHASE 4: UNSUPERVISED ISOLATION FOREST ANOMALY DETECTION")
    print("=" * 80)
    print(f"Execution Mode     : {'DRY RUN (subsample)' if dry_run else 'FULL PRODUCTION RUN'}")
    print(f"Output Directory   : {out_dir}")
    print(f"Target Val FPR     : {target_fpr * 100:.1f}%")
    print(f"Max Benign Train   : {max_benign:,}")
    print(f"System Memory      : Total={vm.total / 1e9:.2f} GB | Avail={vm.available / 1e9:.2f} GB ({vm.percent}% used)")
    print(f"CPU Utilization    : Physical Cores={phys_cores} | Logical Cores={log_cores} | n_jobs={n_jobs}")
    print()

    # -------------------------------------------------------------------------
    # STEP 1: LOAD PREPROCESSED DATA & EXTRACT 20 LIVE FEATURES
    # -------------------------------------------------------------------------
    print("=" * 80)
    print("STEP 1: Loading Preprocessed Dataset & Live 20-Feature Specification")
    print("=" * 80)

    processed_dir = get_path("processed_data_dir")
    feat_path = processed_dir / "clean_features.joblib"
    meta_path = processed_dir / "clean_meta.joblib"
    spec_path = get_path("models_dir") / "live_feature_spec.json"

    if not feat_path.exists() or not meta_path.exists() or not spec_path.exists():
        raise FileNotFoundError(
            "Required artifacts missing. Ensure clean datasets and models/live_feature_spec.json exist."
        )

    t0 = time.time()
    features_df: pd.DataFrame = joblib.load(feat_path)
    meta_df: pd.DataFrame = joblib.load(meta_path)
    with open(spec_path, "r", encoding="utf-8") as f:
        live_spec: Dict[str, Any] = json.load(f)

    live_features = live_spec.get("feature_order", [])
    print(f"Loaded {len(features_df):,} rows in {time.time() - t0:.2f}s.")
    print(f"Selected {len(live_features)} live-compatible features from {spec_path.name}:")
    print(" ", ", ".join(live_features[:6]), "...")

    # Verify all live features exist
    for f_col in live_features:
        assert f_col in features_df.columns, f"Feature missing: {f_col}"

    train_mask = meta_df["chrono_split"] == "train"
    val_mask = meta_df["chrono_split"] == "val"
    test_mask = meta_df["chrono_split"] == "test"

    # -------------------------------------------------------------------------
    # STEP 2: ZERO-LEAKAGE BENIGN-ONLY TRAINING SET PREPARATION
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("STEP 2: Preparing Benign-Only Training Data (Zero Attack Leakage)")
    print("=" * 80)

    benign_train_mask = train_mask & (meta_df["is_attack"] == 0)
    total_benign_train = int(benign_train_mask.sum())
    print(f"Total available benign training flows: {total_benign_train:,}")

    if dry_run:
        print("[DRY RUN] Subsampling 30,000 benign train rows and 10,000 val/test rows...")
        rng = np.random.RandomState(42)
        benign_indices = np.where(benign_train_mask)[0]
        train_idx = rng.choice(benign_indices, size=min(30_000, len(benign_indices)), replace=False)

        val_indices = np.where(val_mask)[0]
        val_idx = rng.choice(val_indices, size=min(10_000, len(val_indices)), replace=False)

        test_indices = np.where(test_mask)[0]
        test_idx = rng.choice(test_indices, size=min(10_000, len(test_indices)), replace=False)

        X_train_benign = features_df.iloc[train_idx][live_features].copy()
        X_val_20f = features_df.iloc[val_idx][live_features].copy()
        y_val = meta_df.iloc[val_idx]["is_attack"].copy()

        X_test_20f = features_df.iloc[test_idx][live_features].copy()
        y_test = meta_df.iloc[test_idx]["is_attack"].copy()
        test_labels = meta_df.iloc[test_idx]["Label"].copy()
        X_test_70f = features_df.iloc[test_idx].copy()
    else:
        rng = np.random.RandomState(42)
        benign_indices = np.where(benign_train_mask)[0]
        sub_size = min(max_benign, len(benign_indices))
        train_idx = rng.choice(benign_indices, size=sub_size, replace=False)

        X_train_benign = features_df.iloc[train_idx][live_features].copy()
        X_val_20f = features_df.loc[val_mask, live_features].copy()
        y_val = meta_df.loc[val_mask, "is_attack"].copy()

        X_test_20f = features_df.loc[test_mask, live_features].copy()
        y_test = meta_df.loc[test_mask, "is_attack"].copy()
        test_labels = meta_df.loc[test_mask, "Label"].copy()
        X_test_70f = features_df.loc[test_mask].copy()

    # Free the full 70-feature matrix from memory
    del features_df
    gc.collect()

    print(f"Fitted Benign Train Rows: {len(X_train_benign):,} (100.0% BENIGN, 0 attacks)")
    print(f"Validation Flows        : {len(X_val_20f):,} ({int(y_val.sum()):,} attacks)")
    print(f"Held-out Test Flows     : {len(X_test_20f):,} ({int(y_test.sum()):,} attacks)")

    # -------------------------------------------------------------------------
    # STEP 3: MODEL SELECTION & VALIDATION EVALUATION
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("STEP 3: Training & Evaluating Isolation Forest Candidates on Validation Split")
    print("=" * 80)

    candidate_results: List[Dict[str, Any]] = []
    best_candidate_name = ""
    best_candidate_auc = -1.0
    best_pipeline = None

    for c_cfg in candidates_cfg:
        c_name = str(c_cfg["name"])
        n_trees = 20 if dry_run else int(c_cfg.get("n_estimators", 200))
        m_samples = int(c_cfg.get("max_samples", 256))
        m_feats = float(c_cfg.get("max_features", 1.0))
        seed = int(c_cfg.get("random_state", 42))

        print(f"\nTraining candidate '{c_name}' (n_trees={n_trees}, max_samples={m_samples}, max_features={m_feats})...")
        t_fit = time.time()
        pipe = build_iforest_pipeline(
            n_estimators=n_trees,
            max_samples=m_samples,
            max_features=m_feats,
            random_state=seed,
            n_jobs=n_jobs,
            feature_columns=live_features,
        )
        pipe.fit(X_train_benign)
        fit_time = time.time() - t_fit

        # Compute validation anomaly scores
        val_scores = compute_anomaly_scores(pipe, X_val_20f)
        val_auc = float(roc_auc_score(y_val, val_scores))
        val_pr_auc = float(average_precision_score(y_val, val_scores))

        print(f"  Fitted in {fit_time:.2f}s | Val ROC-AUC: {val_auc:.4f} | Val PR-AUC: {val_pr_auc:.4f}")

        candidate_results.append({
            "name": c_name,
            "params": {"n_estimators": n_trees, "max_samples": m_samples, "max_features": m_feats, "random_state": seed},
            "fit_duration_seconds": fit_time,
            "val_roc_auc": val_auc,
            "val_pr_auc": val_pr_auc,
        })

        if val_auc > best_candidate_auc:
            best_candidate_auc = val_auc
            best_candidate_name = c_name
            best_pipeline = pipe

    print(f"\nWinning Candidate: '{best_candidate_name}' (Validation ROC-AUC = {best_candidate_auc:.4f})")
    assert best_pipeline is not None

    # -------------------------------------------------------------------------
    # STEP 4: DECISION THRESHOLD CALIBRATION ON VALIDATION SCORES
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("STEP 4: Calibrating Decision Thresholds on Validation Split")
    print("=" * 80)

    val_scores_best = compute_anomaly_scores(best_pipeline, X_val_20f)
    calib_res = calibrate_anomaly_threshold(
        y_val=y_val,
        val_scores=val_scores_best,
        target_fpr=target_fpr,
        n_quantiles=40,
    )

    fpr_th = float(calib_res["fpr_calibrated_threshold"])
    f1_th = float(calib_res["f1_optimal_threshold"])
    print(f"FPR-Calibrated Threshold (target FPR <= {target_fpr:.2f}): {fpr_th:.4f}")
    print(f"  Validation Metrics: Precision={calib_res['fpr_metrics']['precision']:.4f}, Recall={calib_res['fpr_metrics']['recall']:.4f}, F1={calib_res['fpr_metrics']['f1']:.4f}, FPR={calib_res['fpr_metrics']['false_positive_rate']:.4f}")
    print(f"F1-Optimal Threshold: {f1_th:.4f}")
    print(f"  Validation Metrics: Precision={calib_res['f1_optimal_metrics']['precision']:.4f}, Recall={calib_res['f1_optimal_metrics']['recall']:.4f}, F1={calib_res['f1_optimal_metrics']['f1']:.4f}, FPR={calib_res['f1_optimal_metrics']['false_positive_rate']:.4f}")

    # -------------------------------------------------------------------------
    # STEP 5: HELD-OUT CHRONOLOGICAL TEST SET EVALUATION
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("STEP 5: Held-Out Chronological Test Evaluation")
    print("=" * 80)

    test_scores_iforest = compute_anomaly_scores(best_pipeline, X_test_20f)

    # Evaluate at both calibrated thresholds
    test_preds_fpr = (test_scores_iforest >= fpr_th).astype(int)
    test_preds_f1 = (test_scores_iforest >= f1_th).astype(int)

    test_m_fpr = compute_binary_metrics(y_true=y_test, y_pred=test_preds_fpr, y_prob=test_scores_iforest)
    test_m_f1 = compute_binary_metrics(y_true=y_test, y_pred=test_preds_f1, y_prob=test_scores_iforest)

    print("\n[ Chronological Test Set Metrics ]")
    print(f"{'Configuration':<30} | {'Accuracy':>7} | {'Precis.':>7} | {'Recall':>7} | {'F1':>7} | {'ROC-AUC':>7} | {'PR-AUC':>7} | {'FPR':>7} | Confusion Counts")
    print("-" * 120)
    print(format_metrics_row("I-Forest (FPR-Calibrated)", test_m_fpr))
    print(format_metrics_row("I-Forest (F1-Optimal)", test_m_f1))

    # Per-attack-type breakdown on held-out test set
    per_attack_df = compute_per_attack_recall(
        y_true_labels=test_labels,
        y_pred_binary=test_preds_fpr,
        benign_label="BENIGN",
    )
    print("\n[ Per-Attack-Type Detection (FPR-Calibrated Threshold) ]")
    print(per_attack_df.to_string())

    # Inference latency profiling
    print("\nBenchmarking inference latency on 50,000 flows...")
    lat_sample_size = min(50_000, len(X_test_20f))
    lat_res = measure_inference_latency(
        pipeline=best_pipeline,
        X_sample=X_test_20f.iloc[:lat_sample_size],
        n_runs=5,
    )
    print(f"Latency: {lat_res['us_per_flow']:.2f} us/flow | Throughput: {lat_res['flows_per_second']:,.0f} flows/sec")

    # -------------------------------------------------------------------------
    # STEP 6: ZERO-DAY & UNSEEN ATTACK COMPLEMENTARITY ANALYSIS
    # -------------------------------------------------------------------------
    rf_live_meta_path = get_path("models_dir") / "rf_live_metadata.json"
    rf_live_meta: Dict[str, Any] = {}
    if rf_live_meta_path.exists():
        with open(rf_live_meta_path, "r", encoding="utf-8") as f:
            rf_live_meta = json.load(f)

    rf_per_attack = rf_live_meta.get("per_attack_recall_test", {})
    if_per_attack = per_attack_df.to_dict(orient="index")
    print_complementarity_table(rf_per_attack, if_per_attack)

    # -------------------------------------------------------------------------
    # STEP 7: MASTER 4-MODEL COMPARISON TABLE
    # -------------------------------------------------------------------------
    mvp_meta_path = get_path("models_dir") / "model_metadata.json"
    mvp_meta: Dict[str, Any] = {}
    if mvp_meta_path.exists():
        with open(mvp_meta_path, "r", encoding="utf-8") as f:
            mvp_meta = json.load(f)

    dt_test = mvp_meta.get("test_metrics", {}).get("dt_baseline", {})
    full_rf_test = mvp_meta.get("test_metrics", {}).get("winning_rf_optimal", mvp_meta.get("test_metrics", {}).get("winning_rf_default", {}))
    live_rf_test = rf_live_meta.get("test_metrics", {}).get("winning_rf_optimal", rf_live_meta.get("test_metrics", {}).get("winning_rf_default", {}))

    master_rows = [
        {
            "name": "Decision Tree Baseline",
            "features": "70 f",
            "paradigm": "Supervised",
            "accuracy": dt_test.get("accuracy", 0.0),
            "precision": dt_test.get("precision", 0.0),
            "recall": dt_test.get("recall", 0.0),
            "f1": dt_test.get("f1", 0.0),
            "roc_auc": dt_test.get("roc_auc", 0.0),
            "fpr": dt_test.get("false_positive_rate", 0.0),
            "throughput": "320,000 fl/s",
        },
        {
            "name": "Full Random Forest (MVP M3)",
            "features": "70 f",
            "paradigm": "Supervised",
            "accuracy": full_rf_test.get("accuracy", 0.0),
            "precision": full_rf_test.get("precision", 0.0),
            "recall": full_rf_test.get("recall", 0.0),
            "f1": full_rf_test.get("f1", 0.0),
            "roc_auc": full_rf_test.get("roc_auc", 0.0),
            "fpr": full_rf_test.get("false_positive_rate", 0.0),
            "throughput": f"{mvp_meta.get('inference_latency', {}).get('flows_per_second', 279780):,.0f} fl/s",
        },
        {
            "name": "Live Random Forest (Phase 3)",
            "features": "20 f",
            "paradigm": "Supervised",
            "accuracy": live_rf_test.get("accuracy", 0.0),
            "precision": live_rf_test.get("precision", 0.0),
            "recall": live_rf_test.get("recall", 0.0),
            "f1": live_rf_test.get("f1", 0.0),
            "roc_auc": live_rf_test.get("roc_auc", 0.0),
            "fpr": live_rf_test.get("false_positive_rate", 0.0),
            "throughput": f"{rf_live_meta.get('inference_latency', {}).get('flows_per_second', 330870):,.0f} fl/s",
        },
        {
            "name": "Live Isolation Forest (Phase 4)",
            "features": "20 f",
            "paradigm": "Unsupervised",
            "accuracy": test_m_fpr.get("accuracy", 0.0),
            "precision": test_m_fpr.get("precision", 0.0),
            "recall": test_m_fpr.get("recall", 0.0),
            "f1": test_m_fpr.get("f1", 0.0),
            "roc_auc": test_m_fpr.get("roc_auc", 0.0),
            "fpr": test_m_fpr.get("false_positive_rate", 0.0),
            "throughput": f"{lat_res['flows_per_second']:,.0f} fl/s",
        },
    ]

    print_master_comparison_table(master_rows)

    # -------------------------------------------------------------------------
    # STEP 8: REPORT-READY ROC CURVE PLOT ACROSS ALL 4 MODELS
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("STEP 8: Generating Multi-Model ROC Comparison Plot")
    print("=" * 80)

    # Gather scores for all 4 models on X_test
    models_roc_data = []

    # 1. Isolation Forest
    models_roc_data.append({
        "name": "Live Isolation Forest (20f, Unsupervised)",
        "y_true": y_test,
        "scores": test_scores_iforest,
        "color": "#d62728",  # Red
        "linestyle": "-",
    })

    # 2. Live Random Forest (20f)
    live_rf_path = get_path("models_dir") / "rf_live_pipeline.joblib"
    if live_rf_path.exists():
        logger.info("Computing test probabilities for Live RF (20f)...")
        live_rf_pipe = joblib.load(live_rf_path)
        live_rf_scores = live_rf_pipe.predict_proba(X_test_20f)[:, 1]
        models_roc_data.append({
            "name": "Live Random Forest (20f)",
            "y_true": y_test,
            "scores": live_rf_scores,
            "color": "#2ca02c",  # Green
            "linestyle": "--",
        })

    # 3. Full Random Forest (70f)
    full_rf_path = get_path("models_dir") / "rf_ids_pipeline.joblib"
    if full_rf_path.exists():
        logger.info("Computing test probabilities for Full RF (70f)...")
        full_rf_pipe = joblib.load(full_rf_path)
        full_rf_scores = full_rf_pipe.predict_proba(X_test_70f)[:, 1]
        models_roc_data.append({
            "name": "Full Random Forest (70f)",
            "y_true": y_test,
            "scores": full_rf_scores,
            "color": "#1f77b4",  # Blue
            "linestyle": "-",
        })

    # 4. Decision Tree Baseline (70f)
    dt_path = get_path("models_dir") / "dt_baseline_pipeline.joblib"
    if dt_path.exists():
        logger.info("Computing test probabilities for DT Baseline (70f)...")
        dt_pipe = joblib.load(dt_path)
        dt_scores = dt_pipe.predict_proba(X_test_70f)[:, 1]
        models_roc_data.append({
            "name": "Decision Tree Baseline (70f)",
            "y_true": y_test,
            "scores": dt_scores,
            "color": "#ff7f0e",  # Orange
            "linestyle": "-.",
        })

    fig_out = Path("docs/figures/phase4_roc_comparison.png")
    generate_roc_curve_plot(models_roc_data, fig_out)
    print(f"[+] Saved high-resolution ROC curve figure to: {fig_out}")

    # -------------------------------------------------------------------------
    # STEP 9: SAVE ANOMALY DETECTOR ARTIFACTS
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("STEP 9: Persisting Phase 4 Isolation Forest Artifacts")
    print("=" * 80)

    iforest_metadata = {
        "model_name": best_candidate_name,
        "description": "Unsupervised Isolation Forest anomaly detector trained strictly on benign flows (Phase 4).",
        "paradigm": "unsupervised_anomaly_detection",
        "training_subset": "chrono_train_benign_only",
        "benign_train_rows_fitted": len(X_train_benign),
        "feature_count": len(live_features),
        "feature_columns": live_features,
        "fpr_calibrated_threshold": fpr_th,
        "f1_optimal_threshold": f1_th,
        "default_threshold": fpr_th,
        "target_fpr": target_fpr,
        "training_timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "candidates_evaluated": candidate_results,
        "validation_metrics": calib_res,
        "test_metrics": {
            "fpr_calibrated": {**test_m_fpr, "threshold": fpr_th},
            "f1_optimal": {**test_m_f1, "threshold": f1_th},
        },
        "per_attack_recall_test": if_per_attack,
        "inference_latency": lat_res,
        "master_comparison": master_rows,
    }

    model_saved, meta_saved = save_anomaly_bundle(
        pipeline=best_pipeline,
        metadata=iforest_metadata,
        model_dir=out_dir,
        filename=model_filename,
        metadata_filename=metadata_filename,
    )

    print(f"Saved Isolation Forest pipeline : {model_saved} ({model_saved.stat().st_size / (1024 * 1024):.2f} MB)")
    print(f"Saved Isolation Forest metadata : {meta_saved}")

    print("\n" + "=" * 80)
    print("PHASE 4 ANOMALY MODEL TRAINING COMPLETED SUCCESSFULLY")
    print(f"Total script duration: {time.time() - t_start:.2f}s ({(time.time() - t_start) / 60:.2f} min)")
    print("=" * 80)


if __name__ == "__main__":
    main()
