"""
scripts/train_live_model.py
----------------------------
Train, calibrate, and benchmark a live-capture-compatible Random Forest model
for intrusion detection (Post-MVP Phase 3).

This script performs:
1. Leakage-safe loading of the preprocessed dataset split chronologically.
2. Two-stage feature selection (correlation filtering + RF importance ranking)
   restricted strictly to the training split to select 18-25 live-computable features.
3. Building and training a dedicated scikit-learn pipeline (SimpleImputer + RandomForest)
   on only the selected live features using the winning M3 hyperparameters.
4. Decision threshold tuning on the validation split (chrono_split == 'val').
5. Final held-out evaluation on the chronological test split (chrono_split == 'test')
   with binary classification metrics, per-attack-family recall, and latency benchmarks.
6. Direct side-by-side benchmarking against the 70-feature full MVP model.
7. Saving dedicated artifacts: models/rf_live_pipeline.joblib, models/rf_live_metadata.json,
   and models/live_feature_spec.json without modifying any MVP files.

Supports '--dry-run' for rapid integration and pipeline verification.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import psutil
from sklearn.ensemble import RandomForestClassifier

from nta.config import get_config, get_path
from nta.features.selection import (
    LIVE_CANDIDATE_FEATURES,
    build_live_feature_contract,
    select_live_features,
)
from nta.logger import get_logger
from nta.models.evaluate import (
    compute_binary_metrics,
    compute_per_attack_recall,
    measure_inference_latency,
    tune_threshold_on_val,
)
from nta.models.pipeline import build_ids_pipeline, save_model_bundle

logger = get_logger("nta.train_live")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and benchmark live-compatible Random Forest IDS model (Phase 3)."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Fast verification on small subsample (50k train, 10k val/test, 10 trees).",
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
        f"{name:<28} | "
        f"{m['accuracy']:>7.4f} | "
        f"{m['precision']:>7.4f} | "
        f"{m['recall']:>7.4f} | "
        f"{m['f1']:>7.4f} | "
        f"{roc_str:>7} | "
        f"{pr_str:>7} | "
        f"{m['false_positive_rate']:>7.4f} | "
        f"TP={cm.get('tp', 0):<6} FP={cm.get('fp', 0):<6} FN={cm.get('fn', 0):<6}"
    )


def print_comparison_benchmark(
    full_meta: Dict[str, Any],
    live_meta: Dict[str, Any],
    full_model_path: Optional[Path],
    live_model_path: Path,
) -> None:
    """Print a clean side-by-side comparison table between Full 70-feature MVP and Live model."""
    full_test = full_meta.get("test_metrics", {}).get("winning_rf_optimal", full_meta.get("test_metrics", {}).get("winning_rf_default", {}))
    full_test_def = full_meta.get("test_metrics", {}).get("winning_rf_default", {})
    full_lat = full_meta.get("inference_latency", {})

    live_opt = live_meta.get("test_metrics", {}).get("winning_rf_optimal", {})
    live_def = live_meta.get("test_metrics", {}).get("winning_rf_default", {})
    live_lat = live_meta.get("inference_latency", {})

    full_size_mb = (full_model_path.stat().st_size / (1024 * 1024)) if (full_model_path and full_model_path.exists()) else float("nan")
    live_size_mb = (live_model_path.stat().st_size / (1024 * 1024)) if live_model_path.exists() else float("nan")

    rows = [
        ("Feature Count", f"{len(full_meta.get('feature_columns', []))}", f"{len(live_meta.get('feature_columns', []))}"),
        ("Optimal Threshold", f"{full_opt_th:.2f}" if (full_opt_th := full_meta.get("decision_threshold")) else "0.50", f"{live_opt.get('threshold', 0.50):.2f}"),
        ("Accuracy (default 0.50)", f"{full_test_def.get('accuracy', 0.0):.4f}", f"{live_def.get('accuracy', 0.0):.4f}"),
        ("Accuracy (optimal th)", f"{full_test.get('accuracy', 0.0):.4f}", f"{live_opt.get('accuracy', 0.0):.4f}"),
        ("Precision (optimal th)", f"{full_test.get('precision', 0.0):.4f}", f"{live_opt.get('precision', 0.0):.4f}"),
        ("Recall (optimal th)", f"{full_test.get('recall', 0.0):.4f}", f"{live_opt.get('recall', 0.0):.4f}"),
        ("F1 Score (optimal th)", f"{full_test.get('f1', 0.0):.4f}", f"{live_opt.get('f1', 0.0):.4f}"),
        ("ROC-AUC", f"{full_test.get('roc_auc', 0.0):.4f}", f"{live_opt.get('roc_auc', 0.0):.4f}"),
        ("False Positive Rate (FPR)", f"{full_test.get('false_positive_rate', 0.0):.5f}", f"{live_opt.get('false_positive_rate', 0.0):.5f}"),
        ("Latency (us/flow)", f"{full_lat.get('us_per_flow', 0.0):.2f} us", f"{live_lat.get('us_per_flow', 0.0):.2f} us"),
        ("Throughput (flows/sec)", f"{full_lat.get('flows_per_second', 0.0):,.0f}", f"{live_lat.get('flows_per_second', 0.0):,.0f}"),
        ("Model File Size (MB)", f"{full_size_mb:.2f} MB", f"{live_size_mb:.2f} MB"),
    ]

    print("\n" + "=" * 80)
    print("  BENCHMARK: FULL 70-FEATURE MVP MODEL VS. COMPACT LIVE-FEATURE MODEL")
    print("=" * 80)
    print(f"{'Performance Metric':<30} | {'Full MVP (70 Features)':<23} | {'Compact Live Model':<22}")
    print("-" * 80)
    for metric_name, val_full, val_live in rows:
        print(f"{metric_name:<30} | {val_full:<23} | {val_live:<22}")
    print("=" * 80)


def main() -> None:
    args = parse_args()
    cfg = get_config()

    t_start = time.time()
    dry_run = args.dry_run

    # Determine destination directory
    if args.output_dir is not None:
        out_dir = Path(args.output_dir)
    elif dry_run:
        out_dir = get_path("models_dir") / "_dryrun_live"
    else:
        out_dir = get_path("models_dir")

    out_dir.mkdir(parents=True, exist_ok=True)

    # Resource check
    vm = psutil.virtual_memory()
    phys_cores = psutil.cpu_count(logical=False) or 4
    log_cores = psutil.cpu_count(logical=True) or 4

    training_cfg = cfg.get("training", {})
    live_cfg = cfg.get("live_features", {})
    n_jobs = int(training_cfg.get("n_jobs", min(4, phys_cores)))
    target_col = str(training_cfg.get("target_col", "is_attack"))
    corr_threshold = float(live_cfg.get("corr_threshold", 0.95))
    target_feature_count = int(live_cfg.get("target_feature_count", 20))

    live_model_fname = str(live_cfg.get("live_model_filename", "rf_live_pipeline.joblib"))
    live_metadata_fname = str(live_cfg.get("live_metadata_filename", "rf_live_metadata.json"))
    live_spec_fname = str(live_cfg.get("live_spec_filename", "live_feature_spec.json"))

    print("=" * 80)
    print("  NTA PHASE 3: LIVE FEATURE SELECTION & COMPACT RF TRAINING")
    print("=" * 80)
    print(f"Execution Mode       : {'DRY RUN (subsample)' if dry_run else 'FULL PRODUCTION RUN'}")
    print(f"Output Directory     : {out_dir}")
    print(f"Correlation Cutoff   : r >= {corr_threshold}")
    print(f"Target Feature Count : {target_feature_count}")
    print(f"System Memory        : Total={vm.total / 1e9:.2f} GB | Avail={vm.available / 1e9:.2f} GB ({vm.percent}% used)")
    print(f"CPU Utilization      : Physical Cores={phys_cores} | Logical Cores={log_cores} | n_jobs={n_jobs}")
    print()

    # -------------------------------------------------------------------------
    # STEP 1: LOAD PREPROCESSED DATA & SPLIT CHRONOLOGICALLY
    # -------------------------------------------------------------------------
    print("=" * 80)
    print("STEP 1: Loading Preprocessed Dataset & Chronological Splits")
    print("=" * 80)

    processed_dir = get_path("processed_data_dir")
    feat_path = processed_dir / "clean_features.joblib"
    meta_path = processed_dir / "clean_meta.joblib"
    spec_path = processed_dir / "preprocess_spec.json"

    if not feat_path.exists() or not meta_path.exists() or not spec_path.exists():
        raise FileNotFoundError(
            "Preprocessed artifacts missing. Please run scripts/build_dataset.py first."
        )

    t0 = time.time()
    features_df: pd.DataFrame = joblib.load(feat_path)
    meta_df: pd.DataFrame = joblib.load(meta_path)
    with open(spec_path, "r", encoding="utf-8") as f:
        preprocess_spec: Dict[str, Any] = json.load(f)

    print(f"Loaded {len(features_df):,} rows x {len(features_df.columns)} features in {time.time() - t0:.2f}s")

    # Verify zero overlap between candidates and identifiers/labels
    assert len(features_df) == len(meta_df), "Features and metadata row counts mismatch!"

    train_mask = meta_df["chrono_split"] == "train"
    val_mask = meta_df["chrono_split"] == "val"
    test_mask = meta_df["chrono_split"] == "test"

    if dry_run:
        print("\n[DRY RUN] Subsampling datasets for rapid validation...")
        rng = np.random.RandomState(42)
        train_idx = rng.choice(np.where(train_mask)[0], size=min(50_000, int(train_mask.sum())), replace=False)
        val_idx = rng.choice(np.where(val_mask)[0], size=min(10_000, int(val_mask.sum())), replace=False)
        test_idx = rng.choice(np.where(test_mask)[0], size=min(10_000, int(test_mask.sum())), replace=False)

        X_train_full = features_df.iloc[train_idx]
        y_train = meta_df.iloc[train_idx][target_col]
        X_val_full = features_df.iloc[val_idx]
        y_val = meta_df.iloc[val_idx][target_col]
        X_test_full = features_df.iloc[test_idx]
        y_test = meta_df.iloc[test_idx][target_col]
        test_labels = meta_df.iloc[test_idx]["Label"]
    else:
        X_train_full = features_df.loc[train_mask]
        y_train = meta_df.loc[train_mask, target_col]
        X_val_full = features_df.loc[val_mask]
        y_val = meta_df.loc[val_mask, target_col]
        X_test_full = features_df.loc[test_mask]
        y_test = meta_df.loc[test_mask, target_col]
        test_labels = meta_df.loc[test_mask, "Label"]

    print(f"Train rows : {len(X_train_full):,} ({y_train.sum():,} attacks)")
    print(f"Val rows   : {len(X_val_full):,} ({y_val.sum():,} attacks)")
    print(f"Test rows  : {len(X_test_full):,} ({y_test.sum():,} attacks)")

    # -------------------------------------------------------------------------
    # STEP 2: LIVE FEATURE SELECTION (TRAIN DATA ONLY)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("STEP 2: Train-Only Feature Selection & Correlation Pruning")
    print("=" * 80)

    # Verify all candidate features exist in X_train_full
    missing_candidates = [c for c in LIVE_CANDIDATE_FEATURES if c not in X_train_full.columns]
    if missing_candidates:
        raise ValueError(f"Candidate features missing from dataset: {missing_candidates}")

    t_sel_start = time.time()
    selection_results = select_live_features(
        X_train=X_train_full,
        y_train=y_train,
        candidate_cols=LIVE_CANDIDATE_FEATURES,
        corr_threshold=corr_threshold,
        top_k=target_feature_count,
        random_state=42,
        n_jobs=n_jobs,
    )
    sel_duration = time.time() - t_sel_start

    final_features = selection_results["final_features"]
    dropped_correlated = selection_results["dropped_correlated"]
    importance_table = selection_results["importance_table"]

    print(f"\nFeature selection completed in {sel_duration:.2f}s.")
    print(f"\n[ Correlation Pruning Results (threshold >= {corr_threshold}) ]")
    print(f"Pruned {len(dropped_correlated)} redundant features:")
    for drop_item in dropped_correlated:
        print(
            f"  - Dropped: {drop_item['feature_dropped']:<26} | "
            f"Kept: {drop_item['feature_kept']:<26} | "
            f"Pearson r = {drop_item['correlation']:.4f}"
        )

    print(f"\n[ Final Selected Live Features ({len(final_features)}) ]")
    print(f"{'Rank':<5} | {'Feature Name':<28} | {'RF Importance':>14}")
    print("-" * 52)
    for rank_idx, (_, row) in enumerate(importance_table.iterrows(), 1):
        print(f"{rank_idx:<5} | {row['feature']:<28} | {row['importance']:>14.6f}")

    # Slice matrices to strictly the selected features
    X_train = X_train_full[final_features].copy()
    X_val = X_val_full[final_features].copy()
    X_test = X_test_full[final_features].copy()

    # Free 70-feature full matrices to maximize available RAM for Random Forest
    del features_df, X_train_full, X_val_full, X_test_full
    import gc
    gc.collect()

    # Build Phase 5 live feature contract
    feature_contract = build_live_feature_contract(final_features)

    # -------------------------------------------------------------------------
    # STEP 3: TRAIN LIVE-COMPATIBLE RANDOM FOREST PIPELINE
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("STEP 3: Training Live-Compatible Random Forest Pipeline")
    print("=" * 80)

    n_trees = 10 if dry_run else 150
    rf_live_clf = RandomForestClassifier(
        n_estimators=n_trees,
        max_depth=24,
        min_samples_leaf=2,
        max_features="sqrt",
        max_samples=0.25,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=n_jobs,
    )

    live_pipeline = build_ids_pipeline(
        estimator=rf_live_clf,
        feature_columns=final_features,
    )

    print(f"Fitting pipeline on {len(X_train):,} training flows across {len(final_features)} features...")
    t_fit_start = time.time()
    live_pipeline.fit(X_train, y_train)
    fit_duration = time.time() - t_fit_start
    print(f"Model fitting complete in {fit_duration:.2f}s ({fit_duration / 60:.2f} min).")

    # -------------------------------------------------------------------------
    # STEP 4: DECISION THRESHOLD TUNING ON VALIDATION SET
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("STEP 4: Tuning Decision Threshold on Validation Set")
    print("=" * 80)

    val_probs = live_pipeline.predict_proba(X_val)[:, 1]
    tuning_res = tune_threshold_on_val(
        y_val=y_val,
        y_val_prob=val_probs,
        min_threshold=0.15,
        max_threshold=0.85,
        step=0.05,
    )

    opt_threshold = float(tuning_res["optimal_threshold"])
    print(f"Optimal threshold found on validation set: {opt_threshold:.2f} (Val F1: {tuning_res['optimal_f1']:.4f})")
    print(f"Default (0.50) Val Metrics  : Precision={tuning_res['default_metrics']['precision']:.4f}, Recall={tuning_res['default_metrics']['recall']:.4f}, F1={tuning_res['default_metrics']['f1']:.4f}")
    print(f"Optimal ({opt_threshold:.2f}) Val Metrics: Precision={tuning_res['optimal_metrics']['precision']:.4f}, Recall={tuning_res['optimal_metrics']['recall']:.4f}, F1={tuning_res['optimal_metrics']['f1']:.4f}")

    # -------------------------------------------------------------------------
    # STEP 5: HELD-OUT CHRONOLOGICAL TEST SET EVALUATION
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("STEP 5: Held-Out Chronological Test Evaluation")
    print("=" * 80)

    test_probs = live_pipeline.predict_proba(X_test)[:, 1]
    test_preds_def = (test_probs >= 0.50).astype(int)
    test_preds_opt = (test_probs >= opt_threshold).astype(int)

    test_metrics_def = compute_binary_metrics(y_true=y_test, y_pred=test_preds_def, y_prob=test_probs)
    test_metrics_opt = compute_binary_metrics(y_true=y_test, y_pred=test_preds_opt, y_prob=test_probs)

    print("\n[ Chronological Test Set Metrics ]")
    print(f"{'Configuration':<28} | {'Accuracy':>7} | {'Precis.':>7} | {'Recall':>7} | {'F1':>7} | {'ROC-AUC':>7} | {'PR-AUC':>7} | {'FPR':>7} | Confusion Counts")
    print("-" * 118)
    print(format_metrics_row(f"Live RF (Default 0.50)", test_metrics_def))
    print(format_metrics_row(f"Live RF (Optimal {opt_threshold:.2f})", test_metrics_opt))

    # Per-attack-type breakdown on held-out test set
    per_attack_df = compute_per_attack_recall(
        y_true_labels=test_labels,
        y_pred_binary=test_preds_opt,
        benign_label="BENIGN",
    )

    print("\n[ Per-Attack-Type Detection on Chronological Test Set (Optimal Threshold) ]")
    print(per_attack_df.to_string())

    # Latency and throughput benchmark
    print("\nBenchmarking inference latency on 50,000 flows...")
    latency_sample_size = min(50_000, len(X_test))
    latency_res = measure_inference_latency(
        pipeline=live_pipeline,
        X_sample=X_test.iloc[:latency_sample_size],
        n_runs=5,
    )
    print(f"Latency: {latency_res['us_per_flow']:.2f} us/flow | Throughput: {latency_res['flows_per_second']:,.0f} flows/sec")

    # -------------------------------------------------------------------------
    # STEP 6: BENCHMARK AGAINST 70-FEATURE FULL MVP MODEL
    # -------------------------------------------------------------------------
    full_meta_path = get_path("models_dir") / "model_metadata.json"
    full_model_path = get_path("models_dir") / "rf_ids_pipeline.joblib"
    full_metadata: Dict[str, Any] = {}
    if full_meta_path.exists():
        with open(full_meta_path, "r", encoding="utf-8") as f:
            full_metadata = json.load(f)

    # -------------------------------------------------------------------------
    # STEP 7: SAVE ARTIFACTS NON-DESTRUCTIVELY
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("STEP 7: Saving Phase 3 Live Model Artifacts")
    print("=" * 80)

    # Prepare metadata dictionary
    live_metadata: Dict[str, Any] = {
        "model_name": "rf_live_compatible_20features",
        "description": "Compact live-computable Random Forest IDS model for Phase 3 and Phase 5 Scapy capture.",
        "target_name": target_col,
        "benign_label": "BENIGN",
        "feature_count": len(final_features),
        "feature_columns": final_features,
        "decision_threshold": opt_threshold,
        "default_threshold": 0.50,
        "training_timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "split_strategy": "chronological_per_file_label",
        "hyperparameters": rf_live_clf.get_params(),
        "selection_summary": {
            "candidate_count": len(LIVE_CANDIDATE_FEATURES),
            "correlation_threshold": corr_threshold,
            "pruned_features_count": len(dropped_correlated),
            "dropped_pairs": dropped_correlated,
            "feature_importances": [
                {"feature": str(r["feature"]), "importance": round(float(r["importance"]), 6)}
                for _, r in importance_table.iterrows()
            ],
        },
        "validation_metrics": {
            "default": tuning_res["default_metrics"],
            "optimal": tuning_res["optimal_metrics"],
            "threshold_sweep": tuning_res["threshold_sweep"],
        },
        "test_metrics": {
            "winning_rf_default": test_metrics_def,
            "winning_rf_optimal": {
                **test_metrics_opt,
                "threshold": opt_threshold,
            },
        },
        "per_attack_recall_test": per_attack_df.to_dict(orient="index"),
        "inference_latency": latency_res,
        "comparison_vs_full_mvp": {
            "full_features_count": len(full_metadata.get("feature_columns", [])),
            "live_features_count": len(final_features),
            "accuracy_delta": round(test_metrics_opt["accuracy"] - full_metadata.get("test_metrics", {}).get("winning_rf_optimal", {}).get("accuracy", 0.0), 5),
            "f1_delta": round(test_metrics_opt["f1"] - full_metadata.get("test_metrics", {}).get("winning_rf_optimal", {}).get("f1", 0.0), 5),
            "latency_ratio": round(latency_res["us_per_flow"] / full_metadata.get("inference_latency", {}).get("us_per_flow", 1.0), 2) if full_metadata.get("inference_latency") else 1.0,
        },
    }

    # Save live pipeline and metadata using the enhanced save_model_bundle
    model_saved_path, meta_saved_path = save_model_bundle(
        pipeline=live_pipeline,
        metadata=live_metadata,
        model_dir=out_dir,
        filename=live_model_fname,
        metadata_filename=live_metadata_fname,
    )

    # Save live feature spec contract
    spec_saved_path = out_dir / live_spec_fname
    with open(spec_saved_path, "w", encoding="utf-8") as f:
        json.dump(feature_contract, f, indent=2)

    print(f"Saved live pipeline model to  : {model_saved_path} ({model_saved_path.stat().st_size / (1024 * 1024):.2f} MB)")
    print(f"Saved live model metadata to  : {meta_saved_path}")
    print(f"Saved live feature spec to    : {spec_saved_path}")

    # Print benchmark comparison
    print_comparison_benchmark(
        full_meta=full_metadata,
        live_meta=live_metadata,
        full_model_path=full_model_path,
        live_model_path=model_saved_path,
    )

    print("\n" + "=" * 80)
    print("PHASE 3 LIVE MODEL TRAINING COMPLETED SUCCESSFULLY")
    print(f"Total script duration: {time.time() - t_start:.2f}s ({(time.time() - t_start) / 60:.2f} min)")
    print("=" * 80)


if __name__ == "__main__":
    main()
