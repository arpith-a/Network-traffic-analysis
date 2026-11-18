"""
scripts/train.py
----------------
Full training, evaluation, threshold tuning, and diagnostic ablation pipeline
for the Network Traffic Analyzer (NTA) intrusion detection system (MVP Step M3).

This script performs:
1. Leakage-safe data loading and verification.
2. Chronological training & validation model selection:
   - Baseline Decision Tree
   - Multiple Random Forest candidates (with bounded depth, subsampling, and balanced weights)
   - Decision threshold tuning on the validation set
3. Final held-out test evaluation on chronological X_test (touched strictly once).
4. Diagnostic Ablation 1: Optimistic Random Split Comparison (proving empirical leakage).
5. Diagnostic Ablation 2: Destination Port shortcut check (with vs. without Destination Port).
6. Artifact persistence (models/rf_ids_pipeline.joblib, models/dt_baseline_pipeline.joblib,
   and models/model_metadata.json).

Supports '--dry-run' for rapid end-to-end verification.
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
import numpy as np
import pandas as pd
import psutil
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from nta.config import get_config, get_path
from nta.logger import get_logger
from nta.models.evaluate import (
    compute_binary_metrics,
    compute_per_attack_recall,
    measure_inference_latency,
    tune_threshold_on_val,
)
from nta.models.pipeline import (
    build_ids_pipeline,
    save_model_bundle,
)

logger = get_logger("nta.train")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate NTA intrusion detection models (M3)."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run fast verification on stratified subsample with reduced trees.",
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
        f"{name:<24} | "
        f"{m['accuracy']:>7.4f} | "
        f"{m['precision']:>7.4f} | "
        f"{m['recall']:>7.4f} | "
        f"{m['f1']:>7.4f} | "
        f"{roc_str:>7} | "
        f"{pr_str:>7} | "
        f"{m['false_positive_rate']:>7.4f} | "
        f"TP={cm.get('tp', 0):<6} FP={cm.get('fp', 0):<6} FN={cm.get('fn', 0):<6}"
    )


def print_metrics_table(header_title: str, results: List[Tuple[str, Dict[str, Any]]]) -> None:
    print(f"\n[ {header_title} ]")
    print(
        f"{'Model / Configuration':<24} | "
        f"{'Accuracy':>7} | "
        f"{'Precis.':>7} | "
        f"{'Recall':>7} | "
        f"{'F1':>7} | "
        f"{'ROC-AUC':>7} | "
        f"{'PR-AUC':>7} | "
        f"{'FPR':>7} | "
        f"Confusion Counts"
    )
    print("-" * 115)
    for name, m in results:
        print(format_metrics_row(name, m))


def main() -> None:
    args = parse_args()
    cfg = get_config()

    t_start = time.time()
    dry_run = args.dry_run

    # Determine output directory
    if args.output_dir is not None:
        out_dir = Path(args.output_dir)
    elif dry_run:
        out_dir = get_path("models_dir") / "_dryrun"
    else:
        out_dir = get_path("models_dir")

    out_dir.mkdir(parents=True, exist_ok=True)

    # Resource check
    vm = psutil.virtual_memory()
    phys_cores = psutil.cpu_count(logical=False) or 4
    log_cores = psutil.cpu_count(logical=True) or 4

    training_cfg = cfg.get("training", {})
    n_jobs = int(training_cfg.get("n_jobs", min(4, phys_cores)))
    target_col = str(training_cfg.get("target_col", "is_attack"))

    print("=" * 80)
    print("  NETWORK TRAFFIC ANALYZER — MODEL TRAINING & EVALUATION (M3)")
    print("=" * 80)
    print(f"Execution Mode   : {'DRY RUN (subsample)' if dry_run else 'FULL PRODUCTION RUN'}")
    print(f"Output Directory : {out_dir}")
    print(f"System Memory    : Total={vm.total / 1e9:.2f} GB | Avail={vm.available / 1e9:.2f} GB | Used={vm.used / 1e9:.2f} GB ({vm.percent}%)")
    print(f"CPU Utilization  : Physical Cores={phys_cores} | Logical Cores={log_cores} | n_jobs={n_jobs}")
    print()

    # -------------------------------------------------------------------------
    # STEP 1: LOAD PREPROCESSED DATA & VERIFY LEAKAGE BOUNDARY
    # -------------------------------------------------------------------------
    print("=" * 80)
    print("STEP 1: Loading Preprocessed Dataset & Verifying Leakage Rules")
    print("=" * 80)

    t0 = time.time()
    processed_dir = get_path("processed_data_dir")
    feat_path = processed_dir / "clean_features.joblib"
    meta_path = processed_dir / "clean_meta.joblib"
    spec_path = processed_dir / "preprocess_spec.json"

    if not feat_path.exists() or not meta_path.exists() or not spec_path.exists():
        raise FileNotFoundError(
            "Preprocessed artifacts missing. Please run scripts/build_dataset.py first."
        )

    features_df: pd.DataFrame = joblib.load(feat_path)
    meta_df: pd.DataFrame = joblib.load(meta_path)
    with open(spec_path, "r", encoding="utf-8") as f:
        preprocess_spec: Dict[str, Any] = json.load(f)

    load_time = time.time() - t0
    print(f"Loaded {len(features_df):,} rows x {len(features_df.columns)} features in {load_time:.2f}s")
    print(f"Feature matrix memory: {features_df.memory_usage(deep=True).sum() / 1e6:.1f} MB (float32)")

    # Assert shapes match
    assert len(features_df) == len(meta_df), "Features and Metadata row counts mismatch!"
    feature_columns = list(features_df.columns)

    # Leakage check: Verify feature set contains zero identifiers or labels
    forbidden = {"Flow ID", "Source IP", "Destination IP", "Source Port", "Timestamp", "Label", "is_attack", "row_id"}
    leaked = [c for c in feature_columns if c in forbidden]
    if leaked:
        raise ValueError(f"Leakage detected! Target or identifier columns in feature set: {leaked}")
    print("[PASS] Leakage Rule Verified: Zero identifier, timestamp, or label columns in features.")

    # -------------------------------------------------------------------------
    # STEP 2: CHRONOLOGICAL SPLIT PREPARATION & MODEL SELECTION
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("STEP 2: Chronological Split Training & Validation Selection")
    print("=" * 80)

    # Slice chronological splits (exclude 'purged' buffer rows)
    chrono_splits = meta_df["chrono_split"]
    train_mask = (chrono_splits == "train").to_numpy()
    val_mask = (chrono_splits == "val").to_numpy()
    test_mask = (chrono_splits == "test").to_numpy()

    if dry_run:
        print("[DRY RUN] Subsampling: 50,000 train rows, 10,000 val rows, 10,000 test rows...")
        np.random.seed(42)
        train_indices = np.where(train_mask)[0]
        val_indices = np.where(val_mask)[0]
        test_indices = np.where(test_mask)[0]

        train_sub = np.random.choice(train_indices, size=min(50000, len(train_indices)), replace=False)
        val_sub = np.random.choice(val_indices, size=min(10000, len(val_indices)), replace=False)
        test_sub = np.random.choice(test_indices, size=min(10000, len(test_indices)), replace=False)

        X_train = features_df.iloc[train_sub]
        y_train = meta_df.iloc[train_sub][target_col].to_numpy(dtype=np.int8)
        labels_train = meta_df.iloc[train_sub]["Label"]

        X_val = features_df.iloc[val_sub]
        y_val = meta_df.iloc[val_sub][target_col].to_numpy(dtype=np.int8)
        labels_val = meta_df.iloc[val_sub]["Label"]

        X_test = features_df.iloc[test_sub]
        y_test = meta_df.iloc[test_sub][target_col].to_numpy(dtype=np.int8)
        labels_test = meta_df.iloc[test_sub]["Label"]
    else:
        X_train = features_df[train_mask]
        y_train = meta_df.loc[train_mask, target_col].to_numpy(dtype=np.int8)
        labels_train = meta_df.loc[train_mask, "Label"]

        X_val = features_df[val_mask]
        y_val = meta_df.loc[val_mask, target_col].to_numpy(dtype=np.int8)
        labels_val = meta_df.loc[val_mask, "Label"]

        X_test = features_df[test_mask]
        y_test = meta_df.loc[test_mask, target_col].to_numpy(dtype=np.int8)
        labels_test = meta_df.loc[test_mask, "Label"]

    print(f"Chronological Splits : Train={len(X_train):,} | Val={len(X_val):,} | Test={len(X_test):,}")
    print(f"Train Attack Ratio   : {np.mean(y_train == 1) * 100:.2f}% ({np.sum(y_train == 1):,} attack flows)")
    print(f"Val Attack Ratio     : {np.mean(y_val == 1) * 100:.2f}% ({np.sum(y_val == 1):,} attack flows)")
    print(f"Test Attack Ratio    : {np.mean(y_test == 1) * 100:.2f}% ({np.sum(y_test == 1):,} attack flows)")

    # 1. Baseline Decision Tree
    print("\n--- Training Baseline Decision Tree ---")
    dt_params = dict(training_cfg.get("dt_baseline_params", {
        "max_depth": 15,
        "min_samples_leaf": 10,
        "class_weight": "balanced",
        "random_state": 42,
    }))
    dt_clf = DecisionTreeClassifier(**dt_params)
    dt_pipeline = build_ids_pipeline(dt_clf, feature_columns=feature_columns)

    t_dt_start = time.time()
    dt_pipeline.fit(X_train, y_train)
    t_dt_fit = time.time() - t_dt_start

    val_dt_preds = dt_pipeline.predict(X_val)
    val_dt_probs = dt_pipeline.predict_proba(X_val)[:, 1]
    val_dt_metrics = compute_binary_metrics(y_val, val_dt_preds, val_dt_probs)
    print(f"Decision Tree fit in {t_dt_fit:.2f}s | Val F1: {val_dt_metrics['f1']:.4f}")

    # 2. Random Forest Candidates
    rf_candidates_cfg = training_cfg.get("rf_candidates", [])
    if not rf_candidates_cfg:
        # Default fallback configurations
        rf_candidates_cfg = [
            {
                "name": "rf_depth16_100trees",
                "n_estimators": 100,
                "max_depth": 16,
                "min_samples_leaf": 5,
                "max_features": "sqrt",
                "max_samples": 0.25,
                "class_weight": "balanced_subsample",
                "random_state": 42,
            },
            {
                "name": "rf_depth24_150trees",
                "n_estimators": 150,
                "max_depth": 24,
                "min_samples_leaf": 2,
                "max_features": "sqrt",
                "max_samples": 0.25,
                "class_weight": "balanced_subsample",
                "random_state": 42,
            },
        ]

    val_rf_results: List[Tuple[str, Any, Dict[str, Any], np.ndarray]] = []

    for c_cfg in rf_candidates_cfg:
        c_name = str(c_cfg["name"])
        n_trees = 10 if dry_run else int(c_cfg.get("n_estimators", 100))
        max_d = int(c_cfg.get("max_depth", 16))
        min_leaf = int(c_cfg.get("min_samples_leaf", 5))
        max_feat = c_cfg.get("max_features", "sqrt")
        max_samp = float(c_cfg.get("max_samples", 0.25))
        c_weight = c_cfg.get("class_weight", "balanced_subsample")
        r_state = int(c_cfg.get("random_state", 42))

        print(f"\n--- Training Candidate: {c_name} (trees={n_trees}, depth={max_d}, leaf={min_leaf}, max_samples={max_samp}) ---")
        rf_clf = RandomForestClassifier(
            n_estimators=n_trees,
            max_depth=max_d,
            min_samples_leaf=min_leaf,
            max_features=max_feat,
            max_samples=max_samp,
            class_weight=c_weight,
            n_jobs=n_jobs,
            random_state=r_state,
        )
        rf_pipe = build_ids_pipeline(rf_clf, feature_columns=feature_columns)

        t_rf_start = time.time()
        rf_pipe.fit(X_train, y_train)
        t_rf_fit = time.time() - t_rf_start

        val_probs = rf_pipe.predict_proba(X_val)[:, 1]
        val_preds = (val_probs >= 0.50).astype(int)
        val_m = compute_binary_metrics(y_val, val_preds, val_probs)
        print(f"Fit in {t_rf_fit:.2f}s | Val F1: {val_m['f1']:.4f} | Precis: {val_m['precision']:.4f} | Recall: {val_m['recall']:.4f}")

        val_rf_results.append((c_name, rf_pipe, val_m, val_probs))

    # Print Validation Selection Table
    val_table_data = [("DT Baseline", val_dt_metrics)] + [(name, m) for name, _, m, _ in val_rf_results]
    print_metrics_table("Validation Comparison & Model Selection", val_table_data)

    # Pick Winning RF based on Validation F1
    winning_rf_name, winning_rf_pipeline, winning_val_m, winning_val_probs = max(
        val_rf_results, key=lambda x: x[2]["f1"]
    )
    print(f"\nWINNING ARCHITECTURE: '{winning_rf_name}' (Validation F1 = {winning_val_m['f1']:.4f})")

    # 3. Decision Threshold Tuning on Validation Probabilities
    print("\n--- Tuning Decision Threshold on Validation Probabilities ---")
    tuning_res = tune_threshold_on_val(y_val, winning_val_probs, min_threshold=0.20, max_threshold=0.80, step=0.05)
    optimal_th = float(tuning_res["optimal_threshold"])
    optimal_val_f1 = float(tuning_res["optimal_f1"])
    print(f"Default Threshold (0.50) : F1={tuning_res['default_metrics']['f1']:.4f} | Recall={tuning_res['default_metrics']['recall']:.4f} | FPR={tuning_res['default_metrics']['false_positive_rate']:.4f}")
    print(f"Optimal Threshold ({optimal_th:.2f}) : F1={optimal_val_f1:.4f} | Recall={tuning_res['optimal_metrics']['recall']:.4f} | FPR={tuning_res['optimal_metrics']['false_positive_rate']:.4f}")

    # -------------------------------------------------------------------------
    # STEP 3: FINAL HELD-OUT CHRONOLOGICAL TEST EVALUATION
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("STEP 3: Final Held-Out Test Evaluation (Touch X_test Strictly Once)")
    print("=" * 80)

    # 1. Evaluate DT on Test
    test_dt_preds = dt_pipeline.predict(X_test)
    test_dt_probs = dt_pipeline.predict_proba(X_test)[:, 1]
    test_dt_metrics = compute_binary_metrics(y_test, test_dt_preds, test_dt_probs)

    # 2. Evaluate Winning RF on Test (at default 0.50 threshold and tuned threshold)
    test_rf_probs = winning_rf_pipeline.predict_proba(X_test)[:, 1]
    test_rf_preds_def = (test_rf_probs >= 0.50).astype(int)
    test_rf_preds_opt = (test_rf_probs >= optimal_th).astype(int)

    test_rf_m_def = compute_binary_metrics(y_test, test_rf_preds_def, test_rf_probs)
    test_rf_m_opt = compute_binary_metrics(y_test, test_rf_preds_opt, test_rf_probs)

    test_table_data = [
        ("DT Baseline (th=0.50)", test_dt_metrics),
        (f"Winning RF (th=0.50)", test_rf_m_def),
        (f"Winning RF (th={optimal_th:.2f})", test_rf_m_opt),
    ]
    print_metrics_table("Chronological Held-Out Test Results", test_table_data)

    # 3. Per-Attack-Type Detection Breakdown on Test Set
    print("\n[ Per-Attack-Type Detection Table on Chronological Test Set ]")
    attack_report_rf = compute_per_attack_recall(labels_test, test_rf_preds_def, benign_label="BENIGN")
    attack_report_dt = compute_per_attack_recall(labels_test, test_dt_preds, benign_label="BENIGN")

    # Combine for clean side-by-side display
    display_attack_df = pd.DataFrame({
        "Type": attack_report_rf["Type"],
        "Total Flows": attack_report_rf["Total Flows"],
        "RF Detected": attack_report_rf["Detected as Attack"],
        "RF Recall (%)": attack_report_rf["Detection Rate (%)"],
        "DT Detected": attack_report_dt["Detected as Attack"],
        "DT Recall (%)": attack_report_dt["Detection Rate (%)"],
    })
    print(display_attack_df.to_string())

    # 4. Measure Inference Latency
    latency_sample_size = min(50000, len(X_test))
    print(f"\n--- Measuring Inference Latency on {latency_sample_size:,} Test Flows ---")
    latency_sample = X_test.iloc[:latency_sample_size]
    latency_res = measure_inference_latency(winning_rf_pipeline, latency_sample, n_runs=3)
    print(f"Sample Size     : {latency_res['sample_size']:,} flows")
    print(f"Average Latency : {latency_res['us_per_flow']:.2f} microseconds / flow")
    print(f"Throughput      : {latency_res['flows_per_second']:,} flows / second")

    # 5. Top 20 Feature Importances
    print("\n--- Top 20 Most Informative Features (Winning RF) ---")
    rf_estimator = winning_rf_pipeline.named_steps["classifier"]
    raw_importances = rf_estimator.feature_importances_
    sorted_feat_indices = np.argsort(raw_importances)[::-1]
    top_20_features: List[Dict[str, Any]] = []

    for rank, idx in enumerate(sorted_feat_indices[:20], start=1):
        f_name = feature_columns[idx]
        f_imp = float(raw_importances[idx])
        top_20_features.append({"feature": f_name, "importance": round(f_imp, 6)})
        print(f"  {rank:>2}. {f_name:<36} : {f_imp * 100:>6.3f}%")

    # -------------------------------------------------------------------------
    # STEP 4: DIAGNOSTIC ABLATION 1 — OPTIMISTIC RANDOM SPLIT COMPARISON
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("STEP 4: Diagnostic Ablation 1 — Optimistic Random Split Comparison")
    print("=" * 80)
    print("Hypothesis: Random splitting leaks temporal correlation, inflating test scores.")

    rand_train_mask = (meta_df["random_split"] == "train").to_numpy()
    rand_test_mask = (meta_df["random_split"] == "test").to_numpy()

    if dry_run:
        np.random.seed(42)
        r_tr_idx = np.where(rand_train_mask)[0]
        r_te_idx = np.where(rand_test_mask)[0]
        r_tr_sub = np.random.choice(r_tr_idx, size=min(50000, len(r_tr_idx)), replace=False)
        r_te_sub = np.random.choice(r_te_idx, size=min(10000, len(r_te_idx)), replace=False)

        X_rand_tr = features_df.iloc[r_tr_sub]
        y_rand_tr = meta_df.iloc[r_tr_sub][target_col].to_numpy(dtype=np.int8)
        X_rand_te = features_df.iloc[r_te_sub]
        y_rand_te = meta_df.iloc[r_te_sub][target_col].to_numpy(dtype=np.int8)
        labels_rand_te = meta_df.iloc[r_te_sub]["Label"]
    else:
        X_rand_tr = features_df[rand_train_mask]
        y_rand_tr = meta_df.loc[rand_train_mask, target_col].to_numpy(dtype=np.int8)
        X_rand_te = features_df[rand_test_mask]
        y_rand_te = meta_df.loc[rand_test_mask, target_col].to_numpy(dtype=np.int8)
        labels_rand_te = meta_df.loc[rand_test_mask, "Label"]

    # Fresh instance of winning RF architecture
    rf_win_params = rf_estimator.get_params()
    rand_rf_clf = RandomForestClassifier(**rf_win_params)
    rand_rf_pipe = build_ids_pipeline(rand_rf_clf, feature_columns=feature_columns)

    t_rand_start = time.time()
    rand_rf_pipe.fit(X_rand_tr, y_rand_tr)
    t_rand_fit = time.time() - t_rand_start

    rand_test_probs = rand_rf_pipe.predict_proba(X_rand_te)[:, 1]
    rand_test_preds = (rand_test_probs >= 0.50).astype(int)
    rand_test_metrics = compute_binary_metrics(y_rand_te, rand_test_preds, rand_test_probs)
    rand_attack_report = compute_per_attack_recall(labels_rand_te, rand_test_preds, benign_label="BENIGN")

    print(f"Random Split model fit in {t_rand_fit:.2f}s")
    ablation_split_table = [
        ("Chronological Test", test_rf_m_def),
        ("Random Split Test", rand_test_metrics),
    ]
    print_metrics_table("Ablation 1: Chronological vs. Optimistic Random Split", ablation_split_table)

    # Memory cleanup for ablation 1
    del X_rand_tr, y_rand_tr, X_rand_te, y_rand_te, rand_rf_clf, rand_rf_pipe
    gc.collect()

    # -------------------------------------------------------------------------
    # STEP 5: DIAGNOSTIC ABLATION 2 — DESTINATION PORT SHORTCUT CHECK
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("STEP 5: Diagnostic Ablation 2 — Destination Port Shortcut Check")
    print("=" * 80)
    print("Hypothesis: Models might overfit to Destination Port numbers (e.g. 80, 21, 22).")

    has_dport = "Destination Port" in feature_columns
    dport_ablation_results: Optional[Dict[str, Any]] = None

    if has_dport:
        no_dport_features = [c for c in feature_columns if c != "Destination Port"]
        X_train_no_dp = X_train[no_dport_features]
        X_test_no_dp = X_test[no_dport_features]

        no_dp_clf = RandomForestClassifier(**rf_win_params)
        no_dp_pipe = build_ids_pipeline(no_dp_clf, feature_columns=no_dport_features)

        t_dp_start = time.time()
        no_dp_pipe.fit(X_train_no_dp, y_train)
        t_dp_fit = time.time() - t_dp_start

        no_dp_probs = no_dp_pipe.predict_proba(X_test_no_dp)[:, 1]
        no_dp_preds = (no_dp_probs >= 0.50).astype(int)
        no_dp_metrics = compute_binary_metrics(y_test, no_dp_preds, no_dp_probs)
        no_dp_attack_report = compute_per_attack_recall(labels_test, no_dp_preds, benign_label="BENIGN")

        print(f"No-Destination-Port model fit in {t_dp_fit:.2f}s")
        ablation_dp_table = [
            ("With Destination Port", test_rf_m_def),
            ("Without Destination Port", no_dp_metrics),
        ]
        print_metrics_table("Ablation 2: Destination Port Sensitivity", ablation_dp_table)

        dport_ablation_results = {
            "metrics": no_dp_metrics,
            "per_attack_recall": no_dp_attack_report.to_dict(orient="index"),
        }

        # Memory cleanup for ablation 2
        del X_train_no_dp, X_test_no_dp, no_dp_clf, no_dp_pipe
        gc.collect()
    else:
        print("[SKIP] 'Destination Port' not present in feature set.")

    # -------------------------------------------------------------------------
    # STEP 6: ARTIFACTS PERSISTENCE
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("STEP 6: Persisting Production Pipeline & Metadata Artifacts")
    print("=" * 80)

    # Save baseline Decision Tree pipeline
    dt_path = out_dir / "dt_baseline_pipeline.joblib"
    logger.info("Saving baseline Decision Tree pipeline to %s", dt_path)
    joblib.dump(dt_pipeline, dt_path, compress=3)

    # Save winning Random Forest bundle
    metadata: Dict[str, Any] = {
        "model_name": winning_rf_name,
        "target_name": target_col,
        "benign_label": "BENIGN",
        "decision_threshold": optimal_th,
        "default_threshold": 0.50,
        "training_timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "split_strategy": str(training_cfg.get("split_strategy", "chronological_per_file_label")),
        "feature_columns": feature_columns,
        "hyperparameters": rf_estimator.get_params(),
        "dt_hyperparameters": dt_clf.get_params(),
        "validation_metrics": {
            **winning_val_m,
            "dt_baseline": val_dt_metrics,
            "winning_rf_default": winning_val_m,
            "winning_rf_optimal": tuning_res["optimal_metrics"],
            "candidates_evaluated": [
                {"name": name, "val_metrics": m} for name, _, m, _ in val_rf_results
            ],
            "threshold_sweep": tuning_res["threshold_sweep"],
        },
        "test_metrics": {
            **test_rf_m_def,
            "dt_baseline": test_dt_metrics,
            "winning_rf_default": test_rf_m_def,
            "winning_rf_optimal": test_rf_m_opt,
        },
        "top_20_features": top_20_features,
        "per_attack_recall_test": attack_report_rf.to_dict(orient="index"),
        "inference_latency": latency_res,
        "ablations": {
            "optimistic_random_split": {
                "test_metrics": rand_test_metrics,
                "per_attack_recall": rand_attack_report.to_dict(orient="index"),
            },
            "destination_port_ablation": dport_ablation_results,
        },
    }

    rf_model_path, metadata_path = save_model_bundle(
        pipeline=winning_rf_pipeline,
        metadata=metadata,
        model_dir=out_dir,
        filename="rf_ids_pipeline.joblib",
    )

    total_pipeline_time = time.time() - t_start
    print(f"Artifacts successfully saved to {out_dir}:")
    print(f"  1. {rf_model_path.name}  ({rf_model_path.stat().st_size / 1e6:.2f} MB)")
    print(f"  2. {metadata_path.name}  ({metadata_path.stat().st_size / 1e3:.2f} KB)")
    print(f"  3. {dt_path.name}        ({dt_path.stat().st_size / 1e6:.2f} MB)")
    print(f"\nPipeline completed in {total_pipeline_time:.1f}s ({total_pipeline_time / 60:.2f} mins).")


if __name__ == "__main__":
    main()
