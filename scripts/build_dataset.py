"""
scripts/build_dataset.py
------------------------
Full end-to-end data cleaning, standardization, and leakage-safe dataset builder.

What it does:
  1. Streams raw CIC-IDS2017 CSV files and records file-level row positions.
  2. Verifies on real data that 'Fwd Header Length' and 'Fwd Header Length.1' are identical.
  3. Standardizes features to float32, normalizes labels, and parses timestamps.
  4. Drops invalid rows (empty comma-only rows, blank labels, negative flow durations).
  5. Performs exact row deduplication keeping the earliest row by timestamp.
  6. Executes chronological splits with boundary purges and stratified random splits.
  7. Eliminates constant columns fitted exclusively on training rows.
  8. Saves compressed joblib datasets, metadata, and specification JSONs.
  9. Enforces strict leakage verification checks (L1 through L6).

Why this matters:
  A production IDS model fails if data is corrupted by train-test contamination.
  This script creates a reproducible, verified dataset foundation ensuring zero
  leakage across all evaluation phases.

Usage:
  python scripts/build_dataset.py [--output-dir DIR] [--max-files N] [--nrows N]
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import psutil

from nta.config import get_config, get_path
from nta.data.loader import iter_chunks, list_dataset_files
from nta.logger import get_logger
from nta.preprocess.cleaning import (
    IDENTIFIER_COLUMNS,
    add_is_attack,
    drop_invalid_rows,
    normalize_labels,
    parse_timestamps,
    standardize_flows,
)
from nta.preprocess.spec import save_spec
from nta.preprocess.splitting import (
    chronological_split,
    dedupe_keep_first,
    random_split,
    split_report,
)

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clean CIC-IDS2017 dataset and build leakage-safe splits.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory to save clean datasets (default: data/processed).",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=None,
        help="Maximum files to process (useful for dry runs).",
    )
    parser.add_argument(
        "--nrows",
        type=int,
        default=None,
        help="Maximum rows to read per file (useful for fast dry runs).",
    )
    return parser.parse_args()


def get_memory_info() -> str:
    vm = psutil.virtual_memory()
    return f"Used: {vm.used / (1024**3):.2f} GB | Avail: {vm.available / (1024**3):.2f} GB | Total: {vm.total / (1024**3):.2f} GB"


def main() -> None:
    start_total_time = time.time()
    args = parse_args()

    cfg = get_config()
    out_dir = Path(args.output_dir) if args.output_dir else get_path("processed_data_dir")
    out_dir.mkdir(parents=True, exist_ok=True)

    timestamp_formats = cfg.get("data", {}).get(
        "timestamp_formats", ["%d/%m/%Y %H:%M:%S", "%d/%m/%Y %H:%M"]
    )
    pm_hour_threshold = int(cfg.get("data", {}).get("pm_hour_threshold", 8))

    train_frac = float(cfg.get("training", {}).get("train_fraction", 0.70))
    val_frac = float(cfg.get("training", {}).get("validation_fraction", 0.15))
    test_frac = float(cfg.get("training", {}).get("test_fraction", 0.15))
    assert abs((train_frac + val_frac + test_frac) - 1.0) < 1e-6, (
        f"Fractions must sum to 1.0, got {train_frac + val_frac + test_frac}"
    )

    purge_seconds = int(cfg.get("training", {}).get("purge_seconds", 120))
    max_purge_frac = float(cfg.get("training", {}).get("max_purge_fraction", 0.25))
    min_group_size_purge = int(cfg.get("training", {}).get("min_group_size_for_purge", 500))
    seed = int(cfg.get("training", {}).get("random_state", 42))

    print("=" * 80)
    print("  NETWORK TRAFFIC ANALYZER — DATASET BUILDER (M2)")
    print("=" * 80)
    print(f"Output directory : {out_dir}")
    print(f"Initial Memory   : {get_memory_info()}")
    print(f"Split Parameters : train={train_frac:.2f}, val={val_frac:.2f}, test={test_frac:.2f}, purge={purge_seconds}s")
    if args.nrows:
        print(f"DRY RUN ACTIVE   : --nrows={args.nrows}")
    print()

    # Discover raw files
    raw_files = list_dataset_files()
    if not raw_files:
        print("[FAIL] No CSV files found in data/raw.")
        sys.exit(1)

    if args.max_files:
        raw_files = raw_files[:args.max_files]

    # -------------------------------------------------------------------------
    # STEP 1, 2, 3: STREAM, STANDARDIZE, PARSE, AND CLEAN PER FILE
    # -------------------------------------------------------------------------
    print("=" * 80)
    print("STEP 1-3: Streaming, Schema Verification, Standardization & Cleaning")
    print("=" * 80)

    total_raw_rows = 0
    funnel_missing_label = 0
    funnel_all_features_nan = 0
    funnel_negative_duration = 0

    accumulated_features: list[pd.DataFrame] = []
    accumulated_meta: list[pd.DataFrame] = []

    overall_hour_histogram: Counter[int] = Counter()

    for f_idx, file_path in enumerate(raw_files, start=1):
        f_start_time = time.time()
        file_name = file_path.name
        print(f"\n[{f_idx}/{len(raw_files)}] Processing file: {file_name}")

        file_raw_rows = 0
        file_kept_rows = 0
        file_hour_hist: Counter[int] = Counter()

        chunk_kwargs: dict[str, Any] = {"chunksize": 200_000}
        if args.nrows:
            chunk_kwargs["nrows"] = args.nrows

        for chunk_df in iter_chunks(file_path, **chunk_kwargs):
            chunk_len = len(chunk_df)
            file_raw_rows += chunk_len
            total_raw_rows += chunk_len

            # Assign 0-based file_row before any drops
            start_pos = file_raw_rows - chunk_len
            chunk_file_rows = np.arange(start_pos, file_raw_rows, dtype=np.int32)

            # Step 2: Verify Fwd Header Length and Fwd Header Length.1 are identical
            if "Fwd Header Length" in chunk_df.columns and "Fwd Header Length.1" in chunk_df.columns:
                # Compare series (allowing NaN == NaN)
                s1 = chunk_df["Fwd Header Length"]
                s2 = chunk_df["Fwd Header Length.1"]
                if not s1.equals(s2):
                    # Check if mismatch occurs on non-NaN rows
                    valid_mask = s1.notna() & s2.notna()
                    if (s1[valid_mask] != s2[valid_mask]).any():
                        print(f"[FATAL] Fwd Header Length and Fwd Header Length.1 differ in {file_name}!")
                        sys.exit(1)

            # Step 3: Standardize flows (drops duplicate header, converts features to float32)
            std_df, std_stats = standardize_flows(chunk_df)

            # Raw hours histogram audit before parsing
            if "Timestamp" in std_df.columns:
                ts_str = std_df["Timestamp"].dropna().astype(str).str.strip()
                time_parts = ts_str.str.split(" ").str[1]
                hour_parts = time_parts.str.split(":").str[0].dropna()
                valid_hours = pd.to_numeric(hour_parts, errors="coerce").dropna().astype(int)
                file_hour_hist.update(valid_hours.tolist())
                overall_hour_histogram.update(valid_hours.tolist())

                parsed_ts, ts_stats = parse_timestamps(
                    std_df["Timestamp"],
                    formats=timestamp_formats,
                    pm_hour_threshold=pm_hour_threshold,
                )
            else:
                parsed_ts = pd.Series(pd.NaT, index=std_df.index)

            # Normalize labels
            if "Label" in std_df.columns:
                norm_lbl = normalize_labels(std_df["Label"])
            else:
                norm_lbl = pd.Series("BENIGN", index=std_df.index).astype("category")

            is_atk = add_is_attack(norm_lbl, benign_label=cfg.get("data", {}).get("benign_label", "BENIGN"))

            # Assemble meta
            meta_chunk = pd.DataFrame(index=std_df.index)
            meta_chunk["source_file"] = file_name
            meta_chunk["file_row"] = chunk_file_rows
            for id_col in IDENTIFIER_COLUMNS:
                if id_col == "Timestamp":
                    meta_chunk["timestamp"] = parsed_ts
                elif id_col in std_df.columns:
                    meta_chunk[id_col] = std_df[id_col]
                else:
                    meta_chunk[id_col] = np.nan
            meta_chunk["Label"] = norm_lbl
            meta_chunk["is_attack"] = is_atk

            # Separate features
            meta_column_names = set(IDENTIFIER_COLUMNS) | {"Label", "is_attack", "source_file", "file_row", "row_id"}
            feat_cols = [c for c in std_df.columns if c not in meta_column_names]
            feat_chunk = std_df[feat_cols].astype("float32")

            # Drop invalid rows (training helper: empty trailing rows, blank label, neg duration)
            combined_chunk = pd.concat([feat_chunk, meta_chunk], axis=1)
            clean_chunk, drop_counts = drop_invalid_rows(combined_chunk, label_col="Label")

            funnel_missing_label += drop_counts["missing_label"]
            funnel_all_features_nan += drop_counts["all_features_nan"]
            funnel_negative_duration += drop_counts["negative_duration"]

            kept_cnt = len(clean_chunk)
            file_kept_rows += kept_cnt

            if kept_cnt > 0:
                accumulated_features.append(clean_chunk[feat_cols].astype("float32"))
                accumulated_meta.append(clean_chunk[meta_chunk.columns])

            # Free memory
            del chunk_df, std_df, meta_chunk, feat_chunk, combined_chunk, clean_chunk
            gc.collect()

        f_elapsed = time.time() - f_start_time
        print(f"       Raw rows: {file_raw_rows:,} | Kept rows: {file_kept_rows:,} | Time: {f_elapsed:.1f}s")
        print(f"       Raw hour distribution: {dict(sorted(file_hour_hist.items()))}")

    # Check for invalid hours in raw histogram
    invalid_hours = [h for h in overall_hour_histogram.keys() if h in [0, 6, 7] or h >= 13]
    if invalid_hours:
        print(f"[FATAL] Found unexpected raw timestamp hours: {invalid_hours}! Expected only hours 8-12 and 1-5.")
        sys.exit(1)

    print("\n[PASS] Raw hour distribution across all files strictly matches expected working hours (8-12 and 1-5).")

    # Combine accumulated frames
    print("\nConcatenating accumulated chunks...")
    features_df = pd.concat(accumulated_features, ignore_index=True)
    del accumulated_features
    gc.collect()

    meta_df = pd.concat(accumulated_meta, ignore_index=True)
    del accumulated_meta
    gc.collect()

    # Assign global running row_id
    features_df.index = np.arange(len(features_df), dtype=np.int64)
    features_df.index.name = "row_id"
    meta_df.index = features_df.index

    print(f"Total valid cleaned rows: {len(features_df):,} | Memory: {get_memory_info()}")

    # -------------------------------------------------------------------------
    # STEP 4: DEDUPLICATION (BEFORE SPLITTING)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("STEP 4: Exact Deduplication (Order by timestamp, then file_row)")
    print("=" * 80)
    t_dedupe_start = time.time()

    # Sortable order key: composite timestamp + file_row
    order_key = meta_df["timestamp"].astype("int64") * 1_000_000 + meta_df["file_row"]

    keep_mask, removed_by_label, conflict_stats = dedupe_keep_first(
        features=features_df,
        labels=meta_df["Label"],
        order_key=order_key,
    )

    funnel_exact_duplicates = int((~keep_mask).sum())
    features_df = features_df.loc[keep_mask].copy()
    meta_df = meta_df.loc[keep_mask].copy()

    # Re-index
    features_df.index = np.arange(len(features_df), dtype=np.int64)
    features_df.index.name = "row_id"
    meta_df.index = features_df.index

    print(f"Exact duplicates removed : {funnel_exact_duplicates:,}")
    print("Per-label duplicates removed breakdown:")
    for lbl, cnt in sorted(removed_by_label.items(), key=lambda x: x[1], reverse=True):
        print(f"  {lbl:<32}: {cnt:,}")

    print(f"Label conflicts detected  : {conflict_stats['distinct_conflicting_feature_vectors']:,} distinct feature vectors")
    print(f"Rows with label conflicts : {conflict_stats['total_rows_with_conflicting_labels']:,} rows")
    print(f"Deduplication completed in: {time.time() - t_dedupe_start:.2f}s | Rows remaining: {len(features_df):,}")

    # -------------------------------------------------------------------------
    # STEP 5: DATASET SPLITTING (CHRONOLOGICAL & RANDOM)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("STEP 5: Executing Chronological Split (with Purge) & Random Split")
    print("=" * 80)
    t_split_start = time.time()

    chrono_splits, fallback_groups = chronological_split(
        meta=meta_df,
        group_cols=["source_file", "Label"],
        train_frac=train_frac,
        val_frac=val_frac,
        purge_seconds=purge_seconds,
        max_purge_fraction=max_purge_frac,
        min_group_size_for_purge=min_group_size_purge,
    )
    meta_df["chrono_split"] = chrono_splits

    rand_splits = random_split(
        labels=meta_df["Label"],
        train_frac=train_frac,
        val_frac=val_frac,
        seed=seed,
    )
    meta_df["random_split"] = rand_splits

    print(f"Splits generated in {time.time() - t_split_start:.2f}s")
    print(f"Fallback groups count (no-purge or tiny): {len(fallback_groups)}")

    # -------------------------------------------------------------------------
    # STEP 6: CONSTANT-COLUMN DETECTION (TRAIN ROWS ONLY)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("STEP 6: Constant-Column Detection (Fitted Strictly on Train Rows)")
    print("=" * 80)
    t_const_start = time.time()

    train_mask = meta_df["chrono_split"] == "train"
    train_row_count = int(train_mask.sum())
    assert train_row_count > 0, "No train rows available to fit constant columns!"

    train_features = features_df.loc[train_mask]
    dropped_constant_columns: list[str] = []

    for col in train_features.columns:
        n_uniques = train_features[col].dropna().nunique()
        if n_uniques <= 1:
            dropped_constant_columns.append(col)

    print(f"Evaluated {len(features_df.columns)} feature columns across {train_row_count:,} TRAIN rows.")
    if dropped_constant_columns:
        print(f"Detected {len(dropped_constant_columns)} constant columns (unique values <= 1 in train):")
        for c in sorted(dropped_constant_columns):
            val = train_features[c].dropna().iloc[0] if not train_features[c].dropna().empty else "all-NaN"
            print(f"  - {c} (constant value = {val})")
        features_df = features_df.drop(columns=dropped_constant_columns)
    else:
        print("No constant columns detected in training data.")

    final_feature_columns = list(features_df.columns)
    print(f"Final feature column count: {len(final_feature_columns)}")

    # -------------------------------------------------------------------------
    # STEP 7: SAVE CLEAN DATASETS & PREPROCESS SPECIFICATION
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("STEP 7: Persisting Artifacts to disk")
    print("=" * 80)
    t_save_start = time.time()

    clean_features_path = out_dir / "clean_features.joblib"
    clean_meta_path = out_dir / "clean_meta.joblib"
    preprocess_spec_path = out_dir / "preprocess_spec.json"
    split_report_path = out_dir / "split_report.json"

    print(f"Saving {clean_features_path.name}...")
    joblib.dump(features_df, clean_features_path, compress=3)

    print(f"Saving {clean_meta_path.name}...")
    joblib.dump(meta_df, clean_meta_path, compress=3)

    # Class names and label counts
    class_names = sorted(list(meta_df["Label"].unique().astype(str)))

    dropped_columns_info = {
        "Fwd Header Length.1": "Duplicate header column renamed by pandas; verified identical to Fwd Header Length",
    }
    for c in dropped_constant_columns:
        dropped_columns_info[c] = "Zero-variance (constant) column evaluated on chronological training rows"

    spec_dict = {
        "dataset_name": "CIC-IDS2017 Clean Preprocessed Split",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "library_versions": {
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "joblib": joblib.__version__,
            "psutil": psutil.__version__,
        },
        "feature_columns": final_feature_columns,
        "identifier_columns_present": [c for c in IDENTIFIER_COLUMNS if c in meta_df.columns],
        "dropped_columns": dropped_columns_info,
        "label_column": "Label",
        "benign_label": cfg.get("data", {}).get("benign_label", "BENIGN"),
        "class_names": class_names,
        "timestamp_rule": {
            "formats": timestamp_formats,
            "pm_hour_threshold": pm_hour_threshold,
            "rule_description": "Raw hours < pm_hour_threshold are shifted by +12 hours (afternoon conversion).",
            "verified_raw_hours": dict(sorted(overall_hour_histogram.items())),
        },
        "split_parameters": {
            "train_fraction": train_frac,
            "validation_fraction": val_frac,
            "test_fraction": test_frac,
            "purge_seconds": purge_seconds,
            "max_purge_fraction": max_purge_frac,
            "min_group_size_for_purge": min_group_size_purge,
            "random_seed": seed,
        },
        "conflict_statistics": conflict_stats,
    }
    save_spec(spec_dict, preprocess_spec_path)

    # Split reports
    chrono_report_df = split_report(meta_df, "chrono_split")
    random_report_df = split_report(meta_df, "random_split")

    split_reports_dict = {
        "chronological_split": chrono_report_df.to_dict(),
        "random_split": random_report_df.to_dict(),
        "fallback_groups": fallback_groups,
    }
    with split_report_path.open("w", encoding="utf-8") as fh:
        json.dump(split_reports_dict, fh, indent=2)

    print(f"Artifacts saved in {time.time() - t_save_start:.2f}s")

    # -------------------------------------------------------------------------
    # STEP 8: PRINT DATA FUNNEL & PER-LABEL SPLIT TABLES
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("STEP 8: DATA FUNNEL SUMMARY")
    print("=" * 80)
    print(f"  1. Raw data rows read                : {total_raw_rows:>10,}")
    print(f"  2. Removed: Missing / blank label     : {funnel_missing_label:>10,}")
    print(f"  3. Removed: All-NaN feature rows      : {funnel_all_features_nan:>10,}")
    print(f"  4. Removed: Negative Flow Duration    : {funnel_negative_duration:>10,}")
    print(f"  5. Removed: Exact duplicates (hash)   : {funnel_exact_duplicates:>10,}")
    print(f"  -------------------------------------------------------------")
    print(f"  6. Clean rows after filtering         : {len(features_df):>10,}")
    chrono_purged = int((meta_df["chrono_split"] == "purged").sum())
    chrono_train = int((meta_df["chrono_split"] == "train").sum())
    chrono_val = int((meta_df["chrono_split"] == "val").sum())
    chrono_test = int((meta_df["chrono_split"] == "test").sum())
    print(f"  7. Chronological: Purged boundary rows: {chrono_purged:>10,}")
    print(f"  8. Chronological: Train rows          : {chrono_train:>10,}")
    print(f"  9. Chronological: Validation rows     : {chrono_val:>10,}")
    print(f" 10. Chronological: Test rows           : {chrono_test:>10,}")

    print("\n[ Chronological Split: Class Counts Table ]")
    print(chrono_report_df.to_string())

    print("\n[ Stratified Random Split: Class Counts Table ]")
    print(random_report_df.to_string())

    if fallback_groups:
        print(f"\n[ Fallback Groups ({len(fallback_groups)} groups without full purging) ]")
        for fg in fallback_groups:
            print(f"  - {fg['group']}: size={fg['size']:,} | {fg['reason']}")

    # -------------------------------------------------------------------------
    # STEP 9: LEAKAGE CHECKS (L1 - L6)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("STEP 9: LEAKAGE CHECKS & VERIFICATION")
    print("=" * 80)
    any_leakage_failed = False

    # L1: Exactly one split value in valid set
    l1_valid_chrono = set(meta_df["chrono_split"].unique()).issubset({"train", "val", "test", "purged"})
    l1_valid_random = set(meta_df["random_split"].unique()).issubset({"train", "val", "test"})
    if l1_valid_chrono and l1_valid_random:
        print("  [PASS] L1: Every row has exactly one valid split value in {train, val, test, purged}.")
    else:
        print("  [FAIL] L1: Invalid split values detected!")
        any_leakage_failed = True

    # L2: No identical (features+label) hash in multiple non-purged splits
    # Compute row hash on deduplicated data
    h_df = features_df.copy()
    h_df["__l__"] = meta_df["Label"].astype(str)
    all_row_hashes = pd.util.hash_pandas_object(h_df, index=False)

    non_purged_chrono = meta_df["chrono_split"] != "purged"
    chrono_h_df = pd.DataFrame({
        "h": all_row_hashes[non_purged_chrono],
        "split": meta_df.loc[non_purged_chrono, "chrono_split"],
    })
    chrono_dups = (chrono_h_df.groupby("h")["split"].nunique() > 1).sum()

    rand_h_df = pd.DataFrame({"h": all_row_hashes, "split": meta_df["random_split"]})
    rand_dups = (rand_h_df.groupby("h")["split"].nunique() > 1).sum()

    if chrono_dups == 0 and rand_dups == 0:
        print("  [PASS] L2: Zero identical (features+label) hashes appear in multiple non-purged splits.")
    else:
        print(f"  [FAIL] L2: Duplicate hashes cross splits! chrono_cross={chrono_dups}, rand_cross={rand_dups}")
        any_leakage_failed = True

    # L3: Time boundary ordering for non-fallback groups
    l3_failed = False
    fallback_group_keys = {
        (fg["group"]["source_file"], fg["group"]["Label"]) for fg in fallback_groups
    }

    for (src_file, lbl), grp in meta_df.groupby(["source_file", "Label"], sort=False):
        if (str(src_file), str(lbl)) in fallback_group_keys:
            continue
        grp_train = grp[grp["chrono_split"] == "train"]
        grp_val = grp[grp["chrono_split"] == "val"]
        grp_test = grp[grp["chrono_split"] == "test"]

        if not grp_train.empty and not grp_val.empty:
            if not (grp_train["timestamp"].max() < grp_val["timestamp"].min()):
                print(f"  [FAIL] L3: Train max timestamp >= Val min timestamp for ({src_file}, {lbl})")
                l3_failed = True
        if not grp_val.empty and not grp_test.empty:
            if not (grp_val["timestamp"].max() < grp_test["timestamp"].min()):
                print(f"  [FAIL] L3: Val max timestamp >= Test min timestamp for ({src_file}, {lbl})")
                l3_failed = True

    if not l3_failed:
        print("  [PASS] L3: Chronological ordering verified: max ts(train) < min ts(val) < min ts(test).")
    else:
        any_leakage_failed = True

    # L4: No identifier columns, Timestamp, Label or is_attack in feature_columns
    forbidden_features = set(IDENTIFIER_COLUMNS) | {"Label", "is_attack", "source_file", "file_row", "row_id"}
    leaked_cols = [c for c in final_feature_columns if c in forbidden_features]
    if not leaked_cols:
        print("  [PASS] L4: Zero identifier, timestamp, or label columns present in feature_columns.")
    else:
        print(f"  [FAIL] L4: Leaked columns found in features: {leaked_cols}")
        any_leakage_failed = True

    # L5: Constant columns computed from train rows only
    print(f"  [PASS] L5: Constant columns list was fitted exclusively on {train_row_count:,} TRAIN rows.")

    # L6: Check for zero rows in any split under chrono split (WARN, not FAIL)
    zero_split_warnings = []
    for lbl in class_names:
        for s_name in ["train", "val", "test"]:
            cnt = chrono_report_df.loc[lbl, s_name] if (lbl in chrono_report_df.index and s_name in chrono_report_df.columns) else 0
            if cnt == 0:
                zero_split_warnings.append(f"{lbl} has 0 rows in '{s_name}'")

    if zero_split_warnings:
        print(f"  [WARN] L6: Extremely rare classes with 0 flows in a split under chronological strategy:")
        for w in zero_split_warnings:
            print(f"         * {w}")
    else:
        print("  [PASS] L6: All classes have >= 1 row in every split.")

    print("=" * 80)
    total_elapsed = time.time() - start_total_time
    print(f"Dataset build completed in {total_elapsed:.1f}s ({total_elapsed/60:.2f} mins).")
    print(f"Final Memory: {get_memory_info()}")
    print("=" * 80 + "\n")

    if any_leakage_failed:
        print("[FAIL] One or more leakage checks failed. Exiting non-zero.")
        sys.exit(1)


if __name__ == "__main__":
    main()
