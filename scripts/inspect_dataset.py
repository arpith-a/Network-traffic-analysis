"""
scripts/inspect_dataset.py
--------------------------
Comprehensive dataset inspection script for the CIC-IDS2017 dataset.

What it does:
  - Discovers all CSV files under data/raw/ recursively.
  - Processes each file in memory-safe chunks (chunksize=200,000).
  - Collects structural statistics: row and column counts, encodings, dtypes,
    and duplicate column headers (before and after cleaning).
  - Checks for exact duplicate rows within each file using 64-bit row hashing.
  - Inspects label distributions and represents each label with repr() to reveal
    odd characters (such as non-standard dashes).
  - Audits data quality: counts +inf, -inf, NaN, and negative values in key metrics.
  - Evaluates timestamps, parsing formats, ranges, and format discrepancies.
  - Gathers leakage evidence: evaluates whether attacks originate from specific Source IPs.
  - Compares columns against configured identifier_columns.
  - Exports a machine-readable summary to data/processed/dataset_summary.json.

Why this matters:
  A machine learning model is only as good as the understanding of its input data.
  Before cleaning or splitting the dataset in M2, we must document every quirk,
  flaw, and potential leakage vector directly from real data evidence.

Usage:
  python scripts/inspect_dataset.py [--max-files N] [--nrows N]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from nta.config import get_config, get_path
from nta.data.loader import clean_column_names, iter_chunks, list_dataset_files


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect CIC-IDS2017 raw CSV files.")
    parser.add_argument(
        "--max-files",
        type=int,
        default=None,
        help="Maximum number of CSV files to inspect (useful for dry runs).",
    )
    parser.add_argument(
        "--nrows",
        type=int,
        default=None,
        help="Maximum rows to read per file (useful for fast dry runs).",
    )
    parser.add_argument(
        "--chunksize",
        type=int,
        default=200_000,
        help="Number of rows per chunk (default: 200,000).",
    )
    return parser.parse_args()


def detect_file_encoding(path: Path) -> str:
    """Check if the first 2 MB of a file can be decoded as UTF-8."""
    try:
        with path.open("rb") as fh:
            chunk = fh.read(2 * 1024 * 1024)
            chunk.decode("utf-8")
        # Also probe the rest if needed, or if error occurs
        with path.open("r", encoding="utf-8") as fh:
            for _ in range(5000):
                line = fh.readline()
                if not line:
                    break
        return "utf-8"
    except UnicodeDecodeError:
        return "latin-1"


def inspect_dataset(max_files: int | None = None, nrows: int | None = None, chunksize: int = 200_000) -> dict[str, Any]:
    cfg = get_config()
    configured_label_col = cfg.get("data", {}).get("label_column", "Label")
    configured_benign_label = cfg.get("data", {}).get("benign_label", "BENIGN")
    configured_identifier_cols = cfg.get("data", {}).get("identifier_columns", [])

    files = list_dataset_files()
    if not files:
        print("[FAIL] No CSV files found in raw data directory.")
        sys.exit(1)

    if max_files is not None:
        files = files[:max_files]

    print("=" * 80)
    print("  NETWORK TRAFFIC ANALYZER — DATASET INSPECTION REPORT (M1)")
    print("=" * 80)
    print(f"Total files to inspect: {len(files)}")
    if nrows:
        print(f"Limiting rows per file to: {nrows}")
    print(f"Chunksize: {chunksize:,}\n")

    overall_label_counts: Counter[str] = Counter()
    overall_pos_inf: Counter[str] = Counter()
    overall_neg_inf: Counter[str] = Counter()
    overall_nan: Counter[str] = Counter()
    overall_negative_vals: Counter[str] = Counter()
    overall_distinct_source_ips: set[str] = set()
    overall_attack_source_ips: dict[str, Counter[str]] = defaultdict(Counter)

    # For constant columns detection: map col -> set of seen distinct values (max 2)
    candidate_constant_values: dict[str, set[Any]] = {}
    eliminated_constant_columns: set[str] = set()

    first_file_columns: list[str] | None = None
    file_summaries: list[dict[str, Any]] = []

    for file_idx, file_path in enumerate(files, start=1):
        file_name = file_path.name
        file_size_mb = file_path.stat().st_size / (1024 * 1024)
        print("-" * 80)
        print(f"[{file_idx}/{len(files)}] Inspecting: {file_name}")
        print(f"       File size: {file_size_mb:.2f} MB")

        # 1. Encoding
        encoding = detect_file_encoding(file_path)
        print(f"       Encoding used: {encoding}")

        # 2. Raw headers & duplicates before cleaning
        with file_path.open("r", encoding=encoding, errors="replace") as fh:
            raw_header_line = fh.readline().rstrip("\r\n")
        raw_headers = raw_header_line.split(",")
        raw_header_counts = Counter(raw_headers)
        raw_duplicate_headers = {k: v for k, v in raw_header_counts.items() if v > 1}

        cleaned_headers = clean_column_names(raw_headers)
        cleaned_header_counts = Counter(cleaned_headers)
        cleaned_duplicate_headers = {k: v for k, v in cleaned_header_counts.items() if v > 1}

        print(f"       Total columns in header: {len(raw_headers)}")
        if raw_duplicate_headers:
            print(f"       [WARN] Duplicate headers BEFORE cleaning: {raw_duplicate_headers}")
        else:
            print("       Duplicate headers BEFORE cleaning: None")

        if cleaned_duplicate_headers:
            print(f"       [WARN] Duplicate headers AFTER cleaning: {cleaned_duplicate_headers}")
        else:
            print("       Duplicate headers AFTER cleaning: None")

        # 3. Column consistency with first file
        if first_file_columns is None:
            first_file_columns = cleaned_headers
            columns_match_first = True
            column_diff: dict[str, list[str]] = {"extra": [], "missing": []}
            print("       Columns baseline set from this file.")
        else:
            extra = [c for c in cleaned_headers if c not in first_file_columns]
            missing = [c for c in first_file_columns if c not in cleaned_headers]
            columns_match_first = (cleaned_headers == first_file_columns)
            column_diff = {"extra": extra, "missing": missing}
            if columns_match_first:
                print("       Columns match first file: YES (identical names and ordering)")
            else:
                print(f"       [WARN] Columns match first file: NO! Extra: {extra}, Missing: {missing}")

        # Initialize candidate constant values map on first file
        if not candidate_constant_values and not eliminated_constant_columns:
            for col in cleaned_headers:
                candidate_constant_values[col] = set()

        # Iterate chunks
        total_rows_file = 0
        seen_row_hashes: set[int] = set()
        file_duplicate_rows = 0
        file_label_counts: Counter[str] = Counter()
        file_pos_inf: Counter[str] = Counter()
        file_neg_inf: Counter[str] = Counter()
        file_nan: Counter[str] = Counter()
        file_negative_vals: Counter[str] = Counter()
        file_dtypes: dict[str, str] = {}
        file_source_ips: set[str] = set()

        raw_timestamp_samples: list[str] = []
        parsed_min_timestamp: pd.Timestamp | None = None
        parsed_max_timestamp: pd.Timestamp | None = None
        timestamp_parse_failures = 0
        total_timestamp_values = 0

        kwargs: dict[str, Any] = {"chunksize": chunksize}
        if nrows is not None:
            kwargs["nrows"] = nrows

        for chunk_df in iter_chunks(file_path, **kwargs):
            chunk_rows = len(chunk_df)
            total_rows_file += chunk_rows

            # Dtypes summary from first chunk
            if not file_dtypes:
                for c, dt in chunk_df.dtypes.items():
                    file_dtypes[c] = str(dt)

            # 7. Exact duplicate rows using 64-bit row hashing
            # pandas.util.hash_pandas_object produces uint64 hashes per row
            row_hashes = pd.util.hash_pandas_object(chunk_df, index=False).values
            for h in row_hashes:
                int_h = int(h)
                if int_h in seen_row_hashes:
                    file_duplicate_rows += 1
                else:
                    seen_row_hashes.add(int_h)

            # 5. Label column analysis
            if configured_label_col in chunk_df.columns:
                for lbl, count in chunk_df[configured_label_col].value_counts().items():
                    lbl_str = str(lbl).strip()
                    file_label_counts[lbl_str] += int(count)
                    overall_label_counts[lbl_str] += int(count)

            # 6. Inf and NaN audit
            numeric_cols = chunk_df.select_dtypes(include=[np.number]).columns
            for col in numeric_cols:
                series = chunk_df[col]
                pos_infs = int(np.isposinf(series).sum())
                neg_infs = int(np.isneginf(series).sum())
                nans = int(series.isna().sum())

                if pos_infs:
                    file_pos_inf[col] += pos_infs
                    overall_pos_inf[col] += pos_infs
                if neg_infs:
                    file_neg_inf[col] += neg_infs
                    overall_neg_inf[col] += neg_infs
                if nans:
                    file_nan[col] += nans
                    overall_nan[col] += nans

            # Check string/object columns for string "Infinity" or "NaN"
            object_cols = chunk_df.select_dtypes(include=["object", "string"]).columns
            for col in object_cols:
                nans = int(chunk_df[col].isna().sum())
                if nans:
                    file_nan[col] += nans
                    overall_nan[col] += nans

            # 8. Constant columns tracking
            for col in list(candidate_constant_values.keys()):
                if col in chunk_df.columns:
                    # Sample non-null unique values (take up to 2)
                    uniques = chunk_df[col].dropna().unique()
                    for u in uniques[:2]:
                        candidate_constant_values[col].add(str(u))
                    if len(candidate_constant_values[col]) > 1:
                        eliminated_constant_columns.add(col)
                        del candidate_constant_values[col]

            # 9. Timestamp inspection
            if "Timestamp" in chunk_df.columns:
                ts_series = chunk_df["Timestamp"].dropna().astype(str)
                total_timestamp_values += len(ts_series)
                if len(raw_timestamp_samples) < 3:
                    raw_timestamp_samples.extend(ts_series.head(3 - len(raw_timestamp_samples)).tolist())

                # Best effort parse using dayfirst=True
                parsed_ts = pd.to_datetime(ts_series, errors="coerce", dayfirst=True)
                fails = int(parsed_ts.isna().sum())
                timestamp_parse_failures += fails

                valid_ts = parsed_ts.dropna()
                if not valid_ts.empty:
                    c_min = valid_ts.min()
                    c_max = valid_ts.max()
                    if parsed_min_timestamp is None or c_min < parsed_min_timestamp:
                        parsed_min_timestamp = c_min
                    if parsed_max_timestamp is None or c_max > parsed_max_timestamp:
                        parsed_max_timestamp = c_max

            # 10. Source IP leakage evidence
            if "Source IP" in chunk_df.columns and configured_label_col in chunk_df.columns:
                src_ips = chunk_df["Source IP"].astype(str).str.strip()
                labels = chunk_df[configured_label_col].astype(str).str.strip()
                file_source_ips.update(src_ips.unique())
                overall_distinct_source_ips.update(src_ips.unique())

                # Collect attack source IPs
                attack_mask = labels != configured_benign_label
                if attack_mask.any():
                    attack_df = pd.DataFrame({"label": labels[attack_mask], "src_ip": src_ips[attack_mask]})
                    for (lbl, ip), cnt in attack_df.value_counts().items():
                        overall_attack_source_ips[lbl][ip] += int(cnt)

            # 11. Negative values check in key columns
            key_check_cols = ["Flow Duration", "Total Fwd Packets", "Flow Bytes/s", "Total Backward Packets"]
            for col in key_check_cols:
                if col in chunk_df.columns:
                    num_series = pd.to_numeric(chunk_df[col], errors="coerce")
                    neg_count = int((num_series < 0).sum())
                    if neg_count > 0:
                        file_negative_vals[col] += neg_count
                        overall_negative_vals[col] += neg_count

        # Dtype summary count
        num_numeric = sum(1 for dt in file_dtypes.values() if any(k in dt for k in ["int", "float"]))
        num_object = sum(1 for dt in file_dtypes.values() if "object" in dt or "str" in dt)
        num_other = len(file_dtypes) - num_numeric - num_object

        print(f"       Total rows: {total_rows_file:,}")
        print(f"       Dtypes: {num_numeric} numeric, {num_object} object, {num_other} other")
        print(f"       Exact duplicate rows: {file_duplicate_rows:,} (using 64-bit row hashing across chunks)")
        print(f"       Raw timestamp sample (first 3): {raw_timestamp_samples}")
        print(f"       Parsed timestamp range: {parsed_min_timestamp} to {parsed_max_timestamp} (failures: {timestamp_parse_failures:,})")
        print(f"       Distinct Source IPs: {len(file_source_ips):,}")

        print("       Labels breakdown:")
        for lbl, count in file_label_counts.most_common():
            pct = (count / total_rows_file * 100) if total_rows_file else 0.0
            print(f"         {repr(lbl):<36}: {count:>8,} ({pct:6.2f}%)")

        if file_pos_inf or file_neg_inf or file_nan:
            print("       Inf / NaN issues in this file:")
            for c in set(list(file_pos_inf.keys()) + list(file_neg_inf.keys()) + list(file_nan.keys())):
                print(f"         {c}: +inf={file_pos_inf[c]:,}, -inf={file_neg_inf[c]:,}, NaN={file_nan[c]:,}")
        else:
            print("       Inf / NaN issues: None")

        if file_negative_vals:
            print("       Negative values in key metrics:")
            for c, cnt in file_negative_vals.items():
                print(f"         {c}: {cnt:,} negative values")

        file_summaries.append({
            "file_name": file_name,
            "size_mb": round(file_size_mb, 2),
            "encoding": encoding,
            "rows": total_rows_file,
            "columns": len(cleaned_headers),
            "duplicate_headers_raw": raw_duplicate_headers,
            "duplicate_headers_cleaned": cleaned_duplicate_headers,
            "columns_match_first": columns_match_first,
            "column_diff": column_diff,
            "dtypes": {"numeric": num_numeric, "object": num_object, "other": num_other},
            "duplicate_rows": file_duplicate_rows,
            "labels": dict(file_label_counts),
            "pos_inf": dict(file_pos_inf),
            "neg_inf": dict(file_neg_inf),
            "nan": dict(file_nan),
            "negative_values": dict(file_negative_vals),
            "timestamp": {
                "samples": raw_timestamp_samples,
                "min": str(parsed_min_timestamp),
                "max": str(parsed_max_timestamp),
                "failures": timestamp_parse_failures,
            },
            "distinct_source_ips": len(file_source_ips),
        })

    # =========================================================================
    # OVERALL DATASET SUMMARY
    # =========================================================================
    total_dataset_rows = sum(f["rows"] for f in file_summaries)
    total_duplicate_rows = sum(f["duplicate_rows"] for f in file_summaries)
    constant_columns = [col for col, vals in candidate_constant_values.items() if len(vals) <= 1]

    print("\n" + "=" * 80)
    print("  OVERALL DATASET SUMMARY")
    print("=" * 80)
    print(f"Total dataset files : {len(file_summaries)}")
    print(f"Total rows          : {total_dataset_rows:,}")
    print(f"Total duplicate rows: {total_duplicate_rows:,} (within-file duplicates)")
    print(f"Distinct Source IPs : {len(overall_distinct_source_ips):,}")

    # 12. Identifier columns verification
    print("\n[ Identifier Columns Verification ]")
    if first_file_columns is not None:
        present_identifiers = [col for col in configured_identifier_cols if col in first_file_columns]
        missing_identifiers = [col for col in configured_identifier_cols if col not in first_file_columns]
        print(f"Configured identifier columns: {configured_identifier_cols}")
        print(f"Verified present in data     : {present_identifiers}")
        print(f"Missing from data            : {missing_identifiers}")
    else:
        present_identifiers, missing_identifiers = [], []

    # 5. Overall Label Distribution
    print("\n[ Overall Label Distribution ]")
    for lbl, count in overall_label_counts.most_common():
        pct = (count / total_dataset_rows * 100) if total_dataset_rows else 0.0
        print(f"  {repr(lbl):<36}: {count:>9,} ({pct:6.2f}%)")

    # 6. Inf and NaN Totals (Top 10)
    print("\n[ Top Columns with +inf, -inf, NaN Values ]")
    combined_issues: Counter[str] = Counter()
    for col in set(list(overall_pos_inf.keys()) + list(overall_neg_inf.keys()) + list(overall_nan.keys())):
        combined_issues[col] = overall_pos_inf[col] + overall_neg_inf[col] + overall_nan[col]

    if combined_issues:
        for col, total in combined_issues.most_common(10):
            print(f"  {col:<30}: total={total:>8,} (+inf={overall_pos_inf[col]:,}, -inf={overall_neg_inf[col]:,}, NaN={overall_nan[col]:,})")
    else:
        print("  No +inf, -inf, or NaN values found across the dataset!")

    # 8. Constant Columns
    print("\n[ Constant (Single-Value) Columns Across Entire Dataset ]")
    if constant_columns:
        print(f"  Found {len(constant_columns)} constant columns:")
        for col in sorted(constant_columns):
            val = list(candidate_constant_values[col])[0] if candidate_constant_values[col] else "(empty)"
            print(f"    - {col}: constant value = {repr(val)}")
    else:
        print("  None found.")

    # 10. Leakage Evidence: Top Source IPs per Attack Type
    print("\n[ Attack Traffic Leakage Evidence: Top 3 Source IPs per Attack ]")
    leakage_summary: dict[str, list[dict[str, Any]]] = {}
    for attack_lbl, ip_counts in sorted(overall_attack_source_ips.items()):
        top_ips = ip_counts.most_common(3)
        total_attack_flows = sum(ip_counts.values())
        top_ips_data = []
        print(f"  {repr(attack_lbl)} ({total_attack_flows:,} total flows):")
        for ip, cnt in top_ips:
            pct = (cnt / total_attack_flows * 100) if total_attack_flows else 0.0
            print(f"    - {ip:<20}: {cnt:>8,} flows ({pct:6.2f}%)")
            top_ips_data.append({"ip": ip, "count": cnt, "percentage": round(pct, 2)})
        leakage_summary[attack_lbl] = top_ips_data

    # 11. Negative values summary
    print("\n[ Negative Values Summary in Key Columns ]")
    if overall_negative_vals:
        for col, cnt in overall_negative_vals.items():
            print(f"  {col:<25}: {cnt:,} rows with negative values")
    else:
        print("  No negative values detected in key metrics.")

    # Export machine-readable JSON summary
    summary_output_path = get_path("processed_data_dir") / "dataset_summary.json"
    full_summary = {
        "dataset_name": "CIC-IDS2017 (TrafficLabelling / GeneratedLabelledFlows)",
        "total_files": len(file_summaries),
        "total_rows": total_dataset_rows,
        "total_duplicate_rows": total_duplicate_rows,
        "distinct_source_ips": len(overall_distinct_source_ips),
        "configured_identifiers_verified": {
            "present": present_identifiers,
            "missing": missing_identifiers,
        },
        "constant_columns": constant_columns,
        "overall_labels": dict(overall_label_counts),
        "overall_pos_inf": dict(overall_pos_inf),
        "overall_neg_inf": dict(overall_neg_inf),
        "overall_nan": dict(overall_nan),
        "overall_negative_values": dict(overall_negative_vals),
        "attack_leakage_top_ips": leakage_summary,
        "files": file_summaries,
    }

    with summary_output_path.open("w", encoding="utf-8") as fh:
        json.dump(full_summary, fh, indent=2)

    print("\n" + "=" * 80)
    print(f"Machine-readable summary successfully written to:")
    print(f"  {summary_output_path}")
    print("=" * 80 + "\n")

    return full_summary


if __name__ == "__main__":
    args = parse_args()
    inspect_dataset(max_files=args.max_files, nrows=args.nrows, chunksize=args.chunksize)
