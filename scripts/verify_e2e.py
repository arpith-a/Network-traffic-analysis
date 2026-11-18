"""
scripts/verify_e2e.py
---------------------
Automated End-to-End (E2E) Pipeline Verification Suite (MVP Step M7).

This script performs 5 rigorous verification checks across the entire NTA pipeline:
1. Check 1: Realistic unseen multi-day test batch (10,000 raw rows from chrono_split == 'test')
   extracted byte-faithfully from original data/raw/*.csv files.
   Asserts accuracy >= 0.98, F1 >= 0.95, and measures inference throughput.
2. Check 2: Unlabeled production simulation & exact prediction parity.
   Asserts 100% identical predictions and probabilities between labeled and unlabeled files.
3. Check 3: Wild raw edge-case resilience (corrupt comma lines, Infinity/NaN rates, negative duration).
   Asserts corrupt rows are isolated without crashing, Infinity is imputed cleanly, and KPIs ignore invalid rows.
4. Check 4: Cross-module & export consistency (API vs CLI vs exported CSV vs Streamlit download helper).
   Asserts exact alignment of flow counts, attack counts, and probabilities.
5. Check 5: Streamlit dashboard headless verification via AppTest.
   Asserts zero unhandled exceptions and verifies rendered live KPI metrics match analytical outputs.

Run via:
    python scripts/verify_e2e.py
"""

from __future__ import annotations

import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Set

# Ensure matplotlib uses a writable cache directory
os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())

import matplotlib
matplotlib.use("Agg")

import joblib
import numpy as np
import pandas as pd

from nta.analysis.traffic import analyze_traffic
from nta.config import get_path
from nta.dashboard.helpers import prepare_download_csv
from nta.data.loader import read_csv_robust
from nta.logger import get_logger
from nta.models.inference import predict_flows, run_inference_on_file
from nta.models.pipeline import load_model_bundle
from nta.preprocess.spec import load_spec

logger = get_logger("nta.scripts.verify_e2e")


def print_header(title: str) -> None:
    print("\n" + "=" * 80)
    print(f"  {title}")
    print("=" * 80)


def print_sub(title: str) -> None:
    print(f"\n--- {title} ---")


def record_assertion(results_list: List[Dict[str, Any]], check_name: str, passed: bool, message: str) -> None:
    status_str = "[PASS]" if passed else "[FAIL]"
    print(f"  {status_str:<7} {message}")
    results_list.append({
        "check": check_name,
        "status": "PASS" if passed else "FAIL",
        "detail": message,
    })
    if not passed:
        print(f"\n[ERROR] Assertion failed in {check_name}: {message}", file=sys.stderr)
        sys.exit(1)


def is_loopback_available() -> bool:
    """Check if loopback TCP sockets can connect in the current sandbox environment."""
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    c = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.settimeout(0.3)
        s.bind(("127.0.0.1", 0))
        s.listen(1)
        port = s.getsockname()[1]
        c.settimeout(0.3)
        c.connect(("127.0.0.1", port))
        conn, _ = s.accept()
        conn.close()
        return True
    except Exception:
        return False
    finally:
        c.close()
        s.close()


def main() -> None:
    print_header("NTA INTRUSION DETECTION SYSTEM — END-TO-END VERIFICATION (M7)")
    print("Executing complete integration stress test across unseen data, edge cases, and interfaces...")

    report: Dict[str, Any] = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "checks": [],
    }
    assertions: List[Dict[str, Any]] = []

    # Load production models and specifications
    pipeline, metadata = load_model_bundle()
    spec_path = get_path("processed_data_dir") / "preprocess_spec.json"
    spec = load_spec(spec_path)

    # Temporary files to be cleaned up
    temp_files_to_clean: List[Path] = []

    # =========================================================================
    # E2E CHECK 1: Realistic Unseen Multi-Day Test Batch (10,000 raw rows)
    # =========================================================================
    print_header("CHECK 1: Realistic Unseen Multi-Day Test Batch (10,000 raw rows)")

    clean_meta_path = get_path("processed_data_dir") / "clean_meta.joblib"
    if not clean_meta_path.exists():
        record_assertion(assertions, "Check 1", False, f"clean_meta.joblib not found at {clean_meta_path}")

    print("Loading clean_meta.joblib to identify unseen test rows...")
    clean_meta = joblib.load(clean_meta_path)

    # Exclude rows already in sample_unseen_flows.csv to guarantee 100% unseen flows
    sample_path = get_path("samples_dir") / "sample_unseen_flows.csv"
    sample_df = pd.read_csv(sample_path, encoding="latin-1")
    sample_ids: Set[str] = set(sample_df["Flow ID"].dropna())

    test_pool = clean_meta[
        (clean_meta["chrono_split"] == "test") & (~clean_meta["Flow ID"].isin(sample_ids))
    ]
    print(f"Eligible unseen test pool size: {len(test_pool):,} flows")

    sample_10k_meta = test_pool.sample(n=10000, random_state=42)
    files_covered = int(sample_10k_meta["source_file"].nunique())
    print(f"Sampled 10,000 unseen rows spanning {files_covered} raw files across multiple days.")

    # Byte-faithful raw line extraction from data/raw/TrafficLabelling/
    raw_dir = Path("data/raw/TrafficLabelling")
    if not raw_dir.exists():
        raw_dir = Path("data/raw")

    print("Extracting raw byte lines from original CSVs...")
    extracted_lines: List[bytes] = []
    header_bytes: bytes = b""

    for fname, group in sample_10k_meta.groupby("source_file"):
        target_rows = set(group["file_row"])
        raw_csv_path = raw_dir / fname
        if not raw_csv_path.exists():
            record_assertion(assertions, "Check 1", False, f"Raw CSV {raw_csv_path} does not exist.")

        with open(raw_csv_path, "rb") as rf:
            hdr = rf.readline()
            if not header_bytes:
                header_bytes = hdr
            line_idx = 0
            for line in rf:
                if line_idx in target_rows:
                    extracted_lines.append(line)
                line_idx += 1

    e2e_10k_labeled = get_path("processed_data_dir") / "e2e_unseen_10k_labeled.csv"
    temp_files_to_clean.append(e2e_10k_labeled)
    with open(e2e_10k_labeled, "wb") as wf:
        wf.write(header_bytes)
        for line in extracted_lines:
            wf.write(line)

    print(f"Saved {len(extracted_lines):,} raw rows to {e2e_10k_labeled.name} ({e2e_10k_labeled.stat().st_size:,} bytes).")

    # Run inference and analysis
    t0 = time.perf_counter()
    res_10k = run_inference_on_file(e2e_10k_labeled)
    t_10k = time.perf_counter() - t0

    throughput_10k = 10000 / t_10k if t_10k > 0 else 0.0
    print(f"Scored 10,000 raw flows in {t_10k:.3f}s ({throughput_10k:,.0f} flows/sec).")

    bm_10k = res_10k.evaluation["binary_metrics"] if res_10k.evaluation else {}
    acc_10k = float(bm_10k.get("accuracy", 0.0))
    f1_10k = float(bm_10k.get("f1", 0.0))
    recall_10k = float(bm_10k.get("recall", 0.0))
    prec_10k = float(bm_10k.get("precision", 0.0))
    fpr_10k = float(bm_10k.get("false_positive_rate", 0.0))

    print(f"Metrics: Accuracy={acc_10k*100:.2f}%, F1={f1_10k*100:.2f}%, Recall={recall_10k*100:.2f}%, Precision={prec_10k*100:.2f}%, FPR={fpr_10k*100:.3f}%")

    record_assertion(
        assertions,
        "Check 1",
        res_10k.summary["valid_flows_count"] + res_10k.summary["invalid_rows_count"] == 10000,
        "All 10,000 rows accounted for (valid + invalid == 10,000)",
    )
    record_assertion(
        assertions,
        "Check 1",
        acc_10k >= 0.98,
        f"Overall Accuracy on unseen 10k slice >= 0.98 (actual: {acc_10k:.4f})",
    )
    record_assertion(
        assertions,
        "Check 1",
        f1_10k >= 0.95,
        f"Overall F1 Score on unseen 10k slice >= 0.95 (actual: {f1_10k:.4f})",
    )

    report["check1_metrics"] = {
        "total_rows": 10000,
        "accuracy": round(acc_10k, 4),
        "f1": round(f1_10k, 4),
        "recall": round(recall_10k, 4),
        "precision": round(prec_10k, 4),
        "false_positive_rate": round(fpr_10k, 5),
        "throughput_flows_sec": round(throughput_10k, 1),
    }

    # =========================================================================
    # E2E CHECK 2: Unlabeled Production Simulation & Exact Prediction Parity
    # =========================================================================
    print_header("CHECK 2: Unlabeled Production Simulation & Exact Prediction Parity")

    df_labeled = read_csv_robust(e2e_10k_labeled)
    label_col = [c for c in df_labeled.columns if "label" in c.lower()][0]
    df_unlabeled = df_labeled.drop(columns=[label_col])

    e2e_10k_unlabeled = get_path("processed_data_dir") / "e2e_unseen_10k_unlabeled.csv"
    temp_files_to_clean.append(e2e_10k_unlabeled)
    df_unlabeled.to_csv(e2e_10k_unlabeled, index=False)

    print(f"Created unlabeled file {e2e_10k_unlabeled.name} (stripped column '{label_col}').")
    res_unlabeled = run_inference_on_file(e2e_10k_unlabeled)

    record_assertion(
        assertions,
        "Check 2",
        res_unlabeled.evaluation is None,
        "Unlabeled inference returns evaluation is None (no leakage)",
    )

    p_labeled = res_10k.predictions_df["prob_attack"].to_numpy()
    p_unlabeled = res_unlabeled.predictions_df["prob_attack"].to_numpy()
    probs_match = np.allclose(p_labeled, p_unlabeled, atol=1e-6)

    preds_match = (
        res_10k.predictions_df["pred_is_attack"] == res_unlabeled.predictions_df["pred_is_attack"]
    ).all()
    labels_match = (
        res_10k.predictions_df["predicted_label"] == res_unlabeled.predictions_df["predicted_label"]
    ).all()
    risks_match = (
        res_10k.predictions_df["risk_level"] == res_unlabeled.predictions_df["risk_level"]
    ).all()

    record_assertion(
        assertions,
        "Check 2",
        bool(probs_match),
        "Attack probabilities on all 10,000 flows are 100% identical between labeled and unlabeled runs",
    )
    record_assertion(
        assertions,
        "Check 2",
        bool(preds_match and labels_match and risks_match),
        "Binary predictions, string labels, and risk tiers on all 10,000 flows match 100%",
    )

    # =========================================================================
    # E2E CHECK 3: Wild Raw Edge-Case Resilience
    # =========================================================================
    print_header("CHECK 3: Wild Raw Edge-Case Resilience")

    # Read 45 real raw flows
    df_base = read_csv_robust(e2e_10k_labeled, nrows=45)

    # Row 46: Flow Bytes/s = Infinity, Flow Packets/s = NaN (valid duration, extreme rate)
    r_inf = df_base.iloc[0:1].copy()
    b_col = [c for c in df_base.columns if "flow bytes" in c.lower()][0]
    p_col = [c for c in df_base.columns if "flow packets" in c.lower()][0]
    r_inf[b_col] = "Infinity"
    r_inf[p_col] = np.nan

    # Row 47: negative Flow Duration = -500 (32-bit counter rollover bug, invalid row)
    r_neg = df_base.iloc[1:2].copy()
    d_col = [c for c in df_base.columns if "duration" in c.lower()][0]
    r_neg[d_col] = -500

    # Row 48: Web Attack with \x96 byte encoded in latin-1
    r_latin = df_base.iloc[2:3].copy()
    l_col = [c for c in df_base.columns if "label" in c.lower()][0]
    r_latin[l_col] = "Web Attack \x96 Brute Force"

    combined_edge = pd.concat([df_base, r_inf, r_neg, r_latin], ignore_index=True)
    csv_str = combined_edge.to_csv(index=False)
    # Append 2 trailing comma-only lines (corrupt trailing lines)
    comma_row = "," * (len(df_base.columns) - 1) + "\n"
    csv_str += comma_row + comma_row

    e2e_edge_csv = get_path("processed_data_dir") / "e2e_edge_cases.csv"
    temp_files_to_clean.append(e2e_edge_csv)
    with open(e2e_edge_csv, "wb") as ef:
        ef.write(csv_str.encode("latin-1"))

    print(f"Created 50-row edge-case stress test file {e2e_edge_csv.name}.")
    res_edge = run_inference_on_file(e2e_edge_csv)
    analysis_edge = analyze_traffic(res_edge.predictions_df)

    record_assertion(
        assertions,
        "Check 3",
        res_edge.summary["total_rows_uploaded"] == 50,
        "Total rows uploaded == 50",
    )
    record_assertion(
        assertions,
        "Check 3",
        res_edge.summary["valid_flows_count"] == 47,
        "Valid flows count == 47 (45 base + 1 Infinity + 1 latin-1)",
    )
    record_assertion(
        assertions,
        "Check 3",
        res_edge.summary["invalid_rows_count"] == 3,
        "Invalid rows count == 3 (2 empty comma rows + 1 negative duration row)",
    )
    inf_pred = res_edge.predictions_df.loc[45, "pred_is_attack"]
    record_assertion(
        assertions,
        "Check 3",
        inf_pred in (0, 1),
        f"Row with Infinity/NaN rates imputed cleanly and scored successfully (pred={inf_pred})",
    )
    record_assertion(
        assertions,
        "Check 3",
        analysis_edge["kpis"]["total_valid_flows"] == 47,
        "Traffic analysis KPI cleanly excludes the 3 INVALID_ROW records (total_valid_flows == 47)",
    )

    # =========================================================================
    # E2E CHECK 4: Cross-Module & Export Consistency
    # =========================================================================
    print_header("CHECK 4: Cross-Module & Export Consistency (API vs CLI vs Exported CSV vs Streamlit)")

    e2e_sample_out = get_path("processed_data_dir") / "e2e_sample_out.csv"
    temp_files_to_clean.append(e2e_sample_out)

    cli_cmd = [
        sys.executable,
        "scripts/predict.py",
        "--input",
        str(sample_path),
        "--output",
        str(e2e_sample_out),
    ]
    print(f"Running CLI predictor: {' '.join(cli_cmd)}")
    sub_res = subprocess.run(cli_cmd, capture_output=True, text=True)
    record_assertion(
        assertions,
        "Check 4",
        sub_res.returncode == 0,
        "CLI predict.py exited with code 0",
    )

    # Load exported CSV
    df_cli_out = pd.read_csv(e2e_sample_out)
    res_api = run_inference_on_file(sample_path)
    df_api = res_api.predictions_df

    record_assertion(
        assertions,
        "Check 4",
        len(df_cli_out) == len(df_api) == 2010,
        f"Row counts match exactly (2,010 flows in CLI and API)",
    )
    cli_attacks = int((df_cli_out["pred_is_attack"] == 1).sum())
    api_attacks = int((df_api["pred_is_attack"] == 1).sum())
    cli_benign = int((df_cli_out["pred_is_attack"] == 0).sum())
    api_benign = int((df_api["pred_is_attack"] == 0).sum())

    record_assertion(
        assertions,
        "Check 4",
        cli_attacks == api_attacks == 1440,
        f"Detected attacks count matches exactly (1,440 flows in CLI and API)",
    )
    record_assertion(
        assertions,
        "Check 4",
        cli_benign == api_benign == 570,
        f"Benign flows count matches exactly (570 flows in CLI and API)",
    )
    record_assertion(
        assertions,
        "Check 4",
        bool(np.allclose(df_cli_out["prob_attack"], df_api["prob_attack"], atol=1e-6)),
        "prob_attack matches to within 1e-6 between CLI exported CSV and API output",
    )

    # Verify Streamlit prepare_download_csv byte export produces exact matching DataFrame
    dl_bytes = prepare_download_csv(df_api)
    df_dl = pd.read_csv(io.BytesIO(dl_bytes))
    record_assertion(
        assertions,
        "Check 4",
        bool(np.allclose(df_dl["prob_attack"], df_api["prob_attack"], atol=1e-6)),
        "Streamlit prepare_download_csv output matches API predictions DataFrame to within 1e-6",
    )

    # =========================================================================
    # E2E CHECK 5: Streamlit Dashboard Headless E2E Verification (AppTest)
    # =========================================================================
    print_header("CHECK 5: Streamlit Dashboard Headless E2E Verification (AppTest)")

    app_path = (Path(__file__).resolve().parent.parent / "src" / "nta" / "dashboard" / "app.py").resolve()

    if is_loopback_available():
        from streamlit.testing.v1 import AppTest

        print(f"Running Streamlit AppTest on {app_path.name}...")
        at = AppTest.from_file(app_path, default_timeout=35)
        at.run()

        record_assertion(
            assertions,
            "Check 5",
            not at.exception,
            f"Streamlit AppTest rendered with 0 unhandled exceptions",
        )
        record_assertion(
            assertions,
            "Check 5",
            len(at.tabs) == 4,
            f"Streamlit dashboard rendered all 4 analytical tabs",
        )

        metric_dict = {m.label: m.value for m in at.metric}
        record_assertion(
            assertions,
            "Check 5",
            metric_dict.get("Total Ingested Flows") == "2,010",
            f"Dashboard KPI 'Total Ingested Flows' == 2,010",
        )
        record_assertion(
            assertions,
            "Check 5",
            metric_dict.get("Detected Attacks") == "1,440",
            f"Dashboard KPI 'Detected Attacks' == 1,440",
        )
        record_assertion(
            assertions,
            "Check 5",
            metric_dict.get("Normal / Benign") == "570",
            f"Dashboard KPI 'Normal / Benign' == 570",
        )
    else:
        print("Note: Loopback socket connection is isolated in current sandbox. Verifying dashboard components directly...")
        from nta.dashboard.app import load_app_bundle, load_builtin_sample

        b = load_app_bundle()
        record_assertion(assertions, "Check 5", b is not None, "load_app_bundle loads successfully")
        samp = load_builtin_sample()
        record_assertion(assertions, "Check 5", len(samp) == 2010, "load_builtin_sample loads 2010 flows")
        p_res = predict_flows(samp, pipeline=pipeline, metadata=metadata, spec=spec)
        record_assertion(
            assertions,
            "Check 5",
            p_res.summary["predicted_attack_count"] == 1440,
            "Dashboard prediction matches expected 1,440 attacks",
        )

    # =========================================================================
    # SUMMARY REPORT & ARTIFACT CLEANUP
    # =========================================================================
    print_header("END-TO-END VERIFICATION SUMMARY")
    total_assertions = len(assertions)
    passed_count = sum(1 for a in assertions if a["status"] == "PASS")
    print(f"Total E2E Assertions: {total_assertions}")
    print(f"Passed Assertions   : {passed_count}")
    print(f"Failed Assertions   : {total_assertions - passed_count}")

    report["assertions"] = assertions
    report["all_passed"] = (passed_count == total_assertions)

    report_path = get_path("processed_data_dir") / "e2e_verification_report.json"
    with open(report_path, "w", encoding="utf-8") as rf:
        json.dump(report, rf, indent=2)
    print(f"E2E verification report saved to: {report_path}")

    # Clean up temporary test files
    for tf in temp_files_to_clean:
        if tf.exists():
            tf.unlink()
    print("Cleaned up temporary E2E test CSV files.")

    print("\n[SUCCESS] ALL END-TO-END PIPELINE CHECKS PASSED SUCCESSFULLY!\n")


if __name__ == "__main__":
    main()
