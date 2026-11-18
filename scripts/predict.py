"""
scripts/predict.py
------------------
Command-Line Interface (CLI) for running intrusion detection inference
on uploaded CIC-IDS2017 network flow CSV files (MVP Step M4).

Usage examples:
  # Basic prediction on a flow CSV using the default validation-tuned threshold:
  python scripts/predict.py --input data/samples/sample_unseen_flows.csv

  # Save predictions to output CSV and specify custom threshold:
  python scripts/predict.py --input data/samples/sample_unseen_flows.csv \\
                            --output data/processed/sample_predictions.csv \\
                            --threshold 0.50

This script:
1. Loads the specified CSV (handles non-UTF8 bytes and raw format).
2. Scores all valid network flows using the persisted Random Forest pipeline.
3. Isolates corrupt/empty rows without dropping rows or shifting indices.
4. Categorizes flows into risk tiers (BENIGN, LOW, MEDIUM, HIGH).
5. Displays the top 10 most suspicious flows with full connection metadata.
6. Automatically evaluates detection rates if ground-truth labels are present.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from nta.analysis import analyze_traffic
from nta.config import get_path
from nta.logger import get_logger
from nta.models.inference import run_inference_on_file

logger = get_logger("nta.cli.predict")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run NTA Random Forest intrusion detection on a network flow CSV."
    )
    parser.add_argument(
        "--input",
        "-i",
        type=Path,
        required=True,
        help="Path to input network flow CSV file (e.g. data/samples/sample_unseen_flows.csv).",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=None,
        help="Optional destination path to write output predictions CSV.",
    )
    parser.add_argument(
        "--threshold",
        "-t",
        type=float,
        default=None,
        help="Optional probability decision threshold (default: uses validation-tuned threshold from model metadata).",
    )
    parser.add_argument(
        "--nrows",
        "-n",
        type=int,
        default=None,
        help="Optional limit on number of rows to read from the input file.",
    )
    parser.add_argument(
        "--no-analyze",
        action="store_true",
        default=False,
        help="Disable automatic traffic analysis summary (traffic analysis is run by default).",
    )
    return parser.parse_args()


def print_section(title: str) -> None:
    print("\n" + "=" * 80)
    print(f"  {title}")
    print("=" * 80)


def main() -> None:
    args = parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"[ERROR] Input file not found: {input_path}", file=sys.stderr)
        sys.exit(1)

    print_section("NETWORK TRAFFIC ANALYZER — INFERENCE ENGINE (M4)")
    print(f"Input Flow File     : {input_path}")
    if args.output:
        print(f"Output Predictions  : {args.output}")
    if args.threshold is not None:
        print(f"Threshold Override  : {args.threshold:.4f}")
    if args.nrows is not None:
        print(f"Row Read Limit      : {args.nrows:,}")

    # Run inference pipeline
    try:
        result = run_inference_on_file(
            csv_path=input_path,
            output_csv_path=args.output,
            threshold=args.threshold,
            nrows=args.nrows,
        )
    except Exception as e:
        print(f"\n[ERROR] Inference failed: {e}", file=sys.stderr)
        logger.exception("Inference failed")
        sys.exit(1)

    summary = result.summary
    preds_df = result.predictions_df
    eval_res = result.evaluation

    # -------------------------------------------------------------------------
    # 1. EXECUTION & INGESTION SUMMARY
    # -------------------------------------------------------------------------
    print_section("INGESTION & EXECUTION SUMMARY")
    print(f"Total Rows Ingested     : {summary['total_rows_uploaded']:>10,}")
    print(f"Valid Flow Records      : {summary['valid_flows_count']:>10,} ({summary['valid_flows_count']/summary['total_rows_uploaded']*100:.1f}%)")
    print(f"Corrupt / Empty Rows    : {summary['invalid_rows_count']:>10,} ({summary['invalid_rows_count']/summary['total_rows_uploaded']*100:.1f}%)")
    print(f"Decision Threshold Used : {summary['threshold_used']:>10.4f}")
    print(f"Inference Latency       : {summary['inference_time_sec']:>10.4f} seconds")
    print(f"Scoring Throughput      : {summary['flows_per_sec']:>10,.1f} flows / sec")

    # -------------------------------------------------------------------------
    # 2. CLASSIFICATION & RISK SUMMARY
    # -------------------------------------------------------------------------
    print_section("PREDICTION & RISK TIER SUMMARY")
    print(f"Predicted Attacks       : {summary['predicted_attack_count']:>10,} ({summary['attack_percentage']:>5.2f}% of valid flows)")
    print(f"Predicted Normal/Benign : {summary['predicted_benign_count']:>10,} ({100 - summary['attack_percentage']:>5.2f}% of valid flows)")
    print("\nRisk Level Breakdown:")
    risk_order = ["HIGH", "MEDIUM", "LOW", "BENIGN", "INVALID"]
    for r in risk_order:
        cnt = summary["risk_level_counts"].get(r, 0)
        pct = (cnt / summary["total_rows_uploaded"]) * 100
        bar = "#" * int(pct / 2.5)
        print(f"  {r:<8} : {cnt:>8,} flows ({pct:>5.1f}%) | {bar}")

    # -------------------------------------------------------------------------
    # 3. TOP 10 HIGHEST-RISK SUSPICIOUS FLOWS
    # -------------------------------------------------------------------------
    print_section("TOP 10 HIGHEST-PROBABILITY DETECTED ATTACKS")
    valid_preds = preds_df[preds_df["pred_is_attack"] != -1].copy()
    if not valid_preds.empty and (valid_preds["pred_is_attack"] == 1).any():
        top_attacks = valid_preds.sort_values(by="prob_attack", ascending=False).head(10)

        # Build clean display columns
        display_cols = []
        for c in ["Timestamp", "Source IP", "Destination IP", "Destination Port", "Protocol"]:
            if c in top_attacks.columns:
                display_cols.append(c)

        display_cols.extend(["prob_attack", "predicted_label", "risk_level"])
        if "ground_truth_label" in top_attacks.columns:
            display_cols.append("ground_truth_label")

        formatted_top = top_attacks[display_cols].copy()
        if "prob_attack" in formatted_top.columns:
            formatted_top["prob_attack"] = formatted_top["prob_attack"].map(lambda p: f"{p:.4f}")
        if "Timestamp" in formatted_top.columns:
            formatted_top["Timestamp"] = formatted_top["Timestamp"].astype(str)

        print(formatted_top.to_string())
    else:
        print("No attack flows detected in the uploaded file.")

    # -------------------------------------------------------------------------
    # 4. GROUND-TRUTH EVALUATION (IF LABELS WERE PRESENT)
    # -------------------------------------------------------------------------
    if eval_res is not None:
        bm = eval_res["binary_metrics"]
        cm = bm["confusion_matrix"]
        roc_str = f"{bm['roc_auc']:.4f}" if bm.get("roc_auc") is not None else "N/A"
        pr_str = f"{bm['pr_auc']:.4f}" if bm.get("pr_auc") is not None else "N/A"

        print_section("GROUND-TRUTH EVALUATION ON UPLOADED FILE")
        print(f"Binary Metrics Summary (Threshold = {summary['threshold_used']:.2f}):")
        print(f"  Accuracy                : {bm['accuracy']:>8.4f}")
        print(f"  Precision               : {bm['precision']:>8.4f}")
        print(f"  Recall                  : {bm['recall']:>8.4f}")
        print(f"  F1 Score                : {bm['f1']:>8.4f}")
        print(f"  ROC-AUC Score           : {roc_str:>8}")
        print(f"  PR-AUC Score            : {pr_str:>8}")
        print(f"  False Alarm Rate (FPR)  : {bm['false_positive_rate']:>8.4f} ({bm['false_positive_rate']*100:.2f}%)")
        print(f"\nConfusion Matrix:")
        print(f"  True Positives  (TP) : {cm['tp']:>6,}  (Attacks correctly detected)")
        print(f"  False Positives (FP) : {cm['fp']:>6,}  (Benign falsely flagged as attack)")
        print(f"  False Negatives (FN) : {cm['fn']:>6,}  (Attacks missed as benign)")
        print(f"  True Negatives  (TN) : {cm['tn']:>6,}  (Benign correctly classified)")

        print("\n[ Per-Attack-Type Detection Rate on Uploaded File ]")
        per_attack_df = eval_res["per_attack_df"]
        display_df = pd.DataFrame({
            "Category": per_attack_df["Type"],
            "Total Flows": per_attack_df["Total Flows"],
            "Detected": per_attack_df["Detected as Attack"],
            "Missed": per_attack_df["Missed / Benign"],
            "Detection Rate": per_attack_df["Detection Rate (%)"].map(lambda r: f"{r:.2f}%"),
            "Note": per_attack_df["Metric Note"],
        })
        print(display_df.to_string())

    # -------------------------------------------------------------------------
    # 5. TRAFFIC ANALYSIS SUMMARY (MVP M5)
    # -------------------------------------------------------------------------
    if not args.no_analyze:
        analysis = analyze_traffic(preds_df)
        kpis = analysis["kpis"]
        proto_df = analysis["protocols"]
        top_talkers = analysis["top_talkers"]
        top_ports_df = analysis["top_ports"]
        time_df = analysis["traffic_over_time"]

        print_section("TRAFFIC ANALYSIS — NETWORK BEHAVIOR & PROTOCOLS (M5)")

        # 5a. Overview KPIs
        print("Traffic Volume & Endpoint Overview:")
        bytes_val = kpis.get("total_bytes")
        if bytes_val is not None:
            bytes_mb = bytes_val / (1024 * 1024)
            print(f"  Total Data Volume       : {bytes_val:>12,} bytes ({bytes_mb:.2f} MB)")
        else:
            print(f"  Total Data Volume       :          N/A (byte count columns absent)")

        pkts_val = kpis.get("total_packets")
        if pkts_val is not None:
            print(f"  Total Packets           : {pkts_val:>12,}")
        else:
            print(f"  Total Packets           :          N/A (packet count columns absent)")

        src_ips = kpis.get("unique_src_ips")
        dst_ips = kpis.get("unique_dst_ips")
        dst_ports = kpis.get("unique_dst_ports")
        print(f"  Unique Source IPs       : {src_ips if src_ips is not None else 'N/A':>12}")
        print(f"  Unique Destination IPs  : {dst_ips if dst_ips is not None else 'N/A':>12}")
        print(f"  Unique Dest Ports       : {dst_ports if dst_ports is not None else 'N/A':>12}")

        ts_start = kpis.get("time_span_start")
        ts_end = kpis.get("time_span_end")
        if ts_start and ts_end:
            print(f"  Capture Time Span       : {ts_start} -> {ts_end}")
        else:
            print(f"  Capture Time Span       : N/A (Timestamp absent or invalid)")

        # 5b. Protocol Distribution
        print("\n[ Protocol Breakdown ]")
        if not proto_df.empty:
            proto_display = proto_df.copy()
            proto_display["flow_share_pct"] = proto_display["flow_share_pct"].map(lambda x: f"{x:.2f}%")
            proto_display["attack_rate_pct"] = proto_display["attack_rate_pct"].map(lambda x: f"{x:.2f}%")
            print(proto_display.to_string(index=False))
        else:
            print("No protocol information available in uploaded data.")

        # 5c. Top Talkers
        print("\n[ Top 5 Source IP Addresses ]")
        top_src = top_talkers.get("top_source_ips", pd.DataFrame())
        if not top_src.empty:
            src_disp = top_src.head(5).copy()
            src_disp["attack_rate_pct"] = src_disp["attack_rate_pct"].map(lambda x: f"{x:.2f}%")
            if "total_bytes" in src_disp.columns:
                src_disp["total_bytes"] = src_disp["total_bytes"].map(lambda x: f"{x:,}")
            print(src_disp.to_string(index=False))
        else:
            print("No Source IP data available.")

        print("\n[ Top 5 Most Aggressive Attack Sources ]")
        top_atk = top_talkers.get("top_attack_sources", pd.DataFrame())
        if not top_atk.empty:
            atk_disp = top_atk.head(5).copy()
            atk_disp["max_prob_attack"] = atk_disp["max_prob_attack"].map(lambda x: f"{x:.4f}")
            if "total_bytes" in atk_disp.columns:
                atk_disp["total_bytes"] = atk_disp["total_bytes"].map(lambda x: f"{x:,}")
            print(atk_disp.to_string(index=False))
        else:
            print("No attack sources detected.")

        # 5d. Top Destination Ports
        print("\n[ Top 10 Targeted Destination Ports ]")
        if not top_ports_df.empty:
            ports_disp = top_ports_df.head(10).copy()
            ports_disp["attack_rate_pct"] = ports_disp["attack_rate_pct"].map(lambda x: f"{x:.2f}%")
            if "total_bytes" in ports_disp.columns:
                ports_disp["total_bytes"] = ports_disp["total_bytes"].map(lambda x: f"{x:,}")
            print(ports_disp.to_string(index=False))
        else:
            print("No Destination Port data available.")

        # 5e. Peak Traffic Windows
        print("\n[ Top 5 Peak 5-Minute Traffic Intervals by Flow Count ]")
        if not time_df.empty:
            peak_flows = time_df.sort_values(by="total_flows", ascending=False).head(5).copy()
            peak_flows["time_bucket"] = peak_flows["time_bucket"].astype(str)
            peak_flows["avg_bytes_per_sec"] = peak_flows["avg_bytes_per_sec"].map(lambda x: f"{x:,.2f} B/s")
            if "total_bytes" in peak_flows.columns:
                peak_flows["total_bytes"] = peak_flows["total_bytes"].map(lambda x: f"{x:,}")
            print(peak_flows.to_string(index=False))

            if time_df["attack_flows"].sum() > 0:
                print("\n[ Top 5 Peak 5-Minute Traffic Intervals by Attack Count ]")
                peak_attacks = time_df.sort_values(by="attack_flows", ascending=False).head(5).copy()
                peak_attacks["time_bucket"] = peak_attacks["time_bucket"].astype(str)
                peak_attacks["avg_bytes_per_sec"] = peak_attacks["avg_bytes_per_sec"].map(lambda x: f"{x:,.2f} B/s")
                if "total_bytes" in peak_attacks.columns:
                    peak_attacks["total_bytes"] = peak_attacks["total_bytes"].map(lambda x: f"{x:,}")
                print(peak_attacks.to_string(index=False))
        else:
            print("No timestamp data available for time-series aggregation.")

    # -------------------------------------------------------------------------
    # 6. OUTPUT DESTINATION
    # -------------------------------------------------------------------------
    if args.output:
        print_section("OUTPUT ARTIFACT")
        out_p = Path(args.output)
        size_bytes = summary.get("output_file_size_bytes", out_p.stat().st_size if out_p.exists() else 0)
        print(f"Predictions CSV written to : {out_p.resolve()}")
        print(f"Output File Size           : {size_bytes:,} bytes ({size_bytes / (1024*1024):.2f} MB)")
        print(f"Total Rows Saved           : {len(preds_df):,}")

    print("\nInference completed successfully.\n")


if __name__ == "__main__":
    main()
