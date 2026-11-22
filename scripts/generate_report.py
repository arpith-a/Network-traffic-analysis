"""
scripts/generate_report.py
--------------------------
Standalone CLI tool to generate executive reports (HTML, multi-page PDF, and CSV)
for the Network Traffic Analyzer & Intrusion Detection System (NTA & IDS).

Supports 3 telemetry input sources:
1. CSV: Offline batch flow dataset (runs full RF inference, traffic & bottleneck analysis).
2. PCAP: Offline packet replay (runs Scapy capture, flow builder, and hybrid detection).
3. DB: SQLite telemetry database (queries historical flows, deduplicated alerts, and stats).

Usage:
    python scripts/generate_report.py --source pcap --input data/samples/demo_capture.pcap --output-dir data/processed/reports
    python scripts/generate_report.py --source csv --input data/samples/sample_unseen_flows.csv --output-dir data/processed/reports
    python scripts/generate_report.py --source db --output-dir data/processed/reports
"""

from __future__ import annotations

import argparse
import datetime
import os
import sys
from pathlib import Path
from typing import List

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from nta.dashboard.helpers import format_bytes
from nta.logger import get_logger
from nta.reports.generator import (
    build_report_from_csv,
    build_report_from_pcap,
    build_report_from_sqlite,
    generate_csv_report,
    generate_html_report,
    generate_pdf_report,
)

logger = get_logger("nta.scripts.generate_report")


def parse_args(args: List[str] | None = None) -> argparse.Namespace:
    """Parse command line arguments for report generation."""
    parser = argparse.ArgumentParser(
        description="Automated Report Generator for Network Traffic Analyzer (NTA & IDS)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--source",
        choices=["csv", "pcap", "db"],
        required=True,
        help="Input telemetry source type ('csv', 'pcap', or 'db')",
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Path to input CSV or PCAP file (or custom SQLite database path for 'db')",
    )
    parser.add_argument(
        "--session-id",
        type=str,
        default=None,
        help="Session ID filter when querying SQLite database source",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Optional decision threshold override for Random Forest classification",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/processed/reports",
        help="Directory where generated reports will be stored",
    )
    parser.add_argument(
        "--formats",
        type=str,
        default="html,pdf,csv",
        help="Comma-separated report formats to generate: 'html', 'pdf', 'csv'",
    )

    return parser.parse_args(args)


def main() -> int:
    """Main CLI entrypoint for report generation."""
    args = parse_args()

    # 1. Validation
    if args.source in ["csv", "pcap"]:
        if not args.input:
            print(f"Error: --input path is required when --source is '{args.source}'", file=sys.stderr)
            return 1
        input_path = Path(args.input).resolve()
        if not input_path.exists():
            print(f"Error: Input file '{input_path}' not found.", file=sys.stderr)
            return 1
    else:
        input_path = Path(args.input).resolve() if args.input else None

    # Parse requested formats
    requested_formats = [f.strip().lower() for f in args.formats.split(",") if f.strip()]
    valid_formats = {"html", "pdf", "csv"}
    invalid = set(requested_formats) - valid_formats
    if invalid:
        print(f"Error: Unsupported format(s): {invalid}. Valid options: {valid_formats}", file=sys.stderr)
        return 1

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print(" 🛡️  NETWORK TRAFFIC ANALYZER & IDS — AUTOMATED REPORT GENERATION")
    print("=" * 78)
    print(f" Source Type      : {args.source.upper()}")
    print(f" Input Target     : {input_path or 'Default Telemetry DB'}")
    if args.session_id:
        print(f" Session ID       : {args.session_id}")
    if args.threshold is not None:
        print(f" RF Threshold     : {args.threshold:.4f}")
    print(f" Output Directory : {out_dir}")
    print(f" Requested Formats: {', '.join(requested_formats).upper()}")
    print("-" * 78)
    print(" [1/3] Ingesting telemetry and executing analysis pipeline...")

    # 2. Build Report Payload
    try:
        if args.source == "csv":
            payload = build_report_from_csv(input_path, threshold=args.threshold)
        elif args.source == "pcap":
            payload = build_report_from_pcap(input_path, rf_threshold=args.threshold)
        elif args.source == "db":
            payload = build_report_from_sqlite(db_path=input_path, session_id=args.session_id)
        else:
            raise ValueError(f"Unknown source: {args.source}")
    except Exception as exc:
        logger.error("Failed to execute telemetry pipeline for %s: %s", args.source, exc, exc_info=True)
        print(f"Execution Error: {exc}", file=sys.stderr)
        return 1

    kpis = payload.get("kpis", {})
    tot_flows = kpis.get("total_flows", 0)
    atk_flows = kpis.get("attack_flows", 0)
    ben_flows = kpis.get("benign_flows", 0)
    crit_high = kpis.get("critical_high_count", 0)
    tot_bytes = kpis.get("total_bytes", 0.0)
    bottlenecks = payload.get("bottlenecks_result", {})
    findings_cnt = len(bottlenecks.get("findings", []))

    print(f"       Analyzed {tot_flows:,} flows ({atk_flows:,} attacks, {ben_flows:,} benign, {crit_high:,} crit/high).")
    print(f"       Total Volume: {format_bytes(tot_bytes)} | Bottleneck Findings: {findings_cnt}")
    print("-" * 78)
    print(" [2/3] Rendering requested report formats...")

    now_tag = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    base_stem = f"nta_report_{args.source}_{now_tag}"

    generated_files = []

    # 3. Generate Formats
    try:
        if "html" in requested_formats:
            html_file = out_dir / f"{base_stem}.html"
            generate_html_report(payload, output_path=html_file)
            generated_files.append((html_file, html_file.stat().st_size, "HTML5 Interactive Report"))

        if "pdf" in requested_formats:
            pdf_file = out_dir / f"{base_stem}.pdf"
            generate_pdf_report(payload, output_path=pdf_file)
            generated_files.append((pdf_file, pdf_file.stat().st_size, "5-Page Landscape Executive PDF"))

        if "csv" in requested_formats:
            csv_file = out_dir / f"{base_stem}_alerts.csv"
            alerts_df = payload.get("alerts_df")
            if alerts_df is None or alerts_df.empty:
                verdicts_df = payload.get("verdicts_df")
                if verdicts_df is not None and not verdicts_df.empty:
                    v_col = "verdict" if "verdict" in verdicts_df.columns else "pred_is_attack"
                    if v_col == "verdict":
                        alerts_df = verdicts_df[verdicts_df["verdict"] != "BENIGN"]
                    else:
                        alerts_df = verdicts_df[verdicts_df["pred_is_attack"] == 1]
                else:
                    import pandas as pd
                    alerts_df = pd.DataFrame()

            generate_csv_report(alerts_df, output_path=csv_file)
            generated_files.append((csv_file, csv_file.stat().st_size, f"Security Alerts CSV ({len(alerts_df):,} records)"))

    except Exception as exc:
        logger.error("Failed to render report files: %s", exc, exc_info=True)
        print(f"Rendering Error: {exc}", file=sys.stderr)
        return 1

    # 4. Summary Output
    print("-" * 78)
    print(" [3/3] Report Generation Complete!")
    print(" Generated Artifacts:")
    for fpath, fsize, fdesc in generated_files:
        print(f"   - {fpath.name} ({format_bytes(fsize)}) -> {fdesc}")
        print(f"     Full Path: {fpath}")

    print("=" * 78)
    return 0


if __name__ == "__main__":
    sys.exit(main())
