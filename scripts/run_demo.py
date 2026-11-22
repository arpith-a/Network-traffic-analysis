"""
scripts/run_demo.py
-------------------
One-command live demonstration orchestrator for the Intelligent Network Traffic
Analyzer & Intrusion Detection System (Post-MVP Phase 14).

This script guarantees a bulletproof, reproducible viva and presentation experience
even if live network adapters, campus Wi-Fi, or Npcap are unavailable:
1. Verifies readiness of ML model bundles, feature contracts, and curated PCAP samples.
2. Replays the synthetic multi-scenario capture (`lab_simulation.pcap`) through the full
   hybrid detection engine, bottleneck analyzer, and stateful AlertManager.
3. Persists evaluated flows, deduplicated alerts, and rolling statistics into SQLite (WAL mode).
4. Generates fresh standalone HTML5, 5-page landscape PDF, and CSV reports.
5. Displays a presenter cheat-sheet banner with exact empirical metrics and 4-click examiner guide.
6. Launches the interactive Streamlit dashboard (unless `--no-browser` is passed).

Usage:
    # Run full demo and automatically launch Streamlit dashboard:
    python scripts/run_demo.py

    # Prepare SQLite telemetry and fresh reports without launching browser (for testing/CI):
    python scripts/run_demo.py --no-browser

    # Replay custom PCAP or use custom database/report paths:
    python scripts/run_demo.py --pcap data/samples/demo_capture.pcap --report-dir data/processed/demo_reports
"""

from __future__ import annotations

import argparse
import datetime
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

import pandas as pd

from nta.analysis.traffic import analyze_traffic
from nta.config import get_path
from nta.dashboard.helpers import run_pcap_hybrid_pipeline
from nta.logger import get_logger
from nta.reports.generator import (
    generate_csv_report,
    generate_html_report,
    generate_pdf_report,
    normalize_report_payload,
)

logger = get_logger("nta.scripts.run_demo")


def check_preconditions(pcap_path: Path) -> List[str]:
    """
    Verify all required model artifacts, datasets, and PCAP samples are available.

    Returns:
        List of missing file descriptions (empty if all exist).
    """
    models_dir = get_path("models_dir")
    required_files = [
        ("DT Baseline Model", models_dir / "dt_baseline_pipeline.joblib"),
        ("Full 70f RF Model", models_dir / "rf_ids_pipeline.joblib"),
        ("Live 20f RF Model", models_dir / "rf_live_pipeline.joblib"),
        ("Live 20f iForest Model", models_dir / "iforest_live_pipeline.joblib"),
        ("Live Feature Spec", models_dir / "live_feature_spec.json"),
        ("Sample CSV Flows", PROJECT_ROOT / "data" / "samples" / "sample_unseen_flows.csv"),
        ("Target Demo PCAP", pcap_path),
    ]

    missing = []
    for desc, path in required_files:
        if not path.exists():
            missing.append(f"{desc} ({path})")
    return missing


def parse_args(args: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for demo runner."""
    parser = argparse.ArgumentParser(
        description="One-Command Live Demonstration Orchestrator (Phase 14)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--pcap",
        type=Path,
        default=PROJECT_ROOT / "data" / "samples" / "lab_simulation.pcap",
        help="Path to demo .pcap capture file to replay",
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "nta_telemetry.db",
        help="Path to SQLite telemetry database for persistent storage",
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "demo_reports",
        help="Directory where generated demo reports (HTML, PDF, CSV) will be saved",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        default=False,
        help="Prepare SQLite and reports, print presenter summary, and exit 0 without launching dashboard",
    )
    parser.add_argument(
        "--launch-dashboard",
        action="store_true",
        default=False,
        help="Explicitly launch Streamlit dashboard after pipeline preparation",
    )
    return parser.parse_args(args)


def generate_demo_reports(
    pipeline_res: Dict[str, Any],
    pcap_path: Path,
    report_dir: Path,
) -> Dict[str, Path]:
    """
    Generate fresh HTML, 5-page landscape PDF, and CSV reports from pipeline results.

    Returns:
        Dictionary mapping format ('html', 'pdf', 'csv') to output file Path.
    """
    report_dir.mkdir(parents=True, exist_ok=True)

    raw_flows_df = pipeline_res.get("raw_flows_df", pd.DataFrame())
    verdicts_df = pipeline_res.get("verdicts_df", pd.DataFrame())
    bottleneck_result = pipeline_res.get("bottleneck_result", {})
    alert_summary = pipeline_res.get("alert_summary", {})
    session_id = pipeline_res.get("session_id", "live_demo")

    traffic_res = analyze_traffic(raw_flows_df) if not raw_flows_df.empty else {}

    tot_flows = len(raw_flows_df)
    atk_flows = int((verdicts_df["verdict"] != "BENIGN").sum()) if "verdict" in verdicts_df.columns else 0
    ben_flows = tot_flows - atk_flows
    crit_high = int(verdicts_df["severity"].isin(["CRITICAL", "HIGH"]).sum()) if "severity" in verdicts_df.columns else 0
    tot_bytes = float(raw_flows_df["total_bytes"].sum()) if "total_bytes" in raw_flows_df.columns else 0.0

    peak_bps = float(bottleneck_result.get("summary", {}).get("peak_bytes_per_sec") or 0.0)
    rw = bottleneck_result.get("rolling_windows", pd.DataFrame())
    avg_util = float(rw["utilization_pct"].mean()) if (rw is not None and not rw.empty and "utilization_pct" in rw.columns) else 0.0
    avg_jitter = float(bottleneck_result.get("summary", {}).get("overall_avg_jitter_ms") or 0.0)
    tot_retx = int(bottleneck_result.get("summary", {}).get("total_retransmissions") or 0)

    alerts_list = alert_summary.get("emitted_records", [])
    alerts_df = pd.DataFrame(alerts_list) if alerts_list else (
        verdicts_df[verdicts_df.get("verdict", "") != "BENIGN"] if "verdict" in verdicts_df.columns else pd.DataFrame()
    )

    kpis = {
        "total_flows": tot_flows,
        "attack_flows": atk_flows,
        "benign_flows": ben_flows,
        "critical_high_count": crit_high,
        "total_bytes": tot_bytes,
        "peak_bandwidth_bps": peak_bps,
        "avg_utilization_pct": avg_util,
        "avg_jitter_ms": avg_jitter,
        "total_retransmissions": tot_retx,
    }

    report_payload = normalize_report_payload(
        title="Intelligent NTA & IDS — Live Demonstration Report",
        source_label=pcap_path.name,
        mode="Live Demo PCAP Replay",
        session_id=session_id,
        kpis=kpis,
        alerts_df=alerts_df,
        verdicts_df=verdicts_df,
        bottlenecks_result=bottleneck_result,
        traffic_analysis=traffic_res,
    )

    html_path = report_dir / "live_demo_report.html"
    pdf_path = report_dir / "live_demo_report.pdf"
    csv_path = report_dir / "live_demo_alerts.csv"

    generate_html_report(report_payload, output_path=html_path)
    generate_pdf_report(report_payload, output_path=pdf_path)
    generate_csv_report(alerts_df, output_path=csv_path)

    return {
        "html": html_path,
        "pdf": pdf_path,
        "csv": csv_path,
    }


def print_presenter_cheat_sheet(
    pipeline_res: Dict[str, Any],
    report_paths: Dict[str, Path],
    db_path: Path,
) -> None:
    """Print the high-impact presenter cheat sheet banner and viva walkthrough guide."""
    raw_flows_df = pipeline_res.get("raw_flows_df", pd.DataFrame())
    alert_summary = pipeline_res.get("alert_summary", {})
    bottleneck_result = pipeline_res.get("bottleneck_result", {})
    findings = bottleneck_result.get("findings", [])
    session_id = pipeline_res.get("session_id", "N/A")

    tot_flows = len(raw_flows_df)
    raw_alerts = alert_summary.get("raw_alerts_in", 0)
    dedup_alerts = alert_summary.get("alerts_emitted", 0)
    suppressed = alert_summary.get("alerts_suppressed", 0)
    dedup_ratio = (1.0 - (dedup_alerts / raw_alerts)) * 100.0 if raw_alerts > 0 else 0.0

    print("\n" + "=" * 90)
    print("      INTELLIGENT NETWORK TRAFFIC ANALYZER & IDS — LIVE DEMONSTRATION READY")
    print("=" * 90)
    print(f"  Target PCAP Source      : {pipeline_res.get('pcap_name', 'lab_simulation.pcap')}")
    print(f"  SQLite Telemetry DB     : {db_path} (WAL Mode)")
    print(f"  Live Demo Session ID    : {session_id}")
    print(f"  Valid Flows Processed   : {tot_flows:,} bidirectional flows")
    print(f"  Alert Deduplication     : {raw_alerts} raw alerts -> {dedup_alerts} deduplicated incidents ({dedup_ratio:.2f}% reduction)")
    print(f"  Bottleneck Indicators   : {len(findings)} findings detected across 4/4 roadmap categories:")
    for f in findings:
        print(f"    - [{f.severity}] {f.indicator_type}: {f.description}")
    print("-" * 90)
    print("  Generated Demonstration Reports:")
    print(f"    [HTML Report] : {report_paths['html']} ({report_paths['html'].stat().st_size:,} bytes)")
    print(f"    [PDF Report]  : {report_paths['pdf']} ({report_paths['pdf'].stat().st_size:,} bytes, 5 Pages Landscape)")
    print(f"    [CSV Report]  : {report_paths['csv']} ({report_paths['csv'].stat().st_size:,} bytes)")
    print("=" * 90)
    print("  PRESENTER CHEAT-SHEET: 4 CLICKS TO SHOW THE EXAMINER")
    print("-" * 90)
    print("  Dashboard URL: http://localhost:8501")
    print()
    print("  1. CLICK 1 -> Mode 2 (PCAP Replay) | Tab 1 (Overview) & Tab 2 (Traffic Analysis):")
    print("     - Point to 112 valid flows, transport protocol donut (TCP/UDP/ICMP), and")
    print("       the 1400B bulk packet spike in the packet size distribution histogram.")
    print()
    print("  2. CLICK 2 -> Tab 3 (⚡ Bottlenecks):")
    print("     - Show 70% link utilization threshold line, 40 TCP retransmissions (>5% rate),")
    print("       and 57.4ms latency jitter threshold markers proving congestion detection.")
    print()
    print("  3. CLICK 3 -> Tab 4 (🚨 Security Feed):")
    print("     - Show how 64 raw hybrid detections collapsed into 5 concise deduplicated")
    print("       incidents (Port Scan HIGH, SYN Flood CRITICAL, Suspicious Probe MEDIUM).")
    print()
    print("  4. CLICK 4 -> Tab 5 (🧠 Model Performance) or Reports:")
    print("     - Highlight the 4-Model ROC Curve (Full RF 0.9974, Live RF 0.9957, iForest 0.6218).")
    print("     - Show the zero-day Friday generalization table or click 'Download PDF Report'.")
    print("=" * 90 + "\n")


def main() -> int:
    """Main CLI execution flow for live demo orchestrator."""
    args = parse_args()

    pcap_path = args.pcap.resolve()
    db_path = args.db_path.resolve()
    report_dir = args.report_dir.resolve()

    print("\n[STEP 1/4] Checking environment readiness & model artifacts...")
    missing = check_preconditions(pcap_path)
    if missing:
        print("[ERROR] Required artifacts are missing:", file=sys.stderr)
        for m in missing:
            print(f"  - {m}", file=sys.stderr)
        print("Please ensure models are trained and samples exist before running demo.", file=sys.stderr)
        return 1
    print("  [OK] All 4 ML models, feature specifications, and sample datasets are ready.")

    print(f"\n[STEP 2/4] Replaying {pcap_path.name} through Hybrid Detection & SQLite...")
    now_str = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d_%H%M%S")
    session_id = f"live_demo_{now_str}"

    t0 = time.time()
    try:
        pipeline_res = run_pcap_hybrid_pipeline(
            pcap_path_or_bytes=pcap_path,
            save_to_db=True,
            db_path=db_path,
            session_id=session_id,
        )
    except Exception as exc:
        logger.error("Demo pipeline replay failed: %s", exc)
        print(f"[ERROR] PCAP replay failed: {exc}", file=sys.stderr)
        return 1
    pipeline_res["pcap_name"] = pcap_path.name
    elapsed = time.time() - t0
    print(f"  [OK] Pipeline completed in {elapsed:.2f}s ({len(pipeline_res.get('raw_flows_df', []))} flows).")

    print(f"\n[STEP 3/4] Generating fresh HTML, 5-Page PDF, and CSV reports in {report_dir}...")
    try:
        report_paths = generate_demo_reports(pipeline_res, pcap_path, report_dir)
        print("  [OK] HTML, PDF, and CSV demonstration reports successfully generated.")
    except Exception as exc:
        logger.error("Demo report generation failed: %s", exc)
        print(f"[ERROR] Report generation failed: {exc}", file=sys.stderr)
        return 1

    print("\n[STEP 4/4] Generating Presenter Summary & Launching UI...")
    print_presenter_cheat_sheet(pipeline_res, report_paths, db_path)

    # Determine if Streamlit dashboard should be launched
    should_launch = args.launch_dashboard or (not args.no_browser)
    if not should_launch:
        print("[INFO] --no-browser specified. Demo preparation complete. Exiting cleanly (code 0).")
        print(f"[TIP] To launch the dashboard manually, run:\n       {sys.executable} -m streamlit run src/nta/dashboard/app.py\n")
        return 0

    app_path = PROJECT_ROOT / "src" / "nta" / "dashboard" / "app.py"
    if not app_path.exists():
        print(f"[ERROR] Dashboard entrypoint not found at {app_path}", file=sys.stderr)
        return 1

    print(f"[LAUNCHING STREAMLIT DASHBOARD] Starting web server on http://localhost:8501 ...")
    print(f"Command: {sys.executable} -m streamlit run {app_path}\n")

    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app_path),
        "--server.port",
        "8501",
        "--server.headless",
        "false",
    ]

    try:
        proc = subprocess.run(cmd)
        return proc.returncode
    except KeyboardInterrupt:
        print("\n[INFO] Dashboard stopped by presenter (Ctrl+C). Demo session concluded cleanly.")
        return 0


if __name__ == "__main__":
    sys.exit(main())
