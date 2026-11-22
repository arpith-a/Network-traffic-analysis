"""
scripts/simulate_attacks.py
---------------------------
Safe lab network attack simulation, multi-scenario PCAP synthesizer, and end-to-end verification CLI.

This CLI tool provides:
1. Deterministic offline PCAP generation across 5 laboratory scenarios:
   - Scenario 1: Normal Traffic (HTTP/HTTPS, DNS, ICMP pings)
   - Scenario 2: Port Scan (nmap-style horizontal SYN scan across 30 ports)
   - Scenario 3: SYN Flood (hping3-style unacknowledged TCP SYN burst)
   - Scenario 4: Bandwidth Hog (iperf3-style congestion, TCP retransmissions, jitter)
   - Scenario 5: Suspicious Connections (C2/backdoor probes to port 4444 with resets)
   - Combined: Chronological orchestration of all scenarios in one PCAP.
2. Full automated pipeline execution (capture replay -> flow aggregation -> hybrid detection -> bottleneck detection -> alert deduplication -> SQLite persistence).
3. Automated multi-format report generation (HTML, PDF, CSV).
4. Structured verification matrix table output.

Ethical Warning:
----------------
This tool generates offline .pcap files and uses private RFC 1918 IP addresses only.
It does NOT transmit live attack packets onto production or external networks.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from nta.capture.simulator import (
    DEFAULT_CLIENT_IP,
    DEFAULT_FLOODER_IP,
    DEFAULT_GW_DNS_IP,
    DEFAULT_HOG_IP,
    DEFAULT_SCANNER_IP,
    DEFAULT_SUSPICIOUS_IP,
    DEFAULT_WEB_SERVER_IP,
    write_simulation_pcap,
)
from nta.dashboard.helpers import run_pcap_hybrid_pipeline
from nta.logger import get_logger
from nta.reports.generator import (
    build_report_from_pcap,
    generate_csv_report,
    generate_html_report,
    generate_pdf_report,
)

logger = get_logger("nta.simulate_attacks")


def print_verification_matrix(
    scenario: str,
    sim_stats: Dict[str, Any],
    pipeline_res: Dict[str, Any],
) -> bool:
    """
    Print a structured laboratory verification matrix comparing expected vs actual detections.

    Returns:
        True if all expected scenario assertions pass; False otherwise.
    """
    all_passed = True
    alerts_summary = pipeline_res.get("alert_summary", {})
    emitted_records = alerts_summary.get("emitted_records", [])
    bottlenecks = pipeline_res.get("bottleneck_result", {})
    findings = bottlenecks.get("findings", [])
    finding_types = {f.indicator_type for f in findings}

    # Extract detected alert keys and verdicts
    detected_verdicts = {r.get("verdict") for r in emitted_records}
    detected_sources = set()
    for r in emitted_records:
        for s in r.get("sources_triggered", []):
            detected_sources.add(s)

    print("\n" + "=" * 88)
    print("      PHASE 11: SAFE LAB ATTACK SIMULATION — END-TO-END VERIFICATION MATRIX")
    print("=" * 88)
    print(f"  Target PCAP File  : {sim_stats['output_path']}")
    print(f"  Scenario Mode     : {scenario.upper()}")
    print(f"  Packets Generated : {sim_stats['packet_count']:,} packets ({sim_stats['file_size_bytes']:,} bytes)")
    print(f"  Simulated Duration: {sim_stats['duration_sec']:.2f} seconds")
    print(f"  Flows Aggregated  : {len(pipeline_res.get('raw_flows_df', [])):,} flows")
    print(f"  Raw Alerts Filtered: {alerts_summary.get('raw_alerts_in', 0)} -> {alerts_summary.get('alerts_emitted', 0)} deduplicated alerts")
    print(f"  Bottleneck Findings: {len(findings)} findings")
    print("-" * 88)
    print(f"{'Scenario / Attack Vector':<28} | {'Expected Detection':<22} | {'Actual Verdict / Finding':<24} | {'Status':<6}")
    print("-" * 88)

    # 1. Normal Traffic Check
    if scenario in ("normal", "combined"):
        has_critical_in_normal = any(r.get("severity") in ("CRITICAL", "HIGH") and r.get("src_ip") == DEFAULT_CLIENT_IP for r in emitted_records)
        norm_status = "PASS" if not has_critical_in_normal else "FAIL"
        if norm_status == "FAIL":
            all_passed = False
        print(f"{'Normal HTTP/DNS/ICMP':<28} | {'BENIGN / 0 High Alerts':<22} | {'0 False High Alerts':<24} | {norm_status:<6}")

    # 2. Port Scan Check
    if scenario in ("port_scan", "combined"):
        ps_detected = "PORT_SCAN" in detected_verdicts or any("PORT_SCAN" in r.get("alert_key", "") for r in emitted_records)
        ps_status = "PASS" if ps_detected else "FAIL"
        if not ps_detected:
            all_passed = False
        print(f"{'Recon Port Scan (30 ports)':<28} | {'PORT_SCAN (HIGH)':<22} | {('PORT_SCAN (HIGH)' if ps_detected else 'NOT DETECTED'):<24} | {ps_status:<6}")

    # 3. SYN Flood Check
    if scenario in ("syn_flood", "combined"):
        sf_detected = "SYN_FLOOD_DOS" in detected_verdicts or any("SYN_FLOOD_DOS" in r.get("alert_key", "") for r in emitted_records)
        sf_status = "PASS" if sf_detected else "FAIL"
        if not sf_detected:
            all_passed = False
        print(f"{'TCP SYN Flood (45 SYNs)':<28} | {'SYN_FLOOD_DOS (CRIT)':<22} | {('SYN_FLOOD_DOS (CRIT)' if sf_detected else 'NOT DETECTED'):<24} | {sf_status:<6}")

    # 4. Suspicious Connection Check
    if scenario in ("suspicious", "combined"):
        sc_detected = "SUSPICIOUS_CONNECTION" in detected_verdicts or any("SUSPICIOUS_CONNECTION" in r.get("alert_key", "") for r in emitted_records)
        sc_status = "PASS" if sc_detected else "FAIL"
        if not sc_detected:
            all_passed = False
        print(f"{'Suspicious C2 Probe (:4444)':<28} | {'SUSP_CONNECTION (MED)':<22} | {('SUSP_CONNECTION (MED)' if sc_detected else 'NOT DETECTED'):<24} | {sc_status:<6}")

    # 5. Bandwidth Hog / Bottlenecks
    if scenario in ("bandwidth_hog", "combined"):
        # Check all 4 bottleneck findings
        u_ok = "SUSTAINED_HIGH_UTILIZATION" in finding_types
        r_ok = "TCP_RETRANSMISSIONS" in finding_types
        j_ok = "HIGH_JITTER" in finding_types
        d_ok = "HOST_BANDWIDTH_DOMINANCE" in finding_types

        print(f"{'Link Congestion (>70% link)':<28} | {'SUSTAINED_CONGESTION':<22} | {('SUSTAINED_UTILIZATION' if u_ok else 'MISSING'):<24} | {('PASS' if u_ok else 'FAIL'):<6}")
        print(f"{'Retransmission Loss (>5%)':<28} | {'TCP_RETRANSMISSIONS':<22} | {('TCP_RETRANSMISSIONS' if r_ok else 'MISSING'):<24} | {('PASS' if r_ok else 'FAIL'):<6}")
        print(f"{'Latency Jitter (>50ms)':<28} | {'HIGH_JITTER':<22} | {('HIGH_JITTER' if j_ok else 'MISSING'):<24} | {('PASS' if j_ok else 'FAIL'):<6}")
        print(f"{'Single Host Hog (>60% BW)':<28} | {'HOST_DOMINANCE':<22} | {('HOST_DOMINANCE' if d_ok else 'MISSING'):<24} | {('PASS' if d_ok else 'FAIL'):<6}")

        if not (u_ok and r_ok and j_ok and d_ok):
            all_passed = False

    print("=" * 88)
    if all_passed:
        print("  >>> [SUCCESS] ALL SCENARIO VERIFICATION ASSERTIONS PASSED! <<<")
    else:
        print("  >>> [FAILURE] ONE OR MORE VERIFICATION ASSERTIONS FAILED! <<<")
    print("=" * 88 + "\n")

    return all_passed


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entry point for safe lab attack simulation and end-to-end verification."""
    parser = argparse.ArgumentParser(
        description="NTA Safe Lab Network Attack Simulation & PCAP Synthesizer (Phase 11)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--scenario",
        choices=["normal", "port_scan", "syn_flood", "bandwidth_hog", "suspicious", "combined"],
        default="combined",
        help="Simulation scenario to synthesize (default: combined)",
    )
    parser.add_argument(
        "--output-pcap",
        default="data/samples/lab_simulation.pcap",
        help="Output path for the generated .pcap file (default: data/samples/lab_simulation.pcap)",
    )
    parser.add_argument(
        "--run-pipeline",
        dest="run_pipeline",
        action="store_true",
        default=True,
        help="Execute PCAP capture replay, hybrid detection, and bottleneck analysis (default: True)",
    )
    parser.add_argument(
        "--generate-only",
        dest="run_pipeline",
        action="store_false",
        help="Only synthesize the .pcap file; skip pipeline execution",
    )
    parser.add_argument(
        "--db-path",
        default=None,
        help="Optional SQLite database path for persisting telemetry and alerts",
    )
    parser.add_argument(
        "--save-to-db",
        action="store_true",
        default=False,
        help="Persist flows, alerts, and stats to SQLite TelemetryDatabase",
    )
    parser.add_argument(
        "--report-dir",
        default=None,
        help="Optional directory to export HTML, PDF, and CSV reports (e.g. data/processed/reports)",
    )

    args = parser.parse_args(argv)

    print("\n" + "=" * 80)
    print("  NTA SAFE LAB ATTACK SIMULATOR & PCAP SYNTHESIZER (PHASE 11)")
    print("=" * 80)
    print(f"Scenario Requested : {args.scenario}")
    print(f"Output PCAP Path   : {args.output_pcap}")
    print(f"Run Pipeline Check : {args.run_pipeline}")
    if args.save_to_db or args.db_path:
        print(f"SQLite Persistence : ENABLED (db={args.db_path or 'default'})")
    if args.report_dir:
        print(f"Report Output Dir  : {args.report_dir}")
    print("-" * 80)

    # 1. Synthesize PCAP
    t0 = time.time()
    try:
        sim_stats = write_simulation_pcap(
            output_path=args.output_pcap,
            scenario=args.scenario,
        )
    except Exception as exc:
        logger.error("Failed to generate simulation PCAP: %s", exc)
        print(f"[ERROR] Failed to generate simulation PCAP: {exc}")
        return 1

    synth_time = time.time() - t0
    print(f"[OK] PCAP Synthesized in {synth_time:.2f}s:")
    print(f"     Path     : {sim_stats['output_path']}")
    print(f"     Packets  : {sim_stats['packet_count']:,}")
    print(f"     File Size: {sim_stats['file_size_bytes']:,} bytes ({sim_stats['file_size_bytes'] / (1024*1024):.2f} MB)")
    print(f"     Duration : {sim_stats['duration_sec']:.2f}s")
    print(f"     Scenarios: {', '.join(sim_stats['scenarios_included'])}")

    if not args.run_pipeline:
        print("\n[INFO] --generate-only specified. Pipeline execution skipped.")
        return 0

    # 2. Run PCAP Hybrid Pipeline
    print("\n[INFO] Executing complete PCAP replay and hybrid detection pipeline...")
    t_pipe = time.time()
    save_db = args.save_to_db or (args.db_path is not None)
    try:
        pipeline_res = run_pcap_hybrid_pipeline(
            pcap_path_or_bytes=sim_stats["output_path"],
            save_to_db=save_db,
            db_path=args.db_path,
        )
    except Exception as exc:
        logger.error("Hybrid pipeline execution failed: %s", exc)
        print(f"[ERROR] Pipeline execution failed: {exc}")
        return 1

    pipe_time = time.time() - t_pipe
    print(f"[OK] Pipeline completed in {pipe_time:.2f}s.")

    # 3. Export Reports if requested
    if args.report_dir:
        report_dir = Path(args.report_dir)
        report_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n[INFO] Generating automated reports in {report_dir}...")

        try:
            pcap_payload = build_report_from_pcap(sim_stats["output_path"])

            html_out = report_dir / f"lab_simulation_{args.scenario}_report.html"
            pdf_out = report_dir / f"lab_simulation_{args.scenario}_report.pdf"
            csv_out = report_dir / f"lab_simulation_{args.scenario}_report.csv"

            generate_html_report(pcap_payload, html_out)
            generate_pdf_report(pcap_payload, pdf_out)

            csv_df = pcap_payload.get("alerts_df")
            if csv_df is None or csv_df.empty:
                csv_df = pcap_payload.get("verdicts_df", pd.DataFrame())
            generate_csv_report(csv_df, csv_out)

            print(f"  [HTML Report] : {html_out} ({html_out.stat().st_size:,} bytes)")
            print(f"  [PDF Report]  : {pdf_out} ({pdf_out.stat().st_size:,} bytes)")
            print(f"  [CSV Report]  : {csv_out} ({csv_out.stat().st_size:,} bytes)")
        except Exception as exc:
            logger.error("Report generation failed: %s", exc)
            print(f"[WARNING] Report generation failed: {exc}")

    # 4. Print Structured Verification Matrix
    passed = print_verification_matrix(
        scenario=args.scenario,
        sim_stats=sim_stats,
        pipeline_res=pipeline_res,
    )

    return 0 if passed else 2


if __name__ == "__main__":
    sys.exit(main())
