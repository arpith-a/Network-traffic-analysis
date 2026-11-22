"""
scripts/capture_and_score.py
----------------------------
Real-time network traffic sniffer, offline PCAP replay engine, and multi-tier hybrid scoring CLI.

This command-line utility provides:
1. Replaying offline .pcap / .pcapng files through the 5-tuple flow aggregator.
2. Capturing live network packets from available network interfaces.
3. Scoring aggregated flows with the Phase 7 Hybrid Detection Engine (Random Forest +
   Isolation Forest + Stateful Sliding-Window Rule Detectors) or legacy RF-only scoring.
4. Synthesizing realistic multi-flow demo PCAPs (benign traffic, SYN flood, port scan)
   for demonstration and automated verification without requiring administrator rights.
"""

from __future__ import annotations

import argparse
import datetime
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scapy.layers.inet import IP, TCP, UDP
from scapy.packet import Packet
from scapy.utils import wrpcap

from nta.analysis.bottlenecks import detect_bottlenecks
from nta.capture.flow_builder import FlowBuilder
from nta.capture.sniffer import PacketCaptureEngine, list_network_interfaces
from nta.config import get_config, get_path
from nta.detection.engine import DetectionVerdict, HybridDetectionEngine
from nta.logger import get_logger
from nta.models.pipeline import load_model_bundle
from nta.storage import AlertManager, TelemetryDatabase

logger = get_logger("nta.capture_cli")


def generate_demo_pcap(output_path: Path) -> Path:
    """
    Synthesize a realistic multi-flow network capture containing diverse traffic patterns:
    1. Normal bidirectional HTTP request / response with 3-way handshake and FIN teardown.
    2. Normal DNS UDP query and response.
    3. Normal HTTPS TLS handshake session.
    4. High-rate TCP SYN flood (DoS-like burst).
    5. Horizontal reconnaissance port scan across 25 destination ports from a single host.

    Args:
        output_path: Destination path for the generated .pcap file.

    Returns:
        Resolved Path to the written file.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    packets: List[Packet] = []
    base_time = 1700000000.0  # Stable reference epoch timestamp

    # -------------------------------------------------------------------------
    # Scenario 1: Normal HTTP Session (Client: 192.168.1.105 -> Web Server: 93.184.216.34:80)
    # -------------------------------------------------------------------------
    c_ip, s_ip = "192.168.1.105", "93.184.216.34"
    c_port, s_port = 49152, 80

    # Handshake
    p_syn = IP(src=c_ip, dst=s_ip) / TCP(sport=c_port, dport=s_port, flags="S", seq=1000)
    p_syn.time = base_time + 0.00
    packets.append(p_syn)

    p_synack = IP(src=s_ip, dst=c_ip) / TCP(sport=s_port, dport=c_port, flags="SA", seq=5000, ack=1001)
    p_synack.time = base_time + 0.02
    packets.append(p_synack)

    p_ack = IP(src=c_ip, dst=s_ip) / TCP(sport=c_port, dport=s_port, flags="A", seq=1001, ack=5001)
    p_ack.time = base_time + 0.03
    packets.append(p_ack)

    # HTTP Request (Forward payload)
    http_req = "GET /index.html HTTP/1.1\r\nHost: example.com\r\nUser-Agent: Mozilla/5.0\r\n\r\n"
    p_req = IP(src=c_ip, dst=s_ip) / TCP(sport=c_port, dport=s_port, flags="PA", seq=1001, ack=5001) / http_req
    p_req.time = base_time + 0.05
    packets.append(p_req)

    # HTTP Response (Backward payload)
    http_resp = "HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nContent-Length: 150\r\n\r\n" + ("X" * 150)
    p_resp = IP(src=s_ip, dst=c_ip) / TCP(sport=s_port, dport=c_port, flags="PA", seq=5001, ack=1001 + len(http_req)) / http_resp
    p_resp.time = base_time + 0.09
    packets.append(p_resp)

    # Teardown
    p_fin1 = IP(src=c_ip, dst=s_ip) / TCP(sport=c_port, dport=s_port, flags="FA", seq=1001 + len(http_req), ack=5001 + len(http_resp))
    p_fin1.time = base_time + 0.12
    packets.append(p_fin1)

    p_fin2 = IP(src=s_ip, dst=c_ip) / TCP(sport=s_port, dport=c_port, flags="FA", seq=5001 + len(http_resp), ack=1002 + len(http_req))
    p_fin2.time = base_time + 0.14
    packets.append(p_fin2)

    # -------------------------------------------------------------------------
    # Scenario 2: Normal DNS Query & Response (UDP)
    # -------------------------------------------------------------------------
    dns_client, dns_server = "192.168.1.105", "8.8.8.8"
    dns_cport, dns_sport = 53535, 53

    p_dns_q = IP(src=dns_client, dst=dns_server) / UDP(sport=dns_cport, dport=dns_sport) / ("\x12\x34\x01\x00\x00\x01" + "example.com")
    p_dns_q.time = base_time + 0.20
    packets.append(p_dns_q)

    p_dns_r = IP(src=dns_server, dst=dns_client) / UDP(sport=dns_sport, dport=dns_cport) / ("\x12\x34\x81\x80\x00\x01\x00\x01" + "example.com\x00\x01\x00\x01" + "93.184.216.34")
    p_dns_r.time = base_time + 0.23
    packets.append(p_dns_r)

    # -------------------------------------------------------------------------
    # Scenario 3: Normal HTTPS Handshake (TCP 443)
    # -------------------------------------------------------------------------
    https_cport = 49154
    p_h_syn = IP(src=c_ip, dst="142.250.190.46") / TCP(sport=https_cport, dport=443, flags="S", seq=2000)
    p_h_syn.time = base_time + 0.30
    packets.append(p_h_syn)

    p_h_synack = IP(src="142.250.190.46", dst=c_ip) / TCP(sport=443, dport=https_cport, flags="SA", seq=8000, ack=2001)
    p_h_synack.time = base_time + 0.33
    packets.append(p_h_synack)

    p_h_ack = IP(src=c_ip, dst="142.250.190.46") / TCP(sport=https_cport, dport=443, flags="A", seq=2001, ack=8001)
    p_h_ack.time = base_time + 0.34
    packets.append(p_h_ack)

    # -------------------------------------------------------------------------
    # Scenario 4: High-Rate SYN Flood / DoS Burst (Attacker: 10.0.0.99 -> 192.168.1.105:80)
    # -------------------------------------------------------------------------
    attacker_ip = "10.0.0.99"
    for syn_idx in range(40):
        t_flood = base_time + 0.50 + (syn_idx * 0.001)  # 1 ms spacing (1000 packets/sec)
        p_flood = IP(src=attacker_ip, dst=c_ip) / TCP(
            sport=30000 + syn_idx,
            dport=80,
            flags="S",
            seq=100000 + syn_idx,
        )
        p_flood.time = t_flood
        packets.append(p_flood)

    # -------------------------------------------------------------------------
    # Scenario 5: Horizontal Port Scan (Reconnaissance: 172.16.0.4 -> 192.168.1.105)
    # -------------------------------------------------------------------------
    scanner_ip = "172.16.0.4"
    target_ports = [
        21, 22, 23, 25, 53, 80, 110, 135, 139, 143,
        443, 445, 993, 995, 1433, 1521, 3306, 3389,
        5432, 5900, 8000, 8080, 8443, 8888, 9000,
    ]
    for scan_idx, port in enumerate(target_ports):
        t_scan = base_time + 1.00 + (scan_idx * 0.015)
        p_scan = IP(src=scanner_ip, dst=c_ip) / TCP(
            sport=55000 + scan_idx,
            dport=port,
            flags="S",
            seq=50000 + scan_idx,
        )
        p_scan.time = t_scan
        packets.append(p_scan)

        # Closed ports return RST-ACK
        if port not in (80, 443):
            p_rst = IP(src=c_ip, dst=scanner_ip) / TCP(
                sport=port,
                dport=55000 + scan_idx,
                flags="RA",
                seq=0,
                ack=50001 + scan_idx,
            )
            p_rst.time = t_scan + 0.002
            packets.append(p_rst)

    # Sort packets strictly chronologically
    packets.sort(key=lambda p: getattr(p, "time", 0.0))

    logger.info("Writing %d synthesized packets to %s...", len(packets), output_path)
    wrpcap(str(output_path), packets)
    return output_path


def score_flow_records(
    flow_records: List[Dict[str, Any]],
    threshold_override: Optional[float] = None,
) -> pd.DataFrame:
    """
    Score a list of flow dictionaries with the 20-feature live Random Forest model.

    Args:
        flow_records: List of flow dictionaries generated by FlowBuilder.
        threshold_override: Optional decision threshold override.

    Returns:
        DataFrame with connection metadata, features, predictions, and risk tiers.
    """
    if not flow_records:
        return pd.DataFrame()

    df = pd.DataFrame(flow_records)

    # Load live model pipeline and metadata
    models_dir = get_path("models_dir")
    pipeline, metadata = load_model_bundle(
        model_dir=models_dir,
        filename="rf_live_pipeline.joblib",
        metadata_filename="rf_live_metadata.json",
    )

    feature_cols = metadata.get("feature_columns", [])
    if not feature_cols:
        raise ValueError("Model metadata is missing 'feature_columns'!")

    # Verify all 20 live feature columns are present
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise KeyError(f"Flow records are missing required live model features: {missing}")

    X_live = df[feature_cols].copy()

    # Score probabilities
    t0 = time.perf_counter()
    probs = pipeline.predict_proba(X_live)[:, 1]
    score_time = time.perf_counter() - t0

    threshold = threshold_override if threshold_override is not None else float(metadata.get("decision_threshold", 0.50))
    preds = (probs >= threshold).astype(int)

    df["is_attack_pred"] = preds
    df["prob_attack"] = np.round(probs, 4)
    df["label_pred"] = ["ATTACK" if p == 1 else "BENIGN" for p in preds]

    # Assign security risk level
    risk_levels = []
    for p in probs:
        if p >= 0.85:
            risk_levels.append("CRITICAL")
        elif p >= 0.60:
            risk_levels.append("HIGH")
        elif p >= 0.35:
            risk_levels.append("MEDIUM")
        else:
            risk_levels.append("LOW")
    df["risk_level"] = risk_levels

    df.attrs["score_duration_seconds"] = score_time
    df.attrs["decision_threshold"] = threshold
    return df


def print_flow_scoring_report(scored_df: pd.DataFrame, stats: Dict[str, Any]) -> None:
    """Print legacy executive terminal report of capture statistics and RF security scores."""
    total_flows = len(scored_df)
    if total_flows == 0:
        print("\n[!] No completed network flows detected in capture.")
        return

    attacks = int((scored_df["is_attack_pred"] == 1).sum())
    benign = total_flows - attacks
    attack_pct = (attacks / total_flows) * 100.0
    benign_pct = (benign / total_flows) * 100.0

    score_time = scored_df.attrs.get("score_duration_seconds", 0.0)
    flows_per_sec = (total_flows / score_time) if score_time > 0 else 0.0

    print("\n" + "=" * 80)
    print("  NTA INTRUSION DETECTION — LIVE/PCAP SCORING REPORT (RF-ONLY)")
    print("=" * 80)
    print(f"Total Packets Processed : {stats.get('packets_captured', 0):,}")
    print(f"Total Valid IPv4 Flows  : {total_flows:,}")
    print(f"Model Decision Threshold: {scored_df.attrs.get('decision_threshold', 0.50):.2f}")
    print(f"ML Scoring Throughput   : {flows_per_sec:,.0f} flows/sec ({score_time * 1e3:.2f} ms total)")
    print("-" * 80)
    print(f"Predicted Normal (BENIGN): {benign:<6} ({benign_pct:.1f}%)")
    print(f"Predicted Attack (ATTACK): {attacks:<6} ({attack_pct:.1f}%)")
    print("-" * 80)

    # Risk level breakdown
    risk_counts = scored_df["risk_level"].value_counts().to_dict()
    print("Risk Tiers Breakdown    :")
    for tier in ["CRITICAL", "HIGH", "MEDIUM", "LOW"]:
        cnt = risk_counts.get(tier, 0)
        print(f"  {tier:<9} : {cnt:<6} ({(cnt / total_flows) * 100:.1f}%)")

    # Display Top 10 Scored / Suspicious Flows
    top_flows = scored_df.sort_values("prob_attack", ascending=False).head(10)
    display_cols = ["Flow ID", "Protocol", "Flow Duration", "prob_attack", "risk_level", "label_pred"]
    avail_cols = [c for c in display_cols if c in top_flows.columns]

    print("\n[ Top Scored Flows (Ranked by Attack Probability) ]")
    print(
        f"{'Flow ID':<42} | "
        f"{'Proto':>5} | "
        f"{'Duration':>10} | "
        f"{'Prob':>6} | "
        f"{'Risk Tier':<9} | "
        f"{'Prediction':<7}"
    )
    print("-" * 92)
    for _, row in top_flows.iterrows():
        flow_id = str(row.get("Flow ID", "N/A"))[:42]
        proto = "TCP" if row.get("Protocol") == 6 else ("UDP" if row.get("Protocol") == 17 else str(row.get("Protocol")))
        dur_us = float(row.get("Flow Duration", 0.0))
        dur_str = f"{dur_us / 1000:.1f} ms" if dur_us < 1_000_000 else f"{dur_us / 1e6:.2f} s"
        prob = float(row.get("prob_attack", 0.0))
        risk = str(row.get("risk_level", "LOW"))
        lbl = str(row.get("label_pred", "BENIGN"))

        print(
            f"{flow_id:<42} | "
            f"{proto:>5} | "
            f"{dur_str:>10} | "
            f"{prob:>6.4f} | "
            f"{risk:<9} | "
            f"{lbl:<7}"
        )
    print("=" * 80)


def print_hybrid_detection_report(
    verdicts: List[DetectionVerdict],
    summary: Dict[str, Any],
    stats: Dict[str, Any],
) -> None:
    """
    Print an executive terminal report of Phase 7 Hybrid Detection Engine results.

    Displays:
    - Overview metrics: packet counts, valid flow counts, total alerts vs. benign.
    - Threat Severity breakdown (CRITICAL, HIGH, MEDIUM, LOW, BENIGN).
    - Attack Verdict breakdown (PORT_SCAN, SYN_FLOOD_DOS, SUSPICIOUS_CONNECTION, etc.).
    - Engine Triggers breakdown (RF, iForest, Stateful Rules).
    - Ranked Top 15 Alert table with comprehensive diagnostic telemetry.
    """
    total_flows = summary["total_flows"]
    if total_flows == 0:
        print("\n[!] No completed network flows detected in capture.")
        return

    alerts = summary["total_alerts"]
    benign = summary["benign_count"]
    alert_pct = summary["alert_percentage"]
    benign_pct = 100.0 - alert_pct
    avg_lat = summary.get("avg_latency_ms", 0.0)

    print("\n" + "=" * 80)
    print("  NTA INTRUSION DETECTION — HYBRID ATTACK DETECTION REPORT")
    print("=" * 80)
    print(f"Total Packets Processed : {stats.get('packets_captured', 0):,}")
    print(f"Total Valid IPv4 Flows  : {total_flows:,}")
    print("Detection Engine Mode   : Hybrid (Random Forest + Isolation Forest + Stateful Rules)")
    print(f"Total Threat Alerts     : {alerts:<6} ({alert_pct:.1f}%)")
    print(f"Normal Flows (BENIGN)   : {benign:<6} ({benign_pct:.1f}%)")
    print(f"Per-Flow Latency        : {avg_lat:.4f} ms/flow")
    print("-" * 80)

    # Severity Breakdown
    print("[ Threat Severity Breakdown ]")
    sev_counts = summary.get("severity_counts", {})
    for tier in ["CRITICAL", "HIGH", "MEDIUM", "LOW", "BENIGN"]:
        cnt = sev_counts.get(tier, 0)
        pct = (cnt / total_flows) * 100.0 if total_flows > 0 else 0.0
        print(f"  {tier:<9} : {cnt:<6} ({pct:5.1f}%)")
    print("-" * 80)

    # Verdict Breakdown
    print("[ Attack Verdict Breakdown ]")
    v_counts = summary.get("verdict_counts", {})
    for v_name, cnt in sorted(v_counts.items(), key=lambda item: -item[1]):
        pct = (cnt / total_flows) * 100.0 if total_flows > 0 else 0.0
        print(f"  {v_name:<22} : {cnt:<6} ({pct:5.1f}%)")
    print("-" * 80)

    # Engine Triggers Breakdown
    print("[ Detection Engine Triggers Breakdown ]")
    s_counts = summary.get("source_trigger_counts", {})
    rf_cnt = s_counts.get("RF", 0)
    if_cnt = s_counts.get("IFOREST", 0)
    rule_keys = [k for k in s_counts.keys() if k.startswith("RULE:")]
    total_rule_hits = sum(s_counts[k] for k in rule_keys)

    print(f"  Supervised Random Forest (RF)   : {rf_cnt:<6} flows flagged")
    print(f"  Unsupervised Isolation Forest   : {if_cnt:<6} flows flagged")
    print(f"  Stateful Sliding-Window Rules   : {total_rule_hits:<6} flow matches across rules:")
    for r_key in sorted(rule_keys):
        rule_subname = r_key.replace("RULE:", "")
        print(f"    - {rule_subname:<20} : {s_counts[r_key]:<6} matches")
    print("-" * 80)

    # Top 15 Detection Alerts Table
    alert_verdicts = [v for v in verdicts if v.is_alert]
    sev_rank = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3, "BENIGN": 4}
    alert_verdicts.sort(key=lambda v: (sev_rank.get(v.severity, 9), -v.confidence))
    top_alerts = alert_verdicts[:15]

    if not top_alerts:
        print("\n[*] No threat alerts triggered across any detection engines.")
    else:
        print(f"\n[ Top {len(top_alerts)} Detection Alerts (Ranked by Severity & Confidence) ]")
        print(
            f"{'Flow ID':<36} | "
            f"{'Verdict':<18} | "
            f"{'Severity':<8} | "
            f"{'Conf':>6} | "
            f"{'RF Prob':>7} | "
            f"{'iForest':>7} | "
            f"{'Triggered Sources':<20} | "
            f"{'Detected At':<19}"
        )
        print("-" * 135)
        for v in top_alerts:
            flow_trunc = v.flow_id[:36]
            verdict_str = v.verdict[:18]
            sev_str = v.severity[:8]
            sources_str = ",".join(v.sources_triggered)[:20]
            detected_str = v.detected_at[:19]

            print(
                f"{flow_trunc:<36} | "
                f"{verdict_str:<18} | "
                f"{sev_str:<8} | "
                f"{v.confidence:>6.4f} | "
                f"{v.rf_prob:>7.4f} | "
                f"{v.iforest_score:>7.4f} | "
                f"{sources_str:<20} | "
                f"{detected_str:<19}"
            )
    print("=" * 80 + "\n")


def print_bottleneck_report(bottleneck_results: Dict[str, Any]) -> None:
    """Print executive terminal report of Phase 6 traffic & bottleneck analysis."""
    summary = bottleneck_results.get("summary", {})
    findings = bottleneck_results.get("findings", [])
    ps_df = bottleneck_results.get("packet_size_distribution", pd.DataFrame())

    print("\n" + "=" * 80)
    print("  NTA TRAFFIC ANALYSIS & BOTTLENECK DETECTION REPORT (PHASE 6)")
    print("=" * 80)
    peak_bps = summary.get("peak_bytes_per_sec", 0.0)
    peak_util = summary.get("peak_utilization_pct", 0.0)
    avg_jitter = summary.get("overall_avg_jitter_ms", 0.0)
    retx_tot = summary.get("total_retransmissions", 0)

    print(f"Peak Bandwidth Throughput : {peak_bps:,.2f} B/s ({peak_bps / 1024:.2f} KB/s)")
    print(f"Peak Link Utilization     : {peak_util:.1f}% of reference link capacity")
    print(f"Average Inter-Arrival Jitter: {avg_jitter:.2f} ms")
    print(f"Total TCP Retransmissions : {retx_tot:,} packets")
    print("-" * 80)

    # Packet size distribution
    print("[ Packet Size Distribution ]")
    if not ps_df.empty:
        print(f"{'Packet Size Bucket':<25} | {'Flows':>8} | {'Share':>7} | {'Attacks':>8}")
        print("-" * 55)
        for _, row in ps_df.iterrows():
            print(
                f"{str(row['size_bucket']):<25} | "
                f"{int(row['flow_count']):>8,d} | "
                f"{float(row['share_pct']):>6.1f}% | "
                f"{int(row['attack_flows']):>8,d}"
            )
    print("-" * 80)

    # Bottleneck findings
    print(f"[ Network Bottleneck Findings ({len(findings)} detected) ]")
    if not findings:
        print("  [*] No network bottlenecks or performance degradations detected.")
    else:
        for idx, f in enumerate(findings, 1):
            w_info = f" (Window: {f.window_start[:19]} to {f.window_end[:19]})" if f.window_start and f.window_end else ""
            print(f"  [{idx}] [{f.severity}] {f.indicator_type}{w_info}")
            print(f"      Entity : {f.entity}")
            print(f"      Metric : {f.metric_value:.2f} (Threshold: {f.threshold:.2f})")
            print(f"      Details: {f.description}")
    print("=" * 80 + "\n")


def print_storage_summary(
    db_summary: Dict[str, Any],
    alert_summary: Dict[str, Any],
    session_id: str,
    inserted_flows: int,
    inserted_stats: int,
) -> None:
    """Print executive terminal report of Phase 8 SQLite storage and alert deduplication."""
    print("\n" + "=" * 80)
    print("  NTA TELEMETRY STORAGE & ALERT DEDUPLICATION SUMMARY (PHASE 8)")
    print("=" * 80)
    print(f"Session Identifier        : {session_id}")
    print(f"Database Path             : {db_summary.get('db_path')}")
    print(f"Raw Flow Records Inserted : {inserted_flows:,}")
    print(f"Raw Alert Verdicts In     : {alert_summary.get('raw_alerts_in', 0):,}")
    print(f"New Alerts Emitted        : {alert_summary.get('alerts_emitted', 0):,}")
    print(f"Suppressed Alerts (Cooldown): {alert_summary.get('alerts_suppressed', 0):,}")
    print(f"Escalated Alerts          : {alert_summary.get('alerts_escalated', 0):,}")
    print(f"Rolling Stats Rows Saved  : {inserted_stats:,}")
    print(
        f"Cumulative Database Totals: flows={db_summary.get('total_flows', 0):,}, "
        f"alerts={db_summary.get('total_alerts', 0):,}, "
        f"stats_windows={db_summary.get('total_stats_windows', 0):,}"
    )
    print("-" * 80)

    emitted_records = alert_summary.get("emitted_records", [])
    print(f"[ Deduplicated Security Incidents ({len(emitted_records)} active) ]")
    if not emitted_records:
        print("  [*] No security incidents emitted.")
    else:
        print(
            f"{'Key':<32} | {'Severity':<8} | {'Verdict':<18} | {'Count':>5} | {'Max Conf':>8} | {'Last Seen':<19}"
        )
        print("-" * 105)
        for rec in emitted_records:
            k = rec.get("alert_key", "")[:32]
            sev = str(rec.get("severity", ""))[:8]
            verd = str(rec.get("verdict", ""))[:18]
            cnt = int(rec.get("occurrence_count", 1))
            conf = float(rec.get("confidence", 0.0))
            last_seen = str(rec.get("last_seen", ""))[:19]
            print(f"{k:<32} | {sev:<8} | {verd:<18} | {cnt:>5} | {conf:>8.4f} | {last_seen:<19}")
    print("=" * 80 + "\n")


def print_db_inspection(db: TelemetryDatabase) -> None:
    """Print inspection report of SQLite telemetry database for --show-db-summary."""
    summary = db.get_db_summary()
    print("\n" + "=" * 80)
    print("  NTA TELEMETRY DATABASE INSPECTION & SUMMARY")
    print("=" * 80)
    print(f"Database File            : {summary['db_path']}")
    print(f"Total Flow Records       : {summary['total_flows']:,}")
    print(f"Total Deduplicated Alerts: {summary['total_alerts']:,}")
    print(f"Total Stats Windows      : {summary['total_stats_windows']:,}")
    sess_list = summary.get("distinct_sessions", [])
    sess_disp = ", ".join(sess_list[:5]) + (f" (+{len(sess_list)-5} more)" if len(sess_list) > 5 else "")
    print(f"Active Sessions ({len(sess_list)}) : {sess_disp or 'None'}")
    print("-" * 80)
    print("[ Alerts by Severity ]")
    for sev in ["CRITICAL", "HIGH", "MEDIUM", "LOW"]:
        cnt = summary.get("alerts_by_severity", {}).get(sev, 0)
        print(f"  {sev:<10} : {cnt:,}")
    print("-" * 80)

    alerts_df = db.query_alerts(limit=10)
    print(f"[ Most Recent Alerts (up to 10 rows) ]")
    if alerts_df.empty:
        print("  [*] No alert records found in database.")
    else:
        print(
            f"{'ID':<4} | {'Severity':<8} | {'Verdict':<18} | {'Source IP':<15} | "
            f"{'Dest':<20} | {'Count':>5} | {'Conf':>6} | {'Status':<6} | {'Last Seen':<19}"
        )
        print("-" * 115)
        for _, row in alerts_df.iterrows():
            dst_str = f"{row.get('dst_ip') or ''}:{row.get('dst_port') or ''}"
            print(
                f"{int(row['id']):<4} | "
                f"{str(row['severity'])[:8]:<8} | "
                f"{str(row['verdict'])[:18]:<18} | "
                f"{str(row['src_ip'])[:15]:<15} | "
                f"{dst_str[:20]:<20} | "
                f"{int(row.get('occurrence_count', 1)):>5} | "
                f"{float(row.get('confidence', 0.0)):>6.2f} | "
                f"{str(row.get('status', 'OPEN'))[:6]:<6} | "
                f"{str(row.get('last_seen', ''))[:19]:<19}"
            )
    print("=" * 80 + "\n")


def parse_cli_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Packet Capture, PCAP Replay, and Multi-Tier Hybrid Intrusion Detection (Phase 7)."
    )
    parser.add_argument(
        "--generate-demo-pcap",
        type=Path,
        metavar="PATH",
        help="Synthesize a realistic multi-flow demo capture .pcap file.",
    )
    parser.add_argument(
        "--pcap",
        type=Path,
        metavar="PATH",
        help="Replay and score packets from an offline .pcap or .pcapng file.",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Capture packets live from a network interface.",
    )
    parser.add_argument(
        "--interface",
        type=str,
        default=None,
        help="Network interface to sniff (default: Scapy system default).",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=10.0,
        help="Duration in seconds for live capture (default: 10.0).",
    )
    parser.add_argument(
        "--list-interfaces",
        action="store_true",
        help="List available network interfaces for live capture and exit.",
    )
    parser.add_argument(
        "--engine",
        type=str,
        choices=["hybrid", "rf_only"],
        default="hybrid",
        help="Detection engine mode: 'hybrid' (RF + iForest + Rules) or 'rf_only' (default: hybrid).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Decision probability threshold override for Random Forest (default: from metadata).",
    )
    parser.add_argument(
        "--iforest-threshold",
        type=float,
        default=None,
        help="Decision anomaly score threshold override for Isolation Forest.",
    )
    parser.add_argument(
        "--no-bottlenecks",
        action="store_true",
        help="Disable Phase 6 traffic & bottleneck analysis reporting.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional CSV file path to export scored flow records or detection verdicts.",
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=None,
        metavar="PATH",
        help="Custom SQLite telemetry database file path (default: data/processed/nta_telemetry.db).",
    )
    parser.add_argument(
        "--no-db",
        action="store_true",
        help="Disable SQLite persistence for flows, alerts, and rolling stats.",
    )
    parser.add_argument(
        "--session-id",
        type=str,
        default=None,
        metavar="SESSION",
        help="Custom session identifier for telemetry storage tagging.",
    )
    parser.add_argument(
        "--cooldown",
        type=float,
        default=None,
        metavar="SECONDS",
        help="Alert deduplication cooldown window in seconds (default: 60.0).",
    )
    parser.add_argument(
        "--show-db-summary",
        action="store_true",
        help="Inspect SQLite telemetry database, display table row counts and recent alerts, and exit.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_cli_args()
    cfg = get_config()
    cap_cfg = cfg.get("capture", {})

    # Mode 1: List Interfaces
    if args.list_interfaces:
        print("\n" + "=" * 70)
        print("  Available Network Interfaces")
        print("=" * 70)
        ifaces = list_network_interfaces()
        if not ifaces:
            print("  [!] No network interfaces found or libpcap/Npcap is unavailable.")
        else:
            for idx, name in enumerate(ifaces, 1):
                print(f"  [{idx:2d}] {name}")
        print("=" * 70)
        print("Tip: Use --interface \"<NAME>\" with --live to sniff traffic.\n")
        return

    # Mode 2: Generate Demo PCAP
    if args.generate_demo_pcap:
        dest_path = Path(args.generate_demo_pcap)
        print(f"\n[*] Generating realistic multi-flow demo PCAP at: {dest_path}...")
        written_path = generate_demo_pcap(dest_path)
        print(f"[+] Successfully wrote demo PCAP: {written_path} ({written_path.stat().st_size:,} bytes)")
        print(f"[*] Replay and score this file using:\n    python scripts/capture_and_score.py --pcap \"{written_path}\"\n")
        return

    # Mode 3: Show DB Summary
    if args.show_db_summary:
        db = TelemetryDatabase(db_path=args.db_path)
        print_db_inspection(db)
        db.close()
        return

    # Initialize FlowBuilder and Capture Engine
    builder = FlowBuilder(
        flow_timeout=float(cap_cfg.get("flow_timeout_seconds", 120.0)),
        idle_timeout=float(cap_cfg.get("idle_timeout_seconds", 15.0)),
        finalize_on_tcp_fin_rst=bool(cap_cfg.get("finalize_on_tcp_fin_rst", True)),
    )
    engine = PacketCaptureEngine(
        flow_builder=builder,
        max_queue_size=int(cap_cfg.get("max_queue_size", 10000)),
    )

    flow_records: List[Dict[str, Any]] = []

    # Mode 3: Replay Offline PCAP
    if args.pcap:
        pcap_file = Path(args.pcap)
        if not pcap_file.exists():
            print(f"[!] Error: PCAP file not found: {pcap_file}", file=sys.stderr)
            sys.exit(1)

        print(f"\n[*] Replaying offline packet capture: {pcap_file}...")
        t0 = time.time()
        flow_records = engine.read_pcap(pcap_file)
        replay_duration = time.time() - t0
        print(f"[+] Processed {engine.packets_captured:,} packets ({engine.packets_parsed:,} IPv4) into {len(flow_records):,} flows in {replay_duration:.2f}s.")

    # Mode 4: Live Sniffing
    elif args.live:
        iface = args.interface or cap_cfg.get("default_interface")
        bpf = str(cap_cfg.get("bpf_filter", "ip"))
        dur = float(args.duration)

        print(f"\n[*] Starting live packet capture on interface={iface} for {dur:.1f}s (BPF='{bpf}')...")
        try:
            engine.start_live(interface=iface, bpf_filter=bpf, timeout=dur)
            time.sleep(dur)
            flow_records = engine.stop_live()
            print(f"[+] Live capture finished: {engine.packets_captured:,} packets -> {len(flow_records):,} flows.")
        except RuntimeError as exc:
            print(f"\n[!] Live capture error: {exc}", file=sys.stderr)
            sys.exit(1)
        except KeyboardInterrupt:
            print("\n[*] Capture interrupted by user. Stopping and flushing flows...")
            flow_records = engine.stop_live()

    else:
        print("[!] No action specified. Run with '--help' to view available options.", file=sys.stderr)
        sys.exit(1)

    # Score flow records
    if flow_records:
        stats = {
            "packets_captured": engine.packets_captured,
            "packets_parsed": engine.packets_parsed,
        }

        # ---------------------------------------------------------------------
        # Evaluation Engine Selection: Hybrid vs RF-Only
        # ---------------------------------------------------------------------
        if args.engine == "hybrid":
            hybrid_engine = HybridDetectionEngine(
                rf_threshold=args.threshold,
                iforest_threshold=args.iforest_threshold,
            )
            verdicts = hybrid_engine.evaluate_flows(flow_records)
            summary = hybrid_engine.summarize_verdicts(verdicts)
            print_hybrid_detection_report(verdicts, summary, stats)

            # Export Detection Verdicts to CSV if requested
            if args.output:
                out_file = Path(args.output)
                out_file.parent.mkdir(parents=True, exist_ok=True)
                df_verdicts = pd.DataFrame([v.to_dict() for v in verdicts])
                df_verdicts.to_csv(out_file, index=False)
                print(f"[+] Exported {len(df_verdicts):,} detection verdicts to: {out_file}\n")

        else:
            # Legacy RF-Only scoring
            scored_df = score_flow_records(flow_records, threshold_override=args.threshold)
            print_flow_scoring_report(scored_df, stats)

            # Export Scored DataFrame to CSV if requested
            if args.output:
                out_file = Path(args.output)
                out_file.parent.mkdir(parents=True, exist_ok=True)
                scored_df.to_csv(out_file, index=False)
                print(f"[+] Exported {len(scored_df):,} scored flows to: {out_file}\n")

        # ---------------------------------------------------------------------
        # Phase 6: Traffic & Bottleneck Analysis
        # ---------------------------------------------------------------------
        bottleneck_results = None
        if not args.no_bottlenecks:
            bottleneck_results = detect_bottlenecks(flow_records)
            print_bottleneck_report(bottleneck_results)

        # ---------------------------------------------------------------------
        # Phase 8: SQLite Telemetry Storage & Deduplicating Alert Manager
        # ---------------------------------------------------------------------
        if args.engine == "hybrid" and not args.no_db:
            now_str = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d_%H%M%S")
            if args.session_id:
                session_id = args.session_id
            elif args.pcap:
                session_id = f"pcap_{Path(args.pcap).stem}_{now_str}"
            else:
                session_id = f"live_{now_str}"

            db = TelemetryDatabase(db_path=args.db_path)
            alert_mgr = AlertManager(
                db=db,
                cooldown_seconds=args.cooldown,
                session_id=session_id,
            )

            # 1. Insert evaluated flows
            inserted_flows = db.insert_flows(verdicts, raw_flows=flow_records, session_id=session_id)

            # 2. Process & deduplicate alerts
            alert_summary = alert_mgr.process_verdicts(verdicts)

            # 3. Insert rolling stats
            inserted_stats = 0
            if bottleneck_results is not None and "rolling_windows" in bottleneck_results:
                inserted_stats = db.insert_stats(
                    bottleneck_results["rolling_windows"],
                    findings=bottleneck_results.get("findings", []),
                    session_id=session_id,
                )

            # Print Phase 8 Summary Report
            db_summary = db.get_db_summary(session_id=session_id)
            print_storage_summary(
                db_summary=db_summary,
                alert_summary=alert_summary,
                session_id=session_id,
                inserted_flows=inserted_flows,
                inserted_stats=inserted_stats,
            )
            db.close()


if __name__ == "__main__":
    main()
