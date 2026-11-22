"""
tests/test_bottlenecks.py
-------------------------
Comprehensive unit and integration tests for Phase 6 traffic analysis expansion:
packet size distribution, rolling-window statistics, and bottleneck detection.
"""

from __future__ import annotations

import datetime
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest
from scapy.layers.inet import IP, TCP

from nta.analysis.bottlenecks import (
    BottleneckFinding,
    RollingWindowTracker,
    compute_packet_size_distribution,
    detect_bottlenecks,
)
from nta.capture.flow_builder import FlowBuilder
from nta.capture.parser import parse_scapy_packet
from nta.config import get_path
from nta.data.loader import read_csv_robust
from nta.models.inference import predict_flows


# ---------------------------------------------------------------------------
# Test (a): Packet Size Distribution Across All 6 Buckets
# ---------------------------------------------------------------------------
def test_packet_size_distribution_all_buckets() -> None:
    """
    Test packet size distribution across all 6 standard network frame size buckets:
    - 0-64 B, 65-256 B, 257-512 B, 513-1024 B, 1025-1500 B, >1500 B.
    Asserts exact counts per bucket and 100.0% sum of share_pct.
    """
    # 6 flows with distinct average packet sizes matching each bucket exactly
    flows = [
        {"Average Packet Size": 40.0, "is_attack": 0},    # Bucket 1: 0-64 B
        {"Average Packet Size": 128.0, "is_attack": 1},   # Bucket 2: 65-256 B
        {"Average Packet Size": 350.0, "is_attack": 0},   # Bucket 3: 257-512 B
        {"Average Packet Size": 768.0, "is_attack": 1},   # Bucket 4: 513-1024 B
        {"Average Packet Size": 1420.0, "is_attack": 0},  # Bucket 5: 1025-1500 B
        {"Average Packet Size": 9000.0, "is_attack": 1},  # Bucket 6: >1500 B (Jumbo)
    ]
    df = pd.DataFrame(flows)
    dist_df = compute_packet_size_distribution(df)

    assert len(dist_df) == 6
    assert list(dist_df["flow_count"]) == [1, 1, 1, 1, 1, 1]
    assert list(dist_df["attack_flows"]) == [0, 1, 0, 1, 0, 1]
    assert np.isclose(dist_df["share_pct"].sum(), 100.0, atol=0.1)


# ---------------------------------------------------------------------------
# Test (b): Sustained High Bandwidth Utilization
# ---------------------------------------------------------------------------
def test_sustained_high_utilization_detection() -> None:
    """
    Test sustained high bandwidth link utilization:
    1. Construct 4 consecutive 10s windows exceeding 70% of link_capacity_bytes_per_sec -> fires.
    2. Construct only 2 consecutive windows (< sustained_windows=3) -> does NOT fire.
    """
    link_capacity = 1_000_000.0  # 1 MB/s
    base_time = 1700000000.0

    # 4 consecutive windows with 800,000 B/s (80% utilization > 70% threshold)
    flows_congested = []
    for w in range(4):
        w_time = base_time + (w * 10.0)
        flows_congested.append({
            "start_time": w_time + 1.0,
            "Total Length of Fwd Packets": 4_000_000.0,
            "Total Length of Bwd Packets": 4_000_000.0,  # 8,000,000 bytes / 10s = 800,000 B/s = 80%
            "Total Fwd Packets": 100.0,
            "Total Backward Packets": 100.0,
        })

    out_congested = detect_bottlenecks(
        flows_congested,
        config_overrides={
            "link_capacity_bytes_per_sec": link_capacity,
            "high_utilization_pct": 70.0,
            "sustained_windows": 3,
        },
    )
    util_findings = [f for f in out_congested["findings"] if f.indicator_type == "SUSTAINED_HIGH_UTILIZATION"]
    assert len(util_findings) == 1
    assert util_findings[0].severity in ("HIGH", "CRITICAL")
    assert util_findings[0].metric_value >= 70.0

    # Only 2 consecutive windows -> should not trigger sustained finding
    flows_short = flows_congested[:2]
    out_short = detect_bottlenecks(
        flows_short,
        config_overrides={
            "link_capacity_bytes_per_sec": link_capacity,
            "high_utilization_pct": 70.0,
            "sustained_windows": 3,
        },
    )
    short_findings = [f for f in out_short["findings"] if f.indicator_type == "SUSTAINED_HIGH_UTILIZATION"]
    assert len(short_findings) == 0


# ---------------------------------------------------------------------------
# Test (c): TCP Retransmissions via FlowBuilder & Bottleneck Detection
# ---------------------------------------------------------------------------
def test_tcp_retransmissions_tracking_and_detection() -> None:
    """
    Test TCP retransmission detection:
    1. Parse synthetic Scapy packets with duplicate sequence numbers and payloads.
    2. Assert FlowBuilder increments 'TCP Retransmissions'.
    3. Assert detect_bottlenecks flags TCP_RETRANSMISSIONS.
    """
    builder = FlowBuilder()
    base_t = 1700000000.0

    # Build 10 TCP data packets, with 5 identical retransmissions
    # Initial packet
    p0 = IP(src="192.168.1.10", dst="93.184.216.34") / TCP(sport=50000, dport=80, seq=1000, flags="PA") / "DATA_PAYLOAD"
    p0.time = base_t + 0.01

    # 5 retransmissions of p0 (same direction, same seq=1000, same payload length)
    packets = [p0]
    for r in range(5):
        pr = IP(src="192.168.1.10", dst="93.184.216.34") / TCP(sport=50000, dport=80, seq=1000, flags="PA") / "DATA_PAYLOAD"
        pr.time = base_t + 0.10 + (r * 0.05)
        packets.append(pr)

    for pkt in packets:
        parsed = parse_scapy_packet(pkt)
        assert parsed is not None
        assert parsed.tcp_seq == 1000
        builder.process_packet(parsed)

    flows = builder.flush_all()
    assert len(flows) == 1
    flow = flows[0]
    assert flow["TCP Retransmissions"] == 5

    # Run bottleneck detector
    out = detect_bottlenecks(
        [flow],
        config_overrides={
            "retransmission_min_count": 5,
            "retransmission_rate_pct": 5.0,
        },
    )
    retx_findings = [f for f in out["findings"] if f.indicator_type == "TCP_RETRANSMISSIONS"]
    assert len(retx_findings) >= 1
    assert retx_findings[0].entity == "tcp_transport"
    assert retx_findings[0].metric_value >= 5.0


# ---------------------------------------------------------------------------
# Test (d): High Inter-Arrival Jitter
# ---------------------------------------------------------------------------
def test_high_jitter_detection() -> None:
    """
    Test high packet inter-arrival jitter detection:
    Flow with Flow IAT Std = 120,000 microseconds (120 ms) exceeds 50 ms threshold.
    """
    flow = {
        "start_time": 1700000000.0,
        "Total Length of Fwd Packets": 1000.0,
        "Total Fwd Packets": 20.0,
        "Flow IAT Std": 120_000.0,  # 120 ms
    }
    out = detect_bottlenecks(
        [flow],
        config_overrides={"high_jitter_ms": 50.0},
    )
    jitter_findings = [f for f in out["findings"] if f.indicator_type == "HIGH_JITTER"]
    assert len(jitter_findings) == 1
    assert jitter_findings[0].metric_value == pytest.approx(120.0, abs=0.1)
    assert jitter_findings[0].severity == "HIGH"  # >= 2x threshold (100 ms)


# ---------------------------------------------------------------------------
# Test (e): Host Bandwidth Dominance
# ---------------------------------------------------------------------------
def test_host_bandwidth_dominance_detection() -> None:
    """
    Test host bandwidth dominance:
    1. Single host (10.0.0.1) transferring 85% of 50,000 bytes -> fires finding.
    2. Three hosts sharing traffic equally (33% each) -> does NOT fire.
    """
    flows_dominant = [
        {
            "Source IP": "10.0.0.1",
            "Total Length of Fwd Packets": 42_500.0,  # 85% of 50k
            "Total Fwd Packets": 50.0,
            "start_time": 1700000000.0,
        },
        {
            "Source IP": "10.0.0.2",
            "Total Length of Fwd Packets": 7_500.0,   # 15% of 50k
            "Total Fwd Packets": 10.0,
            "start_time": 1700000000.0,
        },
    ]
    out_dom = detect_bottlenecks(
        flows_dominant,
        config_overrides={"host_dominance_pct": 60.0, "host_dominance_min_bytes": 10000},
    )
    dom_findings = [f for f in out_dom["findings"] if f.indicator_type == "HOST_BANDWIDTH_DOMINANCE"]
    assert len(dom_findings) == 1
    assert dom_findings[0].entity == "10.0.0.1"
    assert dom_findings[0].metric_value == pytest.approx(85.0, abs=0.1)

    # Balanced traffic across 3 hosts
    flows_balanced = [
        {"Source IP": "10.0.0.1", "Total Length of Fwd Packets": 15_000.0, "start_time": 1700000000.0},
        {"Source IP": "10.0.0.2", "Total Length of Fwd Packets": 15_000.0, "start_time": 1700000000.0},
        {"Source IP": "10.0.0.3", "Total Length of Fwd Packets": 15_000.0, "start_time": 1700000000.0},
    ]
    out_bal = detect_bottlenecks(
        flows_balanced,
        config_overrides={"host_dominance_pct": 60.0, "host_dominance_min_bytes": 10000},
    )
    bal_findings = [f for f in out_bal["findings"] if f.indicator_type == "HOST_BANDWIDTH_DOMINANCE"]
    assert len(bal_findings) == 0


# ---------------------------------------------------------------------------
# Test (f): Graceful Degradation on CIC-IDS2017 CSV Data
# ---------------------------------------------------------------------------
def test_graceful_csv_compatibility_on_sample_unseen_flows() -> None:
    """
    Test graceful degradation on sample_unseen_flows.csv:
    Lacks 'TCP Retransmissions' and 'start_time'.
    Asserts zero errors, valid rolling_windows, valid packet_size_distribution,
    and real summary metrics.
    """
    sample_csv = get_path("samples_dir") / "sample_unseen_flows.csv"
    assert sample_csv.exists(), f"Sample CSV missing: {sample_csv}"

    df_raw = read_csv_robust(sample_csv)
    pred_res = predict_flows(df_raw)
    out = detect_bottlenecks(pred_res.predictions_df)

    assert "rolling_windows" in out
    assert "packet_size_distribution" in out
    assert "findings" in out
    assert "summary" in out

    rw_df = out["rolling_windows"]
    ps_df = out["packet_size_distribution"]
    summary = out["summary"]

    assert len(rw_df) > 0
    assert len(ps_df) == 6
    assert summary["total_windows"] > 0
    assert summary["peak_bytes_per_sec"] >= 0.0
