"""
tests/test_analysis.py
----------------------
Unit tests for the traffic analysis module (src/nta/analysis/traffic.py).

Verifies MVP step M5 functionality:
1. compute_overview_kpis filters invalid rows, computes sums, and unique counts.
2. compute_protocol_distribution maps IANA codes and computes flow share and attack rates.
3. compute_top_talkers ranks active endpoints and computes unique targeted ports.
4. compute_top_ports maps well-known services and computes per-port attack rates.
5. compute_traffic_over_time groups by active buckets and calculates throughput (B/s).
6. analyze_traffic degrades gracefully when optional columns (IPs, Protocol, Timestamp) are absent.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
import pytest

from nta.analysis.traffic import (
    analyze_traffic,
    compute_overview_kpis,
    compute_protocol_distribution,
    compute_top_ports,
    compute_top_talkers,
    compute_traffic_over_time,
)


@pytest.fixture
def synthetic_predictions_df() -> pd.DataFrame:
    """
    Create a crafted synthetic predictions DataFrame (15 rows).
    Contains:
    - 14 valid rows (10 attacks, 4 benign).
    - 1 invalid row (marked INVALID_ROW with -1 attack indicator).
    - IPs: 4 sources, 2 destinations.
    - Protocols: 11 TCP (code 6), 3 UDP (code 17).
    - Ports: 7 HTTP (80), 4 HTTPS (443), 3 SSH (22).
    - Timestamps spanning two 5-minute windows (10:00 and 10:05).
    """
    # 14 valid flows
    sources = [
        "10.0.0.99", "10.0.0.99", "10.0.0.99", "10.0.0.99",  # 4 attack flows to port 80
        "10.0.0.99", "10.0.0.99",                              # 2 attack flows to port 22
        "10.0.0.99", "10.0.0.99",                              # 2 attack flows to port 443
        "10.0.0.50", "10.0.0.50",                              # 2 attack flows to port 80
        "192.168.1.10", "192.168.1.10",                        # 2 benign flows to port 443
        "192.168.1.20", "192.168.1.20",                        # 2 benign flows to port 80
    ]
    destinations = [
        "172.16.0.10", "172.16.0.10", "172.16.0.10", "172.16.0.10",
        "172.16.0.20", "172.16.0.20",
        "172.16.0.10", "172.16.0.10",
        "172.16.0.10", "172.16.0.10",
        "172.16.0.20", "172.16.0.20",
        "172.16.0.10", "172.16.0.10",
    ]
    ports = [
        80, 80, 80, 80,
        22, 22,
        443, 443,
        80, 80,
        443, 443,
        80, 80,
    ]
    # 11 TCP (6), 3 UDP (17: 1 attack on row 5, 2 benign on rows 12, 13)
    protocols = [
        6, 6, 6, 6,
        6, 17,
        6, 6,
        6, 6,
        6, 6,
        17, 17,
    ]
    # 10 attacks, 4 benign
    is_attack = [
        1, 1, 1, 1,
        1, 1,
        1, 1,
        1, 1,
        0, 0,
        0, 0,
    ]
    labels = ["ATTACK" if a == 1 else "BENIGN" for a in is_attack]
    risks = ["HIGH" if a == 1 else "BENIGN" for a in is_attack]
    probs = [0.95 if a == 1 else 0.05 for a in is_attack]
    # Set specific probs for attack sources
    probs[0] = 0.9900
    probs[8] = 0.8800
    probs[9] = 0.8500

    # Timestamps across two 5-min intervals:
    # Bucket 1 (10:00:00 - 10:05:00):
    # Rows 0..5 (attacks: 6), Rows 10..11 (benign: 2) -> 8 flows (6 attacks, 2 benign)
    # Bucket 2 (10:05:00 - 10:10:00):
    # Rows 6..9 (attacks: 4), Rows 12..13 (benign: 2) -> 6 flows (4 attacks, 2 benign)
    timestamps = [
        "2026-03-01 10:01:00",  # Row 0 (attack) -> Bucket 1
        "2026-03-01 10:01:30",  # Row 1 (attack) -> Bucket 1
        "2026-03-01 10:02:00",  # Row 2 (attack) -> Bucket 1
        "2026-03-01 10:02:30",  # Row 3 (attack) -> Bucket 1
        "2026-03-01 10:03:00",  # Row 4 (attack) -> Bucket 1
        "2026-03-01 10:03:30",  # Row 5 (attack) -> Bucket 1
        "2026-03-01 10:06:00",  # Row 6 (attack) -> Bucket 2
        "2026-03-01 10:06:30",  # Row 7 (attack) -> Bucket 2
        "2026-03-01 10:07:00",  # Row 8 (attack) -> Bucket 2
        "2026-03-01 10:07:30",  # Row 9 (attack) -> Bucket 2
        "2026-03-01 10:04:00",  # Row 10 (benign) -> Bucket 1
        "2026-03-01 10:04:30",  # Row 11 (benign) -> Bucket 1
        "2026-03-01 10:08:00",  # Row 12 (benign) -> Bucket 2
        "2026-03-01 10:08:30",  # Row 13 (benign) -> Bucket 2
    ]

    total_packets = [10.0] * 14
    total_bytes = [1000.0] * 14  # 14,000 bytes total (8,000 in bucket 1, 6,000 in bucket 2)

    data: Dict[str, list] = {
        "Source IP": sources,
        "Destination IP": destinations,
        "Destination Port": ports,
        "Protocol": protocols,
        "Timestamp": timestamps,
        "prob_attack": probs,
        "pred_is_attack": is_attack,
        "predicted_label": labels,
        "risk_level": risks,
        "total_packets": total_packets,
        "total_bytes": total_bytes,
    }

    df = pd.DataFrame(data)

    # Append 15th row: corrupt/empty invalid row
    invalid_row = pd.DataFrame([{
        "Source IP": np.nan,
        "Destination IP": np.nan,
        "Destination Port": np.nan,
        "Protocol": np.nan,
        "Timestamp": pd.NaT,
        "prob_attack": np.nan,
        "pred_is_attack": -1,
        "predicted_label": "INVALID_ROW",
        "risk_level": "INVALID",
        "total_packets": np.nan,
        "total_bytes": np.nan,
    }])

    return pd.concat([df, invalid_row], ignore_index=True)


def test_overview_kpis(synthetic_predictions_df: pd.DataFrame) -> None:
    """Test (a): compute_overview_kpis ignores INVALID_ROW and computes exact sums/counts."""
    kpis = compute_overview_kpis(synthetic_predictions_df)

    assert kpis["total_valid_flows"] == 14
    assert kpis["invalid_rows"] == 1
    assert kpis["attack_flows"] == 10
    assert kpis["benign_flows"] == 4
    assert kpis["attack_ratio_pct"] == round(10 / 14 * 100.0, 2)
    assert kpis["total_packets"] == 140
    assert kpis["total_bytes"] == 14000
    assert kpis["unique_src_ips"] == 4
    assert kpis["unique_dst_ips"] == 2
    assert kpis["unique_dst_ports"] == 3
    assert kpis["high_risk_flows"] == 10
    assert kpis["time_span_start"] == "2026-03-01T10:01:00"
    assert kpis["time_span_end"] == "2026-03-01T10:08:30"


def test_protocol_distribution(synthetic_predictions_df: pd.DataFrame) -> None:
    """Test (b): compute_protocol_distribution maps IANA codes and computes share/attack rates."""
    proto_df = compute_protocol_distribution(synthetic_predictions_df)

    assert len(proto_df) == 2
    assert list(proto_df["protocol"]) == ["TCP (6)", "UDP (17)"]

    # TCP checks (11 total, 9 attacks, 2 benign)
    tcp_row = proto_df[proto_df["protocol"] == "TCP (6)"].iloc[0]
    assert tcp_row["total_flows"] == 11
    assert tcp_row["attack_flows"] == 9
    assert tcp_row["benign_flows"] == 2
    assert tcp_row["flow_share_pct"] == round(11 / 14 * 100.0, 2)
    assert tcp_row["attack_rate_pct"] == round(9 / 11 * 100.0, 2)

    # UDP checks (3 total, 1 attack, 2 benign)
    udp_row = proto_df[proto_df["protocol"] == "UDP (17)"].iloc[0]
    assert udp_row["total_flows"] == 3
    assert udp_row["attack_flows"] == 1
    assert udp_row["benign_flows"] == 2
    assert udp_row["flow_share_pct"] == round(3 / 14 * 100.0, 2)
    assert udp_row["attack_rate_pct"] == round(1 / 3 * 100.0, 2)


def test_top_talkers(synthetic_predictions_df: pd.DataFrame) -> None:
    """Test (c): compute_top_talkers ranks IPs and computes unique targeted ports."""
    talkers = compute_top_talkers(synthetic_predictions_df, top_n=5)

    # 1. Top source IPs
    top_src = talkers["top_source_ips"]
    assert top_src.iloc[0]["source_ip"] == "10.0.0.99"
    assert top_src.iloc[0]["total_flows"] == 8
    assert top_src.iloc[0]["attack_flows"] == 8
    assert top_src.iloc[0]["total_bytes"] == 8000

    # 2. Top destination IPs
    top_dst = talkers["top_destination_ips"]
    assert top_dst.iloc[0]["destination_ip"] == "172.16.0.10"
    assert top_dst.iloc[0]["total_flows"] == 10

    # 3. Top attack sources (port scan detection)
    top_atk = talkers["top_attack_sources"]
    assert len(top_atk) == 2
    # 10.0.0.99 hit ports 80, 22, 443 -> 3 unique ports targeted
    atk_1 = top_atk[top_atk["source_ip"] == "10.0.0.99"].iloc[0]
    assert atk_1["attack_flows"] == 8
    assert atk_1["unique_dst_ports_targeted"] == 3
    assert atk_1["max_prob_attack"] == 0.9900

    # 10.0.0.50 only hit port 80 -> 1 unique port targeted
    atk_2 = top_atk[top_atk["source_ip"] == "10.0.0.50"].iloc[0]
    assert atk_2["attack_flows"] == 2
    assert atk_2["unique_dst_ports_targeted"] == 1
    assert atk_2["max_prob_attack"] == 0.8800


def test_top_ports(synthetic_predictions_df: pd.DataFrame) -> None:
    """Test (d): compute_top_ports labels well-known services and per-port attack rates."""
    ports_df = compute_top_ports(synthetic_predictions_df, top_n=5)

    assert len(ports_df) == 3
    # Sorted by total flows: Port 80 (8 flows), Port 443 (4 flows), Port 22 (2 flows)
    p80 = ports_df[ports_df["destination_port"] == 80].iloc[0]
    assert p80["service_label"] == "80 (HTTP)"
    assert p80["total_flows"] == 8
    assert p80["attack_flows"] == 6
    assert p80["benign_flows"] == 2
    assert p80["attack_rate_pct"] == round(6 / 8 * 100.0, 2)
    assert p80["total_bytes"] == 8000

    p443 = ports_df[ports_df["destination_port"] == 443].iloc[0]
    assert p443["service_label"] == "443 (HTTPS)"
    assert p443["total_flows"] == 4
    assert p443["attack_flows"] == 2
    assert p443["benign_flows"] == 2
    assert p443["attack_rate_pct"] == 50.0

    p22 = ports_df[ports_df["destination_port"] == 22].iloc[0]
    assert p22["service_label"] == "22 (SSH)"
    assert p22["total_flows"] == 2
    assert p22["attack_flows"] == 2
    assert p22["benign_flows"] == 0
    assert p22["attack_rate_pct"] == 100.0


def test_traffic_over_time(synthetic_predictions_df: pd.DataFrame) -> None:
    """Test (e): compute_traffic_over_time buckets active windows and calculates throughput."""
    time_df = compute_traffic_over_time(synthetic_predictions_df, freq="5min")

    # Exactly 2 active 5-min intervals: 10:00 and 10:05
    assert len(time_df) == 2

    # Bucket 1: 10:00:00 (8 flows: 6 attacks, 2 benign, 8000 bytes)
    b1 = time_df.iloc[0]
    assert b1["total_flows"] == 8
    assert b1["attack_flows"] == 6
    assert b1["benign_flows"] == 2
    assert b1["total_bytes"] == 8000
    # Throughput = 8000 bytes / 300 seconds = 26.67 B/s
    assert b1["avg_bytes_per_sec"] == 26.67

    # Bucket 2: 10:05:00 (6 flows: 4 attacks, 2 benign, 6000 bytes)
    b2 = time_df.iloc[1]
    assert b2["total_flows"] == 6
    assert b2["attack_flows"] == 4
    assert b2["benign_flows"] == 2
    assert b2["total_bytes"] == 6000
    # Throughput = 6000 bytes / 300 seconds = 20.00 B/s
    assert b2["avg_bytes_per_sec"] == 20.00


def test_graceful_degradation_missing_optional_columns() -> None:
    """Test (f): analyze_traffic succeeds and returns clean empty structures when columns absent."""
    # Minimal DataFrame missing Source IP, Destination IP, Protocol, and Timestamp
    minimal_df = pd.DataFrame({
        "Destination Port": [80, 443, 80],
        "pred_is_attack": [1, 0, 1],
        "predicted_label": ["ATTACK", "BENIGN", "ATTACK"],
        "risk_level": ["HIGH", "BENIGN", "HIGH"],
    })

    analysis = analyze_traffic(minimal_df)

    # 1. KPIs remain valid
    kpis = analysis["kpis"]
    assert kpis["total_valid_flows"] == 3
    assert kpis["attack_flows"] == 2
    assert kpis["benign_flows"] == 1
    assert kpis["unique_src_ips"] is None
    assert kpis["unique_dst_ips"] is None
    assert kpis["unique_dst_ports"] == 2
    assert kpis["time_span_start"] is None
    assert kpis["time_span_end"] is None

    # 2. Protocols degrades to empty DataFrame with expected columns
    proto_df = analysis["protocols"]
    assert proto_df.empty
    assert list(proto_df.columns) == [
        "protocol", "total_flows", "benign_flows", "attack_flows", "flow_share_pct", "attack_rate_pct"
    ]

    # 3. Top talkers degrades to empty DataFrames
    talkers = analysis["top_talkers"]
    assert talkers["top_source_ips"].empty
    assert talkers["top_destination_ips"].empty
    assert talkers["top_attack_sources"].empty

    # 4. Top ports succeeds because Destination Port is present
    top_ports = analysis["top_ports"]
    assert len(top_ports) == 2
    assert top_ports.iloc[0]["destination_port"] == 80
    assert top_ports.iloc[0]["total_flows"] == 2

    # 5. Traffic over time degrades to empty DataFrame with expected columns
    time_df = analysis["traffic_over_time"]
    assert time_df.empty
    assert list(time_df.columns) == [
        "time_bucket", "total_flows", "benign_flows", "attack_flows", "total_bytes", "avg_bytes_per_sec"
    ]
