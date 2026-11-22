"""
tests/test_capture.py
---------------------
Unit and integration tests for Scapy packet parsing, bidirectional 5-tuple
flow aggregation, and live Random Forest pipeline scoring (Phase 5).

All tests execute entirely in-memory or using synthetic .pcap files in tmp_path,
requiring zero live interfaces, administrator rights, or Npcap drivers.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import pytest
from scapy.layers.inet import IP, TCP, UDP
from scapy.layers.l2 import ARP
from scapy.packet import Packet
from scapy.utils import wrpcap

from nta.capture.flow_builder import FlowBuilder
from nta.capture.parser import ParsedPacket, parse_scapy_packet
from nta.capture.sniffer import PacketCaptureEngine, list_network_interfaces
from nta.config import get_path
from nta.models.pipeline import load_model_bundle


def test_parser_handles_tcp_udp_and_filters_arp() -> None:
    """
    Test (a): parse_scapy_packet extracts IPv4/TCP and IPv4/UDP layers with flags,
    and returns None for non-IPv4 frames (such as ARP).
    """
    # 1. IPv4 TCP packet with SYN flag
    tcp_pkt = IP(src="192.168.1.50", dst="10.0.0.1", len=64) / TCP(sport=54321, dport=443, flags="S")
    tcp_pkt.time = 1700000000.0

    parsed_tcp = parse_scapy_packet(tcp_pkt)
    assert parsed_tcp is not None
    assert parsed_tcp.src_ip == "192.168.1.50"
    assert parsed_tcp.dst_ip == "10.0.0.1"
    assert parsed_tcp.src_port == 54321
    assert parsed_tcp.dst_port == 443
    assert parsed_tcp.protocol == 6
    assert parsed_tcp.ip_len == 64
    assert parsed_tcp.tcp_flags["syn"] is True
    assert parsed_tcp.tcp_flags["ack"] is False

    # 2. IPv4 UDP packet
    udp_pkt = IP(src="192.168.1.50", dst="8.8.8.8", len=48) / UDP(sport=5353, dport=53)
    udp_pkt.time = 1700000001.0

    parsed_udp = parse_scapy_packet(udp_pkt)
    assert parsed_udp is not None
    assert parsed_udp.src_port == 5353
    assert parsed_udp.dst_port == 53
    assert parsed_udp.protocol == 17
    assert parsed_udp.tcp_flags["syn"] is False

    # 3. ARP packet (non-IPv4)
    arp_pkt = ARP(pdst="192.168.1.1")
    parsed_arp = parse_scapy_packet(arp_pkt)
    assert parsed_arp is None


def test_bidirectional_flow_math_exact_assertions() -> None:
    """
    Test (b): Verify exact hand-calculated flow metrics across a 4-packet
    bidirectional exchange (2 forward, 2 backward).
    """
    builder = FlowBuilder(finalize_on_tcp_fin_rst=False)

    # Packet 1 (Forward A->B): t=100.0, len=60
    p1 = ParsedPacket(
        timestamp=100.0,
        src_ip="192.168.1.10",
        dst_ip="10.0.0.1",
        src_port=50000,
        dst_port=80,
        protocol=6,
        ip_len=60,
        payload_len=20,
    )
    # Packet 2 (Backward B->A): t=100.1, len=100
    p2 = ParsedPacket(
        timestamp=100.1,
        src_ip="10.0.0.1",
        dst_ip="192.168.1.10",
        src_port=80,
        dst_port=50000,
        protocol=6,
        ip_len=100,
        payload_len=60,
    )
    # Packet 3 (Forward A->B): t=100.3, len=140
    p3 = ParsedPacket(
        timestamp=100.3,
        src_ip="192.168.1.10",
        dst_ip="10.0.0.1",
        src_port=50000,
        dst_port=80,
        protocol=6,
        ip_len=140,
        payload_len=100,
    )
    # Packet 4 (Backward B->A): t=100.6, len=200
    p4 = ParsedPacket(
        timestamp=100.6,
        src_ip="10.0.0.1",
        dst_ip="192.168.1.10",
        src_port=80,
        dst_port=50000,
        protocol=6,
        ip_len=200,
        payload_len=160,
    )

    for pkt in [p1, p2, p3, p4]:
        builder.process_packet(pkt)

    flows = builder.flush_all()
    assert len(flows) == 1
    f = flows[0]

    # Duration: 0.6 seconds = 600,000 microseconds
    assert pytest.approx(float(f["Flow Duration"]), rel=1e-5) == 600000.0

    # Inter-Arrival Times: [0.1, 0.2, 0.3] s -> [100000, 200000, 300000] us
    assert pytest.approx(float(f["Flow IAT Min"]), rel=1e-5) == 100000.0
    assert pytest.approx(float(f["Flow IAT Max"]), rel=1e-5) == 300000.0
    assert pytest.approx(float(f["Flow IAT Mean"]), rel=1e-5) == 200000.0
    expected_iat_std = float(np.std([100000.0, 200000.0, 300000.0], ddof=0))
    assert pytest.approx(float(f["Flow IAT Std"]), rel=1e-4) == expected_iat_std

    # Forward Packet Lengths: [60, 140]
    assert float(f["Total Length of Fwd Packets"]) == 200.0
    assert float(f["Fwd Packet Length Min"]) == 60.0
    assert float(f["Fwd Packet Length Max"]) == 140.0
    assert float(f["Fwd Packet Length Mean"]) == 100.0

    # Backward Packet Lengths: [100, 200]
    assert float(f["Total Length of Bwd Packets"]) == 300.0
    assert float(f["Bwd Packet Length Min"]) == 100.0
    assert float(f["Bwd Packet Length Mean"]) == 150.0
    assert float(f["Bwd Packet Length Std"]) == 50.0

    # Global Packet Lengths: [60, 100, 140, 200]
    assert float(f["Min Packet Length"]) == 60.0
    assert float(f["Average Packet Size"]) == 125.0
    assert pytest.approx(float(f["Packet Length Variance"]), rel=1e-5) == 2675.0
    assert pytest.approx(float(f["Packet Length Std"]), rel=1e-5) == float(np.sqrt(2675.0))

    # Destination Port
    assert float(f["Destination Port"]) == 80.0

    # Rate calculations (500 bytes / 0.6 s, 4 packets / 0.6 s)
    assert pytest.approx(float(f["Flow Bytes/s"]), rel=1e-4) == (500.0 / 0.6)
    assert pytest.approx(float(f["Flow Packets/s"]), rel=1e-4) == (4.0 / 0.6)


def test_single_packet_zero_duration_flow() -> None:
    """
    Test (c): A single-packet flow must produce Flow Duration == 0.0,
    Flow Bytes/s and Flow Packets/s as np.nan (never inf), and Bwd stats as 0.0.
    """
    builder = FlowBuilder(finalize_on_tcp_fin_rst=False)
    p = ParsedPacket(
        timestamp=500.0,
        src_ip="10.1.1.1",
        dst_ip="10.1.1.2",
        src_port=12345,
        dst_port=53,
        protocol=17,
        ip_len=85,
        payload_len=45,
    )
    builder.process_packet(p)
    flows = builder.flush_all()
    assert len(flows) == 1
    f = flows[0]

    assert float(f["Flow Duration"]) == 0.0
    assert np.isnan(f["Flow Bytes/s"])
    assert np.isnan(f["Flow Packets/s"])
    assert float(f["Total Length of Bwd Packets"]) == 0.0
    assert float(f["Bwd Packet Length Mean"]) == 0.0
    assert float(f["Bwd Packet Length Std"]) == 0.0
    assert float(f["Average Packet Size"]) == 85.0
    assert float(f["Destination Port"]) == 53.0


def test_expiry_and_flush_behavior() -> None:
    """
    Test (d): Verify idle_timeout separates a long-idle conversation into distinct flows,
    and flush_all empties all active tracking entries.
    """
    builder = FlowBuilder(flow_timeout=60.0, idle_timeout=10.0, finalize_on_tcp_fin_rst=False)

    # First packet at t=10.0
    p1 = ParsedPacket(10.0, "192.168.1.1", "10.0.0.1", 1000, 80, 6, 60, 0)
    builder.process_packet(p1)
    assert builder.active_flow_count == 1

    # Second packet after 15 seconds idle gap (t=25.0 > 10.0 + 10.0 idle timeout)
    p2 = ParsedPacket(25.0, "192.168.1.1", "10.0.0.1", 1000, 80, 6, 60, 0)
    finalized = builder.process_packet(p2)

    # Old flow was finalized due to idle timeout; new flow active
    assert len(finalized) == 1
    assert float(finalized[0]["start_time"]) == 10.0
    assert builder.active_flow_count == 1

    # flush_all flushes the second flow
    flushed = builder.flush_all()
    assert len(flushed) == 1
    assert float(flushed[0]["start_time"]) == 25.0
    assert builder.active_flow_count == 0


def test_end_to_end_pcap_to_live_rf_pipeline(tmp_path: Path) -> None:
    """
    Test (e): Write synthetic packets to a .pcap file, replay through
    PacketCaptureEngine.read_pcap, build exact DataFrame schema, and score
    with models/rf_live_pipeline.joblib. Verify probabilities are in [0, 1]
    with zero schema mismatches.
    """
    pcap_path = tmp_path / "test_capture.pcap"

    # Create synthetic HTTP-like handshake + payload packets
    pkts: List[Packet] = []
    base_t = 100.0

    p_syn = IP(src="192.168.1.10", dst="10.0.0.1") / TCP(sport=40000, dport=80, flags="S")
    p_syn.time = base_t
    pkts.append(p_syn)

    p_sa = IP(src="10.0.0.1", dst="192.168.1.10") / TCP(sport=80, dport=40000, flags="SA")
    p_sa.time = base_t + 0.02
    pkts.append(p_sa)

    p_ack = IP(src="192.168.1.10", dst="10.0.0.1") / TCP(sport=40000, dport=80, flags="A")
    p_ack.time = base_t + 0.03
    pkts.append(p_ack)

    p_data = IP(src="192.168.1.10", dst="10.0.0.1") / TCP(sport=40000, dport=80, flags="PA") / ("A" * 200)
    p_data.time = base_t + 0.05
    pkts.append(p_data)

    wrpcap(str(pcap_path), pkts)
    assert pcap_path.exists()

    # Replay via PacketCaptureEngine
    engine = PacketCaptureEngine()
    flows = engine.read_pcap(pcap_path)
    assert len(flows) == 1

    df_flows = pd.DataFrame(flows)

    # Load 20-feature live pipeline and metadata
    models_dir = get_path("models_dir")
    pipeline, metadata = load_model_bundle(
        model_dir=models_dir,
        filename="rf_live_pipeline.joblib",
        metadata_filename="rf_live_metadata.json",
    )

    feature_cols = metadata["feature_columns"]
    assert len(feature_cols) == 20

    # Ensure all feature columns are present in df_flows
    for col in feature_cols:
        assert col in df_flows.columns, f"Missing feature column: {col}"

    X_live = df_flows[feature_cols]

    # Predict probabilities with SimpleImputer + RandomForest pipeline
    probs = pipeline.predict_proba(X_live)
    assert probs.shape == (1, 2)
    assert 0.0 <= probs[0, 1] <= 1.0
    assert not np.isnan(probs[0, 1])


def test_list_network_interfaces_returns_list() -> None:
    """Verify list_network_interfaces returns a list without crashing."""
    ifaces = list_network_interfaces()
    assert isinstance(ifaces, list)
