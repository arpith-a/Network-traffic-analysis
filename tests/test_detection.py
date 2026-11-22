"""
tests/test_detection.py
-----------------------
Comprehensive unit and integration test suite for Phase 7 Hybrid Detection Engine,
stateful sliding-window rules, and end-to-end PCAP evaluation.
"""

from __future__ import annotations

import datetime
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest

from nta.capture.flow_builder import FlowBuilder
from nta.capture.sniffer import PacketCaptureEngine
from nta.config import get_path
from nta.detection.engine import DetectionVerdict, HybridDetectionEngine
from nta.detection.rules import RuleDetectorEngine, RuleMatch, extract_event_timestamp


class MockRFPipeline:
    """Mock scikit-learn pipeline for controlled Random Forest probability injection."""

    def __init__(self, prob: float = 0.10) -> None:
        self.prob = prob

    def predict_proba(self, X: Any) -> np.ndarray:
        n = len(X)
        p1 = np.full(n, self.prob, dtype=np.float32)
        p0 = 1.0 - p1
        return np.column_stack([p0, p1])


class MockIForestPipeline:
    """Mock scikit-learn pipeline for controlled Isolation Forest score injection."""

    def __init__(self, score: float = 0.30) -> None:
        self.score = score

    def score_samples(self, X: Any) -> np.ndarray:
        # compute_anomaly_scores returns -pipeline.score_samples(X)
        n = len(X)
        return -np.full(n, self.score, dtype=np.float32)


# ---------------------------------------------------------------------------
# Test (a): PORT_SCAN Rule
# ---------------------------------------------------------------------------
def test_port_scan_rule_activation_and_window_expiry() -> None:
    """
    Test port scan rule:
    1. Send 14 distinct destination ports from one Source IP -> 0 matches.
    2. Send 15th distinct destination port within window -> PORT_SCAN fires with severity='HIGH'.
    3. Advance event timestamp past window_seconds -> window expires, 1 new port does not trigger.
    """
    rule_engine = RuleDetectorEngine(
        window_seconds=60.0,
        port_scan_distinct_ports=15,
    )
    base_time = 1700000000.0

    # Step 1: 14 distinct ports from scanner host 10.0.0.1
    for p in range(1, 15):
        flow = {
            "Source IP": "10.0.0.1",
            "Destination IP": "192.168.1.50",
            "Destination Port": p,
            "start_time": base_time + (p * 0.1),
        }
        matches = rule_engine.evaluate(flow)
        assert len([m for m in matches if m.rule_name == "PORT_SCAN"]) == 0

    # Step 2: 15th distinct port within window
    flow_15 = {
        "Source IP": "10.0.0.1",
        "Destination IP": "192.168.1.50",
        "Destination Port": 15,
        "start_time": base_time + 1.5,
    }
    matches_15 = rule_engine.evaluate(flow_15)
    ps_matches = [m for m in matches_15 if m.rule_name == "PORT_SCAN"]
    assert len(ps_matches) == 1
    match = ps_matches[0]
    assert match.severity == "HIGH"
    assert 0.75 <= match.confidence <= 0.99
    assert match.evidence["unique_ports_count"] == 15

    # Step 3: Advance event timestamp past window (e.g., +120s)
    flow_expired = {
        "Source IP": "10.0.0.1",
        "Destination IP": "192.168.1.50",
        "Destination Port": 8080,
        "start_time": base_time + 120.0,
    }
    matches_exp = rule_engine.evaluate(flow_expired)
    assert len([m for m in matches_exp if m.rule_name == "PORT_SCAN"]) == 0


# ---------------------------------------------------------------------------
# Test (b): SYN_FLOOD_DOS Rule
# ---------------------------------------------------------------------------
def test_syn_flood_rule_handshake_imbalance_and_benign_rejection() -> None:
    """
    Test SYN flood rule:
    1. Send 20 TCP flows with SYN=1, ACK=0 -> fires SYN_FLOOD_DOS with severity='CRITICAL'.
    2. Verify normal TCP flows with balanced SYN=1, ACK=1 do NOT trigger SYN_FLOOD_DOS.
    """
    rule_engine = RuleDetectorEngine(
        window_seconds=30.0,
        syn_flood_syn_count=20,
        syn_flood_max_ack_ratio=0.20,
    )
    base_time = 1700000000.0

    # 19 SYN flows -> not yet triggered
    for i in range(19):
        f = {
            "Source IP": "192.168.10.5",
            "Destination IP": "192.168.10.1",
            "SYN Flag Count": 1,
            "ACK Flag Count": 0,
            "start_time": base_time + (i * 0.05),
        }
        m = rule_engine.evaluate(f)
        assert len([match for match in m if match.rule_name == "SYN_FLOOD_DOS"]) == 0

    # 20th SYN flow -> threshold reached!
    f_20 = {
        "Source IP": "192.168.10.5",
        "Destination IP": "192.168.10.1",
        "SYN Flag Count": 1,
        "ACK Flag Count": 0,
        "start_time": base_time + 1.0,
    }
    m_20 = rule_engine.evaluate(f_20)
    syn_matches = [match for match in m_20 if match.rule_name == "SYN_FLOOD_DOS"]
    assert len(syn_matches) == 1
    assert syn_matches[0].severity == "CRITICAL"
    assert syn_matches[0].confidence >= 0.85

    # Verify normal balanced TCP flows from another host do not trigger
    rule_engine.reset()
    for i in range(25):
        f_normal = {
            "Source IP": "172.20.1.2",
            "Destination IP": "172.20.1.1",
            "SYN Flag Count": 1,
            "ACK Flag Count": 1,
            "start_time": base_time + (i * 0.1),
        }
        m_normal = rule_engine.evaluate(f_normal)
        assert len([match for match in m_normal if match.rule_name == "SYN_FLOOD_DOS"]) == 0


# ---------------------------------------------------------------------------
# Test (c): SUSPICIOUS_CONNECTION Rule
# ---------------------------------------------------------------------------
def test_suspicious_connection_rst_burst_and_flagged_port() -> None:
    """
    Test suspicious connection rules:
    1. Cumulative RSTs >= threshold triggers SUSPICIOUS_CONNECTION.
    2. Connection to flagged port 4444 triggers SUSPICIOUS_CONNECTION.
    """
    rule_engine = RuleDetectorEngine(
        window_seconds=60.0,
        suspicious_rst_count=10,
        suspicious_ports=[4444, 1337],
    )
    base_time = 1700000000.0

    # Test flagged port 4444
    flow_flagged = {
        "Source IP": "192.168.1.20",
        "Destination IP": "10.0.0.5",
        "Destination Port": 4444,
        "start_time": base_time,
    }
    m_flagged = rule_engine.evaluate(flow_flagged)
    port_matches = [m for m in m_flagged if m.rule_name == "SUSPICIOUS_CONNECTION"]
    assert len(port_matches) == 1
    assert port_matches[0].severity == "MEDIUM"
    assert port_matches[0].evidence["destination_port"] == 4444

    # Test cumulative RSTs
    rule_engine.reset()
    for i in range(9):
        f = {
            "Source IP": "192.168.1.99",
            "Destination IP": "10.0.0.1",
            "Destination Port": 80,
            "RST Flag Count": 1,
            "start_time": base_time + (i * 0.2),
        }
        m = rule_engine.evaluate(f)
        assert len([match for match in m if match.rule_name == "SUSPICIOUS_CONNECTION"]) == 0

    # 10th RST
    f_10 = {
        "Source IP": "192.168.1.99",
        "Destination IP": "10.0.0.1",
        "Destination Port": 80,
        "RST Flag Count": 1,
        "start_time": base_time + 2.0,
    }
    m_10 = rule_engine.evaluate(f_10)
    rst_matches = [m for m in m_10 if m.rule_name == "SUSPICIOUS_CONNECTION"]
    assert len(rst_matches) == 1
    assert rst_matches[0].severity == "MEDIUM"
    assert rst_matches[0].evidence["cumulative_rst"] == 10


# ---------------------------------------------------------------------------
# Test (d): Hybrid Fusion, Severity Escalation & Consensus Boost
# ---------------------------------------------------------------------------
def test_hybrid_fusion_and_severity_escalation() -> None:
    """
    Test multi-engine fusion using lightweight mock pipelines:
    1. Benign flow -> verdict='BENIGN', severity='BENIGN'.
    2. iForest-only anomaly -> verdict='ANOMALY_DETECTED', severity='MEDIUM'.
    3. RF-only high probability -> verdict='ML_ATTACK', severity='HIGH'.
    4. Consensus (RF + Rule) -> verdict incorporates rule or HYBRID_ATTACK,
       severity escalates to 'CRITICAL', confidence gets +0.05 consensus boost.
    """
    dummy_feature_spec = {
        "feature_order": [
            "Average Packet Size",
            "Bwd Packet Length Mean",
            "Packet Length Variance",
            "Bwd Packet Length Std",
            "Packet Length Std",
            "Total Length of Fwd Packets",
            "Destination Port",
            "Total Length of Bwd Packets",
            "Fwd Packet Length Max",
            "Flow IAT Max",
            "Fwd Packet Length Mean",
            "Flow IAT Mean",
            "Flow IAT Std",
            "Flow Bytes/s",
            "Bwd Packet Length Min",
            "Flow Duration",
            "Flow IAT Min",
            "Min Packet Length",
            "Flow Packets/s",
            "Fwd Packet Length Min",
        ]
    }

    rule_engine = RuleDetectorEngine(suspicious_ports=[4444])

    # 1. Benign Flow (RF low 0.05, iForest low 0.20, no rules)
    engine_benign = HybridDetectionEngine(
        rf_pipeline=MockRFPipeline(prob=0.05),
        rf_metadata={"decision_threshold": 0.50},
        iforest_pipeline=MockIForestPipeline(score=0.20),
        iforest_metadata={"f1_optimal_threshold": 0.5530},
        feature_spec=dummy_feature_spec,
        rule_engine=rule_engine,
    )
    v_benign = engine_benign.evaluate_flow({
        "Flow ID": "test_benign",
        "Source IP": "1.1.1.1",
        "Destination IP": "2.2.2.2",
        "Destination Port": 80,
    })
    assert not v_benign.is_alert
    assert v_benign.verdict == "BENIGN"
    assert v_benign.severity == "BENIGN"
    assert v_benign.confidence == pytest.approx(0.95, abs=1e-3)

    # 2. iForest-Only Anomaly (RF low 0.10, iForest high 0.70, no rules)
    engine_iforest = HybridDetectionEngine(
        rf_pipeline=MockRFPipeline(prob=0.10),
        rf_metadata={"decision_threshold": 0.50},
        iforest_pipeline=MockIForestPipeline(score=0.70),
        iforest_metadata={"f1_optimal_threshold": 0.5530},
        feature_spec=dummy_feature_spec,
        rule_engine=RuleDetectorEngine(),
    )
    v_if = engine_iforest.evaluate_flow({
        "Flow ID": "test_anomaly",
        "Source IP": "1.1.1.1",
        "Destination IP": "2.2.2.2",
        "Destination Port": 80,
    })
    assert v_if.is_alert
    assert v_if.verdict == "ANOMALY_DETECTED"
    assert v_if.severity == "MEDIUM"
    assert v_if.sources_triggered == ["IFOREST"]

    # 3. RF-Only High Probability (RF high 0.88, iForest low 0.30, no rules)
    engine_rf = HybridDetectionEngine(
        rf_pipeline=MockRFPipeline(prob=0.88),
        rf_metadata={"decision_threshold": 0.50},
        iforest_pipeline=MockIForestPipeline(score=0.30),
        iforest_metadata={"f1_optimal_threshold": 0.5530},
        feature_spec=dummy_feature_spec,
        rule_engine=RuleDetectorEngine(),
    )
    v_rf = engine_rf.evaluate_flow({
        "Flow ID": "test_rf",
        "Source IP": "1.1.1.1",
        "Destination IP": "2.2.2.2",
        "Destination Port": 80,
    })
    assert v_rf.is_alert
    assert v_rf.verdict == "ML_ATTACK"
    assert v_rf.severity == "HIGH"
    assert v_rf.sources_triggered == ["RF"]

    # 4. RF + Rule Consensus (RF high 0.85 + Suspicious port 4444 rule conf 0.70)
    # Severity escalates to CRITICAL (rf_flag and >= 2 sources and rf_prob >= 0.80)
    engine_consensus = HybridDetectionEngine(
        rf_pipeline=MockRFPipeline(prob=0.85),
        rf_metadata={"decision_threshold": 0.50},
        iforest_pipeline=MockIForestPipeline(score=0.30),
        iforest_metadata={"f1_optimal_threshold": 0.5530},
        feature_spec=dummy_feature_spec,
        rule_engine=RuleDetectorEngine(suspicious_ports=[4444]),
    )
    v_cons = engine_consensus.evaluate_flow({
        "Flow ID": "test_consensus",
        "Source IP": "1.1.1.1",
        "Destination IP": "2.2.2.2",
        "Destination Port": 4444,
    })
    assert v_cons.is_alert
    assert v_cons.severity == "CRITICAL"
    assert "RF" in v_cons.sources_triggered
    assert "RULE:SUSPICIOUS_CONNECTION" in v_cons.sources_triggered
    # Consensus boost: base_conf 0.85 + 0.05 = 0.90
    assert v_cons.confidence == pytest.approx(0.90, abs=1e-3)


# ---------------------------------------------------------------------------
# Test (e): Real End-to-End PCAP Evaluation
# ---------------------------------------------------------------------------
def test_real_end_to_end_demo_pcap_detection() -> None:
    """
    Replay data/samples/demo_capture.pcap through real PacketCaptureEngine
    and score through real HybridDetectionEngine.

    Assert:
    - 69 valid IPv4 flows are built.
    - Total alerts > 0 (unlike RF-only which scored 0 alerts).
    - Both 'PORT_SCAN' and 'SYN_FLOOD_DOS' alerts are detected.
    - All alerts contain valid detected_at ISO strings and positive detection latencies.
    """
    models_dir = get_path("models_dir")
    pcap_path = get_path("samples_dir") / "demo_capture.pcap"
    assert pcap_path.exists(), f"Demo PCAP not found: {pcap_path}"

    builder = FlowBuilder()
    cap_engine = PacketCaptureEngine(flow_builder=builder)
    flow_records = cap_engine.read_pcap(pcap_path)

    assert len(flow_records) == 69, f"Expected 69 flows from demo PCAP, got {len(flow_records)}"

    # Load real production HybridDetectionEngine
    hybrid_engine = HybridDetectionEngine()
    verdicts = hybrid_engine.evaluate_flows(flow_records)
    summary = hybrid_engine.summarize_verdicts(verdicts)

    assert len(verdicts) == 69
    assert summary["total_alerts"] > 0
    assert summary["alert_percentage"] > 0.0

    verdict_set = set(summary["verdict_counts"].keys())
    assert "PORT_SCAN" in verdict_set, f"Expected PORT_SCAN in verdicts, got {verdict_set}"
    assert "SYN_FLOOD_DOS" in verdict_set, f"Expected SYN_FLOOD_DOS in verdicts, got {verdict_set}"

    # Verify verdict attributes
    for v in verdicts:
        assert isinstance(v, DetectionVerdict)
        assert v.detected_at.startswith("202")  # Valid ISO-8601 string
        assert v.detection_latency_ms >= 0.0
