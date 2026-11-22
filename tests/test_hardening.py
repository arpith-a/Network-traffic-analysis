"""
tests/test_hardening.py
-----------------------
Pre-submission hardening and defect regression test suite for:
- BUG-01: Out-of-order packet timestamps in FlowBuilder (negative IAT / duration prevention)
- BUG-02: 0-row CSV with valid headers vs missing headers in inference
- BUG-03: TelemetryDatabase resource leak / closing idempotency / file unlinking on Windows
- BUG-04: CSV formula injection mitigation in report exports
- BUG-05: NaN / inf float safety in SQLite insertion
- Edge-case robustness: empty inputs, 1-row DataFrames, non-IPv4 PCAPs, WAL concurrency
- Streamlit dashboard UI stress tests (sliders, mode cycling, figure memory leaks)
"""

from __future__ import annotations

import collections
import concurrent.futures
import html
import math
import os
import socket
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.figure
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from nta.analysis.bottlenecks import detect_bottlenecks
from nta.capture.flow_builder import ActiveFlow, FlowBuilder, ParsedPacket
from nta.config import get_path
from nta.detection.engine import DetectionVerdict, HybridDetectionEngine
from nta.models.inference import InferenceResult, predict_flows, validate_and_prepare_upload
from nta.reports.generator import (
    build_report_payload_from_predictions,
    generate_csv_report,
    generate_html_report,
)
from nta.storage.database import TelemetryDatabase


# =============================================================================
# Helper utilities
# =============================================================================

def _is_loopback_available() -> bool:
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


def _get_sample_valid_flow() -> Dict[str, Any]:
    """Return a minimal valid flow record conforming to live feature spec."""
    spec_path = get_path("models_dir") / "live_feature_spec.json"
    import json
    with open(spec_path, "r", encoding="utf-8") as f:
        spec = json.load(f)
    flow: Dict[str, Any] = {
        "Flow ID": "192.168.1.10:54321-10.0.0.1:80-6",
        "Source IP": "192.168.1.10",
        "Destination IP": "10.0.0.1",
        "Source Port": 54321,
        "Destination Port": 80,
        "Protocol": 6,
        "Timestamp": "2026-11-22T12:00:00Z",
        "start_time": 1700000000.0,
        "last_time": 1700000010.0,
        "Total Fwd Packets": 10.0,
        "Total Backward Packets": 8.0,
        "TCP Retransmissions": 0,
    }
    for col in spec.get("feature_order", []):
        flow[col] = 100.0
    return flow


# =============================================================================
# Task 3: Hardening Tests (Bugs 1-5 & Edge Cases)
# =============================================================================

class TestInputHardening:
    """Regression tests for BUG-02 and input data anomalies."""

    def test_zero_row_csv_valid_headers(self) -> None:
        """BUG-02: 0-row CSV with valid 70-feature headers should return empty InferenceResult, not crash."""
        spec_path = get_path("processed_data_dir") / "preprocess_spec.json"
        import json
        with open(spec_path, "r", encoding="utf-8") as f:
            spec = json.load(f)
        feature_cols = spec["feature_columns"]
        # DataFrame with all 70 required feature columns + standard metadata, but 0 rows
        all_cols = list(dict.fromkeys(["Flow ID", "Source IP", "Destination IP", "Destination Port", "Protocol", "Timestamp"] + feature_cols))
        empty_df = pd.DataFrame(columns=all_cols)

        # validate_and_prepare_upload must not raise ValueError("Uploaded file is empty (0 rows).")
        valid_mask, X, meta = validate_and_prepare_upload(empty_df, spec)
        assert len(valid_mask) == 0
        assert len(X) == 0
        assert list(X.columns) == feature_cols

        # predict_flows must return a valid InferenceResult with 0 counts
        result = predict_flows(empty_df, spec=spec)
        assert isinstance(result, InferenceResult)
        assert len(result.predictions_df) == 0
        assert result.summary["total_rows_uploaded"] == 0
        assert result.summary["valid_flows_count"] == 0
        assert result.summary["predicted_attack_count"] == 0
        assert result.summary["predicted_benign_count"] == 0

    def test_zero_row_csv_missing_headers(self) -> None:
        """0-row CSV missing required columns must raise ValueError explicitly naming missing features."""
        spec_path = get_path("processed_data_dir") / "preprocess_spec.json"
        import json
        with open(spec_path, "r", encoding="utf-8") as f:
            spec = json.load(f)

        missing_df = pd.DataFrame(columns=["Flow ID", "Source IP"])
        with pytest.raises(ValueError, match="required feature columns"):
            validate_and_prepare_upload(missing_df, spec)

    def test_corrupt_rows_handling(self) -> None:
        """Corrupt rows (all-NaN, negative duration, infs) are marked INVALID while valid rows score cleanly."""
        spec_path = get_path("processed_data_dir") / "preprocess_spec.json"
        import json
        with open(spec_path, "r", encoding="utf-8") as f:
            spec = json.load(f)
        feature_cols = spec["feature_columns"]

        rows = []
        # Row 0: Normal valid flow
        r0 = {c: 10.0 for c in feature_cols}
        r0["Flow Duration"] = 500000.0
        r0["Destination Port"] = 80
        r0["Protocol"] = 6
        rows.append(r0)

        # Row 1: All NaN corrupt row
        r1 = {c: np.nan for c in feature_cols}
        rows.append(r1)

        # Row 2: Negative Flow Duration (counter wrap-around)
        r2 = {c: 10.0 for c in feature_cols}
        r2["Flow Duration"] = -100.0
        r2["Destination Port"] = 22
        r2["Protocol"] = 6
        rows.append(r2)

        # Row 3: Inf values in flow rate features (should be handled by imputer)
        r3 = {c: 10.0 for c in feature_cols}
        r3["Flow Bytes/s"] = np.inf
        r3["Flow Duration"] = 10000.0
        r3["Destination Port"] = 53
        r3["Protocol"] = 17
        rows.append(r3)

        df = pd.DataFrame(rows)
        res = predict_flows(df, spec=spec)
        assert len(res.predictions_df) == 4
        assert res.summary["total_rows_uploaded"] == 4
        # Rows 1 and 2 are invalid
        assert res.predictions_df.iloc[1]["risk_level"] == "INVALID"
        assert res.predictions_df.iloc[2]["risk_level"] == "INVALID"
        # Rows 0 and 3 are valid
        assert res.predictions_df.iloc[0]["risk_level"] in ["BENIGN", "LOW", "MEDIUM", "HIGH"]
        assert res.predictions_df.iloc[3]["risk_level"] in ["BENIGN", "LOW", "MEDIUM", "HIGH"]


class TestCaptureHardening:
    """Regression tests for BUG-01 and network capture edge cases."""

    def test_flow_builder_out_of_order_packets(self) -> None:
        """BUG-01: Out-of-order packets must not produce negative IATs or duration < 0."""
        flow = ActiveFlow(
            fwd_src_ip="192.168.1.100",
            fwd_dst_ip="10.0.0.1",
            fwd_src_port=12345,
            fwd_dst_port=80,
            protocol=6,
            start_time=100.5,
            last_time=100.5,
        )
        flow.timestamps.append(100.5)
        flow.all_lengths.append(60)
        flow.fwd_lengths.append(60)

        # Add packets out-of-order: earlier timestamp, then later timestamp
        pkt_early = ParsedPacket(
            timestamp=99.0,  # earlier than start_time!
            src_ip="192.168.1.100",
            dst_ip="10.0.0.1",
            src_port=12345,
            dst_port=80,
            protocol=6,
            ip_len=100,
            payload_len=0,
            tcp_flags={"ack": True},
        )
        pkt_late = ParsedPacket(
            timestamp=102.0,
            src_ip="192.168.1.100",
            dst_ip="10.0.0.1",
            src_port=12345,
            dst_port=80,
            protocol=6,
            ip_len=150,
            payload_len=0,
            tcp_flags={"ack": True},
        )
        pkt_mid = ParsedPacket(
            timestamp=101.0,
            src_ip="192.168.1.100",
            dst_ip="10.0.0.1",
            src_port=12345,
            dst_port=80,
            protocol=6,
            ip_len=80,
            payload_len=0,
            tcp_flags={"ack": True},
        )

        flow.add_packet(pkt_early, is_forward=True)
        flow.add_packet(pkt_late, is_forward=True)
        flow.add_packet(pkt_mid, is_forward=True)

        rec = flow.to_flow_dict()
        assert rec["Flow Duration"] >= 0.0, "Flow Duration must never be negative"
        assert rec["Flow IAT Min"] >= 0.0, "Flow IAT Min must never be negative"
        assert rec["Flow IAT Max"] >= 0.0, "Flow IAT Max must never be negative"
        assert rec["Flow IAT Mean"] >= 0.0, "Flow IAT Mean must never be negative"
        assert rec["Flow IAT Std"] >= 0.0, "Flow IAT Std must never be negative"
        assert rec["start_time"] <= rec["last_time"], "start_time must be <= last_time"

    def test_flow_builder_zero_packet_pcap(self, tmp_path: Path) -> None:
        """FlowBuilder and Scapy parse on 0-packet PCAP file returns empty list cleanly."""
        from scapy.utils import wrpcap
        from nta.capture.sniffer import PacketCaptureEngine
        pcap_file = tmp_path / "empty.pcap"
        wrpcap(str(pcap_file), [])

        engine = PacketCaptureEngine()
        flows = engine.read_pcap(pcap_file)
        assert flows == [], "Empty PCAP must produce empty flows list"

    def test_flow_builder_non_ipv4_packets(self, tmp_path: Path) -> None:
        """PCAP containing ARP and IPv6 packets is safely processed without crashing."""
        from scapy.all import ARP, Ether, IPv6
        from scapy.utils import wrpcap
        from nta.capture.sniffer import PacketCaptureEngine

        eth_arp = Ether(src="00:11:22:33:44:55", dst="ff:ff:ff:ff:ff:ff") / ARP()
        eth_ipv6 = Ether(src="00:11:22:33:44:55", dst="66:77:88:99:aa:bb") / IPv6(src="fe80::1", dst="fe80::2")

        pcap_file = tmp_path / "non_ipv4.pcap"
        wrpcap(str(pcap_file), [eth_arp, eth_ipv6])

        engine = PacketCaptureEngine()
        flows = engine.read_pcap(pcap_file)
        assert flows == [], "Non-IPv4 packets should be cleanly ignored without crash"


class TestDetectionAndBottleneckHardening:
    """Robustness tests for empty inputs, missing keys, and edge-case DataFrames."""

    def test_hybrid_detection_empty_flows(self) -> None:
        """HybridDetectionEngine.evaluate_flows([]) returns empty list without error."""
        engine = HybridDetectionEngine()
        verdicts = engine.evaluate_flows([])
        assert verdicts == []

    def test_hybrid_detection_missing_optional_keys(self) -> None:
        """Flow dicts missing optional keys (e.g. no Flow ID, ports, etc.) evaluate cleanly."""
        engine = HybridDetectionEngine()
        flow = _get_sample_valid_flow()
        # Strip optional keys
        del flow["Flow ID"]
        del flow["Source IP"]
        del flow["Destination IP"]
        del flow["Source Port"]
        del flow["Destination Port"]
        del flow["Protocol"]

        verdicts = engine.evaluate_flows([flow])
        assert len(verdicts) == 1
        v = verdicts[0]
        assert isinstance(v, DetectionVerdict)
        assert v.confidence >= 0.0 and v.confidence <= 1.0
        assert v.verdict in ["BENIGN", "ML_ATTACK", "ANOMALY_DETECTED", "HYBRID_ATTACK", "PORT_SCAN", "SYN_FLOOD", "SUSPICIOUS_CONNS"]

    def test_bottleneck_detection_empty_and_single_row(self) -> None:
        """detect_bottlenecks handles empty input and 1-row DataFrame without division-by-zero."""
        # 1. Empty list
        res_empty = detect_bottlenecks([])
        assert "rolling_windows" in res_empty
        assert "packet_size_distribution" in res_empty
        assert res_empty["summary"]["total_windows"] == 0
        assert res_empty["summary"]["total_findings"] == 0

        # 2. 1-row DataFrame
        flow = _get_sample_valid_flow()
        df_one = pd.DataFrame([flow])
        res_one = detect_bottlenecks(df_one)
        assert "rolling_windows" in res_one
        assert "packet_size_distribution" in res_one
        assert res_one["summary"]["total_findings"] >= 0


class TestStorageHardening:
    """Regression tests for BUG-03 (handle leaks) and BUG-05 (NaN/inf safety), plus WAL concurrency."""

    def test_database_cleanup_unlink(self, tmp_path: Path) -> None:
        """BUG-03: Query fresh empty DB, call close(), then immediately unlink() without WinError 32."""
        db_path = tmp_path / "cleanup_test.db"
        db = TelemetryDatabase(db_path)
        summary = db.get_telemetry_summary()
        assert summary["total_flows"] == 0
        assert summary["total_alerts"] == 0

        # Close database and unlink
        db.close()
        assert db_path.exists()
        # Immediate unlinking should succeed with no PermissionError / WinError 32
        db_path.unlink()
        assert not db_path.exists()

    def test_database_nan_inf_safety(self, tmp_path: Path) -> None:
        """BUG-05: Inserting flows/alerts with NaN or Inf floats handles them safely without DB errors."""
        db_path = tmp_path / "nan_inf_test.db"
        with TelemetryDatabase(db_path) as db:
            v_nan = DetectionVerdict(
                flow_id="nan-flow-1",
                timestamp="2026-11-22T12:00:00Z",
                src_ip="192.168.1.1",
                dst_ip="10.0.0.1",
                src_port=1234,
                dst_port=80,
                protocol=6,
                is_alert=False,
                verdict="BENIGN",
                severity="LOW",
                confidence=float("nan"),
                rf_prob=float("nan"),
                rf_flag=False,
                iforest_score=float("inf"),
                iforest_flag=False,
                rule_matches=[],
                sources_triggered=[],
                detected_at="2026-11-22T12:00:00Z",
                detection_latency_ms=0.1,
            )
            count = db.insert_flows(
                [v_nan],
                raw_flows=[{"Total Length of Fwd Packets": float("nan"), "Total Length of Bwd Packets": float("inf")}],
            )
            assert count == 1

            flows_df = db.query_flows(limit=10)
            assert len(flows_df) == 1
            # Values retrieved should be safe floats or nulls
            assert not math.isinf(flows_df.iloc[0]["rf_prob"])

    def test_database_wal_concurrency(self, tmp_path: Path) -> None:
        """WAL mode allows concurrent writer and reader threads without database locked errors."""
        db_path = tmp_path / "concurrency_test.db"

        def _writer_worker(worker_id: int, num_ops: int) -> int:
            written = 0
            # Each worker uses its own TelemetryDatabase instance pointing to the same file
            with TelemetryDatabase(db_path) as db:
                for i in range(num_ops):
                    v = DetectionVerdict(
                        flow_id=f"flow-w{worker_id}-{i}",
                        timestamp="2026-11-22T12:00:00Z",
                        src_ip=f"10.0.{worker_id}.{i % 250}",
                        dst_ip="10.0.0.1",
                        src_port=1000 + i,
                        dst_port=80,
                        protocol=6,
                        is_alert=False,
                        verdict="BENIGN",
                        severity="LOW",
                        confidence=0.9,
                        rf_prob=0.1,
                        rf_flag=False,
                        iforest_score=-0.2,
                        iforest_flag=False,
                        rule_matches=[],
                        sources_triggered=[],
                        detected_at="2026-11-22T12:00:00Z",
                        detection_latency_ms=0.1,
                    )
                    db.insert_flows([v], session_id=f"sess_{worker_id}")
                    written += 1
            return written

        def _reader_worker(worker_id: int, num_ops: int) -> int:
            reads = 0
            with TelemetryDatabase(db_path) as db:
                for _ in range(num_ops):
                    s = db.get_telemetry_summary()
                    _ = s["total_flows"]
                    reads += 1
            return reads

        # Run 2 writer + 2 reader threads for 3 repetitions
        for rep in range(3):
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
                f_w1 = executor.submit(_writer_worker, 1 + rep * 10, 50)
                f_w2 = executor.submit(_writer_worker, 2 + rep * 10, 50)
                f_r1 = executor.submit(_reader_worker, 1, 50)
                f_r2 = executor.submit(_reader_worker, 2, 50)

                w1 = f_w1.result()
                w2 = f_w2.result()
                r1 = f_r1.result()
                r2 = f_r2.result()
                assert w1 == 50 and w2 == 50
                assert r1 == 50 and r2 == 50


class TestReportSecurityHardening:
    """Security tests for XSS in HTML reports and formula injection in CSV reports (BUG-04)."""

    def test_html_report_xss_sanitization(self) -> None:
        """XSS payloads in report metadata, verdicts, and IPs are escaped and not rendered raw."""
        payload = {
            "title": "Security Report <script>alert('xss_title')</script>",
            "mode": "PCAP Replay <img src=x onerror=alert('xss_mode')>",
            "source": "malicious.pcap <svg onload=alert(1)>",
            "session_id": "sess<script>alert('xss_sess')</script>",
            "timestamp": "2026-11-22T12:00:00Z",
            "traffic_analysis": {},
            "bottlenecks": {"findings": []},
            "alerts": pd.DataFrame([{
                "timestamp": "2026-11-22T12:00:00Z",
                "verdict": "<script>alert('xss_verdict')</script>",
                "severity": "HIGH",
                "confidence": 0.95,
                "src_ip": "10.0.0.1<script>",
                "dst_ip": "10.0.0.2<script>",
                "src_port": 1234,
                "dst_port": 80,
                "sources_triggered": ["<script>"],
            }]),
            "verdicts": pd.DataFrame(),
            "benchmarks": pd.DataFrame(),
        }

        html_out = generate_html_report(payload)
        # Ensure raw unescaped script tag is NOT in html output
        assert "<script>alert('xss_title')</script>" not in html_out
        assert html.escape("<script>alert('xss_title')</script>") in html_out
        assert "<img src=x onerror=alert('xss_mode')>" not in html_out
        assert html.escape("<script>alert('xss_verdict')</script>") in html_out

    def test_csv_report_formula_injection(self) -> None:
        """BUG-04: String cells starting with =, +, @, - are prefixed with ' to mitigate CSV formula injection."""
        df_malicious = pd.DataFrame({
            "flow_id": ["=cmd|' /C calc'!A0", "+12345", "@SUM(1+1)", "-calc", "normal_flow"],
            "src_ip": ["192.168.1.1", "=1+1", "10.0.0.1", "172.16.0.1", "8.8.8.8"],
            "severity": ["HIGH", "CRITICAL", "-cmd", "+exec", "LOW"],
            "numeric_val": [-42.5, 100.0, -1.0, 0.0, 55.2],  # valid numbers should remain numbers
        })

        csv_bytes = generate_csv_report(df_malicious)
        csv_text = csv_bytes.decode("utf-8")

        # In formula cells, leading formula character must be prefixed by single quote
        assert "'=cmd|' /C calc'!A0" in csv_text
        assert "'+12345" in csv_text
        assert "'@SUM(1+1)" in csv_text
        assert "'-calc" in csv_text
        assert "'=1+1" in csv_text
        # Numeric values should not be corrupted
        assert "-42.5" in csv_text


# =============================================================================
# Task 5: Streamlit Dashboard Stress Tests
# =============================================================================

class TestStreamlitDashboardStress:
    """Headless UI stress tests using Streamlit AppTest."""

    @pytest.fixture(autouse=True)
    def check_loopback(self) -> None:
        if not _is_loopback_available():
            pytest.skip("Loopback socket connection unavailable in current sandbox.")

    def test_dashboard_csv_mode_slider_extremes(self) -> None:
        """Scenario 1: CSV mode loads, threshold slider extreme values (0.0, 1.0, 0.25, 0.85) run cleanly."""
        from streamlit.testing.v1 import AppTest

        app_path = (Path(__file__).resolve().parent.parent / "src" / "nta" / "dashboard" / "app.py").resolve()
        at = AppTest.from_file(app_path, default_timeout=60)
        at.run(timeout=60)
        assert not at.exception, f"Default CSV run failed: {at.exception}"

        # Test threshold slider changes if slider exists
        if len(at.sidebar.slider) > 0:
            for val in [0.0, 1.0, 0.25, 0.85]:
                at.sidebar.slider[0].set_value(val).run()
                assert not at.exception, f"Setting threshold to {val} failed: {at.exception}"

        # Assert no dangling matplotlib figures
        assert plt.get_fignums() == [], "Matplotlib figures must be closed after rendering"

    def test_dashboard_pcap_replay_mode(self) -> None:
        """Scenario 2: Switch to PCAP Replay mode and verify no unhandled exceptions."""
        from streamlit.testing.v1 import AppTest

        app_path = (Path(__file__).resolve().parent.parent / "src" / "nta" / "dashboard" / "app.py").resolve()
        at = AppTest.from_file(app_path, default_timeout=60)
        at.run(timeout=60)
        assert not at.exception

        at.sidebar.selectbox[0].select("PCAP Replay & Hybrid IDS").run()
        assert not at.exception, f"PCAP Replay mode failed: {at.exception}"
        assert plt.get_fignums() == []

    def test_dashboard_live_mode_offline(self) -> None:
        """Scenario 3: Switch to Live Capture mode with Npcap absent / empty DB; verify graceful UI."""
        from streamlit.testing.v1 import AppTest

        app_path = (Path(__file__).resolve().parent.parent / "src" / "nta" / "dashboard" / "app.py").resolve()
        at = AppTest.from_file(app_path, default_timeout=60)
        at.run(timeout=60)
        assert not at.exception

        at.sidebar.selectbox[0].select("Live Capture & SQLite Monitor").run()
        assert not at.exception, f"Live mode failed: {at.exception}"
        assert plt.get_fignums() == []

    def test_dashboard_mode_cycle(self) -> None:
        """Scenario 4: Cycle modes (CSV -> PCAP -> Live -> CSV) without state leaks or key collisions."""
        from streamlit.testing.v1 import AppTest

        app_path = (Path(__file__).resolve().parent.parent / "src" / "nta" / "dashboard" / "app.py").resolve()
        at = AppTest.from_file(app_path, default_timeout=60)
        at.run(timeout=60)
        assert not at.exception

        modes = [
            "PCAP Replay & Hybrid IDS",
            "Live Capture & SQLite Monitor",
            "CSV Flow Analysis (MVP)",
        ]
        for mode in modes:
            at.sidebar.selectbox[0].select(mode).run()
            assert not at.exception, f"Cycling to {mode} failed: {at.exception}"

        assert plt.get_fignums() == []
