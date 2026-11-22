"""
tests/test_storage.py
---------------------
Comprehensive automated test suite for SQLite telemetry storage,
deduplicating Alert Manager, and pluggable notification dispatchers (Phase 8).
"""

from __future__ import annotations

import datetime
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from nta.analysis.bottlenecks import detect_bottlenecks
from nta.capture.flow_builder import FlowBuilder
from nta.capture.sniffer import PacketCaptureEngine
from nta.config import get_path
from nta.detection.engine import DetectionVerdict, HybridDetectionEngine
from nta.storage.alert_manager import AlertManager, _parse_timestamp
from nta.storage.database import TelemetryDatabase
from nta.storage.notifiers import (
    BaseNotifier,
    ConsoleNotifier,
    EmailNotifier,
    TelegramNotifier,
)


def _make_dummy_verdict(
    flow_id: str = "192.168.1.10:1000-10.0.0.1:80-6",
    timestamp: str = "2026-11-22T10:00:00+00:00",
    src_ip: str = "192.168.1.10",
    dst_ip: str = "10.0.0.1",
    dst_port: int = 80,
    verdict: str = "SYN_FLOOD_DOS",
    severity: str = "HIGH",
    confidence: float = 0.90,
    is_alert: bool = True,
    sources_triggered: List[str] = None,
) -> DetectionVerdict:
    return DetectionVerdict(
        flow_id=flow_id,
        timestamp=timestamp,
        src_ip=src_ip,
        dst_ip=dst_ip,
        src_port=1000,
        dst_port=dst_port,
        protocol=6,
        is_alert=is_alert,
        verdict=verdict,
        severity=severity,
        confidence=confidence,
        rf_prob=0.88,
        rf_flag=True,
        iforest_score=0.45,
        iforest_flag=False,
        rule_matches=[{"rule_name": verdict, "description": f"Test {verdict}"}],
        sources_triggered=sources_triggered or ["RF", f"RULE:{verdict}"],
        detected_at="2026-11-22T10:00:01+00:00",
        detection_latency_ms=0.5,
    )


class TestTelemetryDatabase:
    """Test suite for SQLite schema creation, WAL mode, and CRUD operations."""

    def test_database_initialization_and_wal_mode(self, tmp_path: Path) -> None:
        db_file = tmp_path / "test_telemetry.db"
        with TelemetryDatabase(db_path=db_file) as db:
            assert db.db_path.exists()

            # Verify WAL journal mode
            cur = db._conn.cursor()
            cur.execute("PRAGMA journal_mode;")
            journal_mode = cur.fetchone()[0]
            assert journal_mode.lower() == "wal"

            # Verify tables exist
            cur.execute("SELECT name FROM sqlite_master WHERE type='table';")
            tables = {row[0] for row in cur.fetchall()}
            assert {"flows", "alerts", "stats"}.issubset(tables)

    def test_database_crud_operations(self, tmp_path: Path) -> None:
        db_file = tmp_path / "test_crud.db"
        with TelemetryDatabase(db_path=db_file) as db:
            # 1. Insert Flows
            verdicts = [
                _make_dummy_verdict(flow_id="f1", severity="HIGH", confidence=0.85),
                _make_dummy_verdict(flow_id="f2", severity="LOW", confidence=0.40, is_alert=False, verdict="BENIGN"),
            ]
            raw_flows = [
                {"Total Length of Fwd Packets": 100, "Total Length of Bwd Packets": 200, "Total Fwd Packets": 2, "Total Backward Packets": 3},
                {"Total Length of Fwd Packets": 50, "Total Length of Bwd Packets": 50, "Total Fwd Packets": 1, "Total Backward Packets": 1},
            ]
            n_flows = db.insert_flows(verdicts, raw_flows=raw_flows, session_id="test_sess")
            assert n_flows == 2

            df_flows = db.query_flows(session_id="test_sess")
            assert len(df_flows) == 2
            assert df_flows.iloc[0]["total_bytes"] == 100.0 or df_flows.iloc[0]["total_bytes"] == 300.0

            df_alerts_only = db.query_flows(alerts_only=True, session_id="test_sess")
            assert len(df_alerts_only) == 1
            assert df_alerts_only.iloc[0]["flow_id"] == "f1"

            # 2. Upsert Alerts
            alert_rec = {
                "alert_key": "192.168.1.10:10.0.0.1:SYN_FLOOD_DOS",
                "flow_id": "f1",
                "src_ip": "192.168.1.10",
                "dst_ip": "10.0.0.1",
                "dst_port": 80,
                "verdict": "SYN_FLOOD_DOS",
                "severity": "HIGH",
                "confidence": 0.85,
                "sources_triggered": ["RF", "RULE:SYN_FLOOD_DOS"],
                "reason": "Initial burst",
                "occurrence_count": 1,
                "first_seen": "2026-11-22T10:00:00",
                "last_seen": "2026-11-22T10:00:00",
                "detected_at": "2026-11-22T10:00:01",
                "status": "OPEN",
            }
            alert_id1 = db.upsert_alert(alert_rec, session_id="test_sess")
            assert alert_id1 > 0

            # Update alert
            alert_rec["occurrence_count"] = 5
            alert_rec["confidence"] = 0.95
            alert_id2 = db.upsert_alert(alert_rec, session_id="test_sess")
            assert alert_id2 == alert_id1

            df_alerts = db.query_alerts(session_id="test_sess")
            assert len(df_alerts) == 1
            assert df_alerts.iloc[0]["occurrence_count"] == 5
            assert df_alerts.iloc[0]["confidence"] == 0.95

            # 3. Insert Stats
            stats_df = pd.DataFrame([{
                "window_start": "2026-11-22T10:00:00",
                "window_end": "2026-11-22T10:00:05",
                "flow_count": 10,
                "total_bytes": 50000.0,
                "total_packets": 200.0,
                "bytes_per_sec": 10000.0,
                "utilization_pct": 5.0,
                "avg_jitter_ms": 1.2,
                "tcp_retransmissions": 0,
                "retransmission_rate_pct": 0.0,
                "top_host_ip": "192.168.1.10",
                "top_host_share_pct": 65.0,
            }])
            n_stats = db.insert_stats(stats_df, session_id="test_sess")
            assert n_stats == 1

            df_stats_res = db.query_stats(session_id="test_sess")
            assert len(df_stats_res) == 1
            assert df_stats_res.iloc[0]["flow_count"] == 10

            # Summary
            summary = db.get_db_summary(session_id="test_sess")
            assert summary["total_flows"] == 2
            assert summary["total_alerts"] == 1
            assert summary["total_stats_windows"] == 1
            assert summary["alerts_by_severity"].get("HIGH") == 1


class TestAlertManagerDeduplication:
    """Test suite for event-time incident deduplication and cooldown windows."""

    def test_alert_deduplication_under_cooldown(self, tmp_path: Path) -> None:
        db_file = tmp_path / "test_dedup.db"
        with TelemetryDatabase(db_path=db_file) as db:
            mgr = AlertManager(db=db, cooldown_seconds=60.0, min_severity="LOW", session_id="sess_dedup")

            base_epoch = 1700000000.0
            # Send 10 PORT_SCAN verdicts spaced 0.5s apart across different ports
            verdicts = []
            for i in range(10):
                t_str = datetime.datetime.fromtimestamp(base_epoch + i * 0.5, datetime.timezone.utc).isoformat()
                v = _make_dummy_verdict(
                    flow_id=f"scan_{i}",
                    timestamp=t_str,
                    src_ip="192.168.1.200",
                    dst_ip="10.0.0.1",
                    dst_port=1000 + i,
                    verdict="PORT_SCAN",
                    severity="HIGH",
                    confidence=0.70 + (i * 0.02),
                )
                verdicts.append(v)

            summary = mgr.process_verdicts(verdicts)
            assert summary["raw_alerts_in"] == 10
            assert summary["alerts_emitted"] == 1
            assert summary["alerts_suppressed"] == 9
            assert len(summary["emitted_records"]) == 1

            incident = summary["emitted_records"][0]
            assert incident["occurrence_count"] == 10
            assert incident["alert_key"] == "192.168.1.200:PORT_SCAN"
            assert pytest.approx(incident["confidence"], 0.01) == 0.88

            # Verify SQLite alerts table has exactly 1 row with occurrence_count == 10
            df_alerts = db.query_alerts(session_id="sess_dedup")
            assert len(df_alerts) == 1
            assert df_alerts.iloc[0]["occurrence_count"] == 10

    def test_alert_emitted_after_cooldown_expires(self, tmp_path: Path) -> None:
        db_file = tmp_path / "test_cooldown.db"
        with TelemetryDatabase(db_path=db_file) as db:
            mgr = AlertManager(db=db, cooldown_seconds=30.0, min_severity="LOW", session_id="sess_cd")

            base_epoch = 1700000000.0
            t0 = datetime.datetime.fromtimestamp(base_epoch, datetime.timezone.utc).isoformat()
            t1 = datetime.datetime.fromtimestamp(base_epoch + 10.0, datetime.timezone.utc).isoformat()
            # Advance beyond 30.0s cooldown
            t2 = datetime.datetime.fromtimestamp(base_epoch + 45.0, datetime.timezone.utc).isoformat()

            v0 = _make_dummy_verdict(timestamp=t0, verdict="SYN_FLOOD_DOS")
            v1 = _make_dummy_verdict(timestamp=t1, verdict="SYN_FLOOD_DOS")
            v2 = _make_dummy_verdict(timestamp=t2, verdict="SYN_FLOOD_DOS")

            res0 = mgr.process_verdict(v0)
            assert res0["status"] == "EMITTED"

            res1 = mgr.process_verdict(v1)
            assert res1["status"] == "SUPPRESSED"
            assert res1["alert"]["occurrence_count"] == 2

            res2 = mgr.process_verdict(v2)
            assert res2["status"] == "EMITTED"
            assert res2["alert"]["occurrence_count"] == 1


class TestSeverityEscalationAndFiltering:
    """Test suite for severity escalation and minimum severity threshold gating."""

    def test_severity_escalation(self, tmp_path: Path) -> None:
        db_file = tmp_path / "test_escalation.db"
        with TelemetryDatabase(db_path=db_file) as db:
            mgr = AlertManager(db=db, cooldown_seconds=60.0, min_severity="LOW", session_id="sess_esc")

            base_epoch = 1700000000.0
            t0 = datetime.datetime.fromtimestamp(base_epoch, datetime.timezone.utc).isoformat()
            t1 = datetime.datetime.fromtimestamp(base_epoch + 5.0, datetime.timezone.utc).isoformat()

            # First alert at MEDIUM
            v0 = _make_dummy_verdict(timestamp=t0, severity="MEDIUM", confidence=0.70)
            res0 = mgr.process_verdict(v0)
            assert res0["status"] == "EMITTED"
            assert res0["alert"]["severity"] == "MEDIUM"

            # Second alert arrives with CRITICAL severity within cooldown
            v1 = _make_dummy_verdict(timestamp=t1, severity="CRITICAL", confidence=0.98)
            res1 = mgr.process_verdict(v1)
            assert res1["status"] == "ESCALATED"
            assert res1["alert"]["severity"] == "CRITICAL"
            assert res1["alert"]["occurrence_count"] == 2
            assert res1["alert"]["confidence"] == 0.98
            assert "ESCALATED to CRITICAL" in res1["alert"]["reason"]

    def test_min_severity_filter(self) -> None:
        # Require HIGH or CRITICAL
        mgr = AlertManager(db=None, min_severity="HIGH")

        v_low = _make_dummy_verdict(severity="LOW")
        v_med = _make_dummy_verdict(severity="MEDIUM")
        v_high = _make_dummy_verdict(severity="HIGH")
        v_crit = _make_dummy_verdict(severity="CRITICAL")

        assert mgr.process_verdict(v_low) is None
        assert mgr.process_verdict(v_med) is None

        res_high = mgr.process_verdict(v_high)
        assert res_high is not None
        assert res_high["status"] == "EMITTED"

        # Separate key for critical
        v_crit.src_ip = "192.168.1.99"
        res_crit = mgr.process_verdict(v_crit)
        assert res_crit is not None
        assert res_crit["status"] == "EMITTED"


class TestNotifierSafety:
    """Test suite verifying safe execution and fallback behavior of notifiers."""

    def test_console_notifier(self) -> None:
        notifier = ConsoleNotifier(min_severity="HIGH")
        low_alert = {"severity": "LOW", "verdict": "SCAN"}
        high_alert = {"severity": "HIGH", "verdict": "DOS", "src_ip": "1.1.1.1", "dst_ip": "2.2.2.2"}

        assert notifier.notify(low_alert) is False
        assert notifier.notify(high_alert) is True

    def test_email_notifier_disabled_or_unconfigured(self) -> None:
        notifier = EmailNotifier(enabled=False)
        alert = {"severity": "HIGH", "verdict": "TEST"}
        assert notifier.notify(alert) is False

        # Enabled but unconfigured
        notifier_enabled = EmailNotifier(enabled=True, smtp_host="", smtp_from="", smtp_to="")
        assert notifier_enabled.notify(alert) is False

    @patch("smtplib.SMTP")
    def test_email_notifier_mock_dispatch(self, mock_smtp_class: MagicMock, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("NTA_SMTP_PASSWORD", "secret_pass")
        mock_server = MagicMock()
        mock_smtp_class.return_value.__enter__.return_value = mock_server

        notifier = EmailNotifier(
            smtp_host="smtp.example.com",
            smtp_port=587,
            smtp_from="alerts@example.com",
            smtp_to="admin@example.com",
            enabled=True,
        )
        alert = {
            "severity": "CRITICAL",
            "verdict": "SYN_FLOOD_DOS",
            "src_ip": "10.0.0.1",
            "dst_ip": "192.168.1.1",
            "dst_port": 80,
            "confidence": 0.99,
            "occurrence_count": 50,
            "reason": "DoS burst",
        }
        success = notifier.notify(alert)
        assert success is True
        mock_server.starttls.assert_called_once()
        mock_server.login.assert_called_once_with("alerts@example.com", "secret_pass")
        mock_server.send_message.assert_called_once()

    def test_telegram_notifier_disabled_or_unconfigured(self) -> None:
        notifier = TelegramNotifier(enabled=False)
        alert = {"severity": "HIGH", "verdict": "TEST"}
        assert notifier.notify(alert) is False

        # Missing token
        notifier_enabled = TelegramNotifier(chat_id="12345", enabled=True)
        assert notifier_enabled.notify(alert) is False

    @patch("urllib.request.urlopen")
    def test_telegram_notifier_mock_dispatch(self, mock_urlopen: MagicMock, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("NTA_TELEGRAM_BOT_TOKEN", "mock_bot_token")
        mock_resp = MagicMock()
        mock_resp.status = 200
        mock_urlopen.return_value.__enter__.return_value = mock_resp

        notifier = TelegramNotifier(chat_id="987654321", enabled=True)
        alert = {
            "severity": "HIGH",
            "verdict": "PORT_SCAN",
            "src_ip": "172.16.0.4",
            "dst_ip": "192.168.1.105",
            "dst_port": 80,
            "confidence": 0.85,
            "occurrence_count": 11,
            "reason": "Horizontal probe",
        }
        success = notifier.notify(alert)
        assert success is True
        mock_urlopen.assert_called_once()


class TestEndToEndPcapStoragePipeline:
    """End-to-end integration test reading demo_capture.pcap into SQLite via AlertManager."""

    def test_demo_capture_e2e_storage(self, tmp_path: Path) -> None:
        pcap_path = get_path("samples_dir") / "demo_capture.pcap"
        assert pcap_path.exists(), f"Missing required PCAP sample: {pcap_path}"

        # 1. Capture & Flow Aggregation
        builder = FlowBuilder(flow_timeout=120.0, idle_timeout=15.0)
        capture_engine = PacketCaptureEngine(flow_builder=builder)
        flow_records = capture_engine.read_pcap(pcap_path)
        assert len(flow_records) == 69

        # 2. Hybrid Detection Engine
        hybrid = HybridDetectionEngine()
        verdicts = hybrid.evaluate_flows(flow_records)
        raw_alerts = [v for v in verdicts if v.is_alert and v.verdict != "BENIGN"]
        assert len(raw_alerts) == 36

        # 3. Traffic & Bottleneck Analysis
        bottlenecks = detect_bottlenecks(flow_records)
        rolling_df = bottlenecks.get("rolling_windows", pd.DataFrame())

        # 4. Storage & Alert Manager
        db_file = tmp_path / "e2e_telemetry.db"
        with TelemetryDatabase(db_path=db_file) as db:
            mgr = AlertManager(db=db, cooldown_seconds=60.0, session_id="test_pcap_e2e")

            inserted_flows = db.insert_flows(verdicts, raw_flows=flow_records, session_id="test_pcap_e2e")
            assert inserted_flows == 69

            alert_summary = mgr.process_verdicts(verdicts)
            assert alert_summary["raw_alerts_in"] == 36
            assert alert_summary["alerts_emitted"] == 3
            assert alert_summary["alerts_suppressed"] == 33

            inserted_stats = db.insert_stats(rolling_df, findings=bottlenecks.get("findings", []), session_id="test_pcap_e2e")
            assert inserted_stats >= 1

            # 5. Database Schema & Row Verification
            db_summary = db.get_db_summary(session_id="test_pcap_e2e")
            assert db_summary["total_flows"] == 69
            assert db_summary["total_alerts"] == 3
            assert db_summary["total_stats_windows"] >= 1

            df_alerts = db.query_alerts(session_id="test_pcap_e2e")
            assert len(df_alerts) == 3

            # Verify specific collapsed incidents
            syn_flood_row = df_alerts[df_alerts["verdict"] == "SYN_FLOOD_DOS"].iloc[0]
            assert syn_flood_row["occurrence_count"] == 21
            assert syn_flood_row["severity"] == "CRITICAL"

            port_scan_row = df_alerts[df_alerts["verdict"] == "PORT_SCAN"].iloc[0]
            assert port_scan_row["occurrence_count"] == 11
            assert port_scan_row["severity"] == "HIGH"
