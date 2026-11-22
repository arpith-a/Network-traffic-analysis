"""
tests/test_dashboard_phase9.py
------------------------------
Automated test suite for the upgraded Phase 9 multi-section Streamlit dashboard,
new Matplotlib chart generators, multi-model benchmark matrix, PCAP hybrid pipeline,
and SQLite telemetry integration.
"""

from __future__ import annotations

import socket
from pathlib import Path
from typing import Any, Dict

import matplotlib.figure
import numpy as np
import pandas as pd
import pytest

from nta.config import get_path
from nta.dashboard.helpers import (
    create_alert_timeline_figure,
    create_attack_distribution_figure,
    create_jitter_threshold_figure,
    create_packet_size_figure,
    create_protocol_pie_figure,
    create_utilization_threshold_figure,
    load_all_model_benchmarks,
    load_sqlite_telemetry,
    run_pcap_hybrid_pipeline,
)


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


class TestPhase9ChartGenerators:
    """Test suite verifying all 6 new figure generators on populated and empty DataFrames."""

    def test_protocol_pie_figure(self) -> None:
        # 1. Populated DataFrame
        df_pop = pd.DataFrame({
            "Protocol": ["TCP", "UDP", "ICMP"],
            "flow_count": [1500, 450, 60],
            "share_pct": [74.6, 22.4, 3.0],
        })
        fig1 = create_protocol_pie_figure(df_pop)
        assert isinstance(fig1, matplotlib.figure.Figure)

        # 2. Empty DataFrame
        fig_empty = create_protocol_pie_figure(pd.DataFrame())
        assert isinstance(fig_empty, matplotlib.figure.Figure)

    def test_packet_size_figure(self) -> None:
        # 1. Populated DataFrame
        df_pop = pd.DataFrame({
            "size_bucket": [
                "0-64 B (Control/Tiny)",
                "65-256 B (Small)",
                "257-512 B (Medium)",
                "513-1024 B (Large)",
                "1025-1500 B (MTU)",
                ">1500 B (Jumbo)",
            ],
            "flow_count": [120, 45, 10, 5, 200, 2],
            "share_pct": [31.4, 11.8, 2.6, 1.3, 52.4, 0.5],
        })
        fig1 = create_packet_size_figure(df_pop)
        assert isinstance(fig1, matplotlib.figure.Figure)

        # 2. Empty DataFrame
        fig_empty = create_packet_size_figure(pd.DataFrame())
        assert isinstance(fig_empty, matplotlib.figure.Figure)

    def test_utilization_threshold_figure(self) -> None:
        # 1. Populated DataFrame
        df_pop = pd.DataFrame({
            "window_start": ["2026-11-22T10:00:00", "2026-11-22T10:00:05", "2026-11-22T10:00:10"],
            "utilization_pct": [45.2, 82.5, 61.0],
        })
        fig1 = create_utilization_threshold_figure(df_pop, threshold_pct=70.0)
        assert isinstance(fig1, matplotlib.figure.Figure)

        # 2. Empty DataFrame
        fig_empty = create_utilization_threshold_figure(pd.DataFrame())
        assert isinstance(fig_empty, matplotlib.figure.Figure)

    def test_jitter_threshold_figure(self) -> None:
        # 1. Populated DataFrame
        df_pop = pd.DataFrame({
            "window_start": ["2026-11-22T10:00:00", "2026-11-22T10:00:05", "2026-11-22T10:00:10"],
            "avg_jitter_ms": [12.4, 58.7, 34.2],
        })
        fig1 = create_jitter_threshold_figure(df_pop, threshold_ms=50.0)
        assert isinstance(fig1, matplotlib.figure.Figure)

        # 2. Empty DataFrame
        fig_empty = create_jitter_threshold_figure(pd.DataFrame())
        assert isinstance(fig_empty, matplotlib.figure.Figure)

    def test_alert_timeline_figure(self) -> None:
        # 1. Populated DataFrame
        df_pop = pd.DataFrame({
            "timestamp": [
                "2026-11-22T10:00:01",
                "2026-11-22T10:00:02",
                "2026-11-22T10:00:03",
                "2026-11-22T10:00:04",
            ],
            "severity": ["CRITICAL", "HIGH", "CRITICAL", "MEDIUM"],
            "is_alert": [1, 1, 1, 1],
            "verdict": ["SYN_FLOOD_DOS", "PORT_SCAN", "SYN_FLOOD_DOS", "SUSPICIOUS_CONNECTION"],
        })
        fig1 = create_alert_timeline_figure(df_pop)
        assert isinstance(fig1, matplotlib.figure.Figure)

        # 2. Empty DataFrame
        fig_empty = create_alert_timeline_figure(pd.DataFrame())
        assert isinstance(fig_empty, matplotlib.figure.Figure)

    def test_attack_distribution_figure(self) -> None:
        # 1. Populated DataFrame
        df_pop = pd.DataFrame({
            "verdict": [
                "SYN_FLOOD_DOS",
                "SYN_FLOOD_DOS",
                "PORT_SCAN",
                "SUSPICIOUS_CONNECTION",
                "BENIGN",
            ]
        })
        fig1 = create_attack_distribution_figure(df_pop)
        assert isinstance(fig1, matplotlib.figure.Figure)

        # 2. Empty DataFrame
        fig_empty = create_attack_distribution_figure(pd.DataFrame())
        assert isinstance(fig_empty, matplotlib.figure.Figure)


class TestModelBenchmarksAdapter:
    """Test suite verifying load_all_model_benchmarks extracts all 4 project models."""

    def test_load_all_model_benchmarks(self) -> None:
        bench_df = load_all_model_benchmarks()
        assert isinstance(bench_df, pd.DataFrame)
        assert len(bench_df) == 4

        model_names = bench_df["Model Name"].tolist()
        assert any("Decision Tree Baseline" in m for m in model_names)
        assert any("Full Random Forest" in m for m in model_names)
        assert any("Live Random Forest" in m for m in model_names)
        assert any("Live Isolation Forest" in m for m in model_names)

        # Check expected numeric metric columns exist
        numeric_cols = ["Accuracy (%)", "Precision (%)", "Recall (%)", "F1 Score", "ROC-AUC", "PR-AUC", "FPR (%)"]
        for col in numeric_cols:
            assert col in bench_df.columns
            assert (bench_df[col] >= 0.0).all()


class TestPcapAndSqliteAdapters:
    """Test suite verifying run_pcap_hybrid_pipeline and load_sqlite_telemetry adapters."""

    def test_run_pcap_hybrid_pipeline_and_sqlite(self, tmp_path: Path) -> None:
        demo_pcap = get_path("samples_dir") / "demo_capture.pcap"
        assert demo_pcap.exists(), "demo_capture.pcap must exist"

        test_db = tmp_path / "dashboard_test_telemetry.db"

        # Execute hybrid pipeline with persistence to tmp SQLite DB
        res = run_pcap_hybrid_pipeline(
            pcap_path_or_bytes=demo_pcap,
            rf_threshold=0.50,
            iforest_mode="f1_optimal",
            save_to_db=True,
            db_path=test_db,
            session_id="test_dashboard_pcap",
        )

        assert res["capture_stats"]["flow_count"] == 69
        assert len(res["raw_flows_df"]) == 69
        assert len(res["verdicts_df"]) == 69
        assert res["alert_summary"]["raw_alerts_in"] == 36
        assert res["alert_summary"]["alerts_emitted"] == 3
        assert "rolling_windows" in res["bottleneck_result"]

        # Verify load_sqlite_telemetry returns matching data
        telem = load_sqlite_telemetry(db_path=test_db, session_id="test_dashboard_pcap")
        assert telem["exists"] is True
        assert len(telem["flows_df"]) == 69
        assert len(telem["alerts_df"]) == 3
        assert telem["summary"]["total_flows"] == 69
        assert telem["summary"]["total_alerts"] == 3

    def test_load_sqlite_telemetry_nonexistent_path(self, tmp_path: Path) -> None:
        fake_db = tmp_path / "nonexistent_subfolder" / "fake.db"
        telem = load_sqlite_telemetry(db_path=fake_db)
        assert telem["exists"] is False
        assert telem["flows_df"].empty
        assert telem["alerts_df"].empty
        assert telem["summary"]["total_flows"] == 0


class TestStreamlitAppTestPhase9:
    """Headless integration test verifying all 6 tabs and workspace mode switching via AppTest."""

    def test_streamlit_app_phase9_multitab(self) -> None:
        if not _is_loopback_available():
            pytest.skip("Loopback socket connection unavailable in current sandbox.")

        from streamlit.testing.v1 import AppTest

        app_path = (Path(__file__).resolve().parent.parent / "src" / "nta" / "dashboard" / "app.py").resolve()
        at = AppTest.from_file(app_path, default_timeout=60)
        at.run(timeout=60)

        # Zero unhandled exceptions in default CSV mode
        assert not at.exception, f"AppTest encountered unhandled exception: {at.exception}"

        # Verify 6 tabs rendered in Phase 9 mode
        assert len(at.tabs) == 6, f"Expected 6 Phase 9 tabs, found {len(at.tabs)}"

        # Verify top metrics in default CSV mode
        metric_labels = [m.label for m in at.metric]
        assert "Total Ingested Flows" in metric_labels
        assert "Detected Attacks" in metric_labels
        assert "Normal / Benign" in metric_labels
        assert "High-Risk Flows" in metric_labels
        assert "Total Data Volume" in metric_labels

        # Test switching workspace mode to 'PCAP Replay & Hybrid IDS'
        at.sidebar.selectbox[0].select("PCAP Replay & Hybrid IDS").run()
        assert not at.exception, f"Switch to PCAP Replay mode threw exception: {at.exception}"
        assert len(at.tabs) == 6

        # Test switching workspace mode to 'Live Capture & SQLite Monitor'
        at.sidebar.selectbox[0].select("Live Capture & SQLite Monitor").run()
        assert not at.exception, f"Switch to Live Capture mode threw exception: {at.exception}"
        assert len(at.tabs) == 6
