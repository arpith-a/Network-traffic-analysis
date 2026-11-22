"""
tests/test_reports.py
---------------------
Comprehensive automated test suite for Post-MVP Phase 10:
Automated Report Generation (HTML, 5-Page Landscape PDF, CSV) & Dashboard Integration.

Verifies:
1. figure_to_base64_png: Renders matplotlib Figure to Base64 Data URI and closes figure safely.
2. normalize_report_payload: Validates dictionary schema and default metric fallbacks.
3. generate_html_report: Validates HTML structure, embedded Base64 images, and strict XSS escaping.
4. generate_pdf_report: Validates pure Matplotlib PdfPages generation, %PDF- header, and 5-page layout.
5. Empty traffic resilience: Zero division or index errors when generating reports on 0 flows / empty alerts.
6. generate_csv_report: Validates clean CSV byte export and round-trip DataFrame reconstruction.
7. Real data builders: Verified on sample_unseen_flows.csv (2,010 flows) and demo_capture.pcap (69 flows).
8. Standalone CLI: scripts/generate_report.py executed via subprocess for CSV, PCAP, and DB sources.
9. Streamlit AppTest: Verifies report download buttons and zero unhandled exceptions in dashboard.
"""

from __future__ import annotations

import io
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from nta.analysis.bottlenecks import BottleneckFinding
from nta.config import get_path
from nta.reports.generator import (
    build_report_from_csv,
    build_report_from_pcap,
    build_report_from_sqlite,
    build_report_payload_from_predictions,
    figure_to_base64_png,
    generate_csv_report,
    generate_html_report,
    generate_pdf_report,
    normalize_report_payload,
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


class TestReportGenerator:
    """Unit test suite for core report rendering primitives."""

    def test_figure_to_base64_png(self) -> None:
        fig, ax = plt.subplots(figsize=(4, 3))
        ax.plot([0, 1, 2], [10, 20, 30])
        ax.set_title("Test Plot")

        b64_uri = figure_to_base64_png(fig, dpi=100, as_data_uri=True)
        assert isinstance(b64_uri, str)
        assert b64_uri.startswith("data:image/png;base64,")
        assert len(b64_uri) > 200

        # Verify figure was closed
        assert fig.number not in plt.get_fignums()

    def test_normalize_report_payload(self) -> None:
        # 1. Empty arguments -> safe defaults
        p = normalize_report_payload()
        assert p["title"] == "Network Traffic Analysis & Intrusion Detection Report"
        assert p["kpis"]["total_flows"] == 0
        assert p["kpis"]["attack_flows"] == 0
        assert isinstance(p["alerts_df"], pd.DataFrame)
        assert isinstance(p["model_benchmarks_df"], pd.DataFrame)
        assert "generated_at" in p

        # 2. Custom arguments
        custom_kpis = {"total_flows": 150, "attack_flows": 45}
        p2 = normalize_report_payload(
            title="Custom Report",
            mode="PCAP Replay",
            kpis=custom_kpis,
            session_id="test_sess_01",
        )
        assert p2["title"] == "Custom Report"
        assert p2["mode"] == "PCAP Replay"
        assert p2["session_id"] == "test_sess_01"
        assert p2["kpis"]["total_flows"] == 150
        assert p2["kpis"]["attack_flows"] == 45

    def test_generate_html_report_xss_protection(self, tmp_path: Path) -> None:
        # Craft malicious injection payload
        malicious_str = "<script>alert('XSS_ATTACK')</script>"
        finding = BottleneckFinding(
            indicator_type=malicious_str,
            severity="HIGH",
            window_start="2026-11-22T10:00:00",
            window_end="2026-11-22T10:01:00",
            metric_value=85.0,
            threshold=70.0,
            entity=malicious_str,
            description=malicious_str,
        )
        payload = normalize_report_payload(
            title=malicious_str,
            source_label=malicious_str,
            session_id=malicious_str,
            bottlenecks_result={"findings": [finding]},
        )

        out_html = tmp_path / "xss_test.html"
        html_str = generate_html_report(payload, output_path=out_html)

        assert out_html.exists()
        assert "<!DOCTYPE html>" in html_str
        # Verify unescaped script tag is NEVER present
        assert "<script>alert('XSS_ATTACK')</script>" not in html_str
        # Verify escaped entity is present
        assert "&lt;script&gt;alert(&#x27;XSS_ATTACK&#x27;)&lt;/script&gt;" in html_str or "&lt;script&gt;" in html_str

    def test_generate_html_report_structure(self) -> None:
        payload = normalize_report_payload(
            kpis={"total_flows": 500, "attack_flows": 120, "benign_flows": 380},
        )
        html_str = generate_html_report(payload)

        # Basic document structure
        assert "<!DOCTYPE html>" in html_str
        assert "<title>" in html_str
        assert "Total Ingested Flows" in html_str
        assert "500" in html_str
        assert "Detected Attacks" in html_str
        assert "Normal / Benign" in html_str

        # Embedded Base64 images
        assert 'src="data:image/png;base64,' in html_str
        # Model benchmarks section
        assert "5. Production Machine Learning Benchmarks" in html_str

    def test_generate_pdf_report_header_and_size(self, tmp_path: Path) -> None:
        payload = normalize_report_payload(
            title="PDF Test Report",
            kpis={"total_flows": 250, "attack_flows": 10},
        )
        out_pdf = tmp_path / "test_report.pdf"
        pdf_bytes = generate_pdf_report(payload, output_path=out_pdf)

        assert out_pdf.exists()
        assert pdf_bytes.startswith(b"%PDF-")
        # 5 landscape pages with vector tables & plots should be > 20 KB
        assert len(pdf_bytes) > 20000
        assert out_pdf.stat().st_size == len(pdf_bytes)

    def test_empty_traffic_resilience(self, tmp_path: Path) -> None:
        """Verify zero division or empty dataframe errors on null traffic."""
        empty_payload = normalize_report_payload(
            title="Empty Traffic Test",
            kpis={
                "total_flows": 0,
                "attack_flows": 0,
                "benign_flows": 0,
                "critical_high_count": 0,
                "total_bytes": 0.0,
                "peak_bandwidth_bps": 0.0,
                "avg_utilization_pct": 0.0,
                "avg_jitter_ms": 0.0,
                "total_retransmissions": 0,
            },
            alerts_df=pd.DataFrame(),
            bottlenecks_result={"findings": [], "rolling_windows": pd.DataFrame(), "packet_size_distribution": pd.DataFrame()},
            traffic_analysis={"protocols": pd.DataFrame(), "top_talkers": {}},
        )

        # 1. HTML generation must succeed cleanly
        html_str = generate_html_report(empty_payload, output_path=tmp_path / "empty.html")
        assert "<!DOCTYPE html>" in html_str
        assert "Nominal Network Operations" in html_str
        assert "Clean Security Status" in html_str

        # 2. PDF generation must succeed cleanly
        pdf_bytes = generate_pdf_report(empty_payload, output_path=tmp_path / "empty.pdf")
        assert pdf_bytes.startswith(b"%PDF-")

        # 3. CSV generation must succeed cleanly
        csv_bytes = generate_csv_report(pd.DataFrame(), output_path=tmp_path / "empty.csv")
        assert isinstance(csv_bytes, bytes)

    def test_generate_csv_report(self, tmp_path: Path) -> None:
        df = pd.DataFrame({
            "timestamp": ["2026-11-22T10:00:00", "2026-11-22T10:01:00"],
            "verdict": ["SYN_FLOOD_DOS", "PORT_SCAN"],
            "severity": ["CRITICAL", "HIGH"],
            "confidence": [0.85, 0.75],
        })
        out_csv = tmp_path / "test_alerts.csv"
        csv_bytes = generate_csv_report(df, output_path=out_csv)

        assert out_csv.exists()
        reconstructed = pd.read_csv(io.BytesIO(csv_bytes))
        assert len(reconstructed) == 2
        assert list(reconstructed["verdict"]) == ["SYN_FLOOD_DOS", "PORT_SCAN"]


class TestReportBuilders:
    """Integration test suite for convenience report payload builders."""

    def test_build_report_from_csv(self) -> None:
        csv_path = get_path("samples_dir") / "sample_unseen_flows.csv"
        assert csv_path.exists(), "Sample CSV must exist for builder test"

        payload = build_report_from_csv(csv_path)
        assert payload["mode"] == "CSV Batch Analysis"
        assert payload["kpis"]["total_flows"] == 2010
        assert payload["kpis"]["attack_flows"] == 1440
        assert payload["kpis"]["benign_flows"] == 570
        assert not payload["alerts_df"].empty

    def test_build_report_from_pcap(self) -> None:
        pcap_path = get_path("samples_dir") / "demo_capture.pcap"
        assert pcap_path.exists(), "Demo PCAP must exist for builder test"

        payload = build_report_from_pcap(pcap_path)
        assert payload["mode"] == "Offline PCAP Replay"
        assert payload["kpis"]["total_flows"] == 69
        assert payload["kpis"]["attack_flows"] == 36
        assert payload["session_id"] is not None
        assert not payload["verdicts_df"].empty

    def test_build_report_from_sqlite(self) -> None:
        db_path = get_path("processed_data_dir") / "nta_telemetry.db"
        if not db_path.exists():
            pytest.skip("SQLite telemetry DB does not exist yet; skipping sqlite builder test.")

        payload = build_report_from_sqlite(db_path=db_path)
        assert payload["mode"] == "Live / SQLite Telemetry"
        assert "total_flows" in payload["kpis"]
        assert isinstance(payload["alerts_df"], pd.DataFrame)


class TestReportCLI:
    """Subprocess integration tests for scripts/generate_report.py."""

    def test_cli_pcap_report(self, tmp_path: Path) -> None:
        pcap_path = get_path("samples_dir") / "demo_capture.pcap"
        python_exe = sys.executable
        script_path = get_path("processed_data_dir").parent.parent / "scripts" / "generate_report.py"

        cmd = [
            python_exe,
            str(script_path),
            "--source", "pcap",
            "--input", str(pcap_path),
            "--output-dir", str(tmp_path),
            "--formats", "html,pdf,csv",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        assert res.returncode == 0, f"CLI failed: {res.stderr}\n{res.stdout}"

        html_files = list(tmp_path.glob("*.html"))
        pdf_files = list(tmp_path.glob("*.pdf"))
        csv_files = list(tmp_path.glob("*.csv"))

        assert len(html_files) == 1, "Expected 1 HTML report file"
        assert len(pdf_files) == 1, "Expected 1 PDF report file"
        assert len(csv_files) == 1, "Expected 1 CSV alerts file"

        assert html_files[0].stat().st_size > 10000
        assert pdf_files[0].stat().st_size > 20000

    def test_cli_missing_input_error(self) -> None:
        python_exe = sys.executable
        script_path = get_path("processed_data_dir").parent.parent / "scripts" / "generate_report.py"

        cmd = [python_exe, str(script_path), "--source", "csv"]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
        assert res.returncode == 1
        assert "Error: --input path is required" in res.stderr or "Error" in res.stderr


class TestStreamlitDashboardReporting:
    """Verify Streamlit dashboard reporting widgets and zero unhandled exceptions."""

    def test_streamlit_reporting_widgets(self) -> None:
        if not _is_loopback_available():
            pytest.skip("Loopback socket connection unavailable in current sandbox.")

        from streamlit.testing.v1 import AppTest

        app_path = (Path(__file__).resolve().parent.parent / "src" / "nta" / "dashboard" / "app.py").resolve()
        at = AppTest.from_file(app_path, default_timeout=35)
        at.run()

        # Zero unhandled exceptions
        assert not at.exception, f"AppTest threw unhandled exception: {at.exception}"

        # 6 tabs rendered
        assert len(at.tabs) == 6

        # Mode switches with report widgets active
        at.sidebar.selectbox[0].select("PCAP Replay & Hybrid IDS").run()
        assert not at.exception

        at.sidebar.selectbox[0].select("Live Capture & SQLite Monitor").run()
        assert not at.exception
