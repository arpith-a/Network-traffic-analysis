"""
tests/test_demo.py
------------------
Automated test suite verifying the one-command live demo orchestrator
(scripts/run_demo.py) introduced in Post-MVP Phase 14.

Validates:
1. CLI execution with --no-browser flag exits with code 0.
2. Replay into temporary SQLite database persists flows, alerts, and rolling stats.
3. Generated HTML, PDF, and CSV reports exist, are non-empty, and PDF contains valid header.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from nta.storage.database import TelemetryDatabase

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_run_demo_cli_execution(tmp_path: Path) -> None:
    """Verify scripts/run_demo.py runs end-to-end with --no-browser in isolated directories."""
    script_path = PROJECT_ROOT / "scripts" / "run_demo.py"
    assert script_path.exists(), f"Demo orchestrator missing at {script_path}"

    pcap_path = PROJECT_ROOT / "data" / "samples" / "lab_simulation.pcap"
    if not pcap_path.exists():
        # Fall back to demo_capture.pcap if lab_simulation.pcap is not present
        pcap_path = PROJECT_ROOT / "data" / "samples" / "demo_capture.pcap"
    assert pcap_path.exists(), f"Demo PCAP not found: {pcap_path}"

    test_db = tmp_path / "demo_test.db"
    test_reports = tmp_path / "reports"

    cmd = [
        sys.executable,
        str(script_path),
        "--pcap",
        str(pcap_path),
        "--db-path",
        str(test_db),
        "--report-dir",
        str(test_reports),
        "--no-browser",
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode == 0, f"Demo runner failed (exit {result.returncode}):\n{result.stderr}\n{result.stdout}"

    # Verify SQLite persistence
    assert test_db.exists(), "SQLite database was not created"
    with TelemetryDatabase(db_path=test_db) as db:
        summary = db.get_db_summary()
        assert summary["total_flows"] > 0, "No flows recorded in demo database"
        assert summary["total_alerts"] > 0, "No alerts recorded in demo database"
        assert len(summary["distinct_sessions"]) > 0, "No active sessions tracked in database"

    # Verify generated report artifacts
    html_path = test_reports / "live_demo_report.html"
    pdf_path = test_reports / "live_demo_report.pdf"
    csv_path = test_reports / "live_demo_alerts.csv"

    assert html_path.exists(), f"HTML report missing: {html_path}"
    assert html_path.stat().st_size > 1000, "HTML report is suspiciously small"

    assert pdf_path.exists(), f"PDF report missing: {pdf_path}"
    assert pdf_path.stat().st_size > 1000, "PDF report is suspiciously small"
    # Verify PDF magic bytes
    with open(pdf_path, "rb") as f:
        header = f.read(5)
    assert header == b"%PDF-", f"Invalid PDF header: {header}"

    assert csv_path.exists(), f"CSV report missing: {csv_path}"
    assert csv_path.stat().st_size > 10, "CSV report is empty"
