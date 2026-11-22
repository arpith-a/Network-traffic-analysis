"""
src/nta/reports/__init__.py
--------------------------
Automated report generation package for the Network Traffic Analyzer (NTA).
Supports printable HTML5 reports, multi-page landscape PDF reports, and CSV exports.
"""

from __future__ import annotations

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

__all__ = [
    "figure_to_base64_png",
    "normalize_report_payload",
    "generate_html_report",
    "generate_pdf_report",
    "generate_csv_report",
    "build_report_from_csv",
    "build_report_from_pcap",
    "build_report_from_sqlite",
    "build_report_payload_from_predictions",
]
