"""
src/nta/reports/generator.py
----------------------------
Zero-new-dependency report generation engine for the Network Traffic Analyzer (NTA).

Generates:
1. Self-contained, printable HTML5 reports with embedded Base64 Matplotlib charts,
   executive KPI cards, bottleneck findings, deduplicated threat incidents,
   and 4-model performance benchmarks.
2. Multi-page landscape PDF reports (5 structured pages) generated strictly via
   `matplotlib.backends.backend_pdf.PdfPages` with zero external dependencies (no WeasyPrint/Cairo).
3. Clean CSV exports for alerts and telemetry flows.
4. Convenience builders for CSV, PCAP, and SQLite sources.
"""

from __future__ import annotations

import base64
import datetime
import html
import io
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

# Matplotlib headless backend setup
os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd

from nta.analysis.bottlenecks import BottleneckFinding, detect_bottlenecks
from nta.analysis.traffic import analyze_traffic
from nta.dashboard.helpers import (
    create_alert_timeline_figure,
    create_attack_distribution_figure,
    create_jitter_threshold_figure,
    create_packet_size_figure,
    create_protocol_pie_figure,
    create_utilization_threshold_figure,
    format_bytes,
    load_all_model_benchmarks,
    load_sqlite_telemetry,
    run_pcap_hybrid_pipeline,
)
from nta.data.loader import read_csv_robust
from nta.logger import get_logger
from nta.models.inference import predict_flows

logger = get_logger("nta.reports.generator")


# =============================================================================
# 1. Base Utilities & Converters
# =============================================================================

def _get_val(obj: Any, key: str, default: Any = None) -> Any:
    """Safely get an attribute or dictionary key from an object."""
    if hasattr(obj, key):
        val = getattr(obj, key)
        return val if val is not None else default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return default


def figure_to_base64_png(fig: plt.Figure, dpi: int = 120, as_data_uri: bool = True) -> str:
    """
    Render a Matplotlib Figure to a PNG byte buffer and encode as Base64.
    Safely closes the figure afterwards to release memory.

    Args:
        fig: matplotlib Figure object.
        dpi: Dots-per-inch rendering resolution.
        as_data_uri: If True, prefixes with 'data:image/png;base64,'.

    Returns:
        Base64 encoded string or Data URI string.
    """
    buf = io.BytesIO()
    try:
        fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
        buf.seek(0)
        b64_str = base64.b64encode(buf.getvalue()).decode("utf-8")
        if as_data_uri:
            return f"data:image/png;base64,{b64_str}"
        return b64_str
    finally:
        plt.close(fig)
        buf.close()


def normalize_report_payload(
    title: str = "Network Traffic Analysis & Intrusion Detection Report",
    source_label: str = "Unknown Source",
    mode: str = "CSV Batch Analysis",
    kpis: Optional[Dict[str, Any]] = None,
    alerts_df: Optional[pd.DataFrame] = None,
    verdicts_df: Optional[pd.DataFrame] = None,
    bottlenecks_result: Optional[Dict[str, Any]] = None,
    traffic_analysis: Optional[Dict[str, Any]] = None,
    model_benchmarks_df: Optional[pd.DataFrame] = None,
    session_id: Optional[str] = None,
    generated_at: Optional[str] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """
    Normalize and validate the unified payload dictionary required for HTML and PDF reports.
    Provides robust fallbacks for all missing or empty sections.
    """
    if source_label == "Unknown Source" and "source" in kwargs:
        source_label = str(kwargs["source"])
    if alerts_df is None and "alerts" in kwargs:
        alerts_df = kwargs["alerts"]
    if verdicts_df is None and "verdicts" in kwargs:
        verdicts_df = kwargs["verdicts"]
    if bottlenecks_result is None and "bottlenecks" in kwargs:
        bottlenecks_result = kwargs["bottlenecks"]
    if model_benchmarks_df is None and "benchmarks" in kwargs:
        model_benchmarks_df = kwargs["benchmarks"]

    if generated_at is None:
        generated_at = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    default_kpis = {
        "total_flows": 0,
        "attack_flows": 0,
        "benign_flows": 0,
        "critical_high_count": 0,
        "total_bytes": 0.0,
        "peak_bandwidth_bps": 0.0,
        "avg_utilization_pct": 0.0,
        "avg_jitter_ms": 0.0,
        "total_retransmissions": 0,
    }
    if kpis:
        default_kpis.update(kpis)

    safe_alerts_df = alerts_df.copy() if alerts_df is not None else pd.DataFrame()
    safe_verdicts_df = verdicts_df.copy() if verdicts_df is not None else pd.DataFrame()

    safe_bottlenecks = {
        "findings": [],
        "rolling_windows": pd.DataFrame(),
        "packet_size_distribution": pd.DataFrame(),
        "summary": {},
    }
    if bottlenecks_result:
        safe_bottlenecks.update(bottlenecks_result)

    safe_traffic = {
        "protocols": pd.DataFrame(),
        "top_talkers": {},
        "summary": {},
    }
    if traffic_analysis:
        safe_traffic.update(traffic_analysis)

    if model_benchmarks_df is None:
        try:
            safe_benchmarks_df = load_all_model_benchmarks()
        except Exception as e:
            logger.warning("Could not load default model benchmarks: %s", e)
            safe_benchmarks_df = pd.DataFrame()
    else:
        safe_benchmarks_df = model_benchmarks_df.copy()

    return {
        "title": title,
        "source_label": source_label,
        "mode": mode,
        "session_id": session_id,
        "generated_at": generated_at,
        "kpis": default_kpis,
        "alerts_df": safe_alerts_df,
        "verdicts_df": safe_verdicts_df,
        "bottlenecks_result": safe_bottlenecks,
        "traffic_analysis": safe_traffic,
        "model_benchmarks_df": safe_benchmarks_df,
    }


# =============================================================================
# 2. HTML Report Generator
# =============================================================================

def generate_html_report(
    payload: Dict[str, Any],
    output_path: Optional[Union[Path, str]] = None,
) -> str:
    """
    Generate a self-contained, publication-ready, printable HTML5 report.

    Features:
    - Zero external CSS/JS dependencies (fully self-contained).
    - Dynamic XSS escaping (`html.escape`) on all user-supplied and traffic strings.
    - Embedded Base64 Matplotlib charts (Protocol Donut, Packet Size, Utilization, Jitter, Attack Breakdown, Alert Timeline).
    - Executive KPI card grid.
    - Structured bottleneck findings table and incident audit log.
    - Consolidated 4-Model evaluation matrix.

    Args:
        payload: Normalized report dictionary from `normalize_report_payload`.
        output_path: Optional file path to persist HTML.

    Returns:
        HTML report content as string.
    """
    norm = normalize_report_payload(**payload) if "kpis" not in payload else payload

    title = html.escape(str(norm.get("title", "Network Traffic Analysis & IDS Report")))
    mode = html.escape(str(norm.get("mode", "Batch Analysis")))
    source_label = html.escape(str(norm.get("source_label", "Unknown")))
    session_id = html.escape(str(norm.get("session_id") or "N/A"))
    gen_time = html.escape(str(norm.get("generated_at", "")))

    kpis = norm.get("kpis", {})
    tot_flows = int(kpis.get("total_flows", 0))
    atk_flows = int(kpis.get("attack_flows", 0))
    ben_flows = int(kpis.get("benign_flows", 0))
    crit_high = int(kpis.get("critical_high_count", 0))
    tot_bytes = float(kpis.get("total_bytes", 0.0))
    peak_bps = float(kpis.get("peak_bandwidth_bps", 0.0))
    avg_util = float(kpis.get("avg_utilization_pct", 0.0))
    avg_jitter = float(kpis.get("avg_jitter_ms", 0.0))
    tot_retx = int(kpis.get("total_retransmissions", 0))

    atk_pct = (atk_flows / tot_flows * 100.0) if tot_flows > 0 else 0.0
    ben_pct = (ben_flows / tot_flows * 100.0) if tot_flows > 0 else 0.0

    traffic_analysis = norm.get("traffic_analysis", {})
    protocols_df = traffic_analysis.get("protocols", pd.DataFrame())

    bottlenecks = norm.get("bottlenecks_result", {})
    pkt_dist_df = bottlenecks.get("packet_size_distribution", pd.DataFrame())
    rolling_df = bottlenecks.get("rolling_windows", pd.DataFrame())
    findings = bottlenecks.get("findings", [])

    alerts_df = norm.get("alerts_df", pd.DataFrame())
    verdicts_df = norm.get("verdicts_df", pd.DataFrame())
    if verdicts_df.empty and not alerts_df.empty:
        verdicts_df = alerts_df

    benchmarks_df = norm.get("model_benchmarks_df", pd.DataFrame())

    # Pre-render embedded Matplotlib Base64 charts
    fig_proto = create_protocol_pie_figure(protocols_df)
    b64_proto = figure_to_base64_png(fig_proto)

    fig_pkt = create_packet_size_figure(pkt_dist_df)
    b64_pkt = figure_to_base64_png(fig_pkt)

    fig_util = create_utilization_threshold_figure(rolling_df, threshold_pct=70.0)
    b64_util = figure_to_base64_png(fig_util)

    fig_jit = create_jitter_threshold_figure(rolling_df, threshold_ms=50.0)
    b64_jit = figure_to_base64_png(fig_jit)

    threat_feed = verdicts_df if not verdicts_df.empty else alerts_df
    fig_atk = create_attack_distribution_figure(threat_feed)
    b64_atk = figure_to_base64_png(fig_atk)

    fig_time = create_alert_timeline_figure(threat_feed)
    b64_time = figure_to_base64_png(fig_time)

    # Build Bottleneck Findings HTML
    if findings:
        findings_rows = []
        for f in findings:
            itype = html.escape(str(_get_val(f, "indicator_type", "UNKNOWN")))
            sev = str(_get_val(f, "severity", "LOW")).upper()
            mval = float(_get_val(f, "metric_value", 0.0))
            thresh = float(_get_val(f, "threshold", 0.0))
            entity = html.escape(str(_get_val(f, "entity", "link")))
            desc = html.escape(str(_get_val(f, "description", "")))

            badge_cls = f"badge-{sev.lower()}" if sev in ["CRITICAL", "HIGH", "MEDIUM", "LOW"] else "badge-low"
            findings_rows.append(f"""
                <tr>
                    <td><strong>{itype}</strong></td>
                    <td><span class="badge {badge_cls}">{html.escape(sev)}</span></td>
                    <td>{mval:,.2f}</td>
                    <td>{thresh:,.2f}</td>
                    <td><code>{entity}</code></td>
                    <td>{desc}</td>
                </tr>
            """)
        bottlenecks_html = f"""
            <table class="report-table">
                <thead>
                    <tr>
                        <th>Indicator Type</th>
                        <th>Severity</th>
                        <th>Observed Metric</th>
                        <th>Threshold</th>
                        <th>Entity</th>
                        <th>Diagnostic Details</th>
                    </tr>
                </thead>
                <tbody>
                    {''.join(findings_rows)}
                </tbody>
            </table>
        """
    else:
        bottlenecks_html = """
            <div class="banner banner-success">
                <strong>Nominal Network Operations:</strong> No bandwidth congestion, excessive packet jitter, or TCP transport degradations detected.
            </div>
        """

    # Build Security Alerts HTML Table (Top 50)
    display_alerts = alerts_df if not alerts_df.empty else (verdicts_df[verdicts_df.get("verdict", "") != "BENIGN"] if "verdict" in verdicts_df.columns else pd.DataFrame())
    if not display_alerts.empty:
        alert_rows = []
        for _, row in display_alerts.head(50).iterrows():
            ts_val = html.escape(str(row.get("timestamp") or row.get("detected_at") or row.get("first_seen") or "N/A"))
            v_val = html.escape(str(row.get("verdict", "UNKNOWN")))
            sev_val = str(row.get("severity", "LOW")).upper()
            badge_cls = f"badge-{sev_val.lower()}" if sev_val in ["CRITICAL", "HIGH", "MEDIUM", "LOW"] else "badge-low"
            conf = float(row.get("confidence", 0.0))

            src_ip = html.escape(str(row.get("src_ip", "0.0.0.0")))
            dst_ip = html.escape(str(row.get("dst_ip", "0.0.0.0")))
            src_p = html.escape(str(row.get("src_port"))) if pd.notna(row.get("src_port")) else ""
            dst_p = html.escape(str(row.get("dst_port"))) if pd.notna(row.get("dst_port")) else ""
            src_str = f"{src_ip}:{src_p}" if src_p else src_ip
            dst_str = f"{dst_ip}:{dst_p}" if dst_p else dst_ip

            srcs_trig = html.escape(str(row.get("sources_triggered") or row.get("reasons") or "N/A"))

            alert_rows.append(f"""
                <tr>
                    <td><small>{ts_val}</small></td>
                    <td><strong>{v_val}</strong></td>
                    <td><span class="badge {badge_cls}">{html.escape(sev_val)}</span></td>
                    <td>{conf:.2f}</td>
                    <td><code>{src_str} &rarr; {dst_str}</code></td>
                    <td><small>{srcs_trig}</small></td>
                </tr>
            """)
        alerts_table_html = f"""
            <table class="report-table">
                <thead>
                    <tr>
                        <th>Timestamp</th>
                        <th>Verdict</th>
                        <th>Severity</th>
                        <th>Confidence</th>
                        <th>Flow (Source &rarr; Destination)</th>
                        <th>Triggered Sources / Diagnostics</th>
                    </tr>
                </thead>
                <tbody>
                    {''.join(alert_rows)}
                </tbody>
            </table>
        """
    else:
        alerts_table_html = """
            <div class="banner banner-success">
                <strong>Clean Security Status:</strong> Zero threat incidents detected. All monitored network flows classified as BENIGN.
            </div>
        """

    # Build Master 4-Model Benchmarks HTML Table
    if not benchmarks_df.empty:
        bench_rows = []
        for _, b_row in benchmarks_df.iterrows():
            m_name = html.escape(str(b_row.get("Model Name", "")))
            feats = html.escape(str(b_row.get("Features", "")))
            paradigm = html.escape(str(b_row.get("Paradigm", "")))
            acc = f"{float(b_row.get('Accuracy (%)', 0.0)):.2f}%"
            prec = f"{float(b_row.get('Precision (%)', 0.0)):.2f}%"
            rec = f"{float(b_row.get('Recall (%)', 0.0)):.2f}%"
            f1 = f"{float(b_row.get('F1 Score', 0.0)):.4f}"
            roc = f"{float(b_row.get('ROC-AUC', 0.0)):.4f}"
            role = html.escape(str(b_row.get("Deployment Role", "")))

            bench_rows.append(f"""
                <tr>
                    <td><strong>{m_name}</strong></td>
                    <td>{feats}</td>
                    <td>{paradigm}</td>
                    <td>{acc}</td>
                    <td>{prec}</td>
                    <td>{rec}</td>
                    <td><strong>{f1}</strong></td>
                    <td>{roc}</td>
                    <td><small>{role}</small></td>
                </tr>
            """)
        benchmarks_html = f"""
            <table class="report-table">
                <thead>
                    <tr>
                        <th>Model Name</th>
                        <th>Features</th>
                        <th>Paradigm</th>
                        <th>Accuracy</th>
                        <th>Precision</th>
                        <th>Recall</th>
                        <th>F1 Score</th>
                        <th>ROC-AUC</th>
                        <th>Deployment Role</th>
                    </tr>
                </thead>
                <tbody>
                    {''.join(bench_rows)}
                </tbody>
            </table>
        """
    else:
        benchmarks_html = "<p><em>Benchmark data currently unavailable.</em></p>"

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{title}</title>
    <style>
        :root {{
            --primary: #1a365d;
            --primary-accent: #2b6cb0;
            --text-main: #2d3748;
            --text-muted: #718096;
            --bg-page: #f7fafc;
            --bg-card: #ffffff;
            --border-color: #e2e8f0;
            --danger: #c53030;
            --warning: #dd6b20;
            --info: #3182ce;
            --success: #38a169;
        }}
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
            background-color: var(--bg-page);
            color: var(--text-main);
            line-height: 1.5;
            padding: 24px;
        }}
        .report-container {{
            max-width: 1200px;
            margin: 0 auto;
            background: var(--bg-card);
            border-radius: 8px;
            box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
            padding: 36px;
        }}
        .header {{
            border-bottom: 2px solid var(--border-color);
            padding-bottom: 20px;
            margin-bottom: 24px;
        }}
        .header h1 {{
            color: var(--primary);
            font-size: 24px;
            font-weight: 700;
            margin-bottom: 6px;
        }}
        .header .subtitle {{
            color: var(--primary-accent);
            font-size: 14px;
            font-weight: 600;
            margin-bottom: 12px;
        }}
        .meta-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 12px;
            font-size: 13px;
            color: var(--text-muted);
            background: #edf2f7;
            padding: 10px 16px;
            border-radius: 6px;
        }}
        .meta-grid strong {{ color: var(--text-main); }}
        
        .section-title {{
            font-size: 18px;
            font-weight: 700;
            color: var(--primary);
            margin: 32px 0 16px 0;
            padding-bottom: 6px;
            border-bottom: 1px solid var(--border-color);
        }}
        
        /* KPI Cards Grid */
        .kpi-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
            gap: 14px;
            margin-bottom: 28px;
        }}
        .kpi-card {{
            background: #ffffff;
            border: 1px solid var(--border-color);
            border-radius: 6px;
            padding: 14px;
            text-align: center;
            box-shadow: 0 1px 3px rgba(0,0,0,0.05);
        }}
        .kpi-value {{
            font-size: 20px;
            font-weight: 700;
            color: var(--primary-accent);
            margin-bottom: 4px;
        }}
        .kpi-label {{
            font-size: 11px;
            font-weight: 600;
            color: var(--text-muted);
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }}
        
        /* Chart Grid */
        .chart-grid {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 20px;
            margin-bottom: 28px;
        }}
        .chart-box {{
            background: #ffffff;
            border: 1px solid var(--border-color);
            border-radius: 6px;
            padding: 12px;
            text-align: center;
        }}
        .chart-box img {{
            max-width: 100%;
            height: auto;
            border-radius: 4px;
        }}
        
        /* Tables */
        .report-table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 12.5px;
            margin: 12px 0 24px 0;
        }}
        .report-table th {{
            background-color: #ebf8ff;
            color: var(--primary);
            text-align: left;
            padding: 9px 12px;
            border-bottom: 2px solid #bee3f8;
            font-weight: 700;
        }}
        .report-table td {{
            padding: 8px 12px;
            border-bottom: 1px solid var(--border-color);
        }}
        .report-table tr:hover {{
            background-color: #f7fafc;
        }}
        
        /* Badges & Banners */
        .badge {{
            display: inline-block;
            padding: 2px 7px;
            border-radius: 4px;
            font-size: 10px;
            font-weight: 700;
            letter-spacing: 0.5px;
        }}
        .badge-critical {{ background: #fed7d7; color: #9b2c2c; }}
        .badge-high {{ background: #feebc8; color: #c05621; }}
        .badge-medium {{ background: #fefcbf; color: #b7791f; }}
        .badge-low {{ background: #bee3f8; color: #2b6cb0; }}
        .badge-benign {{ background: #c6f6d5; color: #22543d; }}
        
        .banner {{
            padding: 14px 18px;
            border-radius: 6px;
            font-size: 13.5px;
            margin: 14px 0;
        }}
        .banner-success {{
            background: #f0fff4;
            border: 1px solid #9ae6b4;
            color: #22543d;
        }}
        
        .footer {{
            margin-top: 36px;
            padding-top: 16px;
            border-top: 1px solid var(--border-color);
            display: flex;
            justify-content: space-between;
            font-size: 11px;
            color: var(--text-muted);
        }}
        
        @media print {{
            body {{ background: #fff; padding: 0; }}
            .report-container {{ box-shadow: none; padding: 0; }}
            .chart-grid {{ page-break-inside: avoid; }}
            .report-table {{ page-break-inside: avoid; }}
        }}
    </style>
</head>
<body>
    <div class="report-container">
        <!-- Header -->
        <div class="header">
            <h1>{title}</h1>
            <div class="subtitle">Autonomous Network Telemetry, Anomaly Detection & Incident Diagnostics</div>
            <div class="meta-grid">
                <div><strong>Analysis Mode:</strong> {mode}</div>
                <div><strong>Source:</strong> {source_label}</div>
                <div><strong>Session ID:</strong> {session_id}</div>
                <div><strong>Generated:</strong> {gen_time}</div>
            </div>
        </div>

        <!-- Section 1: Executive KPI Grid -->
        <h2 class="section-title">1. Executive Telemetry Summary</h2>
        <div class="kpi-grid">
            <div class="kpi-card">
                <div class="kpi-value">{tot_flows:,}</div>
                <div class="kpi-label">Total Ingested Flows</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-value" style="color: var(--danger);">{atk_flows:,}</div>
                <div class="kpi-label">Detected Attacks ({atk_pct:.1f}%)</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-value" style="color: var(--success);">{ben_flows:,}</div>
                <div class="kpi-label">Normal / Benign ({ben_pct:.1f}%)</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-value" style="color: var(--warning);">{crit_high:,}</div>
                <div class="kpi-label">Critical / High Incidents</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-value">{format_bytes(tot_bytes)}</div>
                <div class="kpi-label">Total Data Volume</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-value">{format_bytes(peak_bps)}/s</div>
                <div class="kpi-label">Peak Bandwidth</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-value">{avg_util:.1f}%</div>
                <div class="kpi-label">Avg Utilization</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-value">{avg_jitter:.2f} ms</div>
                <div class="kpi-label">Avg Packet Jitter</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-value">{tot_retx:,}</div>
                <div class="kpi-label">TCP Retransmissions</div>
            </div>
        </div>

        <!-- Section 2: Traffic & Capacity Analysis -->
        <h2 class="section-title">2. Traffic Composition & Packet Size Distribution</h2>
        <div class="chart-grid">
            <div class="chart-box">
                <img src="{b64_proto}" alt="Protocol Distribution">
            </div>
            <div class="chart-box">
                <img src="{b64_pkt}" alt="Packet Size Distribution">
            </div>
        </div>

        <!-- Section 3: Performance & Bottleneck Analysis -->
        <h2 class="section-title">3. Link Utilization & Bottleneck Findings</h2>
        <div class="chart-grid">
            <div class="chart-box">
                <img src="{b64_util}" alt="Link Utilization Timeline">
            </div>
            <div class="chart-box">
                <img src="{b64_jit}" alt="Packet Jitter Timeline">
            </div>
        </div>
        {bottlenecks_html}

        <!-- Section 4: Security Incidents & Threat Log -->
        <h2 class="section-title">4. Security Threats & Incident Audit Log</h2>
        <div class="chart-grid">
            <div class="chart-box">
                <img src="{b64_atk}" alt="Threat Verdict Breakdown">
            </div>
            <div class="chart-box">
                <img src="{b64_time}" alt="Alert Timeline">
            </div>
        </div>
        {alerts_table_html}

        <!-- Section 5: Machine Learning Benchmarks -->
        <h2 class="section-title">5. Production Machine Learning Benchmarks</h2>
        {benchmarks_html}

        <!-- Footer -->
        <div class="footer">
            <div>Intelligent Network Traffic Analysis & Intrusion Detection System (NTA & IDS)</div>
            <div>Post-MVP Milestone 10 • Generated {gen_time}</div>
        </div>
    </div>
</body>
</html>
"""

    if output_path is not None:
        out = Path(output_path).resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(html_content, encoding="utf-8")
        logger.info("Saved HTML report (%d bytes) to %s", len(html_content), out)

    return html_content


# =============================================================================
# 3. PDF Report Generator (Pure Matplotlib PdfPages - Zero New Dependencies)
# =============================================================================

def _style_pdf_table(
    table: Any,
    col_widths: Optional[List[float]] = None,
    header_color: str = "#2b6cb0",
    row_even_color: str = "#ffffff",
    row_odd_color: str = "#f7fafc",
    font_size: float = 8.0,
) -> None:
    """Apply professional styling, colors, and typography to a Matplotlib table."""
    table.auto_set_font_size(False)
    table.set_fontsize(font_size)
    table.scale(1.0, 1.35)

    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#cbd5e0")
        cell.set_linewidth(0.6)
        if r == 0:
            cell.set_facecolor(header_color)
            cell.get_text().set_color("white")
            cell.get_text().set_fontweight("bold")
        else:
            bg = row_even_color if r % 2 == 0 else row_odd_color
            cell.set_facecolor(bg)
            cell.get_text().set_color("#2d3748")


def generate_pdf_report(
    payload: Dict[str, Any],
    output_path: Optional[Union[Path, str]] = None,
) -> bytes:
    """
    Generate a 5-page landscape PDF report strictly using `matplotlib.backends.backend_pdf.PdfPages`.
    Zero external C/Pango/Cairo dependencies required.

    Pages:
    - Page 1: Header, Executive KPI Card Grid, and Bottleneck Findings Summary Table.
    - Page 2: Protocol Donut Chart & Packet Size Distribution Bar Chart side-by-side.
    - Page 3: Link Utilization vs 70% Threshold & Inter-Arrival Jitter vs 50ms Threshold.
    - Page 4: Threat Verdict Distribution Bar Chart & Top 15 Security Alerts Audit Table.
    - Page 5: 4-Model Master Performance Comparison Table & Architecture Findings.

    Args:
        payload: Normalized report dictionary from `normalize_report_payload`.
        output_path: Optional file path to persist PDF.

    Returns:
        Raw PDF content as bytes (starts with b'%PDF-').
    """
    norm = normalize_report_payload(**payload) if "kpis" not in payload else payload

    title = str(norm.get("title", "Network Traffic Analysis & IDS Report"))
    mode = str(norm.get("mode", "Batch Analysis"))
    source_label = str(norm.get("source_label", "Unknown"))
    session_id = str(norm.get("session_id") or "N/A")
    gen_time = str(norm.get("generated_at", ""))

    kpis = norm.get("kpis", {})
    tot_flows = int(kpis.get("total_flows", 0))
    atk_flows = int(kpis.get("attack_flows", 0))
    ben_flows = int(kpis.get("benign_flows", 0))
    crit_high = int(kpis.get("critical_high_count", 0))
    tot_bytes = float(kpis.get("total_bytes", 0.0))
    peak_bps = float(kpis.get("peak_bandwidth_bps", 0.0))
    avg_util = float(kpis.get("avg_utilization_pct", 0.0))
    avg_jitter = float(kpis.get("avg_jitter_ms", 0.0))
    tot_retx = int(kpis.get("total_retransmissions", 0))

    traffic_analysis = norm.get("traffic_analysis", {})
    protocols_df = traffic_analysis.get("protocols", pd.DataFrame())

    bottlenecks = norm.get("bottlenecks_result", {})
    pkt_dist_df = bottlenecks.get("packet_size_distribution", pd.DataFrame())
    rolling_df = bottlenecks.get("rolling_windows", pd.DataFrame())
    findings = bottlenecks.get("findings", [])

    alerts_df = norm.get("alerts_df", pd.DataFrame())
    verdicts_df = norm.get("verdicts_df", pd.DataFrame())
    benchmarks_df = norm.get("model_benchmarks_df", pd.DataFrame())

    buf = io.BytesIO()
    with PdfPages(buf) as pdf:

        # =====================================================================
        # PAGE 1: Executive KPI Cards & Bottleneck Findings Table
        # =====================================================================
        fig1 = plt.figure(figsize=(11, 8.5))
        fig1.text(0.06, 0.935, title, fontsize=16, fontweight="bold", color="#1a365d")
        fig1.text(0.06, 0.905, "Executive Performance & Security Telemetry Summary", fontsize=11, fontweight="bold", color="#2b6cb0")
        meta_str = f"Mode: {mode}  |  Source: {source_label}  |  Generated: {gen_time}"
        if session_id and session_id != "N/A":
            meta_str += f"  |  Session: {session_id}"
        fig1.text(0.06, 0.88, meta_str, fontsize=8.5, color="#4a5568")

        # Divider line
        ax_div = fig1.add_axes([0.06, 0.865, 0.88, 0.002])
        ax_div.axhline(0, color="#cbd5e0", linewidth=1.5)
        ax_div.set_axis_off()

        # Section 1 Header
        fig1.text(0.06, 0.84, "1. Executive Key Performance Indicators (KPIs)", fontsize=11, fontweight="bold", color="#1a365d")

        # KPI Cards (3x3 grid)
        ax_kpi = fig1.add_axes([0.06, 0.50, 0.88, 0.32])
        ax_kpi.set_axis_off()
        ax_kpi.set_xlim(0, 1)
        ax_kpi.set_ylim(0, 1)

        atk_pct = (atk_flows / tot_flows * 100.0) if tot_flows > 0 else 0.0
        ben_pct = (ben_flows / tot_flows * 100.0) if tot_flows > 0 else 0.0

        card_data = [
            (f"{tot_flows:,}", "Total Ingested Flows", "#1a365d"),
            (f"{atk_flows:,} ({atk_pct:.1f}%)", "Detected Attacks", "#c53030"),
            (f"{ben_flows:,} ({ben_pct:.1f}%)", "Normal / Benign", "#22543d"),
            (f"{crit_high:,}", "Critical / High Incidents", "#dd6b20"),
            (f"{format_bytes(tot_bytes)}", "Total Data Volume", "#2b6cb0"),
            (f"{format_bytes(peak_bps)}/s", "Peak Bandwidth", "#2b6cb0"),
            (f"{avg_util:.1f}%", "Avg Link Utilization", "#2b6cb0"),
            (f"{avg_jitter:.2f} ms", "Avg Inter-Arrival Jitter", "#702459"),
            (f"{tot_retx:,}", "TCP Retransmissions", "#2b6cb0"),
        ]

        card_w, card_h = 0.31, 0.28
        spacing_x, spacing_y = 0.345, 0.355
        for idx, (val_txt, lbl_txt, val_col) in enumerate(card_data):
            row = idx // 3
            col = idx % 3
            x0 = col * spacing_x
            y0 = (2 - row) * spacing_y

            rect = patches.FancyBboxPatch(
                (x0, y0), card_w, card_h,
                boxstyle="round,pad=0.015,rounding_size=0.03",
                facecolor="#f7fafc",
                edgecolor="#e2e8f0",
                linewidth=1.0,
            )
            ax_kpi.add_patch(rect)
            ax_kpi.text(x0 + card_w / 2.0, y0 + 0.16, val_txt, ha="center", va="center", fontsize=11.5, fontweight="bold", color=val_col)
            ax_kpi.text(x0 + card_w / 2.0, y0 + 0.07, lbl_txt, ha="center", va="center", fontsize=7.5, fontweight="bold", color="#718096")

        # Section 2 Header: Bottlenecks
        fig1.text(0.06, 0.46, "2. Network Bottlenecks & Capacity Degradation Findings", fontsize=11, fontweight="bold", color="#1a365d")

        ax_tbl1 = fig1.add_axes([0.06, 0.08, 0.88, 0.36])
        ax_tbl1.set_axis_off()

        if findings:
            b_headers = ["Indicator Type", "Severity", "Metric", "Threshold", "Entity", "Diagnostic Description"]
            b_cells = []
            for f in findings[:7]:
                itype = str(_get_val(f, "indicator_type", ""))
                sev = str(_get_val(f, "severity", "")).upper()
                mval = float(_get_val(f, "metric_value", 0.0))
                thresh = float(_get_val(f, "threshold", 0.0))
                entity = str(_get_val(f, "entity", ""))
                desc = str(_get_val(f, "description", ""))
                if len(desc) > 55:
                    desc = desc[:52] + "..."
                b_cells.append([itype, sev, f"{mval:,.1f}", f"{thresh:,.1f}", entity, desc])

            t1 = ax_tbl1.table(cellText=b_cells, colLabels=b_headers, colWidths=[0.24, 0.10, 0.10, 0.10, 0.14, 0.32], loc="upper center")
            _style_pdf_table(t1, header_color="#2b6cb0", font_size=8.0)
        else:
            rect = patches.FancyBboxPatch(
                (0.02, 0.50), 0.96, 0.35,
                boxstyle="round,pad=0.02,rounding_size=0.03",
                facecolor="#f0fff4",
                edgecolor="#9ae6b4",
                linewidth=1.0,
            )
            ax_tbl1.add_patch(rect)
            ax_tbl1.set_xlim(0, 1)
            ax_tbl1.set_ylim(0, 1)
            ax_tbl1.text(0.5, 0.68, "Nominal Network Status: No bottlenecks, excessive jitter, or TCP retransmissions flagged.", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#22543d")

        fig1.text(0.06, 0.03, "Page 1 of 5 — Executive Summary & Telemetry KPIs", fontsize=8, color="#718096")
        fig1.text(0.72, 0.03, "Intelligent Network Traffic Analyzer & IDS", fontsize=8, color="#718096")
        pdf.savefig(fig1, dpi=150)
        plt.close(fig1)

        # =====================================================================
        # PAGE 2: Protocol Donut Chart & Packet Size Distribution
        # =====================================================================
        fig2 = plt.figure(figsize=(11, 8.5))
        fig2.text(0.06, 0.935, "Traffic Composition & Packet Size Distribution (Phase 5/6)", fontsize=16, fontweight="bold", color="#1a365d")
        fig2.text(0.06, 0.905, "Breakdown of Transport Protocols and Frame Size Categories across Monitored Network Flows", fontsize=10, color="#4a5568")

        ax_div2 = fig2.add_axes([0.06, 0.885, 0.88, 0.002])
        ax_div2.axhline(0, color="#cbd5e0", linewidth=1.5)
        ax_div2.set_axis_off()

        # Left: Protocol Pie / Donut
        ax_pie = fig2.add_axes([0.06, 0.12, 0.42, 0.72])
        p_col = "Protocol" if "Protocol" in protocols_df.columns else ("proto_name" if "proto_name" in protocols_df.columns else None)
        c_col = "flow_count" if "flow_count" in protocols_df.columns else ("count" if "count" in protocols_df.columns else None)

        if p_col and c_col and not protocols_df.empty:
            valid_p = protocols_df[protocols_df[c_col] > 0]
            if not valid_p.empty:
                labels = [str(x) for x in valid_p[p_col]]
                values = valid_p[c_col].to_numpy()
                colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
                wedges, texts, autotexts = ax_pie.pie(
                    values, labels=labels, autopct="%1.1f%%", startangle=140,
                    colors=colors[:len(labels)], pctdistance=0.75,
                    wedgeprops=dict(width=0.45, edgecolor="white", linewidth=2),
                )
                for at in autotexts:
                    at.set_fontsize(8.5)
                    at.set_fontweight("bold")
                ax_pie.set_title("Transport Protocol Distribution", fontsize=11, fontweight="bold", pad=12)
            else:
                ax_pie.text(0.5, 0.5, "No protocol traffic recorded", ha="center", va="center")
                ax_pie.set_axis_off()
        else:
            ax_pie.text(0.5, 0.5, "No protocol data available", ha="center", va="center")
            ax_pie.set_axis_off()

        # Right: Packet Size Distribution
        ax_pkt = fig2.add_axes([0.52, 0.12, 0.42, 0.72])
        b_col = "size_bucket" if "size_bucket" in pkt_dist_df.columns else None
        cnt_col = "flow_count" if "flow_count" in pkt_dist_df.columns else None

        if b_col and cnt_col and not pkt_dist_df.empty:
            buckets = [str(b).split(" (")[0] for b in pkt_dist_df[b_col]]
            counts = pkt_dist_df[cnt_col].to_numpy()
            total_pkt_cnt = np.sum(counts)
            x_pos = np.arange(len(buckets))
            bars = ax_pkt.bar(x_pos, counts, color="#1f77b4", alpha=0.85, width=0.6)
            ax_pkt.set_title("Packet Size Distribution (Phase 6)", fontsize=11, fontweight="bold", pad=10)
            ax_pkt.set_ylabel("Flow Count", fontsize=9.5)
            ax_pkt.set_xticks(x_pos)
            ax_pkt.set_xticklabels(buckets, rotation=25, ha="right", fontsize=8.0)
            ax_pkt.grid(axis="y", linestyle="--", alpha=0.5)
            max_c = max(counts) if len(counts) > 0 else 1
            for bar, cnt in zip(bars, counts):
                if cnt > 0:
                    pct_str = f" ({cnt/total_pkt_cnt*100:.1f}%)" if total_pkt_cnt > 0 else ""
                    ax_pkt.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        cnt + (max_c * 0.02),
                        f"{int(cnt):,}{pct_str}",
                        ha="center", va="bottom", fontsize=7.5, fontweight="bold",
                    )
        else:
            ax_pkt.text(0.5, 0.5, "No packet size distribution available", ha="center", va="center")
            ax_pkt.set_axis_off()

        fig2.text(0.06, 0.03, "Page 2 of 5 — Traffic Composition & Frame Sizing", fontsize=8, color="#718096")
        fig2.text(0.72, 0.03, "Intelligent Network Traffic Analyzer & IDS", fontsize=8, color="#718096")
        pdf.savefig(fig2, dpi=150)
        plt.close(fig2)

        # =====================================================================
        # PAGE 3: Link Utilization & Inter-Arrival Jitter vs Thresholds
        # =====================================================================
        fig3 = plt.figure(figsize=(11, 8.5))
        fig3.text(0.06, 0.935, "Network Performance & Capacity Bottlenecks (Phase 6)", fontsize=16, fontweight="bold", color="#1a365d")
        fig3.text(0.06, 0.905, "Rolling-Window Link Utilization (70% Threshold) and Packet Inter-Arrival Jitter (50ms Threshold)", fontsize=10, color="#4a5568")

        ax_div3 = fig3.add_axes([0.06, 0.885, 0.88, 0.002])
        ax_div3.axhline(0, color="#cbd5e0", linewidth=1.5)
        ax_div3.set_axis_off()

        # Top: Utilization timeline
        ax_util = fig3.add_axes([0.08, 0.54, 0.86, 0.32])
        if "utilization_pct" in rolling_df.columns and not rolling_df.empty:
            utils = rolling_df["utilization_pct"].to_numpy()
            x = np.arange(len(utils))
            threshold_pct = 70.0
            ax_util.plot(x, utils, color="#1f77b4", linewidth=2.0, marker="o", markersize=4, label="Observed Utilization (%)")
            ax_util.axhline(threshold_pct, color="#d62728", linestyle="--", linewidth=1.8, label="Bottleneck Threshold (70.0%)")
            ax_util.fill_between(x, utils, threshold_pct, where=(utils >= threshold_pct), color="#d62728", alpha=0.30, interpolate=True)
            ax_util.set_title("Link Bandwidth Utilization vs Capacity Threshold", fontsize=11, fontweight="bold", pad=8)
            ax_util.set_ylabel("Utilization (%)", fontsize=9.0)
            ax_util.set_ylim(0, max(100.0, float(np.max(utils)) * 1.15 if len(utils) > 0 else 100.0))
            ax_util.grid(axis="y", linestyle="--", alpha=0.5)
            ax_util.legend(loc="upper right", frameon=True, fontsize=8.0)
            ax_util.set_xticks(x)
            step = max(1, len(x) // 10)
            ax_util.set_xticklabels([f"W{i+1}" if i % step == 0 else "" for i in range(len(x))], fontsize=7.5)
        else:
            ax_util.text(0.5, 0.5, "No rolling window link utilization data recorded", ha="center", va="center")
            ax_util.set_axis_off()

        # Bottom: Jitter timeline
        ax_jit = fig3.add_axes([0.08, 0.12, 0.86, 0.32])
        j_col = "avg_jitter_ms" if "avg_jitter_ms" in rolling_df.columns else ("jitter_ms" if "jitter_ms" in rolling_df.columns else None)
        if j_col and not rolling_df.empty:
            jitters = rolling_df[j_col].to_numpy()
            x = np.arange(len(jitters))
            threshold_ms = 50.0
            ax_jit.plot(x, jitters, color="#9467bd", linewidth=2.0, marker="s", markersize=4, label="Average Jitter (ms)")
            ax_jit.axhline(threshold_ms, color="#d62728", linestyle="--", linewidth=1.8, label="Jitter Threshold (50.0 ms)")
            ax_jit.fill_between(x, jitters, threshold_ms, where=(jitters >= threshold_ms), color="#d62728", alpha=0.30, interpolate=True)
            ax_jit.set_title("Packet Inter-Arrival Jitter vs Latency Threshold", fontsize=11, fontweight="bold", pad=8)
            ax_jit.set_ylabel("Jitter (ms)", fontsize=9.0)
            max_j = float(np.max(jitters)) if len(jitters) > 0 else 0.0
            ax_jit.set_ylim(0, max(threshold_ms * 1.3, max_j * 1.15 if max_j > 0 else 60.0))
            ax_jit.grid(axis="y", linestyle="--", alpha=0.5)
            ax_jit.legend(loc="upper right", frameon=True, fontsize=8.0)
            ax_jit.set_xticks(x)
            step = max(1, len(x) // 10)
            ax_jit.set_xticklabels([f"W{i+1}" if i % step == 0 else "" for i in range(len(x))], fontsize=7.5)
        else:
            ax_jit.text(0.5, 0.5, "No rolling window jitter data recorded", ha="center", va="center")
            ax_jit.set_axis_off()

        fig3.text(0.06, 0.03, "Page 3 of 5 — Link Performance & Capacity Degradation", fontsize=8, color="#718096")
        fig3.text(0.72, 0.03, "Intelligent Network Traffic Analyzer & IDS", fontsize=8, color="#718096")
        pdf.savefig(fig3, dpi=150)
        plt.close(fig3)

        # =====================================================================
        # PAGE 4: Threat Breakdown & Security Incidents Table
        # =====================================================================
        fig4 = plt.figure(figsize=(11, 8.5))
        fig4.text(0.06, 0.935, "Security Incidents & Threat Intelligence (Phase 7/8)", fontsize=16, fontweight="bold", color="#1a365d")
        fig4.text(0.06, 0.905, "Hybrid Engine Detection Breakdown (RF + Isolation Forest + Stateful Rules) and Incident Audit Log", fontsize=10, color="#4a5568")

        ax_div4 = fig4.add_axes([0.06, 0.885, 0.88, 0.002])
        ax_div4.axhline(0, color="#cbd5e0", linewidth=1.5)
        ax_div4.set_axis_off()

        # Top: Threat distribution horizontal bar
        ax_atk = fig4.add_axes([0.08, 0.56, 0.86, 0.29])
        v_source = verdicts_df if not verdicts_df.empty else alerts_df
        v_col = "verdict" if "verdict" in v_source.columns else ("predicted_label" if "predicted_label" in v_source.columns else None)

        if v_col and not v_source.empty:
            threats = v_source[v_source[v_col] != "BENIGN"]
            if not threats.empty:
                counts = threats[v_col].value_counts(ascending=True)
                labels = list(counts.index)
                values = counts.to_numpy()
                color_map = {
                    "SYN_FLOOD_DOS": "#d62728",
                    "PORT_SCAN": "#ff7f0e",
                    "SUSPICIOUS_CONNECTION": "#ffbb78",
                    "ML_ATTACK": "#e377c2",
                    "ANOMALY_DETECTED": "#9467bd",
                    "HYBRID_ATTACK": "#8c564b",
                }
                b_colors = [color_map.get(str(l), "#d62728") for l in labels]
                bars = ax_atk.barh(labels, values, color=b_colors, alpha=0.85, height=0.55)
                ax_atk.set_title("Threat Verdict Incident Counts", fontsize=11, fontweight="bold", pad=8)
                ax_atk.set_xlabel("Incident / Flow Count", fontsize=9.0)
                ax_atk.grid(axis="x", linestyle="--", alpha=0.5)
                max_v = max(values) if len(values) > 0 else 1
                ax_atk.set_xlim(0, max_v * 1.18)
                for bar, val in zip(bars, values):
                    ax_atk.text(val + (max_v * 0.02), bar.get_y() + bar.get_height() / 2.0, f"{int(val):,}", va="center", ha="left", fontsize=8.0, fontweight="bold")
            else:
                ax_atk.text(0.5, 0.5, "Zero threat incidents detected (All monitored flows classified as BENIGN)", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#22543d")
                ax_atk.set_axis_off()
        else:
            ax_atk.text(0.5, 0.5, "No threat verdict data available", ha="center", va="center")
            ax_atk.set_axis_off()

        # Bottom: Top 15 Alerts Table
        fig4.text(0.06, 0.51, "Incident Audit Log (Top 15 Detected Threats)", fontsize=11, fontweight="bold", color="#1a365d")
        ax_tbl4 = fig4.add_axes([0.06, 0.08, 0.88, 0.41])
        ax_tbl4.set_axis_off()

        display_sec = alerts_df if not alerts_df.empty else (verdicts_df[verdicts_df.get("verdict", "") != "BENIGN"] if "verdict" in verdicts_df.columns else pd.DataFrame())
        if not display_sec.empty:
            a_headers = ["Timestamp", "Verdict", "Severity", "Confidence", "Flow (Src -> Dst)", "Triggered Sources"]
            a_cells = []
            for _, r in display_sec.head(15).iterrows():
                ts_str = str(r.get("timestamp") or r.get("detected_at") or r.get("first_seen") or "N/A")
                if len(ts_str) > 19:
                    ts_str = ts_str[:19]
                v_str = str(r.get("verdict", "UNKNOWN"))
                sev_str = str(r.get("severity", "LOW")).upper()
                c_str = f"{float(r.get('confidence', 0.0)):.2f}"
                s_ip = str(r.get("src_ip", "0.0.0.0"))
                d_ip = str(r.get("dst_ip", "0.0.0.0"))
                flow_str = f"{s_ip} -> {d_ip}"
                if len(flow_str) > 28:
                    flow_str = flow_str[:25] + "..."
                diag = str(r.get("sources_triggered") or r.get("reasons") or "N/A")
                if len(diag) > 35:
                    diag = diag[:32] + "..."
                a_cells.append([ts_str, v_str, sev_str, c_str, flow_str, diag])

            t4 = ax_tbl4.table(cellText=a_cells, colLabels=a_headers, colWidths=[0.18, 0.18, 0.10, 0.10, 0.22, 0.22], loc="upper center")
            _style_pdf_table(t4, header_color="#c53030", font_size=7.5)
        else:
            rect = patches.FancyBboxPatch(
                (0.02, 0.50), 0.96, 0.35,
                boxstyle="round,pad=0.02,rounding_size=0.03",
                facecolor="#f0fff4",
                edgecolor="#9ae6b4",
                linewidth=1.0,
            )
            ax_tbl4.add_patch(rect)
            ax_tbl4.set_xlim(0, 1)
            ax_tbl4.set_ylim(0, 1)
            ax_tbl4.text(0.5, 0.68, "Clean Security Record: Zero security incidents recorded in this session.", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#22543d")

        fig4.text(0.06, 0.03, "Page 4 of 5 — Threat Detection & Incident Audit Log", fontsize=8, color="#718096")
        fig4.text(0.72, 0.03, "Intelligent Network Traffic Analyzer & IDS", fontsize=8, color="#718096")
        pdf.savefig(fig4, dpi=150)
        plt.close(fig4)

        # =====================================================================
        # PAGE 5: 4-Model Master Benchmark & Architecture Notes
        # =====================================================================
        fig5 = plt.figure(figsize=(11, 8.5))
        fig5.text(0.06, 0.935, "Machine Learning Model Benchmarks & Validation (Phases 3 & 4)", fontsize=16, fontweight="bold", color="#1a365d")
        fig5.text(0.06, 0.905, "Consolidated Multi-Model Comparison: Supervised Baselines, Production Pipeline & Unsupervised Anomaly Detector", fontsize=10, color="#4a5568")

        ax_div5 = fig5.add_axes([0.06, 0.885, 0.88, 0.002])
        ax_div5.axhline(0, color="#cbd5e0", linewidth=1.5)
        ax_div5.set_axis_off()

        # Master Benchmark Table
        fig5.text(0.06, 0.84, "Production & Research Model Benchmark Matrix", fontsize=11, fontweight="bold", color="#1a365d")
        ax_tbl5 = fig5.add_axes([0.06, 0.44, 0.88, 0.38])
        ax_tbl5.set_axis_off()

        if not benchmarks_df.empty:
            m_headers = ["Model Architecture", "Feats", "Paradigm", "Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC", "Deployment Role"]
            m_cells = []
            for _, r in benchmarks_df.iterrows():
                m_cells.append([
                    str(r.get("Model Name", "")),
                    str(r.get("Features", "")),
                    str(r.get("Paradigm", "")),
                    f"{float(r.get('Accuracy (%)', 0.0)):.2f}%",
                    f"{float(r.get('Precision (%)', 0.0)):.2f}%",
                    f"{float(r.get('Recall (%)', 0.0)):.2f}%",
                    f"{float(r.get('F1 Score', 0.0)):.4f}",
                    f"{float(r.get('ROC-AUC', 0.0)):.4f}",
                    str(r.get("Deployment Role", "")),
                ])
            t5 = ax_tbl5.table(cellText=m_cells, colLabels=m_headers, colWidths=[0.20, 0.06, 0.18, 0.08, 0.08, 0.08, 0.08, 0.08, 0.16], loc="upper center")
            _style_pdf_table(t5, header_color="#2b6cb0", font_size=7.5)
        else:
            ax_tbl5.text(0.5, 0.5, "Model benchmark metrics unavailable", ha="center", va="center")

        # Architectural Highlights & Findings Box
        fig5.text(0.06, 0.40, "Architectural Takeaways & Deployment Strategy", fontsize=11, fontweight="bold", color="#1a365d")
        ax_notes = fig5.add_axes([0.06, 0.08, 0.88, 0.30])
        ax_notes.set_axis_off()
        ax_notes.set_xlim(0, 1)
        ax_notes.set_ylim(0, 1)

        rect_notes = patches.FancyBboxPatch(
            (0.0, 0.0), 1.0, 1.0,
            boxstyle="round,pad=0.015,rounding_size=0.02",
            facecolor="#f7fafc",
            edgecolor="#cbd5e0",
            linewidth=1.0,
        )
        ax_notes.add_patch(rect_notes)

        notes_text = (
            "1. 20-Feature Live Contract (Phase 3): Reduces flow feature space from 70 to 20 compact, Scapy-extractable metrics\n"
            "   (packet lengths, IATs, active/idle durations, header flags) while preserving 99.05% test accuracy and 97.26% F1 score.\n"
            "   Achieves <10 microseconds per flow inference latency, enabling sustained line-rate packet evaluation.\n\n"
            "2. Unsupervised Anomaly Detection (Phase 4): Trained exclusively on benign flows from the chronological split.\n"
            "   Calibrated at target 5% validation false positive rate (threshold = 0.5530), successfully detecting zero-day probe patterns\n"
            "   and out-of-distribution network payloads without requiring supervised attack labels.\n\n"
            "3. Multi-Engine Hybrid Defense (Phase 7 & 8): Supervised Random Forest provides surgical signature classification;\n"
            "   Isolation Forest detects novel anomalies; stateful sliding-window rules catch distributed multi-port sweeps & SYN floods\n"
            "   that evade single-flow classifiers. Stateful Alert Manager collapses bursts into concise, deduplicated security incidents."
        )
        ax_notes.text(0.03, 0.88, notes_text, ha="left", va="top", fontsize=8.2, color="#2d3748", linespacing=1.4)

        fig5.text(0.06, 0.03, "Page 5 of 5 — Machine Learning Architecture & Deployment Benchmark", fontsize=8, color="#718096")
        fig5.text(0.72, 0.03, "Intelligent Network Traffic Analyzer & IDS", fontsize=8, color="#718096")
        pdf.savefig(fig5, dpi=150)
        plt.close(fig5)

    pdf_bytes = buf.getvalue()
    buf.close()

    if output_path is not None:
        out = Path(output_path).resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(pdf_bytes)
        logger.info("Saved 5-page PDF report (%d bytes) to %s", len(pdf_bytes), out)

    return pdf_bytes


# =============================================================================
# 4. CSV Report Generator
# =============================================================================

def generate_csv_report(
    alerts_or_flows_df: pd.DataFrame,
    output_path: Optional[Union[Path, str]] = None,
) -> bytes:
    """
    Export DataFrame to UTF-8 encoded CSV bytes with CSV formula injection mitigation.

    Args:
        alerts_or_flows_df: DataFrame containing alerts or flow telemetry.
        output_path: Optional file path to persist CSV.

    Returns:
        UTF-8 encoded CSV bytes.
    """
    df_export = alerts_or_flows_df.copy()

    # Mitigate CSV formula injection: prefix string cells starting with =, +, @, \t, \r, or non-numeric - with '
    def _sanitize_csv_val(val: Any) -> Any:
        if isinstance(val, str) and len(val) > 0:
            first = val[0]
            if first in ("=", "+", "@", "\t", "\r"):
                return f"'{val}"
            elif first == "-":
                try:
                    float(val)
                except ValueError:
                    return f"'{val}"
        return val

    for col in df_export.columns:
        if df_export[col].dtype == object or pd.api.types.is_string_dtype(df_export[col]):
            df_export[col] = df_export[col].map(_sanitize_csv_val)

    csv_bytes = df_export.to_csv(index=False).encode("utf-8")
    if output_path is not None:
        out = Path(output_path).resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(csv_bytes)
        logger.info("Saved CSV report (%d bytes) to %s", len(csv_bytes), out)
    return csv_bytes


# =============================================================================
# 5. Convenience Report Builders (CSV, PCAP, SQLite, Predictions)
# =============================================================================

def build_report_payload_from_predictions(
    predictions_df: pd.DataFrame,
    traffic_analysis: Optional[Dict[str, Any]] = None,
    bottlenecks_result: Optional[Dict[str, Any]] = None,
    source_label: str = "Uploaded CSV",
    mode: str = "CSV Batch Analysis",
    session_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Construct normalized report payload directly from an enriched predictions DataFrame.
    """
    if traffic_analysis is None:
        traffic_analysis = analyze_traffic(predictions_df)
    if bottlenecks_result is None:
        bottlenecks_result = detect_bottlenecks(predictions_df)

    tot_flows = len(predictions_df)
    if "pred_is_attack" in predictions_df.columns:
        atk_flows = int((predictions_df["pred_is_attack"] == 1).sum())
        ben_flows = int((predictions_df["pred_is_attack"] == 0).sum())
    elif "predicted_label" in predictions_df.columns:
        atk_flows = int((predictions_df["predicted_label"] == "ATTACK").sum())
        ben_flows = int((predictions_df["predicted_label"] == "BENIGN").sum())
    else:
        atk_flows = 0
        ben_flows = tot_flows

    crit_high = 0
    if "risk_level" in predictions_df.columns:
        crit_high = int(predictions_df["risk_level"].isin(["CRITICAL", "HIGH"]).sum())
    elif "severity" in predictions_df.columns:
        crit_high = int(predictions_df["severity"].isin(["CRITICAL", "HIGH"]).sum())

    tot_bytes = float(traffic_analysis.get("summary", {}).get("total_bytes") or 0.0)
    peak_bps = float(bottlenecks_result.get("summary", {}).get("peak_bytes_per_sec") or 0.0)
    rw = bottlenecks_result.get("rolling_windows", pd.DataFrame())
    avg_util = float(rw["utilization_pct"].mean()) if (rw is not None and not rw.empty and "utilization_pct" in rw.columns) else 0.0
    avg_jitter = float(bottlenecks_result.get("summary", {}).get("overall_avg_jitter_ms") or 0.0)
    tot_retx = int(bottlenecks_result.get("summary", {}).get("total_retransmissions") or 0)

    alerts_df = predictions_df[predictions_df["pred_is_attack"] == 1].copy() if "pred_is_attack" in predictions_df.columns else pd.DataFrame()

    kpis = {
        "total_flows": tot_flows,
        "attack_flows": atk_flows,
        "benign_flows": ben_flows,
        "critical_high_count": crit_high,
        "total_bytes": tot_bytes,
        "peak_bandwidth_bps": peak_bps,
        "avg_utilization_pct": avg_util,
        "avg_jitter_ms": avg_jitter,
        "total_retransmissions": tot_retx,
    }

    return normalize_report_payload(
        title="Network Traffic Analysis & Intrusion Detection Report",
        source_label=source_label,
        mode=mode,
        session_id=session_id,
        kpis=kpis,
        alerts_df=alerts_df,
        verdicts_df=predictions_df,
        bottlenecks_result=bottlenecks_result,
        traffic_analysis=traffic_analysis,
    )


def build_report_from_csv(
    csv_path: Union[str, Path],
    threshold: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Ingest a CSV flow dataset, run ML inference, traffic analysis, and bottleneck detection,
    and return the normalized report payload dictionary.
    """
    path_obj = Path(csv_path).resolve()
    df = read_csv_robust(path_obj)
    res = predict_flows(df, threshold=threshold)
    predictions_df = res.predictions_df if hasattr(res, "predictions_df") else res
    traffic_res = analyze_traffic(predictions_df)
    bottlenecks_res = detect_bottlenecks(predictions_df)

    return build_report_payload_from_predictions(
        predictions_df,
        traffic_analysis=traffic_res,
        bottlenecks_result=bottlenecks_res,
        source_label=path_obj.name,
        mode="CSV Batch Analysis",
    )


def build_report_from_pcap(
    pcap_path: Union[str, Path],
    rf_threshold: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Replay a PCAP capture file through the full Phase 5 -> 6 -> 7 pipeline and return
    the normalized report payload dictionary.
    """
    path_obj = Path(pcap_path).resolve()
    res = run_pcap_hybrid_pipeline(path_obj, rf_threshold=rf_threshold)

    raw_flows_df = res.get("raw_flows_df", pd.DataFrame())
    verdicts_df = res.get("verdicts_df", pd.DataFrame())
    bottleneck_result = res.get("bottleneck_result", {})
    alert_summary = res.get("alert_summary", {})
    session_id = res.get("session_id")

    traffic_res = analyze_traffic(raw_flows_df) if not raw_flows_df.empty else {}

    tot_flows = len(raw_flows_df)
    atk_flows = int((verdicts_df["verdict"] != "BENIGN").sum()) if "verdict" in verdicts_df.columns else 0
    ben_flows = tot_flows - atk_flows
    crit_high = int(verdicts_df["severity"].isin(["CRITICAL", "HIGH"]).sum()) if "severity" in verdicts_df.columns else 0
    tot_bytes = float(raw_flows_df["total_bytes"].sum()) if "total_bytes" in raw_flows_df.columns else 0.0

    peak_bps = float(bottleneck_result.get("summary", {}).get("peak_bytes_per_sec") or 0.0)
    rw = bottleneck_result.get("rolling_windows", pd.DataFrame())
    avg_util = float(rw["utilization_pct"].mean()) if (rw is not None and not rw.empty and "utilization_pct" in rw.columns) else 0.0
    avg_jitter = float(bottleneck_result.get("summary", {}).get("overall_avg_jitter_ms") or 0.0)
    tot_retx = int(bottleneck_result.get("summary", {}).get("total_retransmissions") or 0)

    alerts_list = alert_summary.get("emitted_records", [])
    alerts_df = pd.DataFrame(alerts_list) if alerts_list else (verdicts_df[verdicts_df.get("verdict", "") != "BENIGN"] if "verdict" in verdicts_df.columns else pd.DataFrame())

    kpis = {
        "total_flows": tot_flows,
        "attack_flows": atk_flows,
        "benign_flows": ben_flows,
        "critical_high_count": crit_high,
        "total_bytes": tot_bytes,
        "peak_bandwidth_bps": peak_bps,
        "avg_utilization_pct": avg_util,
        "avg_jitter_ms": avg_jitter,
        "total_retransmissions": tot_retx,
    }

    return normalize_report_payload(
        title="Network Traffic Analysis & Intrusion Detection Report",
        source_label=path_obj.name,
        mode="Offline PCAP Replay",
        session_id=session_id,
        kpis=kpis,
        alerts_df=alerts_df,
        verdicts_df=verdicts_df,
        bottlenecks_result=bottleneck_result,
        traffic_analysis=traffic_res,
    )


def build_report_from_sqlite(
    db_path: Optional[Union[str, Path]] = None,
    session_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Query telemetry and incident alerts from SQLite database, compute performance metrics,
    and return the normalized report payload dictionary.
    """
    telem = load_sqlite_telemetry(db_path=db_path, session_id=session_id)
    flows_df = telem.get("flows_df", pd.DataFrame())
    alerts_df = telem.get("alerts_df", pd.DataFrame())
    stats_df = telem.get("stats_df", pd.DataFrame())
    summary = telem.get("summary", {})

    if not flows_df.empty:
        bottlenecks_res = detect_bottlenecks(flows_df)
        traffic_res = analyze_traffic(flows_df)
    else:
        bottlenecks_res = {
            "findings": [],
            "rolling_windows": stats_df,
            "packet_size_distribution": pd.DataFrame(),
            "summary": {},
        }
        traffic_res = {}

    tot_flows = len(flows_df) if not flows_df.empty else summary.get("total_flows", 0)
    atk_flows = int((flows_df["verdict"] != "BENIGN").sum()) if ("verdict" in flows_df.columns and not flows_df.empty) else summary.get("total_alerts", 0)
    ben_flows = tot_flows - atk_flows
    crit_high = int(flows_df["severity"].isin(["CRITICAL", "HIGH"]).sum()) if ("severity" in flows_df.columns and not flows_df.empty) else 0
    tot_bytes = float(flows_df["total_bytes"].sum()) if ("total_bytes" in flows_df.columns and not flows_df.empty) else 0.0

    peak_bps = float(stats_df["bandwidth_bps"].max()) if ("bandwidth_bps" in stats_df.columns and not stats_df.empty) else 0.0
    avg_util = float(stats_df["utilization_pct"].mean()) if ("utilization_pct" in stats_df.columns and not stats_df.empty) else 0.0
    avg_jitter = float(stats_df["avg_jitter_ms"].mean()) if ("avg_jitter_ms" in stats_df.columns and not stats_df.empty) else 0.0
    tot_retx = int(stats_df["retransmissions"].sum()) if ("retransmissions" in stats_df.columns and not stats_df.empty) else 0

    kpis = {
        "total_flows": tot_flows,
        "attack_flows": atk_flows,
        "benign_flows": ben_flows,
        "critical_high_count": crit_high,
        "total_bytes": tot_bytes,
        "peak_bandwidth_bps": peak_bps,
        "avg_utilization_pct": avg_util,
        "avg_jitter_ms": avg_jitter,
        "total_retransmissions": tot_retx,
    }

    db_label = Path(telem.get("db_path", "nta_telemetry.db")).name
    return normalize_report_payload(
        title="Network Traffic Analysis & Intrusion Detection Report",
        source_label=db_label,
        mode="Live / SQLite Telemetry",
        session_id=session_id,
        kpis=kpis,
        alerts_df=alerts_df,
        verdicts_df=flows_df,
        bottlenecks_result=bottlenecks_res,
        traffic_analysis=traffic_res,
    )
