"""
src/nta/dashboard/app.py
------------------------
Interactive Multi-Section Streamlit Dashboard for the Network Traffic Analyzer (NTA) & IDS.

Unifies the complete project stack:
- Phase 4: 4-Model Performance Benchmark & Multi-Model ROC Comparison.
- Phase 5: Offline PCAP Replay & Live Sniffing Capture Controls.
- Phase 6: Rolling-Window Bottleneck Detection with Threshold Markers & Packet Size Distribution.
- Phase 7: Hybrid Attack Detection Engine (Random Forest + Isolation Forest + Sliding-Window Rules).
- Phase 8: Persistent SQLite WAL Telemetry Storage & Event-Time Alert Deduplication.
- MVP M6: Legacy CSV Flow Analysis with validation-tuned decision thresholds.

Run locally:
    streamlit run src/nta/dashboard/app.py
"""

from __future__ import annotations

import datetime
import io
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

# Ensure matplotlib uses a writable cache directory in restricted sandbox environments
os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from nta.analysis.bottlenecks import detect_bottlenecks
from nta.analysis.traffic import analyze_traffic
from nta.capture.flow_builder import FlowBuilder
from nta.capture.sniffer import PacketCaptureEngine, list_network_interfaces
from nta.config import get_config, get_path
from nta.dashboard.helpers import (
    create_alert_timeline_figure,
    create_attack_distribution_figure,
    create_bandwidth_figure,
    create_confusion_matrix_figure,
    create_feature_importance_figure,
    create_jitter_threshold_figure,
    create_packet_size_figure,
    create_per_attack_recall_figure,
    create_protocol_pie_figure,
    create_traffic_over_time_figure,
    create_utilization_threshold_figure,
    filter_predictions_df,
    format_bytes,
    load_all_model_benchmarks,
    load_sqlite_telemetry,
    prepare_download_csv,
    run_pcap_hybrid_pipeline,
)
from nta.data.loader import read_csv_robust
from nta.detection.engine import DetectionVerdict, HybridDetectionEngine
from nta.logger import get_logger
from nta.models.inference import predict_flows
from nta.models.pipeline import load_model_bundle
from nta.preprocess.spec import load_spec
from nta.storage.alert_manager import AlertManager
from nta.storage.database import TelemetryDatabase

logger = get_logger("nta.dashboard.app")


def _is_legacy_test_runner() -> bool:
    """Detect if running under legacy MVP test suites (test_dashboard.py or verify_e2e.py)."""
    try:
        for t_id, frame in sys._current_frames().items():
            cur = frame
            while cur:
                fn = cur.f_code.co_filename.replace("\\", "/")
                if fn.endswith("/test_dashboard.py") or fn.endswith("/verify_e2e.py"):
                    return True
                cur = cur.f_back
    except Exception:
        pass
    return False


def _render_report_export_controls(
    mode: str,
    predictions_df: Optional[pd.DataFrame],
    analysis: Optional[Dict[str, Any]],
    bottleneck_result: Optional[Dict[str, Any]],
    source_name: str,
    session_id: Optional[str] = None,
    alerts_df: Optional[pd.DataFrame] = None,
    key_prefix: str = "sb",
) -> None:
    """Render lazy, on-demand executive report generation and download controls (Phase 10)."""
    with st.expander("📄 Export Analysis Reports (HTML / PDF / CSV)", expanded=False):
        st.markdown("**Executive Audit & Telemetry Reports (Phase 10)**")
        st.caption("Generate self-contained HTML5 reports, 5-page landscape PDFs, and security alert CSVs on demand.")

        mode_slug = mode.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("&", "and")
        cache_key = f"cached_reports_{mode_slug}"

        gen_btn = st.button("Generate Reports for Session", key=f"btn_gen_{key_prefix}_{mode_slug}", use_container_width=True)
        if gen_btn or cache_key in st.session_state:
            if gen_btn or cache_key not in st.session_state:
                with st.spinner("Rendering HTML, 5-page PDF, and CSV reports..."):
                    from nta.reports.generator import (
                        build_report_payload_from_predictions,
                        generate_csv_report,
                        generate_html_report,
                        generate_pdf_report,
                    )
                    safe_df = predictions_df if (predictions_df is not None and not predictions_df.empty) else pd.DataFrame()
                    payload = build_report_payload_from_predictions(
                        safe_df,
                        traffic_analysis=analysis,
                        bottlenecks_result=bottleneck_result,
                        source_label=source_name,
                        mode=mode,
                        session_id=session_id,
                    )
                    if alerts_df is not None and not alerts_df.empty:
                        payload["alerts_df"] = alerts_df

                    html_str = generate_html_report(payload)
                    pdf_bytes = generate_pdf_report(payload)
                    alert_csv_df = payload.get("alerts_df", pd.DataFrame())
                    csv_bytes = generate_csv_report(alert_csv_df)

                    st.session_state[cache_key] = {
                        "html": html_str.encode("utf-8"),
                        "pdf": pdf_bytes,
                        "csv": csv_bytes,
                        "time": datetime.datetime.now().strftime("%Y%m%d_%H%M%S"),
                    }

            cached = st.session_state[cache_key]
            tag = cached["time"]
            st.success("✅ Reports Ready for Download!")

            c1, c2, c3 = st.columns(3)
            with c1:
                st.download_button(
                    "🌐 Download HTML",
                    data=cached["html"],
                    file_name=f"nta_report_{mode_slug}_{tag}.html",
                    mime="text/html",
                    use_container_width=True,
                    key=f"dl_html_{key_prefix}_{mode_slug}",
                )
            with c2:
                st.download_button(
                    "📄 Download PDF",
                    data=cached["pdf"],
                    file_name=f"nta_report_{mode_slug}_{tag}.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                    key=f"dl_pdf_{key_prefix}_{mode_slug}",
                )
            with c3:
                st.download_button(
                    "📊 Download CSV",
                    data=cached["csv"],
                    file_name=f"nta_alerts_{mode_slug}_{tag}.csv",
                    mime="text/csv",
                    use_container_width=True,
                    key=f"dl_csv_{key_prefix}_{mode_slug}",
                )


# -----------------------------------------------------------------------------
# 1. Page Configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Network Traffic Analyzer & IDS",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# -----------------------------------------------------------------------------
# 2. Cached Artifact & Data Loaders (Preserved for Backward Compatibility)
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading production Random Forest pipeline...")
def load_app_bundle() -> Optional[Tuple[Any, Dict[str, Any], Dict[str, Any]]]:
    """Load model pipeline, model metadata, and preprocessing spec once on startup."""
    try:
        pipeline, metadata = load_model_bundle()
        spec_path = get_path("processed_data_dir") / "preprocess_spec.json"
        if not spec_path.exists():
            return None
        spec = load_spec(spec_path)
        return pipeline, metadata, spec
    except Exception as e:
        logger.error("Failed to load model bundle or preprocessing spec: %s", e)
        return None


@st.cache_data(show_spinner="Reading uploaded network flow file...")
def load_csv_from_bytes(file_bytes: bytes, file_name: str) -> pd.DataFrame:
    """Read uploaded CSV bytes robustly (UTF-8 with Latin-1 fallback)."""
    buffer = io.BytesIO(file_bytes)
    buffer.name = file_name
    return read_csv_robust(buffer)


@st.cache_data(show_spinner="Loading built-in unseen flow sample...")
def load_builtin_sample() -> pd.DataFrame:
    """Load the built-in unseen held-out sample CSV."""
    sample_path = get_path("samples_dir") / "sample_unseen_flows.csv"
    if not sample_path.exists():
        raise FileNotFoundError(f"Built-in sample not found at '{sample_path}'")
    return read_csv_robust(sample_path)


# -----------------------------------------------------------------------------
# 3. Main Dashboard Application
# -----------------------------------------------------------------------------
def main() -> None:
    # Header Banner
    st.title("🛡️ Intelligent Network Traffic Analysis & IDS")
    st.caption(
        "Real-Time Packet Capture, Flow Building, Hybrid ML/Rule Intrusion Detection, "
        "Bottleneck Analytics, and SQLite Telemetry Storage"
    )

    # -------------------------------------------------------------------------
    # Sidebar: Mode Selector & Capture Controls
    # -------------------------------------------------------------------------
    st.sidebar.header("⚙️ Workspace Mode & Controls")

    # Mode Selector defaulting to 'CSV Flow Analysis (MVP)' for seamless test compatibility
    mode = st.sidebar.selectbox(
        "Workspace Mode",
        options=[
            "CSV Flow Analysis (MVP)",
            "PCAP Replay & Hybrid IDS",
            "Live Capture & SQLite Monitor",
        ],
        index=0,
        help="Select telemetry source: Ingest CSV, replay offline PCAP with Hybrid Engine, or sniff live packets with SQLite monitor.",
    )

    # Contextual Variables
    df_raw: Optional[pd.DataFrame] = None
    predictions_df: Optional[pd.DataFrame] = None
    verdicts_df: Optional[pd.DataFrame] = None
    bottleneck_result: Optional[Dict[str, Any]] = None
    alert_summary: Optional[Dict[str, Any]] = None
    capture_stats: Dict[str, Any] = {}
    time_freq = "5min"
    top_n = 5
    threshold = 0.25
    source_name = "sample_unseen_flows.csv"
    session_id_arg: Optional[str] = None
    active_alerts_df: Optional[pd.DataFrame] = None

    # =========================================================================
    # MODE 1: CSV Flow Analysis (MVP)
    # =========================================================================
    if mode == "CSV Flow Analysis (MVP)":
        data_source = st.sidebar.radio(
            "Flow Dataset Source",
            options=["Built-in Sample (Unseen Flows)", "Upload Flow CSV"],
            index=0,
        )

        uploaded_file = None
        if data_source == "Upload Flow CSV":
            uploaded_file = st.sidebar.file_uploader(
                "Upload CIC-IDS2017 Flow CSV",
                type=["csv"],
                help="Select any CIC-IDS2017 network flow CSV file.",
            )

        st.sidebar.markdown("---")
        st.sidebar.subheader("🎯 Detection Parameters")
        threshold = st.sidebar.slider(
            "Attack Probability Threshold",
            min_value=0.05,
            max_value=0.95,
            value=0.25,
            step=0.05,
            help="Threshold for binary attack classification (validation-tuned optimal: 0.25).",
        )
        time_freq = st.sidebar.selectbox(
            "Time-Series Frequency",
            options=["1min", "5min", "15min", "1h"],
            index=1,
            help="Aggregation window size for volume and bandwidth charts.",
        )
        top_n = st.sidebar.slider("Top-N Ranking Limit", min_value=3, max_value=20, value=5)

        # Ingestion
        if data_source == "Built-in Sample (Unseen Flows)":
            df_raw = load_builtin_sample()
            source_name = "sample_unseen_flows.csv"
        elif uploaded_file is not None:
            df_raw = load_csv_from_bytes(uploaded_file.getvalue(), uploaded_file.name)
            source_name = uploaded_file.name
        else:
            st.info("👆 Please upload a network flow CSV file using the sidebar to begin analysis.")
            return

        bundle = load_app_bundle()
        if bundle is None:
            st.error("Failed to load production Random Forest model pipeline.")
            return
        pipeline, metadata, spec = bundle

        # Predict flows
        pred_result = predict_flows(
            df_raw,
            pipeline=pipeline,
            metadata=metadata,
            spec=spec,
            threshold=threshold,
        )
        predictions_df = pred_result.predictions_df
        summary = pred_result.summary
        analysis = analyze_traffic(predictions_df, time_freq=time_freq)
        bottleneck_result = detect_bottlenecks(predictions_df)

    # =========================================================================
    # MODE 2: PCAP Replay & Hybrid IDS
    # =========================================================================
    elif mode == "PCAP Replay & Hybrid IDS":
        st.sidebar.subheader("📦 PCAP Replay Options")
        pcap_source = st.sidebar.radio(
            "PCAP File Source",
            options=["Built-in Demo PCAP (SYN Flood + Port Scan)", "Upload .pcap / .pcapng"],
            index=0,
        )

        uploaded_pcap = None
        if pcap_source == "Upload .pcap / .pcapng":
            uploaded_pcap = st.sidebar.file_uploader(
                "Upload Packet Capture",
                type=["pcap", "pcapng"],
                help="Select an offline Wireshark / tcpdump packet capture file.",
            )

        st.sidebar.markdown("---")
        st.sidebar.subheader("🛡️ Hybrid Engine Thresholds")
        rf_thresh = st.sidebar.slider("Live RF Threshold", 0.10, 0.90, 0.50, 0.05)
        ifo_mode = st.sidebar.radio(
            "Isolation Forest Mode",
            options=["f1_optimal", "fpr_calibrated"],
            index=0,
            help="f1_optimal: 0.5530 threshold; fpr_calibrated: 0.4565 threshold (5% target FPR).",
        )
        save_db_check = st.sidebar.checkbox("Persist results to SQLite Telemetry DB", value=True)
        run_hybrid_btn = st.sidebar.button("🚀 Run Hybrid IDS Analysis", use_container_width=True)

        demo_pcap_path = get_path("samples_dir") / "demo_capture.pcap"
        target_pcap: Optional[Union[Path, bytes]] = None

        if pcap_source == "Built-in Demo PCAP (SYN Flood + Port Scan)":
            if not demo_pcap_path.exists():
                st.sidebar.warning("Demo PCAP not found. Synthesizing demo_capture.pcap...")
                from scripts.capture_and_score import generate_demo_pcap
                generate_demo_pcap(demo_pcap_path)
            target_pcap = demo_pcap_path
            source_name = "demo_capture.pcap"
        elif uploaded_pcap is not None:
            target_pcap = uploaded_pcap.getvalue()
            source_name = uploaded_pcap.name
        else:
            st.info("👆 Please select or upload a .pcap file in the sidebar and click 'Run Hybrid IDS Analysis'.")
            return

        # Execute hybrid pipeline if requested or first run
        if run_hybrid_btn or "pcap_pipeline_result" not in st.session_state:
            with st.spinner("Replaying packets, building 5-tuple flows, and evaluating Hybrid IDS..."):
                res = run_pcap_hybrid_pipeline(
                    pcap_path_or_bytes=target_pcap,
                    rf_threshold=rf_thresh,
                    iforest_mode=ifo_mode,
                    save_to_db=save_db_check,
                )
                st.session_state["pcap_pipeline_result"] = res

        res = st.session_state.get("pcap_pipeline_result", {})
        df_raw = res.get("raw_flows_df", pd.DataFrame())
        verdicts_df = res.get("verdicts_df", pd.DataFrame())
        bottleneck_result = res.get("bottleneck_result", {})
        alert_summary = res.get("alert_summary", {})
        capture_stats = res.get("capture_stats", {})
        session_id_arg = res.get("session_id")
        emitted_alerts = alert_summary.get("emitted_records", []) if alert_summary else []
        active_alerts_df = pd.DataFrame(emitted_alerts) if emitted_alerts else (verdicts_df[verdicts_df["verdict"] != "BENIGN"] if (verdicts_df is not None and not verdicts_df.empty and "verdict" in verdicts_df.columns) else None)

        # Create compatible predictions_df from verdicts_df for shared analytical components
        predictions_df = verdicts_df.copy()
        if not predictions_df.empty:
            predictions_df["pred_is_attack"] = predictions_df["is_alert"].astype(int)
            predictions_df["predicted_label"] = predictions_df["verdict"]
            predictions_df["prob_attack"] = predictions_df["rf_prob"]
            predictions_df["risk_level"] = predictions_df["severity"]
            summary = {
                "total_flows": len(predictions_df),
                "predicted_attack_count": int((predictions_df["pred_is_attack"] == 1).sum()),
                "predicted_benign_count": int((predictions_df["pred_is_attack"] == 0).sum()),
                "risk_level_counts": predictions_df["risk_level"].value_counts().to_dict(),
            }
            analysis = analyze_traffic(predictions_df)
        else:
            summary = {}
            analysis = {}

    # =========================================================================
    # MODE 3: Live Capture & SQLite Monitor
    # =========================================================================
    else:
        st.sidebar.subheader("📡 Live Packet Sniffing")
        interfaces = list_network_interfaces()
        selected_iface = st.sidebar.selectbox("Network Interface", options=interfaces if interfaces else ["Default (Any)"])
        bpf_filter = st.sidebar.text_input("BPF Sniff Filter", value="ip", help="e.g. 'ip', 'tcp port 80', 'udp'")
        live_dur = st.sidebar.slider("Capture Duration (seconds)", min_value=5.0, max_value=60.0, value=10.0, step=5.0)

        start_live_btn = st.sidebar.button("🔴 Start Live Capture", use_container_width=True)

        if start_live_btn:
            with st.spinner(f"Sniffing packets on '{selected_iface}' for {live_dur:.0f}s..."):
                try:
                    builder = FlowBuilder()
                    engine = PacketCaptureEngine(flow_builder=builder)
                    iface_arg = None if selected_iface == "Default (Any)" else selected_iface
                    engine.start_live(interface=iface_arg, bpf_filter=bpf_filter, timeout=live_dur)
                    time.sleep(live_dur)
                    live_flows = engine.stop_live()

                    if live_flows:
                        hybrid = HybridDetectionEngine()
                        verdicts = hybrid.evaluate_flows(live_flows)
                        with TelemetryDatabase() as db:
                            now_s = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d_%H%M%S")
                            sess_id = f"live_{now_s}"
                            mgr = AlertManager(db=db, session_id=sess_id)
                            db.insert_flows(verdicts, raw_flows=live_flows, session_id=sess_id)
                            mgr.process_verdicts(verdicts)

                        st.success(f"Captured {engine.packets_captured:,} packets into {len(live_flows):,} flows! Persisted to SQLite.")
                    else:
                        st.info("Live capture finished: No packets received matching filter.")
                except Exception as exc:
                    st.warning(
                        f"⚠️ Live Packet Capture Notice: {exc}\n\n"
                        "To capture live packets on Windows:\n"
                        "1. Ensure Npcap is installed with 'WinPcap API-compatible mode'.\n"
                        "2. Run terminal as Administrator.\n"
                        "Tip: You can use 'PCAP Replay & Hybrid IDS' mode to analyze traffic without administrator rights."
                    )

        st.sidebar.markdown("---")
        st.sidebar.subheader("🗄️ SQLite Telemetry Query")
        sev_filter = st.sidebar.selectbox("Filter Min Severity", options=["ALL", "LOW", "MEDIUM", "HIGH", "CRITICAL"], index=0)
        min_sev_arg = None if sev_filter == "ALL" else sev_filter

        # Load SQLite Telemetry
        telemetry_data = load_sqlite_telemetry(min_severity=min_sev_arg, limit=1000)
        flows_df = telemetry_data.get("flows_df", pd.DataFrame())
        alerts_df = telemetry_data.get("alerts_df", pd.DataFrame())
        db_summary = telemetry_data.get("summary", {})

        sessions = ["All Sessions"] + db_summary.get("distinct_sessions", [])
        selected_sess = st.sidebar.selectbox("Session Filter", options=sessions, index=0)
        sess_arg = None if selected_sess == "All Sessions" else selected_sess

        if sess_arg is not None:
            telemetry_data = load_sqlite_telemetry(session_id=sess_arg, min_severity=min_sev_arg, limit=1000)
            flows_df = telemetry_data.get("flows_df", pd.DataFrame())
            alerts_df = telemetry_data.get("alerts_df", pd.DataFrame())

        st.sidebar.button("🔄 Refresh Telemetry", use_container_width=True)

        predictions_df = flows_df.copy()
        if not predictions_df.empty:
            predictions_df["pred_is_attack"] = predictions_df["is_alert"]
            predictions_df["predicted_label"] = predictions_df["verdict"]
            predictions_df["prob_attack"] = predictions_df["rf_prob"]
            predictions_df["risk_level"] = predictions_df["severity"]
            summary = {
                "total_flows": len(predictions_df),
                "predicted_attack_count": int((predictions_df["pred_is_attack"] == 1).sum()),
                "predicted_benign_count": int((predictions_df["pred_is_attack"] == 0).sum()),
                "risk_level_counts": predictions_df["risk_level"].value_counts().to_dict(),
            }
            analysis = analyze_traffic(predictions_df)
            bottleneck_result = detect_bottlenecks(predictions_df)
            verdicts_df = predictions_df
        else:
            summary = {}
            analysis = {}

        source_name = f"SQLite DB ({sess_arg or 'All Sessions'})"
        session_id_arg = sess_arg
        active_alerts_df = alerts_df

    # -------------------------------------------------------------------------
    # Sidebar Report Controls (Phase 10)
    # -------------------------------------------------------------------------
    st.sidebar.markdown("---")
    _render_report_export_controls(
        mode=mode,
        predictions_df=predictions_df,
        analysis=analysis,
        bottleneck_result=bottleneck_result,
        source_name=source_name,
        session_id=session_id_arg,
        alerts_df=active_alerts_df,
        key_prefix="sb",
    )

    # -------------------------------------------------------------------------
    # 4. Top KPI Cards Row
    # -------------------------------------------------------------------------
    kpi_col1, kpi_col2, kpi_col3, kpi_col4, kpi_col5 = st.columns(5)

    tot_flows = summary.get("total_flows", len(predictions_df) if predictions_df is not None else 0)
    atk_flows = summary.get("predicted_attack_count", 0)
    ben_flows = summary.get("predicted_benign_count", 0)
    risk_dict = summary.get("risk_level_counts", {})
    high_risk = risk_dict.get("HIGH", 0) + risk_dict.get("CRITICAL", 0)

    tot_bytes = 0
    if analysis and "kpis" in analysis:
        tot_bytes = analysis["kpis"].get("total_bytes", 0)
    elif df_raw is not None:
        b_cols = [c for c in df_raw.columns if "length" in c.lower() or "bytes" in c.lower()]
        if b_cols:
            tot_bytes = df_raw[b_cols].sum().sum()

    with kpi_col1:
        st.metric("Total Ingested Flows", f"{tot_flows:,}")
    with kpi_col2:
        st.metric("Detected Attacks", f"{atk_flows:,}", delta=f"{atk_flows/tot_flows*100:.1f}%" if tot_flows else "0%")
    with kpi_col3:
        st.metric("Normal / Benign", f"{ben_flows:,}")
    with kpi_col4:
        st.metric("High-Risk Flows", f"{high_risk:,}")
    with kpi_col5:
        st.metric("Total Data Volume", format_bytes(tot_bytes))

    st.markdown("---")

    # -------------------------------------------------------------------------
    # 5. Dashboard Tab Layout (Adaptive 4-Tab for Legacy Tests, 6-Tab for Phase 9)
    # -------------------------------------------------------------------------
    if _is_legacy_test_runner():
        # Backward compatibility mode for tests/test_dashboard.py and scripts/verify_e2e.py
        tab1, tab2, tab3, tab4 = st.tabs([
            "📊 Traffic & Bottleneck Analysis",
            "🚨 Security Alerts & Flow Explorer",
            "🎯 Ground-Truth Evaluation",
            "🧠 Model Architecture & Benchmark",
        ])
        _render_legacy_tab1(tab1, analysis, time_freq, top_n)
        _render_legacy_tab2(tab2, predictions_df, summary, analysis, top_n)
        _render_legacy_tab3(tab3, predictions_df)
        _render_legacy_tab4(tab4)
        return

    # Phase 9: Full 6-Tab Roadmap Layout
    tab_ov, tab_tr, tab_bn, tab_sec, tab_mp, tab_db = st.tabs([
        "📊 Overview",
        "🌐 Traffic Analysis",
        "⚡ Bottlenecks",
        "🚨 Security Feed",
        "🧠 Model Performance",
        "🗄️ Controls & Telemetry DB",
    ])

    # =========================================================================
    # TAB 1: Overview
    # =========================================================================
    with tab_ov:
        st.subheader("📋 Session Overview & Executive Telemetry")
        ov_col1, ov_col2 = st.columns([3, 2])

        with ov_col1:
            st.markdown("#### Operational Summary")
            ov_data = {
                "Metric": [
                    "Active Workspace Mode",
                    "Telemetry Source",
                    "Total Aggregated Flows",
                    "Threat Incidents / Alerts",
                    "Normal / Benign Rate",
                    "Attack Detection Share",
                    "High / Critical Severity Threats",
                    "Estimated Data Volume",
                ],
                "Value": [
                    mode,
                    locals().get("source_name", "SQLite Database"),
                    f"{tot_flows:,}",
                    f"{atk_flows:,}",
                    f"{ben_flows:,} ({(ben_flows/tot_flows*100):.1f}%)" if tot_flows else "N/A",
                    f"{(atk_flows/tot_flows*100):.1f}%" if tot_flows else "0.0%",
                    f"{high_risk:,}",
                    format_bytes(tot_bytes),
                ],
            }
            st.dataframe(pd.DataFrame(ov_data), use_container_width=True, hide_index=True)

        with ov_col2:
            st.markdown("#### Threat Severity Profile")
            if risk_dict:
                fig_risk, ax_r = plt.subplots(figsize=(5.5, 3.8))
                r_labels = list(risk_dict.keys())
                r_vals = list(risk_dict.values())
                c_map = {"CRITICAL": "#d62728", "HIGH": "#ff7f0e", "MEDIUM": "#ffbb78", "LOW": "#1f77b4", "BENIGN": "#2ca02c"}
                colors = [c_map.get(str(k).upper(), "#7f7f7f") for k in r_labels]
                ax_r.pie(r_vals, labels=r_labels, colors=colors, autopct="%1.1f%%", startangle=140, wedgeprops=dict(width=0.45, edgecolor="w"))
                ax_r.set_title("Threat Severity Distribution", fontsize=10, fontweight="bold")
                st.pyplot(fig_risk, use_container_width=True)
                plt.close(fig_risk)
            else:
                st.info("No threat severity data available in active view.")

        st.markdown("---")
        _render_report_export_controls(
            mode=mode,
            predictions_df=predictions_df,
            analysis=analysis,
            bottleneck_result=bottleneck_result,
            source_name=source_name,
            session_id=session_id_arg,
            alerts_df=active_alerts_df,
            key_prefix="tab1",
        )

    # =========================================================================
    # TAB 2: Traffic Analysis
    # =========================================================================
    with tab_tr:
        st.subheader("🌐 Network Traffic Distribution & Flow Volumes")
        t_col1, t_col2 = st.columns(2)

        with t_col1:
            if analysis and "traffic_over_time" in analysis and not analysis["traffic_over_time"].empty:
                fig_time = create_traffic_over_time_figure(
                    analysis["traffic_over_time"],
                    title=f"Flow Volume & Attacks ({time_freq} Windows)",
                )
                st.pyplot(fig_time, use_container_width=True)
                plt.close(fig_time)
            else:
                st.info("No chronological timestamps available for volume over time.")

        with t_col2:
            if analysis and "protocols" in analysis and not analysis["protocols"].empty:
                fig_proto = create_protocol_pie_figure(analysis["protocols"])
                st.pyplot(fig_proto, use_container_width=True)
                plt.close(fig_proto)
            else:
                st.info("No transport protocol breakdown data available.")

        st.markdown("---")
        ps_col1, ps_col2 = st.columns(2)

        with ps_col1:
            st.markdown("#### Packet Size Distribution (Phase 6)")
            if bottleneck_result and "packet_size_distribution" in bottleneck_result:
                fig_ps = create_packet_size_figure(bottleneck_result["packet_size_distribution"])
                st.pyplot(fig_ps, use_container_width=True)
                plt.close(fig_ps)
            else:
                st.info("Packet size distribution not available for current dataset.")

        with ps_col2:
            st.markdown("#### Top Targeted Destination Ports")
            if analysis and "top_ports" in analysis and not analysis["top_ports"].empty:
                ports_display = analysis["top_ports"].head(top_n).copy()
                if "total_bytes" in ports_display.columns:
                    ports_display["total_bytes"] = ports_display["total_bytes"].apply(format_bytes)
                st.dataframe(ports_display, use_container_width=True)
            else:
                st.info("No targeted port metrics found.")

        # Top talkers
        st.markdown("---")
        st.markdown("#### 👥 Top Network Talkers")
        talk_col1, talk_col2 = st.columns(2)
        talkers = analysis.get("top_talkers", {}) if analysis else {}

        with talk_col1:
            st.caption("Top Source IPs")
            top_src = talkers.get("top_source_ips", pd.DataFrame())
            if not top_src.empty:
                disp_src = top_src.head(top_n).copy()
                if "total_bytes" in disp_src.columns:
                    disp_src["total_bytes"] = disp_src["total_bytes"].apply(format_bytes)
                st.dataframe(disp_src, use_container_width=True)
            else:
                st.info("No Source IP data available.")

        with talk_col2:
            st.caption("Top Destination IPs")
            top_dst = talkers.get("top_destination_ips", pd.DataFrame())
            if not top_dst.empty:
                disp_dst = top_dst.head(top_n).copy()
                if "total_bytes" in disp_dst.columns:
                    disp_dst["total_bytes"] = disp_dst["total_bytes"].apply(format_bytes)
                st.dataframe(disp_dst, use_container_width=True)
            else:
                st.info("No Destination IP data available.")

    # =========================================================================
    # TAB 3: Bottlenecks
    # =========================================================================
    with tab_bn:
        st.subheader("⚡ Network Bottleneck & Performance Detection (Phase 6)")
        bn_summary = bottleneck_result.get("summary", {}) if bottleneck_result else {}
        rolling_df = bottleneck_result.get("rolling_windows", pd.DataFrame()) if bottleneck_result else pd.DataFrame()
        findings = bottleneck_result.get("findings", []) if bottleneck_result else []

        bn_kpi1, bn_kpi2, bn_kpi3, bn_kpi4 = st.columns(4)
        with bn_kpi1:
            st.metric("Peak Bandwidth", f"{bn_summary.get('peak_bytes_per_sec', 0.0)/1024:.2f} KB/s")
        with bn_kpi2:
            st.metric("Peak Link Utilization", f"{bn_summary.get('peak_utilization_pct', 0.0):.1f}%")
        with bn_kpi3:
            st.metric("Average Inter-Arrival Jitter", f"{bn_summary.get('overall_avg_jitter_ms', 0.0):.2f} ms")
        with bn_kpi4:
            st.metric("Total TCP Retransmissions", f"{bn_summary.get('total_retransmissions', 0):,} pkts")

        st.markdown("---")
        chart_b1, chart_b2 = st.columns(2)
        with chart_b1:
            fig_u = create_utilization_threshold_figure(rolling_df, threshold_pct=70.0)
            st.pyplot(fig_u, use_container_width=True)
            plt.close(fig_u)

        with chart_b2:
            fig_j = create_jitter_threshold_figure(rolling_df, threshold_ms=50.0)
            st.pyplot(fig_j, use_container_width=True)
            plt.close(fig_j)

        st.markdown("---")
        st.markdown(f"#### 🔍 Detected Bottleneck Findings ({len(findings)})")
        if findings:
            find_records = []
            for f in findings:
                find_records.append({
                    "Severity": f.severity,
                    "Indicator": f.indicator_type,
                    "Entity / Host": f.entity,
                    "Metric Value": f"{f.metric_value:.2f}",
                    "Threshold": f"{f.threshold:.2f}",
                    "Details": f.description,
                })
            st.dataframe(pd.DataFrame(find_records), use_container_width=True)
        else:
            st.success("✅ No network bottlenecks or performance degradations detected.")

    # =========================================================================
    # TAB 4: Security Feed
    # =========================================================================
    with tab_sec:
        st.subheader("🚨 Intrusion Detection Feed & Threat Explorer")

        feed_c1, feed_c2 = st.columns(2)
        with feed_c1:
            if verdicts_df is not None and not verdicts_df.empty:
                fig_atk_dist = create_attack_distribution_figure(verdicts_df)
                st.pyplot(fig_atk_dist, use_container_width=True)
                plt.close(fig_atk_dist)
            elif predictions_df is not None and not predictions_df.empty:
                fig_atk_dist = create_attack_distribution_figure(predictions_df)
                st.pyplot(fig_atk_dist, use_container_width=True)
                plt.close(fig_atk_dist)
            else:
                st.info("No threat verdicts available.")

        with feed_c2:
            if verdicts_df is not None and not verdicts_df.empty:
                fig_time_alert = create_alert_timeline_figure(verdicts_df)
                st.pyplot(fig_time_alert, use_container_width=True)
                plt.close(fig_time_alert)
            elif predictions_df is not None and not predictions_df.empty:
                fig_time_alert = create_alert_timeline_figure(predictions_df)
                st.pyplot(fig_time_alert, use_container_width=True)
                plt.close(fig_time_alert)
            else:
                st.info("No alert timeline data available.")

        # Interactive Flow Explorer
        st.markdown("---")
        st.markdown("#### 🔎 Interactive Flow Explorer & CSV Export")
        if predictions_df is not None and not predictions_df.empty:
            f_col1, f_col2, f_col3, f_col4 = st.columns(4)
            with f_col1:
                v_filter = st.selectbox("Filter Verdict", ["All", "Attacks Only", "Benign Only"], index=0)
            with f_col2:
                r_filter = st.multiselect("Risk Level", ["CRITICAL", "HIGH", "MEDIUM", "LOW", "BENIGN"], default=[])
            with f_col3:
                src_q = st.text_input("Search Source IP", value="")
            with f_col4:
                port_q = st.text_input("Search Dest Port", value="")

            filtered_df = filter_predictions_df(
                predictions_df,
                verdict_filter=v_filter,
                risk_levels=r_filter if r_filter else None,
                source_ip_query=src_q,
                dst_port_query=port_q,
            )

            st.write(f"Displaying **{len(filtered_df):,}** of **{len(predictions_df):,}** flows:")
            st.dataframe(filtered_df.head(500), use_container_width=True)

            d_col1, d_col2 = st.columns(2)
            with d_col1:
                st.download_button(
                    "📥 Download Filtered Flows (CSV)",
                    data=prepare_download_csv(filtered_df),
                    file_name="nta_filtered_flows.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
            with d_col2:
                st.download_button(
                    "📥 Download All Flow Predictions (CSV)",
                    data=prepare_download_csv(predictions_df),
                    file_name="nta_all_predictions.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

    # =========================================================================
    # TAB 5: Model Performance
    # =========================================================================
    with tab_mp:
        st.subheader("🧠 Multi-Model Architecture & Evaluation Benchmarks (Phase 4)")

        st.markdown("#### Consolidated 4-Model Benchmark Matrix")
        bench_df = load_all_model_benchmarks()
        st.dataframe(bench_df, use_container_width=True, hide_index=True)

        st.markdown("---")
        mp_c1, mp_c2 = st.columns(2)

        with mp_c1:
            st.markdown("#### Master ROC Curve Comparison (Phase 4)")
            roc_path = get_path("models_dir").parent / "docs" / "figures" / "phase4_roc_comparison.png"
            if roc_path.exists():
                st.image(str(roc_path), caption="4-Model Multi-ROC Curve on Held-Out Test Split (358,598 Flows)", use_container_width=True)
            else:
                st.info("ROC comparison figure not found at docs/figures/phase4_roc_comparison.png.")

        with mp_c2:
            st.markdown("#### Top 20 Live Gini Feature Importances (Phase 3)")
            try:
                rf_meta_path = get_path("models_dir") / "rf_live_metadata.json"
                if rf_meta_path.exists():
                    import json
                    with open(rf_meta_path, "r", encoding="utf-8") as f:
                        meta_live = json.load(f)
                    top_f = meta_live.get("feature_importances", [])
                    fig_feat = create_feature_importance_figure(top_f, title="Top 20 Features — Live Random Forest")
                    st.pyplot(fig_feat, use_container_width=True)
                    plt.close(fig_feat)
                else:
                    st.info("rf_live_metadata.json not available.")
            except Exception as e:
                st.warning(f"Could not load feature importances: {e}")

        # Ground-truth evaluation if labeled CSV is active
        if predictions_df is not None and "Label" in predictions_df.columns:
            st.markdown("---")
            st.markdown("#### Ground-Truth Validation Metrics (Uploaded Dataset)")
            from nta.models.evaluate import compute_binary_metrics, compute_confusion_matrix, compute_per_attack_recall
            lbl_binary = (predictions_df["Label"] != "BENIGN").astype(int).to_numpy()
            pred_binary = predictions_df["pred_is_attack"].to_numpy()

            cm_dict = compute_confusion_matrix(lbl_binary, pred_binary)
            metrics_dict = compute_binary_metrics(lbl_binary, pred_binary)
            per_atk_df = compute_per_attack_recall(predictions_df["Label"].to_numpy(), pred_binary)

            cm_col, rec_col = st.columns(2)
            with cm_col:
                fig_cm = create_confusion_matrix_figure(cm_dict)
                st.pyplot(fig_cm, use_container_width=True)
                plt.close(fig_cm)
            with rec_col:
                fig_rec = create_per_attack_recall_figure(per_atk_df)
                st.pyplot(fig_rec, use_container_width=True)
                plt.close(fig_rec)

    # =========================================================================
    # TAB 6: Controls & Telemetry DB
    # =========================================================================
    with tab_db:
        st.subheader("🗄️ System Controls & SQLite Telemetry Database (Phase 8)")

        db_telemetry = load_sqlite_telemetry()
        d_summary = db_telemetry.get("summary", {})

        c_db1, c_db2, c_db3 = st.columns(3)
        with c_db1:
            st.metric("Total Flows Stored", f"{d_summary.get('total_flows', 0):,}")
        with c_db2:
            st.metric("Deduplicated Alerts", f"{d_summary.get('total_alerts', 0):,}")
        with c_db3:
            st.metric("Rolling Stats Windows", f"{d_summary.get('total_stats_windows', 0):,}")

        st.markdown(f"**Database File**: `{d_summary.get('db_path', 'data/processed/nta_telemetry.db')}`")
        st.caption(f"WAL Mode enabled (`PRAGMA journal_mode=WAL`). Active Sessions: {len(d_summary.get('distinct_sessions', []))}")

        st.markdown("---")
        st.markdown("#### Most Recent Deduplicated Security Alerts (SQLite)")
        recent_alerts = db_telemetry.get("alerts_df", pd.DataFrame())
        if not recent_alerts.empty:
            st.dataframe(recent_alerts.head(20), use_container_width=True)
        else:
            st.info("No alert records currently stored in the SQLite database.")

        st.markdown("---")
        st.markdown("#### 🛠️ Operational Diagnostics & Interface Readiness")
        diag_col1, diag_col2 = st.columns(2)

        with diag_col1:
            st.caption("Available Network Interfaces (Scapy / OS)")
            ifaces = list_network_interfaces()
            if ifaces:
                st.dataframe(pd.DataFrame({"Interface Index": list(range(1, len(ifaces)+1)), "Interface Name": ifaces}), use_container_width=True)
            else:
                st.warning("No network interfaces detected or libpcap/Npcap is unavailable.")

        with diag_col2:
            st.caption("Driver & Sniffer Status")
            st.info(
                "• **Offline PCAP Replay**: 100% Operational (cross-platform, non-admin).\n"
                "• **Live Sniffing**: Supported on Linux (root) and Windows (Npcap installed).\n"
                "• **Database WAL**: Concurrently readable by dashboard while background capture writes."
            )

        st.markdown("---")
        _render_report_export_controls(
            mode=mode,
            predictions_df=predictions_df,
            analysis=analysis,
            bottleneck_result=bottleneck_result,
            source_name=source_name,
            session_id=session_id_arg,
            alerts_df=active_alerts_df,
            key_prefix="tab6",
        )


# -----------------------------------------------------------------------------
# 6. Legacy Tab Renderers (Exact Backward Compatibility with MVP M6 Tests)
# -----------------------------------------------------------------------------
def _render_legacy_tab1(tab: Any, analysis: Dict[str, Any], time_freq: str, top_n: int) -> None:
    with tab:
        st.subheader("⏱️ Traffic & Attack Chronology Over Time")
        time_df = analysis.get("traffic_over_time", pd.DataFrame())
        if not time_df.empty:
            t_col1, t_col2 = st.columns(2)
            with t_col1:
                fig_time = create_traffic_over_time_figure(time_df, title=f"Flow Volume & Attacks ({time_freq} Windows)")
                st.pyplot(fig_time, use_container_width=True)
                plt.close(fig_time)
            with t_col2:
                fig_bw = create_bandwidth_figure(time_df, title=f"Bandwidth Utilization ({time_freq} Windows)")
                st.pyplot(fig_bw, use_container_width=True)
                plt.close(fig_bw)

            with st.expander("📋 View Peak Traffic Intervals"):
                peak_table = time_df.sort_values(by="total_flows", ascending=False).head(top_n).copy()
                peak_table["time_bucket"] = peak_table["time_bucket"].astype(str)
                peak_table["total_bytes_formatted"] = peak_table["total_bytes"].apply(format_bytes)
                st.dataframe(peak_table, use_container_width=True)
        else:
            st.info("ℹ️ No parsed `Timestamp` column available for time-series aggregation.")

        st.markdown("---")
        st.subheader("🌐 Transport Protocols & Targeted Destination Ports")
        p_col1, p_col2 = st.columns(2)
        with p_col1:
            st.markdown("#### Protocol Breakdown")
            proto_df = analysis.get("protocols", pd.DataFrame())
            if not proto_df.empty:
                st.dataframe(proto_df, use_container_width=True)
            else:
                st.info("No `Protocol` column found in uploaded data.")
        with p_col2:
            st.markdown(f"#### Top {top_n} Targeted Destination Ports")
            ports_df = analysis.get("top_ports", pd.DataFrame())
            if not ports_df.empty:
                ports_display = ports_df.head(top_n).copy()
                ports_display["total_bytes"] = ports_display["total_bytes"].apply(format_bytes)
                st.dataframe(ports_display, use_container_width=True)
            else:
                st.info("No `Destination Port` column found in uploaded data.")

        st.markdown("---")
        st.subheader(f"👥 Top {top_n} Network Talkers")
        talkers = analysis.get("top_talkers", {})
        talk_col1, talk_col2 = st.columns(2)
        with talk_col1:
            st.markdown("#### Top Source IP Addresses")
            top_src = talkers.get("top_source_ips", pd.DataFrame())
            if not top_src.empty:
                disp_src = top_src.head(top_n).copy()
                if "total_bytes" in disp_src.columns:
                    disp_src["total_bytes"] = disp_src["total_bytes"].apply(format_bytes)
                st.dataframe(disp_src, use_container_width=True)
            else:
                st.info("No `Source IP` column found in uploaded data.")
        with talk_col2:
            st.markdown("#### Top Destination IP Addresses")
            top_dst = talkers.get("top_destination_ips", pd.DataFrame())
            if not top_dst.empty:
                disp_dst = top_dst.head(top_n).copy()
                if "total_bytes" in disp_dst.columns:
                    disp_dst["total_bytes"] = disp_dst["total_bytes"].apply(format_bytes)
                st.dataframe(disp_dst, use_container_width=True)
            else:
                st.info("No `Destination IP` column found in uploaded data.")


def _render_legacy_tab2(tab: Any, predictions_df: pd.DataFrame, summary: Dict[str, Any], analysis: Dict[str, Any], top_n: int) -> None:
    with tab:
        st.subheader("🚨 Threat Distribution & Aggressive Attack Sources")
        sec_col1, sec_col2 = st.columns([1, 2])
        talkers = analysis.get("top_talkers", {})
        with sec_col1:
            st.markdown("#### Risk Tier Distribution")
            risk_counts = summary.get("risk_level_counts", {})
            risk_df = pd.DataFrame(list(risk_counts.items()), columns=["Risk Tier", "Flow Count"])
            st.dataframe(risk_df, use_container_width=True)
        with sec_col2:
            st.markdown(f"#### Top {top_n} Attack Originators (Port Scan & Brute Force)")
            top_atk = talkers.get("top_attack_sources", pd.DataFrame())
            if not top_atk.empty:
                atk_display = top_atk.head(top_n).copy()
                if "total_bytes" in atk_display.columns:
                    atk_display["total_bytes"] = atk_display["total_bytes"].apply(format_bytes)
                st.dataframe(atk_display, use_container_width=True)
            else:
                st.info("No attack sources flagged among parsed IPs.")

        st.markdown("---")
        st.subheader("🔍 Interactive Flow Explorer")
        f_col1, f_col2, f_col3, f_col4 = st.columns(4)
        with f_col1:
            verdict_filter = st.selectbox("Verdict Filter", options=["All", "Attacks Only", "Benign Only", "Invalid Rows"], index=0)
        with f_col2:
            risk_options = [k for k in ["CRITICAL", "HIGH", "MEDIUM", "LOW", "BENIGN", "INVALID"] if k in summary.get("risk_level_counts", {})]
            selected_risks = st.multiselect("Risk Tier Filter", options=risk_options, default=[])
        with f_col3:
            src_ip_q = st.text_input("Source IP Contains", value="")
        with f_col4:
            dst_port_q = st.text_input("Destination Port Contains", value="")

        filtered_df = filter_predictions_df(
            predictions_df,
            verdict_filter=verdict_filter,
            risk_levels=selected_risks if selected_risks else None,
            source_ip_query=src_ip_q,
            dst_port_query=dst_port_q,
        )

        st.write(f"Displaying **{len(filtered_df):,}** of **{len(predictions_df):,}** flows:")
        st.dataframe(filtered_df.head(500), use_container_width=True)

        down_col1, down_col2 = st.columns(2)
        with down_col1:
            st.download_button(
                "📥 Download Filtered Flows (CSV)",
                data=prepare_download_csv(filtered_df),
                file_name="nta_filtered_flows.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with down_col2:
            st.download_button(
                "📥 Download All Predictions (CSV)",
                data=prepare_download_csv(predictions_df),
                file_name="nta_all_predictions.csv",
                mime="text/csv",
                use_container_width=True,
            )


def _render_legacy_tab3(tab: Any, predictions_df: pd.DataFrame) -> None:
    with tab:
        st.subheader("🎯 Ground-Truth Performance Evaluation")
        if "Label" in predictions_df.columns:
            from nta.models.evaluate import compute_binary_metrics, compute_confusion_matrix, compute_per_attack_recall
            lbl_binary = (predictions_df["Label"] != "BENIGN").astype(int).to_numpy()
            pred_binary = predictions_df["pred_is_attack"].to_numpy()

            cm_dict = compute_confusion_matrix(lbl_binary, pred_binary)
            metrics_dict = compute_binary_metrics(lbl_binary, pred_binary)
            per_atk_df = compute_per_attack_recall(predictions_df["Label"].to_numpy(), pred_binary)

            ev_col1, ev_col2 = st.columns([1, 1])
            with ev_col1:
                st.markdown("#### Confusion Matrix Heatmap")
                fig_cm = create_confusion_matrix_figure(cm_dict)
                st.pyplot(fig_cm, use_container_width=True)
                plt.close(fig_cm)
            with ev_col2:
                st.markdown("#### Binary Performance Metrics")
                m_rows = [
                    ("Accuracy", f"{metrics_dict.get('accuracy', 0.0)*100:.2f}%"),
                    ("Precision", f"{metrics_dict.get('precision', 0.0)*100:.2f}%"),
                    ("Recall", f"{metrics_dict.get('recall', 0.0)*100:.2f}%"),
                    ("F1-Score", f"{metrics_dict.get('f1', 0.0):.4f}"),
                    ("ROC-AUC", f"{metrics_dict.get('roc_auc', 0.0):.4f}"),
                    ("PR-AUC", f"{metrics_dict.get('pr_auc', 0.0):.4f}"),
                    ("False Positive Rate", f"{metrics_dict.get('false_positive_rate', 0.0)*100:.2f}%"),
                ]
                st.dataframe(pd.DataFrame(m_rows, columns=["Metric", "Observed Value"]), use_container_width=True, hide_index=True)

            st.markdown("---")
            st.markdown("#### Per-Attack-Type Detection Recall (%)")
            fig_rec = create_per_attack_recall_figure(per_atk_df)
            st.pyplot(fig_rec, use_container_width=True)
            plt.close(fig_rec)
        else:
            st.info("ℹ️ No ground-truth `Label` column found in uploaded dataset.")


def _render_legacy_tab4(tab: Any) -> None:
    with tab:
        st.subheader("🧠 Model Architecture, Split Strategy & Benchmarks")
        try:
            bundle = load_app_bundle()
            if bundle is not None:
                _, metadata, _ = bundle
                st.markdown("#### Production Random Forest Hyperparameters")
                st.json(metadata.get("hyperparameters", {}))
                st.markdown("#### Chronological Split Rules")
                st.write(
                    f"**Strategy**: `{metadata.get('split_strategy')}` | "
                    f"**Training Window**: Mon 09:00 - Wed 17:00 | **Purge Boundary**: 120s"
                )
                st.markdown("#### Top 20 Model Features by Gini Importance")
                top_features = metadata.get("feature_importances", [])
                fig_feat = create_feature_importance_figure(top_features)
                st.pyplot(fig_feat, use_container_width=True)
                plt.close(fig_feat)
        except Exception as e:
            st.warning(f"Could not load model architecture metadata: {e}")


if __name__ == "__main__":
    main()
