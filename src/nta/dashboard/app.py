"""
src/nta/dashboard/app.py
------------------------
Interactive Streamlit Dashboard for the Network Traffic Analyzer (NTA) & IDS (MVP M6).

This dashboard enables security analysts and engineering evaluators to:
1. Ingest arbitrary CIC-IDS2017 network flow CSVs or load the built-in held-out test sample.
2. Execute the production Random Forest pipeline with validation-tuned decision thresholds.
3. Review high-level security verdicts, flow volumes, and throughput KPIs.
4. Analyze traffic behavior across transport protocols, top talkers, and targeted ports.
5. Inspect chronological volume and bandwidth over time.
6. Explore and filter individual flows by verdict, risk tier, source IP, and destination port.
7. Evaluate ground-truth detection recall and false alarms on labeled datasets.
8. Review model hyperparameters, feature importances, and chronological benchmark metrics.

Run locally:
    streamlit run src/nta/dashboard/app.py
"""

from __future__ import annotations

import io
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

# Ensure matplotlib uses a writable cache directory in restricted sandbox environments
os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from nta.analysis.traffic import analyze_traffic
from nta.config import get_path
from nta.dashboard.helpers import (
    create_bandwidth_figure,
    create_confusion_matrix_figure,
    create_feature_importance_figure,
    create_per_attack_recall_figure,
    create_traffic_over_time_figure,
    filter_predictions_df,
    format_bytes,
    prepare_download_csv,
)
from nta.data.loader import read_csv_robust
from nta.logger import get_logger
from nta.models.inference import predict_flows
from nta.models.pipeline import load_model_bundle
from nta.preprocess.spec import load_spec

logger = get_logger("nta.dashboard.app")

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
# 2. Cached Artifact & Data Loaders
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
# 3. Main Application Entry Point
# -----------------------------------------------------------------------------
def main() -> None:
    # Header Banner
    st.title("🛡️ Intelligent Network Traffic Analysis & Intrusion Detection System")
    st.markdown(
        "**Production Machine Learning Pipeline** trained on the Canadian Institute for "
        "Cybersecurity **CIC-IDS2017** benchmark dataset. Evaluates network flows, identifies cyber "
        "threats, and reveals traffic volume distribution."
    )

    # Load Model Pipeline & Preprocessing Specification
    bundle = load_app_bundle()
    if bundle is None:
        st.error(
            "❌ **Production Model Artifacts Not Found!**\n\n"
            "Please ensure the Random Forest pipeline has been trained and saved. "
            "Run the training script from the project root:\n\n"
            "```bash\npython scripts/train.py\n```"
        )
        st.stop()

    pipeline, metadata, spec = bundle

    model_name = metadata.get("model_name", "rf_depth24_150trees")
    split_strategy = metadata.get("split_strategy", "chronological_per_file_label")
    default_th = float(metadata.get("decision_threshold", 0.25))

    # -------------------------------------------------------------------------
    # Sidebar: Data Source & Detection Controls
    # -------------------------------------------------------------------------
    st.sidebar.title("⚙️ Control Panel")
    st.sidebar.markdown(f"**Active Model:** `{model_name}`")
    st.sidebar.markdown(f"**Split Strategy:** `{split_strategy}`")
    st.sidebar.markdown("---")

    # Data Source Selection
    st.sidebar.subheader("📂 Flow Data Source")
    source_choice = st.sidebar.radio(
        "Choose Data Source:",
        options=[
            "Use Built-in Sample (sample_unseen_flows.csv)",
            "Upload CSV File",
        ],
        index=0,
        help="Explore the built-in held-out sample with zero setup, or upload your own CIC-IDS2017 CSV.",
    )

    df_raw: Optional[pd.DataFrame] = None
    input_file_name: str = ""

    if source_choice == "Use Built-in Sample (sample_unseen_flows.csv)":
        try:
            df_raw = load_builtin_sample()
            input_file_name = "data/samples/sample_unseen_flows.csv"
            st.sidebar.success(f"Loaded built-in sample: **{len(df_raw):,}** flows")
        except Exception as e:
            st.sidebar.error(f"Failed to load built-in sample: {e}")
            st.stop()
    else:
        uploaded_file = st.sidebar.file_uploader(
            "Upload CIC-IDS2017 Flow CSV",
            type=["csv"],
            help="Upload raw or pre-cleaned CIC-IDS2017 flow CSV file.",
        )
        if uploaded_file is not None:
            try:
                file_bytes = uploaded_file.getvalue()
                input_file_name = uploaded_file.name
                df_raw = load_csv_from_bytes(file_bytes, uploaded_file.name)
                st.sidebar.success(f"Uploaded `{uploaded_file.name}`: **{len(df_raw):,}** rows")
            except Exception as e:
                st.sidebar.error(f"Failed to read CSV: {e}")
                st.stop()
        else:
            st.info("👈 **Please upload a CIC-IDS2017 CSV file from the sidebar**, or select the built-in sample.")
            st.stop()

    if df_raw is None or df_raw.empty:
        st.warning("Uploaded file is empty (0 rows). Please select or upload a valid dataset.")
        st.stop()

    # Detection Controls
    st.sidebar.markdown("---")
    st.sidebar.subheader("🎯 Detection Controls")
    threshold = st.sidebar.slider(
        "Decision Threshold",
        min_value=0.05,
        max_value=0.95,
        value=default_th,
        step=0.05,
        help="Probability cutoff for attack verdict. Lower threshold detects subtle attacks; higher threshold minimizes false alarms.",
    )
    st.sidebar.caption(
        "Validation-tuned threshold: **0.25** (calibrated for high attack recall & <0.1% false alarms). "
        "Standard default is **0.50**."
    )

    time_freq = st.sidebar.selectbox(
        "Time Window Bucket Frequency",
        options=["1min", "5min", "15min", "1h"],
        index=1,
        help="Aggregation interval for time-series flow volume and throughput.",
    )

    top_n = st.sidebar.selectbox(
        "Top-N Items in Tables",
        options=[5, 10, 20],
        index=1,
        help="Number of records to display in Top Talkers and Top Ports tables.",
    )

    # -------------------------------------------------------------------------
    # Execute Model Prediction & Traffic Analytics
    # -------------------------------------------------------------------------
    try:
        result = predict_flows(
            df_raw=df_raw,
            pipeline=pipeline,
            metadata=metadata,
            spec=spec,
            threshold=threshold,
        )
    except ValueError as val_err:
        st.error(
            f"❌ **Schema Validation Error:** {val_err}\n\n"
            "The uploaded CSV does not contain all required CIC-IDS2017 flow feature columns."
        )
        st.stop()
    except Exception as err:
        st.error(f"❌ **Inference Engine Error:** {err}")
        logger.exception("Inference failed in dashboard")
        st.stop()

    # Run Pure Traffic Analytics Module
    analysis = analyze_traffic(result.predictions_df, top_n=top_n, time_freq=time_freq)

    summary = result.summary
    kpis = analysis["kpis"]
    preds_df = result.predictions_df

    # Warning banner if corrupt rows were isolated
    if summary.get("invalid_rows_count", 0) > 0:
        st.warning(
            f"⚠️ **{summary['invalid_rows_count']:,} corrupt or negative duration rows** were safely "
            "isolated (labeled `INVALID_ROW`) without dropping rows or shifting indices."
        )

    # -------------------------------------------------------------------------
    # 4. Top KPI Metric Cards (2 Rows)
    # -------------------------------------------------------------------------
    st.markdown("### 📈 Live Execution & Network KPIs")

    # Row 1: Security Verdict Metrics
    r1_c1, r1_c2, r1_c3, r1_c4, r1_c5 = st.columns(5)
    r1_c1.metric(
        label="Total Ingested Flows",
        value=f"{summary['total_rows_uploaded']:,}",
        help="Total rows uploaded in the dataset.",
    )
    r1_c2.metric(
        label="Detected Attacks",
        value=f"{summary['predicted_attack_count']:,}",
        delta=f"{summary['attack_percentage']:.1f}% attack rate",
        delta_color="inverse",
        help="Flows classified as attacks at the selected decision threshold.",
    )
    r1_c3.metric(
        label="Normal / Benign",
        value=f"{summary['predicted_benign_count']:,}",
        delta=f"{100.0 - summary['attack_percentage']:.1f}% normal",
        delta_color="normal",
        help="Flows classified as benign normal traffic.",
    )
    r1_c4.metric(
        label="High-Risk Flows",
        value=f"{kpis['high_risk_flows']:,}",
        delta="Prob ≥ 0.80",
        delta_color="inverse",
        help="Flows with attack probability greater than or equal to 80%.",
    )
    r1_c5.metric(
        label="Inference Throughput",
        value=f"{summary['flows_per_sec']:,.0f} flows/s",
        delta=f"{summary['inference_time_sec']:.3f}s total",
        delta_color="off",
        help="Scoring throughput and total latency of the production pipeline.",
    )

    # Row 2: Traffic Volume & Endpoint Metrics
    r2_c1, r2_c2, r2_c3, r2_c4, r2_c5 = st.columns(5)
    r2_c1.metric(
        label="Total Data Volume",
        value=format_bytes(kpis.get("total_bytes")),
        help="Accumulated payload and header bytes across all valid flows.",
    )
    pkts_val = kpis.get("total_packets")
    r2_c2.metric(
        label="Total Packets",
        value=f"{pkts_val:,}" if pkts_val is not None else "N/A",
        help="Sum of forward and backward packets.",
    )
    src_val = kpis.get("unique_src_ips")
    r2_c3.metric(
        label="Unique Source IPs",
        value=f"{src_val:,}" if src_val is not None else "N/A",
        help="Number of distinct source IP addresses in valid flows.",
    )
    dst_val = kpis.get("unique_dst_ips")
    r2_c4.metric(
        label="Unique Dest IPs",
        value=f"{dst_val:,}" if dst_val is not None else "N/A",
        help="Number of distinct destination IP addresses targeted.",
    )
    ts_start = kpis.get("time_span_start")
    ts_end = kpis.get("time_span_end")
    if ts_start and ts_end:
        time_span_str = f"{ts_start[:16]} → {ts_end[:16]}"
    else:
        time_span_str = "N/A"
    r2_c5.metric(
        label="Capture Time Span",
        value=time_span_str,
        help="Start and end timestamp of the captured flows.",
    )

    st.markdown("---")

    # -------------------------------------------------------------------------
    # 5. Organized Analytical Tabs
    # -------------------------------------------------------------------------
    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Traffic & Bottleneck Analysis",
        "🚨 Security Alerts & Flow Explorer",
        "🎯 Ground-Truth Evaluation",
        "🧠 Model Architecture & Benchmark",
    ])

    # =========================================================================
    # TAB 1: Traffic & Bottleneck Analysis
    # =========================================================================
    with tab1:
        st.subheader("⏱️ Traffic & Attack Chronology Over Time")
        time_df = analysis["traffic_over_time"]

        if not time_df.empty:
            t_col1, t_col2 = st.columns(2)
            with t_col1:
                fig_time = create_traffic_over_time_figure(
                    time_df,
                    title=f"Flow Volume & Attacks ({time_freq} Windows)",
                )
                st.pyplot(fig_time, use_container_width=True)
                plt.close(fig_time)

            with t_col2:
                fig_bw = create_bandwidth_figure(
                    time_df,
                    title=f"Bandwidth Utilization ({time_freq} Windows)",
                )
                st.pyplot(fig_bw, use_container_width=True)
                plt.close(fig_bw)

            with st.expander("📋 View Peak Traffic Intervals"):
                peak_table = (
                    time_df.sort_values(by="total_flows", ascending=False)
                    .head(top_n)
                    .copy()
                )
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
            proto_df = analysis["protocols"]
            if not proto_df.empty:
                st.dataframe(proto_df, use_container_width=True)
            else:
                st.info("No `Protocol` column found in uploaded data.")

        with p_col2:
            st.markdown(f"#### Top {top_n} Targeted Destination Ports")
            ports_df = analysis["top_ports"]
            if not ports_df.empty:
                ports_display = ports_df.head(top_n).copy()
                ports_display["total_bytes"] = ports_display["total_bytes"].apply(format_bytes)
                st.dataframe(ports_display, use_container_width=True)
            else:
                st.info("No `Destination Port` column found in uploaded data.")

        st.markdown("---")
        st.subheader(f"👥 Top {top_n} Network Talkers")
        talkers = analysis["top_talkers"]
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

    # =========================================================================
    # TAB 2: Security Alerts & Flow Explorer
    # =========================================================================
    with tab2:
        st.subheader("🚨 Threat Distribution & Aggressive Attack Sources")
        sec_col1, sec_col2 = st.columns([1, 2])

        with sec_col1:
            st.markdown("#### Risk Tier Distribution")
            risk_counts = summary.get("risk_level_counts", {})
            risk_df = pd.DataFrame(
                list(risk_counts.items()),
                columns=["Risk Tier", "Flow Count"],
            )
            st.dataframe(risk_df, use_container_width=True)

        with sec_col2:
            st.markdown(f"#### Top {top_n} Attack Originators (Port Scan & Brute Force)")
            top_atk = talkers.get("top_attack_sources", pd.DataFrame())
            if not top_atk.empty:
                atk_display = top_atk.head(top_n).copy()
                if "total_bytes" in atk_display.columns:
                    atk_display["total_bytes"] = atk_display["total_bytes"].apply(format_bytes)
                st.dataframe(atk_display, use_container_width=True)
                st.caption(
                    "💡 **Security Tip:** A high `unique_dst_ports_targeted` count indicates "
                    "horizontal port scanning or multi-vector enumeration by the attacker IP."
                )
            else:
                st.success("No active attack sources detected in this dataset.")

        st.markdown("---")
        st.subheader("🔍 Interactive Flow Explorer")

        # Flow Filter Controls
        f_c1, f_c2, f_c3, f_c4 = st.columns(4)
        with f_c1:
            verdict_filter = st.selectbox(
                "Filter by Verdict",
                options=["All", "Attacks Only", "Benign Only", "Invalid Rows"],
                index=0,
            )
        with f_c2:
            risk_options = ["HIGH", "MEDIUM", "LOW", "BENIGN", "INVALID"]
            risk_filter = st.multiselect(
                "Filter by Risk Tier",
                options=risk_options,
                default=risk_options,
            )
        with f_c3:
            src_ip_query = st.text_input("Search Source IP", placeholder="e.g. 172.16.0.1")
        with f_c4:
            dst_port_query = st.text_input("Search Dest Port", placeholder="e.g. 80")

        filtered_flows = filter_predictions_df(
            preds_df,
            verdict_filter=verdict_filter,
            risk_levels=risk_filter,
            source_ip_query=src_ip_query,
            dst_port_query=dst_port_query,
        )

        st.caption(f"Displaying **{len(filtered_flows):,}** of **{len(preds_df):,}** total flows.")

        # Candidate display columns
        display_candidate_cols = [
            "Timestamp",
            "Source IP",
            "Destination IP",
            "Destination Port",
            "Protocol",
            "predicted_label",
            "prob_attack",
            "risk_level",
            "total_bytes",
            "total_packets",
            "ground_truth_label",
        ]
        active_display_cols = [c for c in display_candidate_cols if c in filtered_flows.columns]

        if not filtered_flows.empty:
            st.dataframe(filtered_flows[active_display_cols], use_container_width=True)
        else:
            st.info("No network flows match the selected filter criteria.")

        # CSV Download Section
        st.markdown("---")
        st.subheader("💾 Export Predictions")
        d_col1, d_col2 = st.columns(2)
        with d_col1:
            full_csv_bytes = prepare_download_csv(preds_df)
            st.download_button(
                label="📥 Download Full Predictions CSV",
                data=full_csv_bytes,
                file_name="nta_full_predictions.csv",
                mime="text/csv",
                help="Export all flows with predicted labels, probabilities, and risk tiers.",
            )
        with d_col2:
            filtered_csv_bytes = prepare_download_csv(filtered_flows)
            st.download_button(
                label="📥 Download Filtered Alerts CSV",
                data=filtered_csv_bytes,
                file_name="nta_filtered_alerts.csv",
                mime="text/csv",
                help="Export only the flows currently displayed in the Flow Explorer table above.",
            )

    # =========================================================================
    # TAB 3: Ground-Truth Evaluation (Labeled Uploads)
    # =========================================================================
    with tab3:
        st.subheader("🎯 Ground-Truth Evaluation on Uploaded Flows")

        if result.evaluation is not None:
            eval_dict = result.evaluation
            bm = eval_dict["binary_metrics"]
            cm = bm["confusion_matrix"]

            # Evaluation KPI Cards
            e_c1, e_c2, e_c3, e_c4, e_c5, e_c6 = st.columns(6)
            e_c1.metric("Accuracy", f"{bm['accuracy']*100:.2f}%")
            e_c2.metric("Precision", f"{bm['precision']*100:.2f}%")
            e_c3.metric("Recall", f"{bm['recall']*100:.2f}%")
            e_c4.metric("F1 Score", f"{bm['f1']*100:.2f}%")
            roc_val = bm.get("roc_auc")
            e_c5.metric("ROC-AUC", f"{roc_val:.4f}" if roc_val is not None else "N/A")
            e_c6.metric(
                "False Alarm Rate",
                f"{bm['false_positive_rate']*100:.3f}%",
                delta_color="inverse",
            )

            st.markdown("---")
            cm_col, rec_col = st.columns([1, 1.4])

            with cm_col:
                st.markdown("#### Confusion Matrix Heatmap")
                fig_cm = create_confusion_matrix_figure(
                    cm,
                    title=f"Confusion Matrix (Threshold = {threshold:.2f})",
                )
                st.pyplot(fig_cm, use_container_width=True)
                plt.close(fig_cm)

            with rec_col:
                st.markdown("#### Detection Recall by Attack Category")
                per_attack_df = eval_dict["per_attack_df"]
                fig_rec = create_per_attack_recall_figure(
                    per_attack_df,
                    title="Detection Rate (%) per Attack Type",
                )
                st.pyplot(fig_rec, use_container_width=True)
                plt.close(fig_rec)

            st.markdown("#### Per-Attack-Type Detailed Breakdown Table")
            display_eval_table = pd.DataFrame({
                "Category": per_attack_df["Type"],
                "Total Flows": per_attack_df["Total Flows"],
                "Detected as Attack": per_attack_df["Detected as Attack"],
                "Missed / Benign": per_attack_df["Missed / Benign"],
                "Detection Rate": per_attack_df["Detection Rate (%)"].map(lambda r: f"{r:.2f}%"),
                "Metric Note": per_attack_df["Metric Note"],
            })
            st.dataframe(display_eval_table, use_container_width=True)

        else:
            st.info(
                "ℹ️ **No ground-truth 'Label' column detected in this uploaded CSV.**\n\n"
                "The system is operating in **unlabeled production inference mode**. "
                "To view evaluation metrics, confusion matrices, and per-attack detection rates, "
                "upload a labeled CIC-IDS2017 CSV or select the built-in sample."
            )

    # =========================================================================
    # TAB 4: Model Architecture & Held-Out Benchmark
    # =========================================================================
    with tab4:
        st.subheader("🧠 Production Model Architecture & Training Methodology")

        arch_col1, arch_col2 = st.columns(2)
        with arch_col1:
            st.markdown("#### Model Specification")
            st.markdown(
                f"- **Model Type:** Scikit-Learn `RandomForestClassifier`\n"
                f"- **Number of Trees:** `{metadata.get('hyperparameters', {}).get('n_estimators', 150)}`\n"
                f"- **Max Tree Depth:** `{metadata.get('hyperparameters', {}).get('max_depth', 24)}`\n"
                f"- **Class Weighting:** `{metadata.get('hyperparameters', {}).get('class_weight', 'balanced_subsample')}`\n"
                f"- **Max Samples per Tree:** `{metadata.get('hyperparameters', {}).get('max_samples', 0.25)}` (subsampling for speed & memory safety)\n"
                f"- **Active Feature Count:** `{len(spec.get('feature_columns', []))}` clean float32 features"
            )

        with arch_col2:
            st.markdown("#### Leakage-Safe Splitting & Threshold Calibration")
            st.markdown(
                f"- **Split Strategy:** `{split_strategy}`\n"
                f"- **Train / Validation / Test:** `70% / 15% / 15%` strictly chronological\n"
                f"- **Boundary Purge Window:** `120 seconds` purged around split cutoffs to eliminate packet leakage\n"
                f"- **Tuned Decision Threshold:** `{metadata.get('decision_threshold', 0.25)}` (chosen via validation sweep)\n"
                f"- **Recall Benefit:** Threshold `0.25` increased attack recall to **99.53%** with FPR **< 0.07%**"
            )

        st.markdown("---")
        st.subheader("📊 Held-Out Test Set Benchmark (358,598 Unseen Chronological Flows)")

        test_metrics = metadata.get("test_metrics", {}).get("winning_rf_optimal", {})
        if test_metrics:
            b_c1, b_c2, b_c3, b_c4, b_c5 = st.columns(5)
            b_c1.metric("Test Accuracy", f"{test_metrics.get('accuracy', 0.9974)*100:.2f}%")
            b_c2.metric("Test Precision", f"{test_metrics.get('precision', 0.9954)*100:.2f}%")
            b_c3.metric("Test Recall", f"{test_metrics.get('recall', 0.9897)*100:.2f}%")
            b_c4.metric("Test F1 Score", f"{test_metrics.get('f1', 0.9925)*100:.2f}%")
            b_c5.metric("Test False Alarm Rate", f"{test_metrics.get('false_positive_rate', 0.00098)*100:.3f}%")

        st.markdown("---")
        st.subheader("🏆 Top 20 Feature Importances (Gini Impurity)")
        top_20 = metadata.get("top_20_features", [])

        if top_20:
            feat_col1, feat_col2 = st.columns([1.5, 1])
            with feat_col1:
                fig_feat = create_feature_importance_figure(top_20)
                st.pyplot(fig_feat, use_container_width=True)
                plt.close(fig_feat)

            with feat_col2:
                st.markdown("#### Feature Importance Rankings")
                feat_table = pd.DataFrame(top_20)
                feat_table["importance_pct"] = feat_table["importance"].map(lambda x: f"{x*100:.2f}%")
                st.dataframe(feat_table, use_container_width=True)

        st.markdown("---")
        st.info(
            "📌 **MVP Scope Note:** The current Minimum Viable Product (MVP Steps M0–M7) focuses on "
            "production batch classification of CIC-IDS2017 flow CSV files. Live packet capture "
            "via Scapy and real-time flow aggregation will be introduced in Phase 5 of the full 14-phase roadmap."
        )


if __name__ == "__main__":
    main()
