"""
src/nta/dashboard/__init__.py
----------------------------
Dashboard package for Network Traffic Analyzer (NTA) & IDS (MVP M6 & Phase 9).

Provides the interactive Streamlit user interface (`app.py`) and associated
data filtering, formatting, visualization, and pipeline execution helpers (`helpers.py`).
"""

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

__all__ = [
    "filter_predictions_df",
    "format_bytes",
    "prepare_download_csv",
    "create_bandwidth_figure",
    "create_confusion_matrix_figure",
    "create_feature_importance_figure",
    "create_per_attack_recall_figure",
    "create_traffic_over_time_figure",
    "create_protocol_pie_figure",
    "create_packet_size_figure",
    "create_utilization_threshold_figure",
    "create_jitter_threshold_figure",
    "create_alert_timeline_figure",
    "create_attack_distribution_figure",
    "load_all_model_benchmarks",
    "run_pcap_hybrid_pipeline",
    "load_sqlite_telemetry",
]
