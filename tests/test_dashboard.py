"""
tests/test_dashboard.py
-----------------------
Unit and headless integration tests for the NTA Streamlit dashboard (MVP Step M6).

Verifies:
1. format_bytes correctly converts raw numbers into human-readable unit strings.
2. filter_predictions_df accurately filters by verdict, risk tier, IP query, and port query,
   while preserving prob_attack descending sort order.
3. prepare_download_csv exports valid UTF-8 CSV bytes parseable back by pandas.
4. test_streamlit_app_headless runs the dashboard via Streamlit AppTest and verifies
   0 unhandled exceptions across all rendered tabs and metric cards.
"""

from __future__ import annotations

import io
import socket
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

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


def test_format_bytes() -> None:
    """Test (a): format_bytes handles 0, 1024, 18M, GB, None, and NaN cleanly."""
    assert format_bytes(0) == "0 B"
    assert format_bytes(1024) == "1.00 KB"
    assert format_bytes(18_234_583) == "17.39 MB"
    assert "GB" in format_bytes(1_500_000_000)
    assert format_bytes(None) == "N/A"
    assert format_bytes(np.nan) == "N/A"
    assert format_bytes(-50) == "N/A"


def test_filter_predictions_df() -> None:
    """Test (b): filter_predictions_df filters by verdict, risk, IP, and port while preserving sort."""
    df = pd.DataFrame({
        "Source IP": ["192.168.1.10", "172.16.0.1", "172.16.0.1", "10.0.0.5", "10.0.0.6"],
        "Destination Port": [80, 80, 443, 22, 8080],
        "pred_is_attack": [0, 1, 1, -1, 1],
        "predicted_label": ["BENIGN", "ATTACK", "ATTACK", "INVALID_ROW", "ATTACK"],
        "risk_level": ["BENIGN", "HIGH", "MEDIUM", "INVALID", "HIGH"],
        "prob_attack": [0.05, 0.95, 0.65, np.nan, 0.88],
    })

    # 1. Attacks Only
    res_attacks = filter_predictions_df(df, verdict_filter="Attacks Only")
    assert len(res_attacks) == 3
    assert (res_attacks["pred_is_attack"] == 1).all()
    # Check sorted descending: 0.95, 0.88, 0.65
    probs = res_attacks["prob_attack"].tolist()
    assert probs == sorted(probs, reverse=True)

    # 2. Risk Levels Filter
    res_high = filter_predictions_df(df, risk_levels=["HIGH"])
    assert len(res_high) == 2
    assert (res_high["risk_level"] == "HIGH").all()

    # 3. Source IP Substring Query
    res_ip = filter_predictions_df(df, source_ip_query="172.16")
    assert len(res_ip) == 2
    assert (res_ip["Source IP"] == "172.16.0.1").all()

    # 4. Destination Port Query
    res_port = filter_predictions_df(df, dst_port_query="80")
    # Matches port 80 and 8080
    assert len(res_port) == 3

    # 5. Combined Filters
    res_combined = filter_predictions_df(
        df,
        verdict_filter="Attacks Only",
        risk_levels=["HIGH"],
        source_ip_query="172.16",
        dst_port_query="80",
    )
    assert len(res_combined) == 1
    assert res_combined.iloc[0]["Source IP"] == "172.16.0.1"
    assert res_combined.iloc[0]["Destination Port"] == 80


def test_prepare_download_csv() -> None:
    """Test (c): prepare_download_csv produces valid UTF-8 CSV bytes matching input shape."""
    df = pd.DataFrame({
        "Flow ID": ["f1", "f2", "f3"],
        "prob_attack": [0.1, 0.5, 0.9],
        "predicted_label": ["BENIGN", "ATTACK", "ATTACK"],
    })

    csv_bytes = prepare_download_csv(df)
    assert isinstance(csv_bytes, bytes)
    assert len(csv_bytes) > 0

    # Parse back
    loaded_df = pd.read_csv(io.BytesIO(csv_bytes))
    assert len(loaded_df) == 3
    assert list(loaded_df.columns) == ["Flow ID", "prob_attack", "predicted_label"]


def test_visualization_helpers() -> None:
    """Verify that matplotlib figure generation functions create figures without errors."""
    time_df = pd.DataFrame({
        "time_bucket": [pd.Timestamp("2026-03-01 10:00:00"), pd.Timestamp("2026-03-01 10:05:00")],
        "total_flows": [10, 20],
        "benign_flows": [4, 5],
        "attack_flows": [6, 15],
        "total_bytes": [10000, 25000],
        "avg_bytes_per_sec": [33.33, 83.33],
    })

    fig1 = create_traffic_over_time_figure(time_df)
    assert fig1 is not None

    fig2 = create_bandwidth_figure(time_df)
    assert fig2 is not None

    cm_dict = {"tn": 100, "fp": 2, "fn": 3, "tp": 50}
    fig3 = create_confusion_matrix_figure(cm_dict)
    assert fig3 is not None

    per_attack_df = pd.DataFrame(
        {
            "Type": ["Attack", "Attack"],
            "Total Flows": [50, 100],
            "Detected as Attack": [48, 100],
            "Missed / Benign": [2, 0],
            "Detection Rate (%)": [96.0, 100.0],
            "Metric Note": ["Recall: 96%", "Recall: 100%"],
        },
        index=["DoS Hulk", "PortScan"],
    )
    fig4 = create_per_attack_recall_figure(per_attack_df)
    assert fig4 is not None

    top_feat = [
        {"feature": "Avg Bwd Segment Size", "importance": 0.07},
        {"feature": "Bwd Packet Length Mean", "importance": 0.06},
    ]
    fig5 = create_feature_importance_figure(top_feat)
    assert fig5 is not None


def test_streamlit_app_headless() -> None:
    """Test (d): Streamlit app headless render with AppTest on default built-in dataset."""
    if not _is_loopback_available():
        # Fallback when loopback socketpair is blocked by Windows sandbox isolation
        from nta.analysis.traffic import analyze_traffic
        from nta.dashboard.app import load_app_bundle, load_builtin_sample
        from nta.models.inference import predict_flows

        bundle = load_app_bundle()
        assert bundle is not None, "Model bundle must load successfully"
        pipeline, metadata, spec = bundle

        df_raw = load_builtin_sample()
        assert len(df_raw) == 2010, "Built-in sample must contain 2010 rows"

        result = predict_flows(df_raw, pipeline=pipeline, metadata=metadata, spec=spec)
        assert len(result.predictions_df) == 2010
        assert result.summary["predicted_attack_count"] == 1440

        analysis = analyze_traffic(result.predictions_df)
        assert analysis["kpis"]["total_valid_flows"] == 2010
        assert analysis["kpis"]["attack_flows"] == 1440
        return

    # Execute via Streamlit AppTest framework
    app_path = (Path(__file__).resolve().parent.parent / "src" / "nta" / "dashboard" / "app.py").resolve()
    at = AppTest.from_file(app_path, default_timeout=35)
    at.run()

    # Zero unhandled exceptions
    assert not at.exception, f"AppTest encountered unhandled exception: {at.exception}"

    # Tabs rendered
    assert len(at.tabs) == 4, f"Expected 4 tabs, found {len(at.tabs)}"

    # Live metrics rendered
    metric_labels = [m.label for m in at.metric]
    assert "Total Ingested Flows" in metric_labels
    assert "Detected Attacks" in metric_labels
    assert "Normal / Benign" in metric_labels
    assert "High-Risk Flows" in metric_labels
    assert "Total Data Volume" in metric_labels
