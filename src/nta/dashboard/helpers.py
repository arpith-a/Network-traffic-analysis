"""
src/nta/dashboard/helpers.py
----------------------------
Reusable utility and plotting helper functions for the NTA Streamlit dashboard.

This module isolates data formatting, dataframe filtering, CSV serialization,
and matplotlib figure generation away from Streamlit widget code. This architectural
separation ensures:
1. Pure business logic can be thoroughly unit-tested without running a live browser.
2. The main Streamlit dashboard (app.py) remains lightweight, readable, and focused
   on layout and state management.
3. Visualization functions produce consistent, publication-quality figures across
   both interactive rendering and static report generation.
"""

from __future__ import annotations

import os
import tempfile
from typing import Any, Dict, List, Optional, Union

# Ensure matplotlib uses a writable cache directory in restricted sandbox environments
os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())

import matplotlib
matplotlib.use("Agg")  # Non-interactive headless backend for clean, thread-safe rendering
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def format_bytes(num_bytes: Optional[Union[float, int]]) -> str:
    """
    Format a raw byte count into a human-readable string (B, KB, MB, GB, TB).

    Examples:
        format_bytes(0)           -> "0 B"
        format_bytes(1024)        -> "1.00 KB"
        format_bytes(18234583)    -> "17.39 MB"
        format_bytes(None)        -> "N/A"
        format_bytes(np.nan)      -> "N/A"

    Args:
        num_bytes: Raw byte count as integer, float, or None.

    Returns:
        Formatted human-readable string.
    """
    if num_bytes is None or pd.isna(num_bytes):
        return "N/A"
    try:
        n = float(num_bytes)
    except (ValueError, TypeError):
        return "N/A"

    if n < 0:
        return "N/A"
    if n == 0:
        return "0 B"

    units = ["B", "KB", "MB", "GB", "TB", "PB"]
    idx = 0
    while n >= 1024.0 and idx < len(units) - 1:
        n /= 1024.0
        idx += 1

    if idx == 0:
        return f"{int(n)} B"
    if n >= 100:
        return f"{n:.1f} {units[idx]}"
    return f"{n:.2f} {units[idx]}"


def _find_column(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    """Helper to locate column case-insensitively from a list of candidate names."""
    for col in candidates:
        if col in df.columns:
            return col
    lower_map = {c.lower(): c for c in df.columns}
    for col in candidates:
        if col.lower() in lower_map:
            return lower_map[col.lower()]
    return None


def filter_predictions_df(
    df: pd.DataFrame,
    verdict_filter: str = "All",
    risk_levels: Optional[List[str]] = None,
    source_ip_query: str = "",
    dst_port_query: str = "",
) -> pd.DataFrame:
    """
    Filter predictions DataFrame for the interactive Flow Explorer view.

    Args:
        df: Enriched predictions DataFrame from predict_flows.
        verdict_filter: "All", "Attacks Only", "Benign Only", or "Invalid Rows".
        risk_levels: List of allowed risk tiers (e.g. ["HIGH", "MEDIUM"]).
                     If empty or None, all tiers are included.
        source_ip_query: Substring filter for Source IP (case-insensitive).
        dst_port_query: Substring or exact filter for Destination Port.

    Returns:
        Filtered DataFrame sorted by prob_attack descending (NaNs placed last).
    """
    if df.empty:
        return df.copy()

    filtered = df.copy()

    # 1. Verdict Filter
    if "pred_is_attack" in filtered.columns:
        if verdict_filter == "Attacks Only":
            filtered = filtered[filtered["pred_is_attack"] == 1]
        elif verdict_filter == "Benign Only":
            filtered = filtered[filtered["pred_is_attack"] == 0]
        elif verdict_filter == "Invalid Rows":
            filtered = filtered[filtered["pred_is_attack"] == -1]

    # 2. Risk Level Filter
    if risk_levels and "risk_level" in filtered.columns:
        filtered = filtered[filtered["risk_level"].isin(risk_levels)]

    # 3. Source IP Query
    if source_ip_query:
        src_col = _find_column(filtered, ["Source IP", "source_ip", "src_ip"])
        if src_col is not None:
            q = str(source_ip_query).strip()
            if q:
                filtered = filtered[
                    filtered[src_col].astype(str).str.contains(q, case=False, na=False)
                ]

    # 4. Destination Port Query
    if dst_port_query:
        port_col = _find_column(filtered, ["Destination Port", "destination_port", "dst_port"])
        if port_col is not None:
            q = str(dst_port_query).strip()
            if q:
                # Support matching both exact numeric and formatted string representations
                filtered = filtered[
                    filtered[port_col].astype(str).str.contains(q, case=False, na=False)
                ]

    # 5. Sort by prob_attack descending
    if "prob_attack" in filtered.columns:
        filtered = filtered.sort_values(by="prob_attack", ascending=False, na_position="last")

    return filtered


def prepare_download_csv(df: pd.DataFrame) -> bytes:
    """
    Convert a DataFrame into UTF-8 encoded CSV bytes suitable for st.download_button.

    Args:
        df: DataFrame to serialize.

    Returns:
        UTF-8 encoded bytes of the CSV.
    """
    return df.to_csv(index=False).encode("utf-8")


def create_traffic_over_time_figure(
    time_df: pd.DataFrame,
    title: str = "Flow Volume & Detected Attacks Over Time",
) -> plt.Figure:
    """
    Generate a matplotlib bar chart showing benign and attack flow volume per time interval.

    Args:
        time_df: Output DataFrame from compute_traffic_over_time.
        title: Plot title.

    Returns:
        matplotlib Figure object.
    """
    fig, ax = plt.subplots(figsize=(10, 4.2))

    if time_df.empty:
        ax.text(0.5, 0.5, "No active time-series data available", ha="center", va="center")
        ax.set_axis_off()
        return fig

    # Format time labels for x-axis
    labels = [
        pd.to_datetime(t).strftime("%m/%d %H:%M") for t in time_df["time_bucket"]
    ]
    x = np.arange(len(labels))
    width = 0.65

    benign_counts = time_df["benign_flows"].to_numpy()
    attack_counts = time_df["attack_flows"].to_numpy()

    ax.bar(x, benign_counts, width, label="Normal / Benign", color="#2ca02c", alpha=0.85)
    ax.bar(
        x,
        attack_counts,
        width,
        bottom=benign_counts,
        label="Detected Attack",
        color="#d62728",
        alpha=0.85,
    )

    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    ax.set_ylabel("Flow Count", fontsize=10)
    ax.set_xticks(x)
    # Stride labels if more than 15 buckets to maintain clean readability
    step = max(1, len(labels) // 15)
    display_labels = [labels[i] if i % step == 0 else "" for i in range(len(labels))]
    ax.set_xticklabels(display_labels, rotation=45, ha="right", fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()

    return fig


def create_bandwidth_figure(
    time_df: pd.DataFrame,
    title: str = "Estimated Network Throughput Over Time",
) -> plt.Figure:
    """
    Generate a line chart showing throughput (avg_bytes_per_sec) with peak interval highlighted.

    Args:
        time_df: Output DataFrame from compute_traffic_over_time.
        title: Plot title.

    Returns:
        matplotlib Figure object.
    """
    fig, ax = plt.subplots(figsize=(10, 4.2))

    if time_df.empty:
        ax.text(0.5, 0.5, "No active throughput data available", ha="center", va="center")
        ax.set_axis_off()
        return fig

    labels = [
        pd.to_datetime(t).strftime("%m/%d %H:%M") for t in time_df["time_bucket"]
    ]
    x = np.arange(len(labels))
    bps = time_df["avg_bytes_per_sec"].to_numpy()

    ax.plot(x, bps, marker="o", markersize=4, color="#1f77b4", linewidth=2, label="Throughput (B/s)")
    ax.fill_between(x, bps, color="#1f77b4", alpha=0.15)

    # Highlight peak bucket
    if len(bps) > 0 and np.max(bps) > 0:
        peak_idx = int(np.argmax(bps))
        peak_val = bps[peak_idx]
        ax.scatter(
            [peak_idx],
            [peak_val],
            color="#d62728",
            s=80,
            zorder=5,
            label=f"Peak: {peak_val:,.1f} B/s ({labels[peak_idx]})",
        )
        ax.annotate(
            f"Peak: {peak_val:,.1f} B/s",
            xy=(peak_idx, peak_val),
            xytext=(peak_idx, peak_val * 1.08 + 10),
            ha="center",
            fontsize=8,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", fc="yellow", alpha=0.6),
            arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=0", color="black"),
        )

    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    ax.set_ylabel("Throughput (Bytes / sec)", fontsize=10)
    ax.set_xticks(x)
    step = max(1, len(labels) // 15)
    display_labels = [labels[i] if i % step == 0 else "" for i in range(len(labels))]
    ax.set_xticklabels(display_labels, rotation=45, ha="right", fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()

    return fig


def create_confusion_matrix_figure(
    cm_dict: Dict[str, int],
    title: str = "Confusion Matrix (Uploaded Flows)",
) -> plt.Figure:
    """
    Generate an annotated 2x2 confusion matrix heatmap.

    Args:
        cm_dict: Dictionary with 'tn', 'fp', 'fn', 'tp'.
        title: Plot title.

    Returns:
        matplotlib Figure object.
    """
    fig, ax = plt.subplots(figsize=(5.2, 4.2))

    tn = cm_dict.get("tn", 0)
    fp = cm_dict.get("fp", 0)
    fn = cm_dict.get("fn", 0)
    tp = cm_dict.get("tp", 0)

    matrix = np.array([[tn, fp], [fn, tp]])
    total = np.sum(matrix)

    im = ax.imshow(matrix, cmap="Blues", interpolation="nearest")

    # Cell labels
    cell_annotations = [
        [f"TN\n{tn:,}\n({tn/total*100:.1f}%)" if total > 0 else f"TN\n{tn:,}",
         f"FP\n{fp:,}\n({fp/total*100:.1f}%)" if total > 0 else f"FP\n{fp:,}"],
        [f"FN\n{fn:,}\n({fn/total*100:.1f}%)" if total > 0 else f"FN\n{fn:,}",
         f"TP\n{tp:,}\n({tp/total*100:.1f}%)" if total > 0 else f"TP\n{tp:,}"],
    ]

    threshold = matrix.max() / 2.0 if matrix.max() > 0 else 1.0
    for i in range(2):
        for j in range(2):
            color = "white" if matrix[i, j] > threshold else "black"
            ax.text(j, i, cell_annotations[i][j], ha="center", va="center", color=color, fontsize=10)

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred Benign", "Pred Attack"], fontsize=9, fontweight="bold")
    ax.set_yticklabels(["True Benign", "True Attack"], fontsize=9, fontweight="bold")
    ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()

    return fig


def create_per_attack_recall_figure(
    per_attack_df: pd.DataFrame,
    title: str = "Detection Recall (%) by Ground-Truth Attack Type",
) -> plt.Figure:
    """
    Generate a horizontal bar chart showing detection rates for each attack category.

    Args:
        per_attack_df: DataFrame from compute_per_attack_recall.
        title: Plot title.

    Returns:
        matplotlib Figure object.
    """
    fig, ax = plt.subplots(figsize=(8, 4.5))

    # Filter out BENIGN baseline row for attack recall plot
    if "Type" in per_attack_df.columns:
        attacks_only = per_attack_df[per_attack_df["Type"] == "Attack"].copy()
    else:
        attacks_only = per_attack_df[per_attack_df.index != "BENIGN"].copy()

    if attacks_only.empty:
        ax.text(0.5, 0.5, "No attack categories available to plot", ha="center", va="center")
        ax.set_axis_off()
        return fig

    # Sort so highest detection rate is at the top
    attacks_only = attacks_only.sort_values(by="Detection Rate (%)", ascending=True)

    y_labels = list(attacks_only.index)
    rates = attacks_only["Detection Rate (%)"].to_numpy()

    # Color bars: green >= 90%, orange >= 50%, red < 50%
    colors = [
        "#2ca02c" if r >= 90.0 else ("#ff7f0e" if r >= 50.0 else "#d62728")
        for r in rates
    ]

    bars = ax.barh(y_labels, rates, color=colors, alpha=0.85, height=0.6)
    ax.set_xlim(0, 108)
    ax.set_xlabel("Detection Rate (%)", fontsize=10)
    ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
    ax.grid(axis="x", linestyle="--", alpha=0.5)

    # Annotate bar values
    for bar, rate in zip(bars, rates):
        ax.text(
            rate + 1.5,
            bar.get_y() + bar.get_height() / 2.0,
            f"{rate:.1f}%",
            va="center",
            ha="left",
            fontsize=8,
            fontweight="bold",
        )

    fig.tight_layout()
    return fig


def create_feature_importance_figure(
    top_features: List[Dict[str, Any]],
    title: str = "Top 20 Model Features by Gini Importance",
) -> plt.Figure:
    """
    Generate a horizontal bar chart of top model feature importances.

    Args:
        top_features: List of dicts with 'feature' and 'importance' keys.
        title: Plot title.

    Returns:
        matplotlib Figure object.
    """
    fig, ax = plt.subplots(figsize=(8, 5.5))

    if not top_features:
        ax.text(0.5, 0.5, "No feature importance data available", ha="center", va="center")
        ax.set_axis_off()
        return fig

    # Reverse so top feature appears at the top
    features = [item["feature"] for item in reversed(top_features[:20])]
    importances = [float(item["importance"]) * 100.0 for item in reversed(top_features[:20])]

    bars = ax.barh(features, importances, color="#1f77b4", alpha=0.85, height=0.65)
    ax.set_xlabel("Relative Importance (%)", fontsize=10)
    ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
    ax.grid(axis="x", linestyle="--", alpha=0.5)

    for bar, imp in zip(bars, importances):
        ax.text(
            imp + 0.15,
            bar.get_y() + bar.get_height() / 2.0,
            f"{imp:.2f}%",
            va="center",
            ha="left",
            fontsize=7.5,
        )

    fig.tight_layout()
    return fig
