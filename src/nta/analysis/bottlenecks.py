"""
src/nta/analysis/bottlenecks.py
-------------------------------
Packet size distribution analysis, rolling-window traffic statistics, and
network bottleneck detection engine for the Network Traffic Analyzer (NTA).

This module implements Phase 6 roadmap capabilities:
1. Packet size distribution across standard network frame buckets.
2. Event-time rolling-window tracking of bandwidth, packet rates, jitter, and TCP retransmissions.
3. Multi-indicator bottleneck detection engine identifying:
   - Sustained high bandwidth link utilization (congestion).
   - Elevated TCP retransmissions (packet loss / transport degradation).
   - High inter-arrival packet jitter / latency variance.
   - Single-host bandwidth dominance (starvation / hogging).
"""

from __future__ import annotations

import collections
import datetime
from dataclasses import asdict, dataclass
from typing import Any, Deque, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from nta.config import get_config
from nta.logger import get_logger

logger = get_logger("nta.analysis.bottlenecks")

# Standard 6 packet size distribution buckets
PACKET_SIZE_BUCKETS: List[Tuple[str, float, float]] = [
    ("0-64 B (Control/Tiny)", 0.0, 64.0),
    ("65-256 B (Small)", 64.0, 256.0),
    ("257-512 B (Medium)", 256.0, 512.0),
    ("513-1024 B (Large)", 512.0, 1024.0),
    ("1025-1500 B (MTU)", 1024.0, 1500.0),
    (">1500 B (Jumbo)", 1500.0, float("inf")),
]


@dataclass
class BottleneckFinding:
    """
    Structured alert record for an identified network bottleneck or degradation event.

    Attributes:
        indicator_type: Category of performance bottleneck ('SUSTAINED_HIGH_UTILIZATION',
                        'TCP_RETRANSMISSIONS', 'HIGH_JITTER', 'HOST_BANDWIDTH_DOMINANCE').
        severity: Threat/degradation severity tier ('MEDIUM', 'HIGH', 'CRITICAL').
        window_start: ISO-8601 string of window start time (or None for global finding).
        window_end: ISO-8601 string of window end time (or None for global finding).
        metric_value: Measured value of the degraded metric.
        threshold: Configured threshold that was exceeded.
        entity: Network entity affected (e.g., host IP, 'network_link', 'tcp_transport').
        description: Human-readable diagnostic description of the bottleneck.
    """

    indicator_type: str
    severity: str  # 'MEDIUM' | 'HIGH' | 'CRITICAL'
    window_start: Optional[str]
    window_end: Optional[str]
    metric_value: float
    threshold: float
    entity: str
    description: str

    def to_dict(self) -> Dict[str, Any]:
        """Convert finding dataclass to a plain serializable dictionary."""
        return asdict(self)


def _extract_flow_metrics(row_or_dict: Any) -> Tuple[float, float, float, float, int]:
    """
    Extract (timestamp_epoch, total_bytes, total_packets, jitter_ms, retransmissions)
    safely across both PCAP flow dicts and CIC-IDS2017 DataFrames.
    """
    get_fn = row_or_dict.get if hasattr(row_or_dict, "get") else (lambda k, d=None: getattr(row_or_dict, k, d))

    # 1. Timestamp (epoch float)
    st = get_fn("start_time", None)
    if st is not None and not pd.isna(st):
        try:
            ts = float(st)
        except (ValueError, TypeError):
            ts = 0.0
    else:
        ts_raw = get_fn("Timestamp", None)
        if ts_raw is not None and not pd.isna(ts_raw):
            if isinstance(ts_raw, (int, float)):
                ts = float(ts_raw)
            else:
                try:
                    dt = pd.to_datetime(ts_raw)
                    ts = float(dt.timestamp())
                except Exception:
                    ts = 0.0
        else:
            ts = 0.0

    # 2. Total Bytes
    fwd_b = get_fn("Total Length of Fwd Packets", None)
    bwd_b = get_fn("Total Length of Bwd Packets", None)
    try:
        fwd_b_val = float(fwd_b) if fwd_b is not None and not pd.isna(fwd_b) else 0.0
    except (ValueError, TypeError):
        fwd_b_val = 0.0
    try:
        bwd_b_val = float(bwd_b) if bwd_b is not None and not pd.isna(bwd_b) else 0.0
    except (ValueError, TypeError):
        bwd_b_val = 0.0

    total_bytes = fwd_b_val + bwd_b_val
    if total_bytes <= 0.0:
        # Fallback to Flow Bytes/s * duration
        bytes_rate = get_fn("Flow Bytes/s", None)
        duration_us = get_fn("Flow Duration", None)
        try:
            if bytes_rate is not None and duration_us is not None:
                br = float(bytes_rate)
                dur = float(duration_us)
                if not pd.isna(br) and not pd.isna(dur) and br > 0 and dur > 0:
                    total_bytes = br * (dur / 1_000_000.0)
        except (ValueError, TypeError):
            pass

    # 3. Total Packets
    fwd_p = get_fn("Total Fwd Packets", None)
    bwd_p = get_fn("Total Backward Packets", None)
    try:
        fwd_p_val = float(fwd_p) if fwd_p is not None and not pd.isna(fwd_p) else 0.0
    except (ValueError, TypeError):
        fwd_p_val = 0.0
    try:
        bwd_p_val = float(bwd_p) if bwd_p is not None and not pd.isna(bwd_p) else 0.0
    except (ValueError, TypeError):
        bwd_p_val = 0.0

    total_pkts = fwd_p_val + bwd_p_val
    if total_pkts <= 0.0:
        # Fallback to Flow Packets/s * duration
        pkt_rate = get_fn("Flow Packets/s", None)
        duration_us = get_fn("Flow Duration", None)
        try:
            if pkt_rate is not None and duration_us is not None:
                pr = float(pkt_rate)
                dur = float(duration_us)
                if not pd.isna(pr) and not pd.isna(dur) and pr > 0 and dur > 0:
                    total_pkts = max(1.0, pr * (dur / 1_000_000.0))
        except (ValueError, TypeError):
            pass

    # 4. Jitter (ms) from 'Flow IAT Std' (which is in microseconds)
    iat_std_us = get_fn("Flow IAT Std", None)
    try:
        if iat_std_us is not None and not pd.isna(iat_std_us):
            val = float(iat_std_us)
            jitter_ms = (val / 1000.0) if val > 0.0 else 0.0
        else:
            jitter_ms = 0.0
    except (ValueError, TypeError):
        jitter_ms = 0.0

    # 5. TCP Retransmissions
    retx_raw = get_fn("TCP Retransmissions", None)
    try:
        retx = int(float(retx_raw)) if retx_raw is not None and not pd.isna(retx_raw) else 0
    except (ValueError, TypeError):
        retx = 0

    return (ts, max(0.0, total_bytes), max(0.0, total_pkts), max(0.0, jitter_ms), max(0, retx))


def compute_packet_size_distribution(df_or_flows: Union[pd.DataFrame, List[Dict[str, Any]]]) -> pd.DataFrame:
    """
    Compute packet size distribution across 6 standard network frame size buckets:
    - 0-64 B (Control/Tiny)
    - 65-256 B (Small)
    - 257-512 B (Medium)
    - 513-1024 B (Large)
    - 1025-1500 B (MTU)
    - >1500 B (Jumbo)

    Uses 'Average Packet Size' if present, falling back to total_bytes / total_packets.

    Args:
        df_or_flows: Input pandas DataFrame or list of flow dictionaries.

    Returns:
        DataFrame with columns ['size_bucket', 'flow_count', 'share_pct', 'attack_flows'].
    """
    if isinstance(df_or_flows, list):
        df = pd.DataFrame(df_or_flows)
    else:
        df = df_or_flows.copy()

    # Filter out invalid rows if prediction flags are present
    if "pred_is_attack" in df.columns:
        df = df[df["pred_is_attack"] != -1]
    if "predicted_label" in df.columns:
        df = df[df["predicted_label"] != "INVALID_ROW"]

    total_flows = len(df)

    # Detect attack indicator column if present
    is_attack_mask = np.zeros(total_flows, dtype=bool)
    for col in ["is_attack_pred", "pred_is_attack", "is_attack", "is_alert"]:
        if col in df.columns:
            series = pd.to_numeric(df[col], errors="coerce").fillna(0)
            is_attack_mask = (series == 1).values
            break
    else:
        for lbl_col in ["label_pred", "predicted_label", "Label", "label"]:
            if lbl_col in df.columns:
                is_attack_mask = (df[lbl_col].astype(str).str.upper() != "BENIGN").values
                break

    # Extract average packet sizes per flow
    if "Average Packet Size" in df.columns:
        sizes = pd.to_numeric(df["Average Packet Size"], errors="coerce").values
    else:
        sizes = np.full(total_flows, np.nan, dtype=np.float32)

    # Impute missing sizes from total_bytes / total_packets
    nan_mask = np.isnan(sizes)
    if np.any(nan_mask) and total_flows > 0:
        imputed_sizes = []
        for idx in range(total_flows):
            if nan_mask[idx]:
                row = df.iloc[idx]
                _, b, p, _, _ = _extract_flow_metrics(row)
                avg_sz = (b / p) if p > 0 else 0.0
                imputed_sizes.append(avg_sz)
            else:
                imputed_sizes.append(sizes[idx])
        sizes = np.array(imputed_sizes, dtype=np.float32)

    sizes = np.nan_to_num(sizes, nan=0.0)

    rows: List[Dict[str, Any]] = []
    for bucket_label, low, high in PACKET_SIZE_BUCKETS:
        if np.isinf(high):
            in_bucket = sizes > low
        elif low == 0.0:
            in_bucket = (sizes >= low) & (sizes <= high)
        else:
            in_bucket = (sizes > low) & (sizes <= high)

        count = int(np.sum(in_bucket))
        share = round((count / total_flows * 100.0), 2) if total_flows > 0 else 0.0
        attack_count = int(np.sum(in_bucket & is_attack_mask))

        rows.append({
            "size_bucket": bucket_label,
            "flow_count": count,
            "share_pct": share,
            "attack_flows": attack_count,
        })

    return pd.DataFrame(rows)


class RollingWindowTracker:
    """
    Event-time sliding/rolling window traffic aggregator.

    Aggregates flows into discrete time windows (e.g. 10.0 seconds) and tracks:
    - Bandwidth throughput (bytes/second) and link capacity utilization (%)
    - Flow counts, packet totals, and average inter-arrival jitter (ms)
    - TCP retransmissions and retransmission loss percentage
    - Top host bandwidth contributors and their dominance percentage
    """

    def __init__(
        self,
        window_seconds: float = 10.0,
        max_windows: int = 360,
        link_capacity_bytes_per_sec: float = 1250000.0,
    ) -> None:
        """
        Initialize the rolling window tracker.

        Args:
            window_seconds: Duration in seconds of each rolling window bucket.
            max_windows: Bounded capacity of rolling windows stored in deque.
            link_capacity_bytes_per_sec: Reference link capacity in Bytes/s (default: 1.25 MB/s = 10 Mbps).
        """
        self.window_seconds = float(window_seconds)
        self.max_windows = int(max_windows)
        self.link_capacity_bytes_per_sec = float(link_capacity_bytes_per_sec)
        self.windows: Deque[Dict[str, Any]] = collections.deque(maxlen=self.max_windows)

    def add_flows(self, df_or_flows: Union[pd.DataFrame, List[Dict[str, Any]]]) -> None:
        """
        Process a collection of flows into event-time rolling window buckets.

        Args:
            df_or_flows: DataFrame or list of flow dictionaries.
        """
        if isinstance(df_or_flows, list):
            df = pd.DataFrame(df_or_flows)
        else:
            df = df_or_flows.copy()

        if df.empty:
            return

        # Filter out invalid rows
        if "pred_is_attack" in df.columns:
            df = df[df["pred_is_attack"] != -1]
        if "predicted_label" in df.columns:
            df = df[df["predicted_label"] != "INVALID_ROW"]

        if df.empty:
            return

        # Extract normalized metrics per flow
        extracted_rows: List[Dict[str, Any]] = []
        has_retx = "TCP Retransmissions" in df.columns

        for idx in range(len(df)):
            row = df.iloc[idx]
            ts, b, p, j, r = _extract_flow_metrics(row)
            src_ip = str(row.get("Source IP") or "").strip() if "Source IP" in df.columns else ""

            extracted_rows.append({
                "ts": ts,
                "bytes": b,
                "packets": p,
                "jitter_ms": j,
                "retx": r,
                "src_ip": src_ip,
            })

        ext_df = pd.DataFrame(extracted_rows)

        # Floor timestamps to window_seconds
        w_sec = self.window_seconds
        # If all timestamps are 0.0, use relative index
        if (ext_df["ts"] == 0.0).all():
            bucket_floors = np.zeros(len(ext_df), dtype=float)
        else:
            bucket_floors = np.floor(ext_df["ts"] / w_sec) * w_sec

        ext_df["bucket_floor"] = bucket_floors

        # Group chronologically by bucket floor
        grouped = ext_df.groupby("bucket_floor", sort=True)
        for b_floor, group in grouped:
            # Timestamp labels
            if b_floor == 0.0:
                w_start_str = "Window-000"
                w_end_str = f"Window-{int(w_sec)}s"
            else:
                try:
                    dt_start = datetime.datetime.fromtimestamp(b_floor, tz=datetime.timezone.utc)
                    dt_end = datetime.datetime.fromtimestamp(b_floor + w_sec, tz=datetime.timezone.utc)
                    w_start_str = dt_start.isoformat()
                    w_end_str = dt_end.isoformat()
                except Exception:
                    w_start_str = str(b_floor)
                    w_end_str = str(b_floor + w_sec)

            f_count = len(group)
            tot_bytes = float(group["bytes"].sum())
            tot_pkts = float(group["packets"].sum())
            bytes_sec = float(tot_bytes / w_sec)
            util_pct = min(100.0, float((bytes_sec / self.link_capacity_bytes_per_sec) * 100.0))
            avg_j = float(group["jitter_ms"].mean()) if f_count > 0 else 0.0
            tot_retx = int(group["retx"].sum()) if has_retx else 0
            retx_rate = float((tot_retx / tot_pkts) * 100.0) if tot_pkts > 0 else 0.0

            # Host bandwidth dominance in window
            valid_hosts = group[group["src_ip"] != ""]
            if not valid_hosts.empty:
                host_sums = valid_hosts.groupby("src_ip")["bytes"].sum()
                top_h_ip = str(host_sums.idxmax())
                top_h_bytes = float(host_sums.max())
                top_h_share = float((top_h_bytes / tot_bytes) * 100.0) if tot_bytes > 0 else 0.0
            else:
                top_h_ip = "N/A"
                top_h_bytes = 0.0
                top_h_share = 0.0

            win_record = {
                "window_start": w_start_str,
                "window_end": w_end_str,
                "flow_count": f_count,
                "total_bytes": tot_bytes,
                "total_packets": tot_pkts,
                "bytes_per_sec": round(bytes_sec, 2),
                "utilization_pct": round(util_pct, 2),
                "avg_jitter_ms": round(avg_j, 2),
                "tcp_retransmissions": tot_retx,
                "retransmission_rate_pct": round(retx_rate, 2),
                "top_host_ip": top_h_ip,
                "top_host_bytes": round(top_h_bytes, 2),
                "top_host_share_pct": round(top_h_share, 2),
            }
            self.windows.append(win_record)

    def to_dataframe(self) -> pd.DataFrame:
        """Export accumulated rolling windows to a DataFrame."""
        columns = [
            "window_start",
            "window_end",
            "flow_count",
            "total_bytes",
            "total_packets",
            "bytes_per_sec",
            "utilization_pct",
            "avg_jitter_ms",
            "tcp_retransmissions",
            "retransmission_rate_pct",
            "top_host_ip",
            "top_host_bytes",
            "top_host_share_pct",
        ]
        if not self.windows:
            return pd.DataFrame(columns=columns)
        return pd.DataFrame(list(self.windows), columns=columns)


def detect_bottlenecks(
    flows_or_df: Union[pd.DataFrame, List[Dict[str, Any]]],
    config_overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Run multi-indicator bottleneck analysis across network flows.

    Evaluates:
    1. SUSTAINED_HIGH_UTILIZATION: Runs of consecutive windows with >= high_utilization_pct.
    2. TCP_RETRANSMISSIONS: High retransmission counts and percentages.
    3. HIGH_JITTER: High inter-arrival packet time standard deviation.
    4. HOST_BANDWIDTH_DOMINANCE: Single source host consuming disproportionate bandwidth.

    Args:
        flows_or_df: Pandas DataFrame or list of flow dictionaries.
        config_overrides: Optional dictionary of threshold overrides.

    Returns:
        Dictionary with keys:
        - 'rolling_windows': DataFrame of rolling window stats.
        - 'packet_size_distribution': DataFrame of packet size histogram.
        - 'findings': List of BottleneckFinding instances.
        - 'summary': High-level performance metrics dictionary.
    """
    cfg = get_config().get("bottlenecks", {})
    if config_overrides:
        cfg = {**cfg, **config_overrides}

    w_sec = float(cfg.get("window_seconds", 10.0))
    max_w = int(cfg.get("max_rolling_windows", 360))
    link_cap = float(cfg.get("link_capacity_bytes_per_sec", 1250000.0))
    high_util_pct = float(cfg.get("high_utilization_pct", 70.0))
    sustained_w = int(cfg.get("sustained_windows", 3))
    retx_min_cnt = int(cfg.get("retransmission_min_count", 5))
    retx_rate_pct = float(cfg.get("retransmission_rate_pct", 5.0))
    high_jitter_ms = float(cfg.get("high_jitter_ms", 50.0))
    host_dom_pct = float(cfg.get("host_dominance_pct", 60.0))
    host_dom_min_b = float(cfg.get("host_dominance_min_bytes", 10000))

    # Convert to DataFrame if list of dicts
    if isinstance(flows_or_df, list):
        df = pd.DataFrame(flows_or_df)
    else:
        df = flows_or_df.copy()

    # Exclude invalid rows if present
    if "pred_is_attack" in df.columns:
        df = df[df["pred_is_attack"] != -1]
    if "predicted_label" in df.columns:
        df = df[df["predicted_label"] != "INVALID_ROW"]

    # 1. Packet size distribution
    packet_size_dist = compute_packet_size_distribution(df)

    # 2. Rolling window tracking
    tracker = RollingWindowTracker(
        window_seconds=w_sec,
        max_windows=max_w,
        link_capacity_bytes_per_sec=link_cap,
    )
    tracker.add_flows(df)
    rw_df = tracker.to_dataframe()

    findings: List[BottleneckFinding] = []

    # Check if TCP Retransmissions was present in the dataset
    has_retx_col = "TCP Retransmissions" in df.columns

    # -------------------------------------------------------------------------
    # Indicator 1: SUSTAINED_HIGH_UTILIZATION
    # -------------------------------------------------------------------------
    if not rw_df.empty:
        curr_run: List[Dict[str, Any]] = []
        for _, row in rw_df.iterrows():
            if float(row["utilization_pct"]) >= high_util_pct:
                curr_run.append(row.to_dict())
            else:
                if len(curr_run) >= sustained_w:
                    peak_u = max(float(r["utilization_pct"]) for r in curr_run)
                    sev = "CRITICAL" if peak_u >= 90.0 else "HIGH"
                    findings.append(
                        BottleneckFinding(
                            indicator_type="SUSTAINED_HIGH_UTILIZATION",
                            severity=sev,
                            window_start=curr_run[0]["window_start"],
                            window_end=curr_run[-1]["window_end"],
                            metric_value=round(peak_u, 2),
                            threshold=high_util_pct,
                            entity="network_link",
                            description=(
                                f"Sustained bandwidth congestion: {len(curr_run)} consecutive windows "
                                f"exceeded {high_util_pct}% link capacity (peak: {peak_u:.1f}% on "
                                f"{link_cap / 1e6:.1f} MB/s link)"
                            ),
                        )
                    )
                curr_run = []

        if len(curr_run) >= sustained_w:
            peak_u = max(float(r["utilization_pct"]) for r in curr_run)
            sev = "CRITICAL" if peak_u >= 90.0 else "HIGH"
            findings.append(
                BottleneckFinding(
                    indicator_type="SUSTAINED_HIGH_UTILIZATION",
                    severity=sev,
                    window_start=curr_run[0]["window_start"],
                    window_end=curr_run[-1]["window_end"],
                    metric_value=round(peak_u, 2),
                    threshold=high_util_pct,
                    entity="network_link",
                    description=(
                        f"Sustained bandwidth congestion: {len(curr_run)} consecutive windows "
                        f"exceeded {high_util_pct}% link capacity (peak: {peak_u:.1f}% on "
                        f"{link_cap / 1e6:.1f} MB/s link)"
                    ),
                )
            )

    # -------------------------------------------------------------------------
    # Indicator 2: TCP_RETRANSMISSIONS (Graceful: skips if col absent)
    # -------------------------------------------------------------------------
    if has_retx_col and not rw_df.empty:
        for _, row in rw_df.iterrows():
            r_cnt = int(row["tcp_retransmissions"])
            r_rate = float(row["retransmission_rate_pct"])
            if r_cnt >= retx_min_cnt and r_rate >= retx_rate_pct:
                sev = "HIGH" if r_rate >= 15.0 else "MEDIUM"
                findings.append(
                    BottleneckFinding(
                        indicator_type="TCP_RETRANSMISSIONS",
                        severity=sev,
                        window_start=row["window_start"],
                        window_end=row["window_end"],
                        metric_value=round(r_rate, 2),
                        threshold=retx_rate_pct,
                        entity="tcp_transport",
                        description=(
                            f"Elevated TCP retransmissions: {r_cnt} retransmissions "
                            f"({r_rate:.1f}% packet loss rate) in window"
                        ),
                    )
                )

    # -------------------------------------------------------------------------
    # Indicator 3: HIGH_JITTER
    # -------------------------------------------------------------------------
    if not rw_df.empty:
        for _, row in rw_df.iterrows():
            j_val = float(row["avg_jitter_ms"])
            if j_val >= high_jitter_ms:
                sev = "HIGH" if j_val >= (2.0 * high_jitter_ms) else "MEDIUM"
                findings.append(
                    BottleneckFinding(
                        indicator_type="HIGH_JITTER",
                        severity=sev,
                        window_start=row["window_start"],
                        window_end=row["window_end"],
                        metric_value=round(j_val, 2),
                        threshold=high_jitter_ms,
                        entity="network_latency",
                        description=(
                            f"High inter-arrival packet jitter: {j_val:.1f} ms exceeds "
                            f"{high_jitter_ms:.1f} ms threshold in window"
                        ),
                    )
                )

    # -------------------------------------------------------------------------
    # Indicator 4: HOST_BANDWIDTH_DOMINANCE
    # -------------------------------------------------------------------------
    if "Source IP" in df.columns and not df.empty:
        # Extract total bytes per row
        row_bytes: List[float] = []
        for idx in range(len(df)):
            _, b, _, _, _ = _extract_flow_metrics(df.iloc[idx])
            row_bytes.append(b)

        df_dom = df.copy()
        df_dom["_extracted_bytes"] = row_bytes
        valid_src = df_dom[df_dom["Source IP"].astype(str).str.strip() != ""]

        if not valid_src.empty:
            host_totals = valid_src.groupby("Source IP")["_extracted_bytes"].sum()
            tot_net_bytes = float(df_dom["_extracted_bytes"].sum())
            if not host_totals.empty and tot_net_bytes >= host_dom_min_b:
                top_ip = str(host_totals.idxmax())
                top_b = float(host_totals.max())
                share_pct = (top_b / tot_net_bytes) * 100.0

                if share_pct >= host_dom_pct:
                    sev = "HIGH" if share_pct >= 80.0 else "MEDIUM"
                    findings.append(
                        BottleneckFinding(
                            indicator_type="HOST_BANDWIDTH_DOMINANCE",
                            severity=sev,
                            window_start=None,
                            window_end=None,
                            metric_value=round(share_pct, 2),
                            threshold=host_dom_pct,
                            entity=top_ip,
                            description=(
                                f"Host bandwidth dominance: {top_ip} consumed {top_b:,.0f} bytes "
                                f"({share_pct:.1f}% of overall network traffic)"
                            ),
                        )
                    )

    # -------------------------------------------------------------------------
    # Executive Summary Metrics
    # -------------------------------------------------------------------------
    total_w = len(rw_df)
    peak_bps = float(rw_df["bytes_per_sec"].max()) if not rw_df.empty else 0.0
    peak_u = float(rw_df["utilization_pct"].max()) if not rw_df.empty else 0.0

    # Overall average jitter
    all_jitters = []
    tot_retx = 0
    for idx in range(len(df)):
        _, _, _, j, r = _extract_flow_metrics(df.iloc[idx])
        if j > 0.0:
            all_jitters.append(j)
        tot_retx += r

    overall_jitter = float(np.mean(all_jitters)) if all_jitters else 0.0

    findings_counter = collections.Counter([f.indicator_type for f in findings])

    summary = {
        "total_windows": total_w,
        "peak_bytes_per_sec": round(peak_bps, 2),
        "peak_utilization_pct": round(peak_u, 2),
        "overall_avg_jitter_ms": round(overall_jitter, 2),
        "total_retransmissions": tot_retx,
        "total_findings": len(findings),
        "findings_by_type": dict(findings_counter),
    }

    return {
        "rolling_windows": rw_df,
        "packet_size_distribution": packet_size_dist,
        "findings": findings,
        "summary": summary,
    }
