"""
src/nta/analysis/traffic.py
---------------------------
Pure traffic analysis functions for the Network Traffic Analyzer (NTA).

This module takes the enriched predictions DataFrame (`predictions_df`) generated
by the inference engine (MVP M4) and computes high-level network statistics:
1. Overview Key Performance Indicators (KPIs): valid flow counts, attack ratios,
   total bytes and packets, unique IP addresses, time spans, and risk tiers.
2. Protocol distribution: breakdown of flows across IANA protocols (TCP, UDP, ICMP).
3. Top talkers: most active source and destination IP addresses, plus the most
   aggressive attack sources and their targeted destination ports.
4. Top targeted ports: destination port frequency mapped to standard service names
   (HTTP, HTTPS, SSH, DNS, etc.) and attack percentage per port.
5. Chronological traffic-over-time: flow volume, attack volume, and throughput
   bucketed into time windows (e.g., 5-minute intervals).

Design principles:
- Graceful degradation: all functions check for optional columns (Source IP,
  Destination IP, Protocol, Timestamp) and return structured empty DataFrames
  or `None` values rather than crashing if a column is missing from an uploaded CSV.
- Row safety: automatically filters out corrupt/empty rows (`pred_is_attack == -1`
  or `predicted_label == "INVALID_ROW"`) so invalid rows do not skew analytics.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd

from nta.logger import get_logger

logger = get_logger("nta.analysis.traffic")

# Mapping of standard IANA IP protocol numbers to human-readable names
IANA_PROTOCOLS: Dict[int, str] = {
    0: "HOPOPT/Other (0)",
    1: "ICMP (1)",
    2: "IGMP (2)",
    6: "TCP (6)",
    17: "UDP (17)",
    41: "IPv6-Route (41)",
    47: "GRE (47)",
    50: "ESP (50)",
    51: "AH (51)",
    58: "ICMPv6 (58)",
    89: "OSPF (89)",
}

# Mapping of well-known and attack-relevant destination ports to service labels
WELL_KNOWN_PORTS: Dict[int, str] = {
    20: "20 (FTP-Data)",
    21: "21 (FTP)",
    22: "22 (SSH)",
    23: "23 (Telnet)",
    25: "25 (SMTP)",
    53: "53 (DNS)",
    67: "67 (DHCP)",
    68: "68 (DHCP)",
    69: "69 (TFTP)",
    80: "80 (HTTP)",
    88: "88 (Kerberos)",
    110: "110 (POP3)",
    123: "123 (NTP)",
    143: "143 (IMAP)",
    389: "389 (LDAP)",
    443: "443 (HTTPS)",
    444: "444 (Heartbleed/SNPP)",
    445: "445 (SMB)",
    993: "993 (IMAPS)",
    995: "995 (POP3S)",
    3306: "3306 (MySQL)",
    3389: "3389 (RDP)",
    5432: "5432 (PostgreSQL)",
    8080: "8080 (HTTP-Alt)",
    8443: "8443 (HTTPS-Alt)",
}


def _find_column(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    """Find the first matching column name in df from a list of candidate names."""
    for col in candidates:
        if col in df.columns:
            return col
    # Case-insensitive search fallback
    lower_map = {c.lower(): c for c in df.columns}
    for col in candidates:
        if col.lower() in lower_map:
            return lower_map[col.lower()]
    return None


def _filter_valid_flows(df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    """
    Filter out corrupt or empty rows flagged by the inference engine.

    Returns:
        Tuple of (valid_flows_df, invalid_rows_count).
    """
    if df.empty:
        return df.copy(), 0

    invalid_mask = pd.Series(False, index=df.index)

    if "pred_is_attack" in df.columns:
        invalid_mask = invalid_mask | (df["pred_is_attack"] == -1)

    if "predicted_label" in df.columns:
        invalid_mask = invalid_mask | (df["predicted_label"] == "INVALID_ROW")

    if "risk_level" in df.columns:
        invalid_mask = invalid_mask | (df["risk_level"] == "INVALID")

    invalid_count = int(invalid_mask.sum())
    valid_df = df.loc[~invalid_mask].copy()

    return valid_df, invalid_count


def _format_protocol_name(val: Any) -> str:
    """Format numeric protocol code into human-readable label."""
    if pd.isna(val):
        return "Unknown"
    try:
        val_int = int(round(float(val)))
    except (ValueError, TypeError):
        return str(val)
    return IANA_PROTOCOLS.get(val_int, f"Proto-{val_int}")


def _format_port_label(port: Any) -> str:
    """Format port integer into service hint label."""
    if pd.isna(port):
        return "Unknown"
    try:
        port_int = int(round(float(port)))
    except (ValueError, TypeError):
        return str(port)
    return WELL_KNOWN_PORTS.get(port_int, str(port_int))


def compute_overview_kpis(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Compute high-level summary KPIs from the predictions DataFrame.

    Filters out invalid flows and computes traffic totals, detection breakdown,
    unique IP/port counts, and time span boundaries.

    Args:
        df: Predictions DataFrame from predict_flows.

    Returns:
        Dictionary containing overview KPIs.
    """
    valid_df, invalid_count = _filter_valid_flows(df)
    total_valid = len(valid_df)

    if total_valid == 0:
        return {
            "total_valid_flows": 0,
            "invalid_rows": len(df),
            "benign_flows": 0,
            "attack_flows": 0,
            "attack_ratio_pct": 0.0,
            "total_packets": None,
            "total_bytes": None,
            "unique_src_ips": None,
            "unique_dst_ips": None,
            "unique_dst_ports": None,
            "time_span_start": None,
            "time_span_end": None,
            "high_risk_flows": 0,
            "medium_risk_flows": 0,
            "low_risk_flows": 0,
        }

    # Attack vs Benign counts
    if "pred_is_attack" in valid_df.columns:
        attack_count = int((valid_df["pred_is_attack"] == 1).sum())
        benign_count = int((valid_df["pred_is_attack"] == 0).sum())
    elif "predicted_label" in valid_df.columns:
        attack_count = int((valid_df["predicted_label"] == "ATTACK").sum())
        benign_count = int((valid_df["predicted_label"] == "BENIGN").sum())
    else:
        attack_count = 0
        benign_count = total_valid

    attack_ratio = round((attack_count / total_valid * 100.0), 2) if total_valid > 0 else 0.0

    # Total Packets
    pkt_col = _find_column(valid_df, ["total_packets"])
    if pkt_col is not None and not valid_df[pkt_col].isna().all():
        total_packets: Optional[int] = int(valid_df[pkt_col].dropna().sum())
    else:
        fwd_p = _find_column(valid_df, ["Total Fwd Packets"])
        bwd_p = _find_column(valid_df, ["Total Backward Packets"])
        if fwd_p and bwd_p:
            total_packets = int(
                valid_df[fwd_p].fillna(0).sum() + valid_df[bwd_p].fillna(0).sum()
            )
        else:
            total_packets = None

    # Total Bytes
    byte_col = _find_column(valid_df, ["total_bytes"])
    if byte_col is not None and not valid_df[byte_col].isna().all():
        total_bytes: Optional[int] = int(valid_df[byte_col].dropna().sum())
    else:
        fwd_b = _find_column(valid_df, ["Total Length of Fwd Packets"])
        bwd_b = _find_column(valid_df, ["Total Length of Bwd Packets"])
        if fwd_b and bwd_b:
            total_bytes = int(
                valid_df[fwd_b].fillna(0).sum() + valid_df[bwd_b].fillna(0).sum()
            )
        else:
            total_bytes = None

    # Unique Entities
    src_ip_col = _find_column(valid_df, ["Source IP", "source_ip", "src_ip"])
    dst_ip_col = _find_column(valid_df, ["Destination IP", "destination_ip", "dst_ip"])
    dst_port_col = _find_column(valid_df, ["Destination Port", "destination_port", "dst_port"])

    unique_src_ips = int(valid_df[src_ip_col].dropna().nunique()) if src_ip_col else None
    unique_dst_ips = int(valid_df[dst_ip_col].dropna().nunique()) if dst_ip_col else None
    unique_dst_ports = int(valid_df[dst_port_col].dropna().nunique()) if dst_port_col else None

    # Time Span
    ts_col = _find_column(valid_df, ["Timestamp", "timestamp", "Time", "time"])
    time_span_start: Optional[str] = None
    time_span_end: Optional[str] = None
    if ts_col is not None:
        ts_series = pd.to_datetime(valid_df[ts_col], errors="coerce").dropna()
        if not ts_series.empty:
            time_span_start = ts_series.min().isoformat()
            time_span_end = ts_series.max().isoformat()

    # Risk level breakdown
    if "risk_level" in valid_df.columns:
        high_risk = int((valid_df["risk_level"] == "HIGH").sum())
        med_risk = int((valid_df["risk_level"] == "MEDIUM").sum())
        low_risk = int((valid_df["risk_level"] == "LOW").sum())
    else:
        high_risk = attack_count
        med_risk = 0
        low_risk = 0

    return {
        "total_valid_flows": total_valid,
        "invalid_rows": invalid_count,
        "benign_flows": benign_count,
        "attack_flows": attack_count,
        "attack_ratio_pct": attack_ratio,
        "total_packets": total_packets,
        "total_bytes": total_bytes,
        "unique_src_ips": unique_src_ips,
        "unique_dst_ips": unique_dst_ips,
        "unique_dst_ports": unique_dst_ports,
        "time_span_start": time_span_start,
        "time_span_end": time_span_end,
        "high_risk_flows": high_risk,
        "medium_risk_flows": med_risk,
        "low_risk_flows": low_risk,
    }


def compute_protocol_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute traffic volume and attack rates grouped by transport protocol.

    Maps numeric IANA protocol codes (6 -> TCP, 17 -> UDP, 1 -> ICMP) to
    human-readable labels. Degrades gracefully to an empty DataFrame if
    the Protocol column is missing.

    Args:
        df: Predictions DataFrame.

    Returns:
        DataFrame sorted by total_flows descending with columns:
        ["protocol", "total_flows", "benign_flows", "attack_flows",
         "flow_share_pct", "attack_rate_pct"].
    """
    expected_cols = [
        "protocol",
        "total_flows",
        "benign_flows",
        "attack_flows",
        "flow_share_pct",
        "attack_rate_pct",
    ]

    valid_df, _ = _filter_valid_flows(df)
    proto_col = _find_column(valid_df, ["Protocol", "protocol", "proto"])

    if proto_col is None or valid_df.empty or valid_df[proto_col].isna().all():
        return pd.DataFrame(columns=expected_cols)

    total_valid = len(valid_df)
    records = []

    for proto_val, group in valid_df.groupby(proto_col, dropna=True, observed=True):
        proto_name = _format_protocol_name(proto_val)
        cnt = len(group)
        if "pred_is_attack" in group.columns:
            att = int((group["pred_is_attack"] == 1).sum())
            ben = int((group["pred_is_attack"] == 0).sum())
        elif "predicted_label" in group.columns:
            att = int((group["predicted_label"] == "ATTACK").sum())
            ben = int((group["predicted_label"] == "BENIGN").sum())
        else:
            att = 0
            ben = cnt

        share_pct = round((cnt / total_valid * 100.0), 2) if total_valid > 0 else 0.0
        att_rate_pct = round((att / cnt * 100.0), 2) if cnt > 0 else 0.0

        records.append({
            "protocol": proto_name,
            "total_flows": cnt,
            "benign_flows": ben,
            "attack_flows": att,
            "flow_share_pct": share_pct,
            "attack_rate_pct": att_rate_pct,
        })

    res_df = pd.DataFrame(records, columns=expected_cols)
    return res_df.sort_values(by="total_flows", ascending=False).reset_index(drop=True)


def compute_top_talkers(df: pd.DataFrame, top_n: int = 10) -> Dict[str, pd.DataFrame]:
    """
    Compute top source and destination talkers and most active attack sources.

    Args:
        df: Predictions DataFrame.
        top_n: Number of top records to return per table (default 10).

    Returns:
        Dictionary containing:
        - "top_source_ips": DataFrame of most active source IPs.
        - "top_destination_ips": DataFrame of most active destination IPs.
        - "top_attack_sources": DataFrame of top attack originators with targeted ports.
    """
    src_cols = ["source_ip", "total_flows", "attack_flows", "benign_flows", "attack_rate_pct", "total_bytes"]
    dst_cols = ["destination_ip", "total_flows", "attack_flows", "benign_flows", "attack_rate_pct", "total_bytes"]
    atk_cols = ["source_ip", "attack_flows", "max_prob_attack", "unique_dst_ports_targeted", "total_bytes"]

    valid_df, _ = _filter_valid_flows(df)

    src_col = _find_column(valid_df, ["Source IP", "source_ip", "src_ip"])
    dst_ip_col = _find_column(valid_df, ["Destination IP", "destination_ip", "dst_ip"])
    dst_port_col = _find_column(valid_df, ["Destination Port", "destination_port", "dst_port"])
    byte_col = _find_column(valid_df, ["total_bytes"])

    # 1. Top Source IPs
    if src_col is not None and not valid_df.empty:
        src_records = []
        for src_val, group in valid_df.groupby(src_col, dropna=True, observed=True):
            cnt = len(group)
            if "pred_is_attack" in group.columns:
                att = int((group["pred_is_attack"] == 1).sum())
                ben = int((group["pred_is_attack"] == 0).sum())
            else:
                att = 0
                ben = cnt
            rate = round((att / cnt * 100.0), 2) if cnt > 0 else 0.0
            bytes_sum = int(group[byte_col].dropna().sum()) if byte_col is not None else 0

            src_records.append({
                "source_ip": str(src_val),
                "total_flows": cnt,
                "attack_flows": att,
                "benign_flows": ben,
                "attack_rate_pct": rate,
                "total_bytes": bytes_sum,
            })
        top_src_df = (
            pd.DataFrame(src_records, columns=src_cols)
            .sort_values(by="total_flows", ascending=False)
            .head(top_n)
            .reset_index(drop=True)
        )
    else:
        top_src_df = pd.DataFrame(columns=src_cols)

    # 2. Top Destination IPs
    if dst_ip_col is not None and not valid_df.empty:
        dst_records = []
        for dst_val, group in valid_df.groupby(dst_ip_col, dropna=True, observed=True):
            cnt = len(group)
            if "pred_is_attack" in group.columns:
                att = int((group["pred_is_attack"] == 1).sum())
                ben = int((group["pred_is_attack"] == 0).sum())
            else:
                att = 0
                ben = cnt
            rate = round((att / cnt * 100.0), 2) if cnt > 0 else 0.0
            bytes_sum = int(group[byte_col].dropna().sum()) if byte_col is not None else 0

            dst_records.append({
                "destination_ip": str(dst_val),
                "total_flows": cnt,
                "attack_flows": att,
                "benign_flows": ben,
                "attack_rate_pct": rate,
                "total_bytes": bytes_sum,
            })
        top_dst_df = (
            pd.DataFrame(dst_records, columns=dst_cols)
            .sort_values(by="total_flows", ascending=False)
            .head(top_n)
            .reset_index(drop=True)
        )
    else:
        top_dst_df = pd.DataFrame(columns=dst_cols)

    # 3. Top Attack Sources
    if src_col is not None and not valid_df.empty and "pred_is_attack" in valid_df.columns:
        attack_flows = valid_df[valid_df["pred_is_attack"] == 1]
        if not attack_flows.empty:
            atk_records = []
            for src_val, group in attack_flows.groupby(src_col, dropna=True, observed=True):
                cnt = len(group)
                max_prob = (
                    round(float(group["prob_attack"].max()), 4)
                    if "prob_attack" in group.columns
                    else 1.0
                )
                unique_ports = (
                    int(group[dst_port_col].dropna().nunique())
                    if dst_port_col is not None
                    else 0
                )
                bytes_sum = int(group[byte_col].dropna().sum()) if byte_col is not None else 0

                atk_records.append({
                    "source_ip": str(src_val),
                    "attack_flows": cnt,
                    "max_prob_attack": max_prob,
                    "unique_dst_ports_targeted": unique_ports,
                    "total_bytes": bytes_sum,
                })
            top_atk_df = (
                pd.DataFrame(atk_records, columns=atk_cols)
                .sort_values(by="attack_flows", ascending=False)
                .head(top_n)
                .reset_index(drop=True)
            )
        else:
            top_atk_df = pd.DataFrame(columns=atk_cols)
    else:
        top_atk_df = pd.DataFrame(columns=atk_cols)

    return {
        "top_source_ips": top_src_df,
        "top_destination_ips": top_dst_df,
        "top_attack_sources": top_atk_df,
    }


def compute_top_ports(df: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """
    Compute traffic and attack metrics grouped by Destination Port.

    Maps well-known ports to service labels (e.g., 80 -> "80 (HTTP)",
    443 -> "443 (HTTPS)") to assist analysts in spotting targeted services.

    Args:
        df: Predictions DataFrame.
        top_n: Number of top destination ports to return (default 10).

    Returns:
        DataFrame sorted by total_flows descending with columns:
        ["destination_port", "service_label", "total_flows", "attack_flows",
         "benign_flows", "attack_rate_pct", "total_bytes"].
    """
    expected_cols = [
        "destination_port",
        "service_label",
        "total_flows",
        "attack_flows",
        "benign_flows",
        "attack_rate_pct",
        "total_bytes",
    ]

    valid_df, _ = _filter_valid_flows(df)
    port_col = _find_column(valid_df, ["Destination Port", "destination_port", "dst_port"])
    byte_col = _find_column(valid_df, ["total_bytes"])

    if port_col is None or valid_df.empty or valid_df[port_col].isna().all():
        return pd.DataFrame(columns=expected_cols)

    records = []
    for port_val, group in valid_df.groupby(port_col, dropna=True, observed=True):
        try:
            port_int: Union[int, str] = int(round(float(port_val)))
        except (ValueError, TypeError):
            port_int = str(port_val)

        service = _format_port_label(port_val)
        cnt = len(group)

        if "pred_is_attack" in group.columns:
            att = int((group["pred_is_attack"] == 1).sum())
            ben = int((group["pred_is_attack"] == 0).sum())
        elif "predicted_label" in group.columns:
            att = int((group["predicted_label"] == "ATTACK").sum())
            ben = int((group["predicted_label"] == "BENIGN").sum())
        else:
            att = 0
            ben = cnt

        rate = round((att / cnt * 100.0), 2) if cnt > 0 else 0.0
        bytes_sum = int(group[byte_col].dropna().sum()) if byte_col is not None else 0

        records.append({
            "destination_port": port_int,
            "service_label": service,
            "total_flows": cnt,
            "attack_flows": att,
            "benign_flows": ben,
            "attack_rate_pct": rate,
            "total_bytes": bytes_sum,
        })

    res_df = pd.DataFrame(records, columns=expected_cols)
    return res_df.sort_values(by="total_flows", ascending=False).head(top_n).reset_index(drop=True)


def compute_traffic_over_time(df: pd.DataFrame, freq: str = "5min") -> pd.DataFrame:
    """
    Compute traffic volume, attack volume, and throughput bucketed by time.

    Floors timestamps to the specified frequency and groups by active intervals
    (only intervals with at least 1 flow are included, preventing huge multi-day
    empty time gap expansions).

    Args:
        df: Predictions DataFrame.
        freq: Pandas time frequency string (default "5min").

    Returns:
        DataFrame sorted chronologically with columns:
        ["time_bucket", "total_flows", "benign_flows", "attack_flows",
         "total_bytes", "avg_bytes_per_sec"].
    """
    expected_cols = [
        "time_bucket",
        "total_flows",
        "benign_flows",
        "attack_flows",
        "total_bytes",
        "avg_bytes_per_sec",
    ]

    valid_df, _ = _filter_valid_flows(df)
    ts_col = _find_column(valid_df, ["Timestamp", "timestamp", "Time", "time"])
    byte_col = _find_column(valid_df, ["total_bytes"])

    if ts_col is None or valid_df.empty:
        return pd.DataFrame(columns=expected_cols)

    # Parse timestamps
    ts_series = pd.to_datetime(valid_df[ts_col], errors="coerce")
    valid_ts_mask = ts_series.notna()

    if not valid_ts_mask.any():
        return pd.DataFrame(columns=expected_cols)

    sub_df = valid_df.loc[valid_ts_mask].copy()
    try:
        sub_df["time_bucket"] = ts_series.loc[valid_ts_mask].dt.floor(freq)
    except Exception as e:
        logger.warning(f"Failed to floor timestamp with freq '{freq}': {e}. Falling back to 5min.")
        sub_df["time_bucket"] = ts_series.loc[valid_ts_mask].dt.floor("5min")

    # Duration of bucket in seconds for throughput calculation
    try:
        bucket_seconds = float(pd.to_timedelta(freq).total_seconds())
    except Exception:
        bucket_seconds = 300.0

    if bucket_seconds <= 0:
        bucket_seconds = 300.0

    records = []
    for bucket_ts, group in sub_df.groupby("time_bucket", observed=True):
        cnt = len(group)
        if "pred_is_attack" in group.columns:
            att = int((group["pred_is_attack"] == 1).sum())
            ben = int((group["pred_is_attack"] == 0).sum())
        elif "predicted_label" in group.columns:
            att = int((group["predicted_label"] == "ATTACK").sum())
            ben = int((group["predicted_label"] == "BENIGN").sum())
        else:
            att = 0
            ben = cnt

        bytes_sum = int(group[byte_col].dropna().sum()) if byte_col is not None else 0
        avg_bps = round(bytes_sum / bucket_seconds, 2) if bucket_seconds > 0 else 0.0

        records.append({
            "time_bucket": bucket_ts,
            "total_flows": cnt,
            "benign_flows": ben,
            "attack_flows": att,
            "total_bytes": bytes_sum,
            "avg_bytes_per_sec": avg_bps,
        })

    res_df = pd.DataFrame(records, columns=expected_cols)
    return res_df.sort_values(by="time_bucket", ascending=True).reset_index(drop=True)


def analyze_traffic(
    df: pd.DataFrame,
    top_n: int = 10,
    time_freq: str = "5min",
) -> Dict[str, Any]:
    """
    Convenience wrapper that runs the complete traffic analysis pipeline.

    Computes:
    - "kpis": Dictionary of summary metrics.
    - "protocols": DataFrame of transport protocol breakdown.
    - "top_talkers": Dictionary of top source, destination, and attack IPs.
    - "top_ports": DataFrame of most targeted destination ports.
    - "traffic_over_time": Chronological time-series DataFrame.

    Args:
        df: Predictions DataFrame from predict_flows.
        top_n: Number of top talkers/ports to retain.
        time_freq: Time window aggregation frequency (default "5min").

    Returns:
        Structured dictionary containing all analytical artifacts.
    """
    return {
        "kpis": compute_overview_kpis(df),
        "protocols": compute_protocol_distribution(df),
        "top_talkers": compute_top_talkers(df, top_n=top_n),
        "top_ports": compute_top_ports(df, top_n=top_n),
        "traffic_over_time": compute_traffic_over_time(df, freq=time_freq),
    }
