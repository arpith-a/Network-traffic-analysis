"""
src/nta/capture/flow_builder.py
-------------------------------
Bidirectional 5-tuple network flow aggregation and live feature calculation.

This module aggregates individual ParsedPacket instances into canonical
bidirectional network flows. It tracks forward/backward packet statistics,
inter-arrival times (IATs), and TCP control flags, and serializes finalized flows
into dictionary records containing the exact 20 live features specified in
models/live_feature_spec.json plus comprehensive connection metadata for
subsequent traffic analysis and ML classification.
"""

from __future__ import annotations

import datetime
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from nta.capture.parser import ParsedPacket
from nta.config import get_path
from nta.logger import get_logger

logger = get_logger("nta.capture.flow_builder")

# Exact list of 20 live features ordered by feature specification
LIVE_FEATURE_NAMES: List[str] = [
    "Average Packet Size",
    "Bwd Packet Length Mean",
    "Packet Length Variance",
    "Bwd Packet Length Std",
    "Packet Length Std",
    "Total Length of Fwd Packets",
    "Destination Port",
    "Total Length of Bwd Packets",
    "Fwd Packet Length Max",
    "Flow IAT Max",
    "Fwd Packet Length Mean",
    "Flow IAT Mean",
    "Flow IAT Std",
    "Flow Bytes/s",
    "Bwd Packet Length Min",
    "Flow Duration",
    "Flow IAT Min",
    "Min Packet Length",
    "Flow Packets/s",
    "Fwd Packet Length Min",
]


@dataclass
class ActiveFlow:
    """
    Internal accumulator for an in-progress bidirectional network flow.
    """

    # Canonical 5-tuple orientation established by the initial packet
    fwd_src_ip: str
    fwd_dst_ip: str
    fwd_src_port: int
    fwd_dst_port: int
    protocol: int

    # Timing accumulators (seconds)
    start_time: float
    last_time: float
    timestamps: List[float] = field(default_factory=list)

    # Packet length accumulators (bytes)
    fwd_lengths: List[int] = field(default_factory=list)
    bwd_lengths: List[int] = field(default_factory=list)
    all_lengths: List[int] = field(default_factory=list)

    # TCP flag accumulators
    tcp_flag_counts: Dict[str, int] = field(
        default_factory=lambda: {
            "fin": 0,
            "syn": 0,
            "rst": 0,
            "psh": 0,
            "ack": 0,
            "urg": 0,
        }
    )

    # State tracking for teardown
    fwd_fin_seen: bool = False
    bwd_fin_seen: bool = False
    rst_seen: bool = False

    # TCP retransmission tracking
    seen_tcp_segments: Set[Tuple[str, int, int]] = field(default_factory=set)
    tcp_retransmissions: int = 0

    def add_packet(self, pkt: ParsedPacket, is_forward: bool) -> None:
        """Update flow accumulators with an incoming packet."""
        if pkt.timestamp < self.start_time:
            self.start_time = pkt.timestamp
        if pkt.timestamp > self.last_time:
            self.last_time = pkt.timestamp
        self.timestamps.append(pkt.timestamp)

        pkt_len = pkt.packet_len
        self.all_lengths.append(pkt_len)

        if is_forward:
            self.fwd_lengths.append(pkt_len)
            if pkt.tcp_flags.get("fin"):
                self.fwd_fin_seen = True
        else:
            self.bwd_lengths.append(pkt_len)
            if pkt.tcp_flags.get("fin"):
                self.bwd_fin_seen = True

        if pkt.tcp_flags.get("rst"):
            self.rst_seen = True

        for flag_name, is_set in pkt.tcp_flags.items():
            if is_set and flag_name in self.tcp_flag_counts:
                self.tcp_flag_counts[flag_name] += 1

        # TCP retransmission tracking
        if pkt.protocol == 6 and pkt.tcp_seq is not None:
            direction = "fwd" if is_forward else "bwd"
            is_syn = pkt.tcp_flags.get("syn", False) and not pkt.tcp_flags.get("ack", False)
            if pkt.payload_len > 0 or is_syn:
                seg_key = (direction, int(pkt.tcp_seq), int(pkt.payload_len))
                if seg_key in self.seen_tcp_segments:
                    self.tcp_retransmissions += 1
                else:
                    self.seen_tcp_segments.add(seg_key)

    def to_flow_dict(self) -> Dict[str, Any]:
        """
        Finalize accumulators into a dictionary record with exact contract features.
        """
        # Sort timestamps to ensure monotonic non-decreasing order for out-of-order packets
        sorted_ts = sorted(self.timestamps) if self.timestamps else [self.start_time]
        self.start_time = sorted_ts[0]
        self.last_time = sorted_ts[-1]

        # Duration calculation in microseconds
        duration_sec = max(0.0, self.last_time - self.start_time)
        flow_duration_us = duration_sec * 1_000_000.0

        # Inter-arrival times (microseconds)
        if len(sorted_ts) > 1:
            diffs_sec = np.maximum(0.0, np.diff(sorted_ts))
            iats_us = diffs_sec * 1_000_000.0
            flow_iat_min = float(np.min(iats_us))
            flow_iat_max = float(np.max(iats_us))
            flow_iat_mean = float(np.mean(iats_us))
            flow_iat_std = float(np.std(iats_us, ddof=0)) if len(iats_us) > 1 else 0.0
        else:
            flow_iat_min = 0.0
            flow_iat_max = 0.0
            flow_iat_mean = 0.0
            flow_iat_std = 0.0

        # Packet length statistics
        total_fwd_bytes = float(sum(self.fwd_lengths))
        total_bwd_bytes = float(sum(self.bwd_lengths))
        total_bytes = float(sum(self.all_lengths))
        total_packets = len(self.all_lengths)

        fwd_len_min = float(np.min(self.fwd_lengths)) if self.fwd_lengths else 0.0
        fwd_len_max = float(np.max(self.fwd_lengths)) if self.fwd_lengths else 0.0
        fwd_len_mean = float(np.mean(self.fwd_lengths)) if self.fwd_lengths else 0.0

        bwd_len_min = float(np.min(self.bwd_lengths)) if self.bwd_lengths else 0.0
        bwd_len_mean = float(np.mean(self.bwd_lengths)) if self.bwd_lengths else 0.0
        bwd_len_std = float(np.std(self.bwd_lengths, ddof=0)) if len(self.bwd_lengths) > 1 else 0.0

        min_packet_len = float(np.min(self.all_lengths)) if self.all_lengths else 0.0
        avg_packet_size = float(total_bytes / total_packets) if total_packets > 0 else 0.0
        packet_len_std = float(np.std(self.all_lengths, ddof=0)) if total_packets > 1 else 0.0
        packet_len_var = float(np.var(self.all_lengths, ddof=0)) if total_packets > 1 else 0.0

        # Rate calculations (set to np.nan for single-packet / zero-duration flows so imputer handles it)
        if duration_sec <= 0.0:
            flow_bytes_s = float(np.nan)
            flow_packets_s = float(np.nan)
        else:
            flow_bytes_s = float(total_bytes / duration_sec)
            flow_packets_s = float(total_packets / duration_sec)

        # Assemble record
        flow_id = (
            f"{self.fwd_src_ip}:{self.fwd_src_port}-"
            f"{self.fwd_dst_ip}:{self.fwd_dst_port}-{self.protocol}"
        )
        iso_timestamp = datetime.datetime.fromtimestamp(
            self.start_time, tz=datetime.timezone.utc
        ).isoformat()

        record: Dict[str, Any] = {
            # Metadata for UI, Analysis & Storage
            "Flow ID": flow_id,
            "Source IP": self.fwd_src_ip,
            "Destination IP": self.fwd_dst_ip,
            "Source Port": self.fwd_src_port,
            "Destination Port": float(self.fwd_dst_port),
            "Protocol": self.protocol,
            "Timestamp": iso_timestamp,
            "start_time": self.start_time,
            "last_time": self.last_time,
            "Total Fwd Packets": float(len(self.fwd_lengths)),
            "Total Backward Packets": float(len(self.bwd_lengths)),
            "FIN Flag Count": float(self.tcp_flag_counts["fin"]),
            "SYN Flag Count": float(self.tcp_flag_counts["syn"]),
            "RST Flag Count": float(self.tcp_flag_counts["rst"]),
            "PSH Flag Count": float(self.tcp_flag_counts["psh"]),
            "ACK Flag Count": float(self.tcp_flag_counts["ack"]),
            "URG Flag Count": float(self.tcp_flag_counts["urg"]),
            "TCP Retransmissions": int(self.tcp_retransmissions),
            # Exact 20 Live Features in models/live_feature_spec.json
            "Average Packet Size": np.float32(avg_packet_size),
            "Bwd Packet Length Mean": np.float32(bwd_len_mean),
            "Packet Length Variance": np.float32(packet_len_var),
            "Bwd Packet Length Std": np.float32(bwd_len_std),
            "Packet Length Std": np.float32(packet_len_std),
            "Total Length of Fwd Packets": np.float32(total_fwd_bytes),
            "Total Length of Bwd Packets": np.float32(total_bwd_bytes),
            "Fwd Packet Length Max": np.float32(fwd_len_max),
            "Flow IAT Max": np.float32(flow_iat_max),
            "Fwd Packet Length Mean": np.float32(fwd_len_mean),
            "Flow IAT Mean": np.float32(flow_iat_mean),
            "Flow IAT Std": np.float32(flow_iat_std),
            "Flow Bytes/s": np.float32(flow_bytes_s),
            "Bwd Packet Length Min": np.float32(bwd_len_min),
            "Flow Duration": np.float32(flow_duration_us),
            "Flow IAT Min": np.float32(flow_iat_min),
            "Min Packet Length": np.float32(min_packet_len),
            "Flow Packets/s": np.float32(flow_packets_s),
            "Fwd Packet Length Min": np.float32(fwd_len_min),
        }

        return record


class FlowBuilder:
    """
    Stateful bidirectional 5-tuple flow aggregator and feature extractor.
    """

    def __init__(
        self,
        flow_timeout: float = 120.0,
        idle_timeout: float = 15.0,
        finalize_on_tcp_fin_rst: bool = True,
        feature_spec_path: Optional[Path] = None,
    ) -> None:
        self.flow_timeout = float(flow_timeout)
        self.idle_timeout = float(idle_timeout)
        self.finalize_on_tcp_fin_rst = bool(finalize_on_tcp_fin_rst)

        # Dictionary of active flows keyed by canonical 5-tuple
        self._active_flows: Dict[Tuple[str, int, str, int, int], ActiveFlow] = {}

        # Load feature specification if available
        if feature_spec_path is None:
            default_spec = get_path("models_dir") / "live_feature_spec.json"
            feature_spec_path = default_spec if default_spec.exists() else None

        self.feature_columns = LIVE_FEATURE_NAMES
        if feature_spec_path and Path(feature_spec_path).exists():
            try:
                with open(feature_spec_path, "r", encoding="utf-8") as f:
                    spec = json.load(f)
                    self.feature_columns = spec.get("feature_order", LIVE_FEATURE_NAMES)
            except Exception as e:
                logger.warning("Could not read feature spec from %s: %s", feature_spec_path, e)

    @staticmethod
    def _canonical_key(pkt: ParsedPacket) -> Tuple[str, int, str, int, int]:
        """
        Create a canonical key invariant to packet direction.
        Endpoints are sorted lexicographically: (ip1, port1) <= (ip2, port2).
        """
        ep1 = (pkt.src_ip, pkt.src_port)
        ep2 = (pkt.dst_ip, pkt.dst_port)
        if ep1 <= ep2:
            return (ep1[0], ep1[1], ep2[0], ep2[1], pkt.protocol)
        return (ep2[0], ep2[1], ep1[0], ep1[1], pkt.protocol)

    def process_packet(self, pkt: ParsedPacket) -> List[Dict[str, Any]]:
        """
        Update the flow corresponding to a ParsedPacket, returning newly finalized flows.

        Args:
            pkt: Dissected ParsedPacket instance.

        Returns:
            List of finalized flow records (empty if no flow retired during this step).
        """
        finalized: List[Dict[str, Any]] = []
        key = self._canonical_key(pkt)

        if key not in self._active_flows:
            # First packet establishes the forward direction
            flow = ActiveFlow(
                fwd_src_ip=pkt.src_ip,
                fwd_dst_ip=pkt.dst_ip,
                fwd_src_port=pkt.src_port,
                fwd_dst_port=pkt.dst_port,
                protocol=pkt.protocol,
                start_time=pkt.timestamp,
                last_time=pkt.timestamp,
            )
            flow.add_packet(pkt, is_forward=True)

            # Check immediate single-packet termination on RST/FIN
            if self.finalize_on_tcp_fin_rst and (pkt.tcp_flags.get("rst") or pkt.tcp_flags.get("fin")):
                finalized.append(flow.to_flow_dict())
            else:
                self._active_flows[key] = flow

            return finalized

        flow = self._active_flows[key]

        # Check timeouts: active flow timeout or idle gap
        is_active_timeout = (pkt.timestamp - flow.start_time) >= self.flow_timeout
        is_idle_timeout = (pkt.timestamp - flow.last_time) >= self.idle_timeout

        if is_active_timeout or is_idle_timeout:
            # Finalize old flow
            finalized.append(flow.to_flow_dict())

            # Start fresh flow with current packet establishing the new forward orientation
            new_flow = ActiveFlow(
                fwd_src_ip=pkt.src_ip,
                fwd_dst_ip=pkt.dst_ip,
                fwd_src_port=pkt.src_port,
                fwd_dst_port=pkt.dst_port,
                protocol=pkt.protocol,
                start_time=pkt.timestamp,
                last_time=pkt.timestamp,
            )
            new_flow.add_packet(pkt, is_forward=True)

            if self.finalize_on_tcp_fin_rst and (pkt.tcp_flags.get("rst") or pkt.tcp_flags.get("fin")):
                finalized.append(new_flow.to_flow_dict())
                del self._active_flows[key]
            else:
                self._active_flows[key] = new_flow

            return finalized

        # Existing flow is active; determine direction
        is_fwd = (pkt.src_ip == flow.fwd_src_ip and pkt.src_port == flow.fwd_src_port)
        flow.add_packet(pkt, is_forward=is_fwd)

        # Check TCP connection termination
        if self.finalize_on_tcp_fin_rst:
            # Terminate immediately on RST or when bidirectional FINs or FIN observed
            if flow.rst_seen or (flow.fwd_fin_seen and flow.bwd_fin_seen) or (flow.protocol == 6 and pkt.tcp_flags.get("fin")):
                finalized.append(flow.to_flow_dict())
                del self._active_flows[key]

        return finalized

    def expire_inactive_flows(self, current_time: float) -> List[Dict[str, Any]]:
        """
        Check all active flows against idle and active timeout thresholds.

        Args:
            current_time: Current epoch timestamp (from clock or latest packet).

        Returns:
            List of finalized flow records that met timeout criteria.
        """
        expired: List[Dict[str, Any]] = []
        keys_to_remove: List[Tuple[str, int, str, int, int]] = []

        for key, flow in self._active_flows.items():
            is_idle = (current_time - flow.last_time) >= self.idle_timeout
            is_active = (current_time - flow.start_time) >= self.flow_timeout
            if is_idle or is_active:
                expired.append(flow.to_flow_dict())
                keys_to_remove.append(key)

        for key in keys_to_remove:
            del self._active_flows[key]

        return expired

    def flush_all(self) -> List[Dict[str, Any]]:
        """
        Finalize and remove all currently active flows.

        Called at the end of PCAP file replay or when sniffing terminates.

        Returns:
            List of all remaining finalized flow records.
        """
        flushed: List[Dict[str, Any]] = []
        for flow in self._active_flows.values():
            flushed.append(flow.to_flow_dict())
        self._active_flows.clear()
        return flushed

    @property
    def active_flow_count(self) -> int:
        """Current number of active tracking flows."""
        return len(self._active_flows)
