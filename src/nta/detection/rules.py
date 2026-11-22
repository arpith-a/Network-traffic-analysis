"""
src/nta/detection/rules.py
--------------------------
Stateful sliding-window rule-based detectors for network intrusion analysis.

This module implements lightweight, deterministic intrusion detection rules that operate
over event-time sliding windows. It tracks host-level metrics across multiple individual flows
(such as horizontal port scans, TCP SYN floods, and abnormal RST reset rates) that stateless,
single-flow machine learning classifiers miss when evaluating isolated single packets.
"""

from __future__ import annotations

import collections
import datetime
import time
from dataclasses import asdict, dataclass
from typing import Any, Deque, Dict, List, Optional, Set, Tuple

import numpy as np

from nta.config import get_config
from nta.logger import get_logger

logger = get_logger("nta.detection.rules")


@dataclass
class RuleMatch:
    """
    Structured record representing an individual rule detection match.

    Attributes:
        rule_name: Canonical rule identifier (e.g., 'PORT_SCAN', 'SYN_FLOOD_DOS').
        severity: Threat severity tier ('LOW', 'MEDIUM', 'HIGH', 'CRITICAL').
        confidence: Normalized confidence score between 0.0 and 1.0.
        reason: Plain-English explanation of why the rule fired.
        evidence: Dictionary of diagnostic key-value metrics that triggered the rule.
    """

    rule_name: str
    severity: str  # 'LOW' | 'MEDIUM' | 'HIGH' | 'CRITICAL'
    confidence: float
    reason: str
    evidence: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        """Convert the match record into a serializable dictionary."""
        return {
            "rule_name": self.rule_name,
            "severity": self.severity,
            "confidence": round(float(self.confidence), 4),
            "reason": self.reason,
            "evidence": self.evidence,
        }


def extract_event_timestamp(flow: Dict[str, Any]) -> float:
    """
    Extract a numeric POSIX timestamp (seconds since epoch) from a flow record.

    Prioritizes 'start_time' numeric field, parses 'Timestamp' string (ISO or standard),
    and falls back to current epoch time if no timestamp is present.

    Args:
        flow: Flow record dictionary.

    Returns:
        Float epoch timestamp in seconds.
    """
    # 1. Direct numeric start_time
    if "start_time" in flow:
        st = flow["start_time"]
        if isinstance(st, (int, float)) and not np.isnan(st):
            return float(st)

    # 2. String or numeric Timestamp field
    ts_raw = flow.get("Timestamp")
    if ts_raw is not None:
        if isinstance(ts_raw, (int, float)) and not np.isnan(ts_raw):
            return float(ts_raw)
        if isinstance(ts_raw, str) and ts_raw.strip():
            ts_clean = ts_raw.strip()
            # ISO format parsing
            try:
                dt = datetime.datetime.fromisoformat(ts_clean.replace("Z", "+00:00"))
                return dt.timestamp()
            except Exception:
                pass

    # 3. Direct numeric last_time
    if "last_time" in flow:
        lt = flow["last_time"]
        if isinstance(lt, (int, float)) and not np.isnan(lt):
            return float(lt)

    # 4. Fallback to current wall-clock time
    return time.time()


class RuleDetectorEngine:
    """
    Stateful rule detection engine maintaining event-time sliding windows per host/pair.

    Detects:
    1. PORT_SCAN: Tracks unique destination ports probed by a single Source IP.
    2. SYN_FLOOD_DOS: Tracks high-rate SYN packets with minimal/missing ACKs, or extreme pps.
    3. SUSPICIOUS_CONNECTION: Tracks abnormal RST bursts and connections to flagged ports.
    """

    def __init__(
        self,
        window_seconds: Optional[float] = None,
        port_scan_distinct_ports: Optional[int] = None,
        syn_flood_syn_count: Optional[int] = None,
        syn_flood_max_ack_ratio: Optional[float] = None,
        dos_high_pps_threshold: Optional[float] = None,
        dos_min_fwd_packets: Optional[int] = None,
        suspicious_rst_count: Optional[int] = None,
        suspicious_ports: Optional[List[int]] = None,
    ) -> None:
        """
        Initialize rule engine thresholds from config or explicit overrides.

        Args:
            window_seconds: Duration in seconds of the event-time sliding window.
            port_scan_distinct_ports: Distinct destination ports to trigger PORT_SCAN.
            syn_flood_syn_count: Minimum SYN packets to trigger SYN flood rule.
            syn_flood_max_ack_ratio: Maximum ACK/SYN ratio to flag incomplete handshakes.
            dos_high_pps_threshold: Single-flow packets/sec threshold for volumetric DoS.
            dos_min_fwd_packets: Minimum forward packets for volumetric DoS.
            suspicious_rst_count: Cumulative RST packets from a Source IP to flag suspicious.
            suspicious_ports: List of destination port numbers flagged as suspicious.
        """
        cfg = get_config().get("detection", {})

        self.window_seconds: float = float(
            window_seconds if window_seconds is not None else cfg.get("window_seconds", 60.0)
        )
        self.port_scan_distinct_ports: int = int(
            port_scan_distinct_ports
            if port_scan_distinct_ports is not None
            else cfg.get("port_scan_distinct_ports", 15)
        )
        self.syn_flood_syn_count: int = int(
            syn_flood_syn_count
            if syn_flood_syn_count is not None
            else cfg.get("syn_flood_syn_count", 20)
        )
        self.syn_flood_max_ack_ratio: float = float(
            syn_flood_max_ack_ratio
            if syn_flood_max_ack_ratio is not None
            else cfg.get("syn_flood_max_ack_ratio", 0.20)
        )
        self.dos_high_pps_threshold: float = float(
            dos_high_pps_threshold
            if dos_high_pps_threshold is not None
            else cfg.get("dos_high_pps_threshold", 500.0)
        )
        self.dos_min_fwd_packets: int = int(
            dos_min_fwd_packets
            if dos_min_fwd_packets is not None
            else cfg.get("dos_min_fwd_packets", 10)
        )
        self.suspicious_rst_count: int = int(
            suspicious_rst_count
            if suspicious_rst_count is not None
            else cfg.get("suspicious_rst_count", 10)
        )
        ports_list = (
            suspicious_ports
            if suspicious_ports is not None
            else cfg.get("suspicious_ports", [23, 444, 1337, 2323, 4444, 6667, 31337])
        )
        self.suspicious_ports: Set[int] = set(int(p) for p in ports_list)

        # Stateful window accumulators
        # src_ip -> deque of (event_ts, dst_port)
        self._port_scan_windows: Dict[str, Deque[Tuple[float, int]]] = collections.defaultdict(collections.deque)
        # (src_ip, dst_ip) -> deque of (event_ts, syn_count, ack_count)
        self._syn_flood_windows: Dict[Tuple[str, str], Deque[Tuple[float, int, int]]] = collections.defaultdict(collections.deque)
        # src_ip -> deque of (event_ts, rst_count)
        self._rst_windows: Dict[str, Deque[Tuple[float, int]]] = collections.defaultdict(collections.deque)

    def reset(self) -> None:
        """Clear all active sliding window state."""
        self._port_scan_windows.clear()
        self._syn_flood_windows.clear()
        self._rst_windows.clear()

    def evaluate(self, flow: Dict[str, Any]) -> List[RuleMatch]:
        """
        Evaluate a single flow record against all stateful rules in event-time.

        Args:
            flow: Flow feature dictionary produced by FlowBuilder or loaded from dataset.

        Returns:
            List of RuleMatch instances triggered by this flow.
        """
        event_ts = extract_event_timestamp(flow)
        cutoff_ts = event_ts - self.window_seconds

        matches: List[RuleMatch] = []

        src_ip = str(flow.get("Source IP") or "").strip()
        dst_ip = str(flow.get("Destination IP") or "").strip()

        # Destination port parsing
        dst_port_raw = flow.get("Destination Port")
        dst_port: Optional[int] = None
        if dst_port_raw is not None:
            try:
                val = float(dst_port_raw)
                if not np.isnan(val):
                    dst_port = int(val)
            except (ValueError, TypeError):
                pass

        # ---------------------------------------------------------------------
        # Rule 1: PORT_SCAN (Distinct destination ports per Source IP)
        # ---------------------------------------------------------------------
        if src_ip and dst_port is not None:
            win_ps = self._port_scan_windows[src_ip]
            while win_ps and win_ps[0][0] < cutoff_ts:
                win_ps.popleft()

            win_ps.append((event_ts, dst_port))
            unique_ports = {p for (_, p) in win_ps}
            unique_count = len(unique_ports)

            if unique_count >= self.port_scan_distinct_ports:
                # Confidence scales smoothly from 0.75 up to 0.99
                surplus = unique_count - self.port_scan_distinct_ports
                scale_denom = max(1, self.port_scan_distinct_ports)
                conf = min(0.99, 0.75 + 0.24 * min(1.0, surplus / scale_denom))

                matches.append(
                    RuleMatch(
                        rule_name="PORT_SCAN",
                        severity="HIGH",
                        confidence=round(conf, 4),
                        reason=(
                            f"Host {src_ip} probed {unique_count} distinct destination ports "
                            f"within {self.window_seconds:.1f}s window (threshold: {self.port_scan_distinct_ports})"
                        ),
                        evidence={
                            "src_ip": src_ip,
                            "unique_ports_count": unique_count,
                            "threshold": self.port_scan_distinct_ports,
                            "window_seconds": self.window_seconds,
                            "sample_ports": sorted(list(unique_ports))[:10],
                        },
                    )
                )

        # ---------------------------------------------------------------------
        # Rule 2: SYN_FLOOD_DOS (High-volume unacknowledged SYNs or extreme pps)
        # ---------------------------------------------------------------------
        syn_flood_fired = False
        if src_ip and dst_ip:
            pair_key = (src_ip, dst_ip)
            win_syn = self._syn_flood_windows[pair_key]
            while win_syn and win_syn[0][0] < cutoff_ts:
                win_syn.popleft()

            syn_cnt = int(flow.get("SYN Flag Count") or 0)
            ack_cnt = int(flow.get("ACK Flag Count") or 0)
            win_syn.append((event_ts, syn_cnt, ack_cnt))

            total_syn = sum(s for (_, s, _) in win_syn)
            total_ack = sum(a for (_, _, a) in win_syn)
            ack_ratio = total_ack / max(total_syn, 1)

            # Condition (a): Incomplete TCP handshake flood
            if total_syn >= self.syn_flood_syn_count and ack_ratio <= self.syn_flood_max_ack_ratio:
                syn_flood_fired = True
                surplus_syn = total_syn - self.syn_flood_syn_count
                conf = min(0.98, 0.85 + 0.13 * min(1.0, surplus_syn / max(1, self.syn_flood_syn_count)))

                matches.append(
                    RuleMatch(
                        rule_name="SYN_FLOOD_DOS",
                        severity="CRITICAL",
                        confidence=round(conf, 4),
                        reason=(
                            f"High-rate TCP SYN flood from {src_ip} to {dst_ip}: {total_syn} SYNs "
                            f"with {total_ack} ACKs (ratio {ack_ratio:.2f} <= {self.syn_flood_max_ack_ratio:.2f}) "
                            f"within {self.window_seconds:.1f}s window"
                        ),
                        evidence={
                            "src_ip": src_ip,
                            "dst_ip": dst_ip,
                            "total_syn": total_syn,
                            "total_ack": total_ack,
                            "ack_ratio": round(ack_ratio, 4),
                            "window_seconds": self.window_seconds,
                        },
                    )
                )

        # Condition (b): Volumetric single-flow DoS burst (if not already triggered by handshake flood)
        if not syn_flood_fired:
            flow_pps_raw = flow.get("Flow Packets/s")
            fwd_pkts_raw = flow.get("Total Fwd Packets", 0)
            try:
                flow_pps = float(flow_pps_raw) if flow_pps_raw is not None else 0.0
                fwd_pkts = float(fwd_pkts_raw) if fwd_pkts_raw is not None else 0.0
                if (
                    not np.isnan(flow_pps)
                    and not np.isinf(flow_pps)
                    and flow_pps >= self.dos_high_pps_threshold
                    and fwd_pkts >= self.dos_min_fwd_packets
                ):
                    matches.append(
                        RuleMatch(
                            rule_name="SYN_FLOOD_DOS",
                            severity="HIGH",
                            confidence=0.85,
                            reason=(
                                f"Volumetric DoS burst: flow packet rate {flow_pps:.1f} pps with "
                                f"{int(fwd_pkts)} forward packets exceeds {self.dos_high_pps_threshold:.1f} pps threshold"
                            ),
                            evidence={
                                "src_ip": src_ip,
                                "dst_ip": dst_ip,
                                "flow_packets_s": float(flow_pps),
                                "total_fwd_packets": int(fwd_pkts),
                                "threshold_pps": self.dos_high_pps_threshold,
                            },
                        )
                    )
            except (ValueError, TypeError):
                pass

        # ---------------------------------------------------------------------
        # Rule 3: SUSPICIOUS_CONNECTION (Repeated RSTs or flagged ports)
        # ---------------------------------------------------------------------
        # Sub-condition (a): Cumulative RST packets
        if src_ip:
            win_rst = self._rst_windows[src_ip]
            while win_rst and win_rst[0][0] < cutoff_ts:
                win_rst.popleft()

            rst_cnt = int(flow.get("RST Flag Count") or 0)
            if rst_cnt > 0:
                win_rst.append((event_ts, rst_cnt))

            total_rst = sum(r for (_, r) in win_rst)
            if total_rst >= self.suspicious_rst_count:
                matches.append(
                    RuleMatch(
                        rule_name="SUSPICIOUS_CONNECTION",
                        severity="MEDIUM",
                        confidence=0.75,
                        reason=(
                            f"Repeated failed/reset connections: {total_rst} RST packets from {src_ip} "
                            f"within {self.window_seconds:.1f}s window (threshold: {self.suspicious_rst_count})"
                        ),
                        evidence={
                            "src_ip": src_ip,
                            "cumulative_rst": total_rst,
                            "threshold": self.suspicious_rst_count,
                            "window_seconds": self.window_seconds,
                        },
                    )
                )

        # Sub-condition (b): Connection attempt to flagged suspicious port
        if dst_port is not None and dst_port in self.suspicious_ports:
            matches.append(
                RuleMatch(
                    rule_name="SUSPICIOUS_CONNECTION",
                    severity="MEDIUM",
                    confidence=0.70,
                    reason=f"Connection attempt to flagged/suspicious destination port {dst_port}",
                    evidence={
                        "src_ip": src_ip,
                        "dst_ip": dst_ip,
                        "destination_port": dst_port,
                        "flagged_ports": sorted(list(self.suspicious_ports)),
                    },
                )
            )

        return matches
