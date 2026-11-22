"""
src/nta/capture/parser.py
-------------------------
Lightweight packet dissection and layer extraction using Scapy.

This module converts raw Scapy packet objects into standardized, cross-platform
ParsedPacket dataclasses. It safely filters non-IPv4 frames (such as ARP and IPv6)
without raising exceptions and extracts transport layer ports, payload sizes, and
TCP state flags required for bidirectional flow construction.

Packet Length Semantics Note:
-----------------------------
In CIC-IDS2017 and models/live_feature_spec.json, packet length metrics (such as
'Total Length of Fwd Packets', 'Average Packet Size', and 'Packet Length Std') reflect
the total wire length of the IPv4 packet (IP header + transport header + payload),
represented by `ip_len`. For completeness, `payload_len` (transport layer payload bytes)
is also extracted for deep packet inspection and traffic analysis in Phase 6.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from scapy.layers.inet import ICMP, IP, TCP, UDP
from scapy.packet import Packet

from nta.logger import get_logger

logger = get_logger("nta.capture.parser")


@dataclass(slots=True)
class ParsedPacket:
    """
    Normalized, lightweight representation of an IPv4 network packet.

    Attributes:
        timestamp: Packet arrival epoch timestamp in seconds (float).
        src_ip: IPv4 source address string (e.g. '192.168.1.10').
        dst_ip: IPv4 destination address string (e.g. '10.0.0.1').
        src_port: Transport source port (0 for ICMP / non-transport protocols).
        dst_port: Transport destination port (0 for ICMP / non-transport protocols).
        protocol: IANA IP protocol number (6=TCP, 17=UDP, 1=ICMP).
        ip_len: Total IPv4 packet length in bytes (IP header + transport + payload).
        payload_len: Transport-layer application payload length in bytes.
        tcp_flags: Dictionary of TCP control flags (fin, syn, rst, psh, ack, urg).
    """

    timestamp: float
    src_ip: str
    dst_ip: str
    src_port: int
    dst_port: int
    protocol: int
    ip_len: int
    payload_len: int
    tcp_seq: Optional[int] = None
    tcp_flags: Dict[str, bool] = field(
        default_factory=lambda: {
            "fin": False,
            "syn": False,
            "rst": False,
            "psh": False,
            "ack": False,
            "urg": False,
        }
    )

    @property
    def packet_len(self) -> int:
        """Canonical packet length in bytes used for flow feature extraction."""
        return self.ip_len


def parse_scapy_packet(pkt: Any) -> Optional[ParsedPacket]:
    """
    Safely dissect a Scapy packet into a ParsedPacket dataclass instance.

    Filters out non-IPv4 packets (such as ARP, IPv6, or raw layer 2 frames)
    and handles malformed or truncated headers gracefully by returning None.

    Args:
        pkt: Raw Scapy Packet object.

    Returns:
        ParsedPacket instance if the packet contains valid IPv4; None otherwise.
    """
    try:
        if not isinstance(pkt, Packet) or IP not in pkt:
            return None

        ip_layer = pkt[IP]
        src_ip = str(ip_layer.src)
        dst_ip = str(ip_layer.dst)
        protocol = int(ip_layer.proto)

        # Wire length of the IPv4 packet
        raw_len = getattr(ip_layer, "len", None)
        total_ip_len = int(raw_len) if raw_len is not None and raw_len > 0 else len(ip_layer)

        # Packet timestamp
        pkt_time = float(getattr(pkt, "time", time.time()))

        src_port = 0
        dst_port = 0
        payload_len = 0
        tcp_seq: Optional[int] = None
        tcp_flags = {
            "fin": False,
            "syn": False,
            "rst": False,
            "psh": False,
            "ack": False,
            "urg": False,
        }

        if TCP in pkt:
            tcp_layer = pkt[TCP]
            src_port = int(tcp_layer.sport)
            dst_port = int(tcp_layer.dport)
            payload_len = len(tcp_layer.payload) if hasattr(tcp_layer, "payload") else 0
            tcp_seq = int(tcp_layer.seq) if hasattr(tcp_layer, "seq") else None

            # Extract TCP flags cleanly
            flags = tcp_layer.flags
            tcp_flags = {
                "fin": bool(flags.F),
                "syn": bool(flags.S),
                "rst": bool(flags.R),
                "psh": bool(flags.P),
                "ack": bool(flags.A),
                "urg": bool(flags.U),
            }
        elif UDP in pkt:
            udp_layer = pkt[UDP]
            src_port = int(udp_layer.sport)
            dst_port = int(udp_layer.dport)
            payload_len = len(udp_layer.payload) if hasattr(udp_layer, "payload") else 0
        elif ICMP in pkt:
            payload_len = len(pkt[ICMP].payload) if hasattr(pkt[ICMP], "payload") else 0
        else:
            payload_len = len(ip_layer.payload) if hasattr(ip_layer, "payload") else 0

        return ParsedPacket(
            timestamp=pkt_time,
            src_ip=src_ip,
            dst_ip=dst_ip,
            src_port=src_port,
            dst_port=dst_port,
            protocol=protocol,
            ip_len=total_ip_len,
            payload_len=payload_len,
            tcp_seq=tcp_seq,
            tcp_flags=tcp_flags,
        )

    except Exception as exc:
        logger.debug("Failed to parse packet: %s", exc)
        return None
