"""
src/nta/capture/sniffer.py
--------------------------
Thread-safe packet capture engine supporting live network sniffing
and streaming offline PCAP replay.

This module decouples packet capture from ML classification using a thread-safe
bounded queue. It streams PCAP files packet-by-packet via scapy.utils.PcapReader
for memory safety and wraps Scapy's AsyncSniffer with friendly error handling
when raw packet capture privileges or Npcap/libpcap drivers are absent.
"""

from __future__ import annotations

import queue
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from scapy.all import conf
from scapy.utils import PcapReader

from nta.capture.flow_builder import FlowBuilder
from nta.capture.parser import parse_scapy_packet
from nta.logger import get_logger

logger = get_logger("nta.capture.sniffer")


def list_network_interfaces() -> List[str]:
    """
    Safely retrieve available network interfaces for live packet sniffing.

    Returns:
        List of human-readable interface names or adapter identifiers.
    """
    interfaces: List[str] = []

    try:
        # On Windows, retrieve friendly adapter names if available
        if sys.platform.startswith("win"):
            try:
                from scapy.arch.windows import get_windows_if_list
                win_if_list = get_windows_if_list()
                for item in win_if_list:
                    name = item.get("name") or item.get("description") or item.get("guid")
                    if name:
                        interfaces.append(str(name))
            except Exception:
                pass

        # Fallback to standard scapy interface list
        if not interfaces:
            import scapy.all as scapy_all
            interfaces = [str(i) for i in scapy_all.get_if_list()]

    except Exception as exc:
        logger.warning("Could not enumerate network interfaces: %s", exc)

    return interfaces


class PacketCaptureEngine:
    """
    Thread-safe packet capture engine for offline PCAP replay and live sniffing.
    """

    def __init__(
        self,
        flow_builder: Optional[FlowBuilder] = None,
        max_queue_size: int = 10_000,
    ) -> None:
        self.flow_builder = flow_builder or FlowBuilder()
        self.flow_queue: queue.Queue[Dict[str, Any]] = queue.Queue(maxsize=max_queue_size)
        self._lock = threading.Lock()
        self._is_sniffing = False
        self._sniffer: Any = None
        self._last_expiry_check = time.time()

        # Thread-safe statistics
        self.packets_captured = 0
        self.packets_parsed = 0
        self.packets_ignored = 0
        self.flows_completed = 0
        self.queue_dropped = 0

    def _push_flow(self, flow_dict: Dict[str, Any]) -> None:
        """Enqueue a finalized flow without blocking packet capture."""
        with self._lock:
            self.flows_completed += 1
        try:
            self.flow_queue.put_nowait(flow_dict)
        except queue.Full:
            with self._lock:
                self.queue_dropped += 1
            logger.warning("Flow queue full (size %d); dropping oldest flow.", self.flow_queue.maxsize)

    def read_pcap(
        self,
        pcap_path: Path,
        max_packets: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        Stream and aggregate packets from an offline PCAP / PCAPNG file.

        Args:
            pcap_path: Path to the .pcap or .pcapng file.
            max_packets: Optional limit on the number of packets to read.

        Returns:
            List of all finalized bidirectional flow dictionaries.
        """
        pcap_path = Path(pcap_path)
        if not pcap_path.exists():
            raise FileNotFoundError(f"PCAP file not found: {pcap_path}")

        logger.info("Reading packets from offline PCAP: %s", pcap_path)
        completed_flows: List[Dict[str, Any]] = []

        with PcapReader(str(pcap_path)) as reader:
            for pkt_idx, pkt in enumerate(reader):
                if max_packets is not None and pkt_idx >= max_packets:
                    break

                with self._lock:
                    self.packets_captured += 1

                parsed = parse_scapy_packet(pkt)
                if parsed is None:
                    with self._lock:
                        self.packets_ignored += 1
                    continue

                with self._lock:
                    self.packets_parsed += 1

                # Periodically sweep idle/active flow timeouts based on packet timestamps
                if pkt_idx % 100 == 0:
                    expired = self.flow_builder.expire_inactive_flows(parsed.timestamp)
                    for f in expired:
                        self._push_flow(f)
                        completed_flows.append(f)

                # Process packet in flow builder
                newly_finalized = self.flow_builder.process_packet(parsed)
                for f in newly_finalized:
                    self._push_flow(f)
                    completed_flows.append(f)

        # Flush any remaining in-flight flows at end of file
        flushed = self.flow_builder.flush_all()
        for f in flushed:
            self._push_flow(f)
            completed_flows.append(f)

        logger.info(
            "PCAP replay finished: %d packets captured, %d parsed, %d flows built.",
            self.packets_captured,
            self.packets_parsed,
            len(completed_flows),
        )
        return completed_flows

    def _on_live_packet(self, pkt: Any) -> None:
        """Callback executed on incoming packet from Scapy AsyncSniffer."""
        with self._lock:
            self.packets_captured += 1

        parsed = parse_scapy_packet(pkt)
        if parsed is None:
            with self._lock:
                self.packets_ignored += 1
            return

        with self._lock:
            self.packets_parsed += 1

        # Check periodic flow timeout expiration every 2 seconds
        now = time.time()
        if now - self._last_expiry_check > 2.0:
            self._last_expiry_check = now
            expired = self.flow_builder.expire_inactive_flows(now)
            for f in expired:
                self._push_flow(f)

        # Process packet
        newly_finalized = self.flow_builder.process_packet(parsed)
        for f in newly_finalized:
            self._push_flow(f)

    def start_live(
        self,
        interface: Optional[str] = None,
        bpf_filter: str = "ip",
        timeout: Optional[float] = None,
    ) -> None:
        """
        Start live packet capture asynchronously.

        Args:
            interface: Sniffing interface name (None = Scapy default interface).
            bpf_filter: Berkeley Packet Filter expression (default: 'ip').
            timeout: Optional maximum duration in seconds.

        Raises:
            RuntimeError: If Npcap/libpcap is missing or administrative rights are required.
        """
        from scapy.sendrecv import AsyncSniffer

        logger.info("Starting live capture on interface=%s (BPF='%s')...", interface, bpf_filter)
        try:
            self._sniffer = AsyncSniffer(
                iface=interface,
                filter=bpf_filter,
                prn=self._on_live_packet,
                store=False,
            )
            self._sniffer.start()
            self._is_sniffing = True
        except Exception as exc:
            err_msg = (
                f"Live packet capture failed: {exc}\n"
                "Requirements for live sniffing:\n"
                "  - On Windows: Npcap must be installed (https://npcap.com/) with 'WinPcap API-compatible Mode' "
                "and may require running as Administrator.\n"
                "  - On Linux/macOS: Run with 'sudo' or grant CAP_NET_RAW / CAP_NET_ADMIN capabilities.\n"
                "Tip: You can always replay offline .pcap captures using '--pcap <path.pcap>' without admin privileges."
            )
            logger.error(err_msg)
            raise RuntimeError(err_msg) from exc

    def stop_live(self) -> List[Dict[str, Any]]:
        """
        Stop live packet sniffing, flush all remaining flows, and return them.

        Returns:
            List of all finalized flow records collected during the session.
        """
        if self._sniffer and self._is_sniffing:
            try:
                self._sniffer.stop()
            except Exception as e:
                logger.debug("Error stopping sniffer: %s", e)
            self._is_sniffing = False

        # Flush any in-progress active flows
        flushed = self.flow_builder.flush_all()
        for f in flushed:
            self._push_flow(f)

        return self.drain_flows()

    def drain_flows(self) -> List[Dict[str, Any]]:
        """
        Drain all currently queued completed flows non-blockingly.

        Returns:
            List of all completed flow dictionaries in the queue.
        """
        flows: List[Dict[str, Any]] = []
        while True:
            try:
                flows.append(self.flow_queue.get_nowait())
            except queue.Empty:
                break
        return flows

    @property
    def is_sniffing(self) -> bool:
        """True if live sniffer is currently active."""
        return self._is_sniffing
