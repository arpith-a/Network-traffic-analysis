"""
src/nta/capture/__init__.py
---------------------------
Real-time network traffic capture, packet dissection, and bidirectional
5-tuple flow aggregation for the Network Traffic Analyzer (NTA).
"""

from nta.capture.flow_builder import FlowBuilder
from nta.capture.parser import ParsedPacket, parse_scapy_packet
from nta.capture.simulator import (
    generate_bandwidth_hog_packets,
    generate_normal_traffic_packets,
    generate_port_scan_packets,
    generate_suspicious_connection_packets,
    generate_syn_flood_packets,
    write_simulation_pcap,
)
from nta.capture.sniffer import PacketCaptureEngine, list_network_interfaces

__all__ = [
    "ParsedPacket",
    "parse_scapy_packet",
    "FlowBuilder",
    "PacketCaptureEngine",
    "list_network_interfaces",
    "generate_normal_traffic_packets",
    "generate_port_scan_packets",
    "generate_syn_flood_packets",
    "generate_suspicious_connection_packets",
    "generate_bandwidth_hog_packets",
    "write_simulation_pcap",
]
