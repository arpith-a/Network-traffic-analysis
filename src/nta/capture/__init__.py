"""
src/nta/capture/__init__.py
---------------------------
Real-time network traffic capture, packet dissection, and bidirectional
5-tuple flow aggregation for the Network Traffic Analyzer (NTA).
"""

from nta.capture.flow_builder import FlowBuilder
from nta.capture.parser import ParsedPacket, parse_scapy_packet
from nta.capture.sniffer import PacketCaptureEngine, list_network_interfaces

__all__ = [
    "ParsedPacket",
    "parse_scapy_packet",
    "FlowBuilder",
    "PacketCaptureEngine",
    "list_network_interfaces",
]
