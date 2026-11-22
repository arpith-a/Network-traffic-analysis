"""
src/nta/analysis/__init__.py
---------------------------
Network Traffic Analysis (NTA) analysis package (MVP Step M5 & Post-MVP Phase 6).

This package provides pure, robust analytical functions that consume the
inference output DataFrame (`predictions_df`) or live/PCAP flow records, computing:
1. High-level network KPIs, protocol breakdowns, top talkers, targeted ports, and traffic-over-time.
2. Packet size distributions across standard network frame buckets.
3. Event-time rolling-window tracking of bandwidth, packet rates, jitter, and TCP retransmissions.
4. Multi-indicator bottleneck detection engine identifying congestion, retransmissions, jitter, and host dominance.
"""

from nta.analysis.bottlenecks import (
    BottleneckFinding,
    RollingWindowTracker,
    compute_packet_size_distribution,
    detect_bottlenecks,
)
from nta.analysis.performance import (
    ProcessResourceMonitor,
    benchmark_csv_batch_inference,
    benchmark_pcap_pipeline,
    get_system_hardware_info,
    run_unseen_friday_experiment,
)
from nta.analysis.traffic import (
    analyze_traffic,
    compute_overview_kpis,
    compute_protocol_distribution,
    compute_top_ports,
    compute_top_talkers,
    compute_traffic_over_time,
)

__all__ = [
    "analyze_traffic",
    "compute_overview_kpis",
    "compute_protocol_distribution",
    "compute_top_ports",
    "compute_top_talkers",
    "compute_traffic_over_time",
    "compute_packet_size_distribution",
    "BottleneckFinding",
    "RollingWindowTracker",
    "detect_bottlenecks",
    "ProcessResourceMonitor",
    "benchmark_pcap_pipeline",
    "benchmark_csv_batch_inference",
    "run_unseen_friday_experiment",
    "get_system_hardware_info",
]
