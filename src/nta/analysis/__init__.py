"""
src/nta/analysis/__init__.py
---------------------------
Network Traffic Analysis (NTA) analysis package (MVP Step M5).

This package provides pure, robust analytical functions that consume the
inference output DataFrame (`predictions_df`) and compute high-level network
KPIs, protocol breakdowns, top talkers, targeted ports, and chronological
traffic-over-time volume distributions.
"""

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
]
