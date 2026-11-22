"""
src/nta/features/__init__.py
----------------------------
Feature engineering, selection, and live-capture contract specifications
for the Network Traffic Analyzer (NTA).
"""

from nta.features.selection import (
    LIVE_CANDIDATE_FEATURES,
    build_live_feature_contract,
    compute_correlation_filter,
    rank_features_by_rf_importance,
    select_live_features,
)

__all__ = [
    "LIVE_CANDIDATE_FEATURES",
    "compute_correlation_filter",
    "rank_features_by_rf_importance",
    "select_live_features",
    "build_live_feature_contract",
]
