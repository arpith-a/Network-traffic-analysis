"""
src/nta/features/selection.py
------------------------------
Live-compatible feature selection, correlation filtering, and mathematical
feature contract definitions for Phase 3 and Phase 5 Scapy packet capture.

This module selects a compact, computationally lightweight subset of flow
features from CIC-IDS2017 that can be measured live from raw IP/TCP/UDP packet
headers and timestamps. It enforces zero data leakage by computing all correlations,
imputations, and feature rankings strictly on training split rows.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from nta.logger import get_logger

logger = get_logger("nta.features.selection")

# Verified candidate features from CIC-IDS2017 computable from raw network packets
LIVE_CANDIDATE_FEATURES: List[str] = [
    # Port / Protocol
    "Destination Port",
    # Duration and rates
    "Flow Duration",
    "Flow Bytes/s",
    "Flow Packets/s",
    # Packet counts
    "Total Fwd Packets",
    "Total Backward Packets",
    # Byte / Volume totals
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
    # Forward packet length statistics
    "Fwd Packet Length Max",
    "Fwd Packet Length Min",
    "Fwd Packet Length Mean",
    "Fwd Packet Length Std",
    # Backward packet length statistics
    "Bwd Packet Length Max",
    "Bwd Packet Length Min",
    "Bwd Packet Length Mean",
    "Bwd Packet Length Std",
    # Global packet length statistics
    "Min Packet Length",
    "Max Packet Length",
    "Packet Length Mean",
    "Packet Length Std",
    "Packet Length Variance",
    "Average Packet Size",
    # Inter-Arrival Time (IAT) statistics
    "Flow IAT Mean",
    "Flow IAT Std",
    "Flow IAT Max",
    "Flow IAT Min",
    # TCP flag counts
    "FIN Flag Count",
    "SYN Flag Count",
    "RST Flag Count",
    "PSH Flag Count",
    "ACK Flag Count",
]

# Mathematical specifications and measurement units for live packet capture
FEATURE_CONTRACT_CATALOG: Dict[str, Dict[str, str]] = {
    "Destination Port": {
        "dtype": "float32",
        "unit": "port_number",
        "direction": "forward (destination of initial packet)",
        "formula": "pkt[TCP].dport if TCP in pkt else (pkt[UDP].dport if UDP in pkt else 0)",
        "description": "Transport-layer destination port number (0 - 65535) of the initial flow packet.",
    },
    "Flow Duration": {
        "dtype": "float32",
        "unit": "microseconds",
        "direction": "bidirectional",
        "formula": "(last_pkt_timestamp - first_pkt_timestamp) * 1e6",
        "description": "Elapsed duration between the first and last packet observed in the flow.",
    },
    "Flow Bytes/s": {
        "dtype": "float32",
        "unit": "bytes/second",
        "direction": "bidirectional",
        "formula": "(total_fwd_bytes + total_bwd_bytes) / ((last_pkt_time - first_pkt_time) if duration > 0 else 1e-6)",
        "description": "Total bytes transferred across both directions divided by flow duration in seconds.",
    },
    "Flow Packets/s": {
        "dtype": "float32",
        "unit": "packets/second",
        "direction": "bidirectional",
        "formula": "(total_fwd_pkts + total_bwd_pkts) / ((last_pkt_time - first_pkt_time) if duration > 0 else 1e-6)",
        "description": "Total packets transferred across both directions divided by flow duration in seconds.",
    },
    "Total Fwd Packets": {
        "dtype": "float32",
        "unit": "count",
        "direction": "forward",
        "formula": "sum(1 for pkt in flow if pkt_direction == 'forward')",
        "description": "Total count of packets transmitted in the forward direction.",
    },
    "Total Backward Packets": {
        "dtype": "float32",
        "unit": "count",
        "direction": "backward",
        "formula": "sum(1 for pkt in flow if pkt_direction == 'backward')",
        "description": "Total count of packets transmitted in the backward direction.",
    },
    "Total Length of Fwd Packets": {
        "dtype": "float32",
        "unit": "bytes",
        "direction": "forward",
        "formula": "sum(len(pkt) for pkt in fwd_packets)",
        "description": "Total byte length of all packets transmitted in the forward direction.",
    },
    "Total Length of Bwd Packets": {
        "dtype": "float32",
        "unit": "bytes",
        "direction": "backward",
        "formula": "sum(len(pkt) for pkt in bwd_packets)",
        "description": "Total byte length of all packets transmitted in the backward direction.",
    },
    "Fwd Packet Length Max": {
        "dtype": "float32",
        "unit": "bytes",
        "direction": "forward",
        "formula": "max([len(p) for p in fwd_packets], default=0.0)",
        "description": "Maximum packet length observed in the forward direction.",
    },
    "Fwd Packet Length Min": {
        "dtype": "float32",
        "unit": "bytes",
        "direction": "forward",
        "formula": "min([len(p) for p in fwd_packets], default=0.0)",
        "description": "Minimum packet length observed in the forward direction.",
    },
    "Fwd Packet Length Mean": {
        "dtype": "float32",
        "unit": "bytes",
        "direction": "forward",
        "formula": "mean([len(p) for p in fwd_packets]) if fwd_packets else 0.0",
        "description": "Mean packet length observed in the forward direction.",
    },
    "Fwd Packet Length Std": {
        "dtype": "float32",
        "unit": "bytes",
        "direction": "forward",
        "formula": "std([len(p) for p in fwd_packets]) if len(fwd_packets) > 1 else 0.0",
        "description": "Standard deviation of packet lengths in the forward direction.",
    },
    "Bwd Packet Length Max": {
        "dtype": "float32",
        "unit": "bytes",
        "direction": "backward",
        "formula": "max([len(p) for p in bwd_packets], default=0.0)",
        "description": "Maximum packet length observed in the backward direction.",
    },
    "Bwd Packet Length Min": {
        "dtype": "float32",
        "unit": "bytes",
        "direction": "backward",
        "formula": "min([len(p) for p in bwd_packets], default=0.0)",
        "description": "Minimum packet length observed in the backward direction.",
    },
    "Bwd Packet Length Mean": {
        "dtype": "float32",
        "unit": "bytes",
        "direction": "backward",
        "formula": "mean([len(p) for p in bwd_packets]) if bwd_packets else 0.0",
        "description": "Mean packet length observed in the backward direction.",
    },
    "Bwd Packet Length Std": {
        "dtype": "float32",
        "unit": "bytes",
        "direction": "backward",
        "formula": "std([len(p) for p in bwd_packets]) if len(bwd_packets) > 1 else 0.0",
        "description": "Standard deviation of packet lengths in the backward direction.",
    },
    "Min Packet Length": {
        "dtype": "float32",
        "unit": "bytes",
        "direction": "bidirectional",
        "formula": "min([len(p) for p in all_packets], default=0.0)",
        "description": "Minimum packet length across all packets in the flow.",
    },
    "Max Packet Length": {
        "dtype": "float32",
        "unit": "bytes",
        "direction": "bidirectional",
        "formula": "max([len(p) for p in all_packets], default=0.0)",
        "description": "Maximum packet length across all packets in the flow.",
    },
    "Packet Length Mean": {
        "dtype": "float32",
        "unit": "bytes",
        "direction": "bidirectional",
        "formula": "mean([len(p) for p in all_packets]) if all_packets else 0.0",
        "description": "Mean packet length across all packets in the flow.",
    },
    "Packet Length Std": {
        "dtype": "float32",
        "unit": "bytes",
        "direction": "bidirectional",
        "formula": "std([len(p) for p in all_packets]) if len(all_packets) > 1 else 0.0",
        "description": "Standard deviation of packet lengths across the flow.",
    },
    "Packet Length Variance": {
        "dtype": "float32",
        "unit": "bytes^2",
        "direction": "bidirectional",
        "formula": "var([len(p) for p in all_packets]) if len(all_packets) > 1 else 0.0",
        "description": "Variance of packet lengths across all packets in the flow.",
    },
    "Average Packet Size": {
        "dtype": "float32",
        "unit": "bytes",
        "direction": "bidirectional",
        "formula": "sum(len(p) for p in all_packets) / len(all_packets)",
        "description": "Average packet size across all packets in the flow.",
    },
    "Flow IAT Mean": {
        "dtype": "float32",
        "unit": "microseconds",
        "direction": "bidirectional",
        "formula": "mean([t[i] - t[i-1] for i in range(1, len(t))]) * 1e6 if len(t) > 1 else 0.0",
        "description": "Mean inter-arrival time between consecutive packets in microseconds.",
    },
    "Flow IAT Std": {
        "dtype": "float32",
        "unit": "microseconds",
        "direction": "bidirectional",
        "formula": "std([t[i] - t[i-1] for i in range(1, len(t))]) * 1e6 if len(t) > 2 else 0.0",
        "description": "Standard deviation of packet inter-arrival times in microseconds.",
    },
    "Flow IAT Max": {
        "dtype": "float32",
        "unit": "microseconds",
        "direction": "bidirectional",
        "formula": "max([t[i] - t[i-1] for i in range(1, len(t))], default=0.0) * 1e6",
        "description": "Maximum packet inter-arrival time in microseconds.",
    },
    "Flow IAT Min": {
        "dtype": "float32",
        "unit": "microseconds",
        "direction": "bidirectional",
        "formula": "min([t[i] - t[i-1] for i in range(1, len(t))], default=0.0) * 1e6",
        "description": "Minimum packet inter-arrival time in microseconds.",
    },
    "FIN Flag Count": {
        "dtype": "float32",
        "unit": "count",
        "direction": "bidirectional",
        "formula": "sum(1 for p in all_packets if TCP in p and p[TCP].flags.F)",
        "description": "Number of packets with the TCP FIN flag set.",
    },
    "SYN Flag Count": {
        "dtype": "float32",
        "unit": "count",
        "direction": "bidirectional",
        "formula": "sum(1 for p in all_packets if TCP in p and p[TCP].flags.S)",
        "description": "Number of packets with the TCP SYN flag set.",
    },
    "RST Flag Count": {
        "dtype": "float32",
        "unit": "count",
        "direction": "bidirectional",
        "formula": "sum(1 for p in all_packets if TCP in p and p[TCP].flags.R)",
        "description": "Number of packets with the TCP RST flag set.",
    },
    "PSH Flag Count": {
        "dtype": "float32",
        "unit": "count",
        "direction": "bidirectional",
        "formula": "sum(1 for p in all_packets if TCP in p and p[TCP].flags.P)",
        "description": "Number of packets with the TCP PSH flag set.",
    },
    "ACK Flag Count": {
        "dtype": "float32",
        "unit": "count",
        "direction": "bidirectional",
        "formula": "sum(1 for p in all_packets if TCP in p and p[TCP].flags.A)",
        "description": "Number of packets with the TCP ACK flag set.",
    },
}


def compute_correlation_filter(
    X_train: pd.DataFrame,
    candidate_cols: List[str],
    threshold: float = 0.95,
    feature_importances: Optional[Dict[str, float]] = None,
    max_samples: int = 200_000,
    random_state: int = 42,
) -> Tuple[List[str], List[Dict[str, Any]]]:
    """
    Identify and prune highly collinear feature pairs using Pearson correlation on train data.

    When two features have |correlation| >= threshold:
    - If `feature_importances` is provided: the feature with higher importance is kept,
      and the lower-importance feature is dropped.
    - If `feature_importances` is None: the second feature in the pair is dropped.

    Args:
        X_train: Training feature DataFrame.
        candidate_cols: List of candidate column names to analyze.
        threshold: Absolute Pearson correlation cutoff for redundancy (default: 0.95).
        feature_importances: Optional mapping of {feature_name: importance_score}.
        max_samples: Maximum rows to sample for RAM and speed safety (default: 200,000).
        random_state: Random seed for deterministic row subsampling.

    Returns:
        Tuple of (kept_cols, dropped_pairs) where:
          - kept_cols: List of column names retained after pruning.
          - dropped_pairs: List of dicts detailing each dropped feature, its kept counterpart,
            and their absolute correlation value.
    """
    valid_cols = [c for c in candidate_cols if c in X_train.columns]
    if len(valid_cols) <= 1:
        return valid_cols, []

    # Deterministic subsample if dataset exceeds max_samples
    if len(X_train) > max_samples:
        rng = np.random.RandomState(random_state)
        sample_indices = rng.choice(len(X_train), size=max_samples, replace=False)
        sub_df = X_train[valid_cols].iloc[sample_indices]
    else:
        sub_df = X_train[valid_cols]

    # Fill NaNs with column median before computing correlation
    medians = sub_df.median(numeric_only=True)
    sub_df_clean = sub_df.fillna(medians)

    # Compute absolute Pearson correlation matrix
    corr_matrix = sub_df_clean.corr(method="pearson").abs()

    # Collect pairs with correlation >= threshold
    correlated_pairs: List[Tuple[str, str, float]] = []
    for i in range(len(valid_cols)):
        for j in range(i + 1, len(valid_cols)):
            col1 = valid_cols[i]
            col2 = valid_cols[j]
            corr_val = float(corr_matrix.loc[col1, col2])
            if np.isnan(corr_val):
                continue
            if corr_val >= threshold:
                correlated_pairs.append((col1, col2, corr_val))

    # Sort pairs by correlation descending so strongest redundancy is resolved first
    correlated_pairs.sort(key=lambda item: item[2], reverse=True)

    dropped_set: set[str] = set()
    dropped_records: List[Dict[str, Any]] = []

    for col1, col2, corr_val in correlated_pairs:
        # If either feature was already dropped in an earlier pair, the redundancy is resolved
        if col1 in dropped_set or col2 in dropped_set:
            continue

        if feature_importances is not None:
            imp1 = feature_importances.get(col1, 0.0)
            imp2 = feature_importances.get(col2, 0.0)
            if imp1 >= imp2:
                to_drop, to_keep = col2, col1
            else:
                to_drop, to_keep = col1, col2
        else:
            # Default fallback: drop the second feature
            to_drop, to_keep = col2, col1

        dropped_set.add(to_drop)
        dropped_records.append({
            "feature_dropped": to_drop,
            "feature_kept": to_keep,
            "correlation": round(corr_val, 4),
        })

    kept_cols = [c for c in valid_cols if c not in dropped_set]
    return kept_cols, dropped_records


def rank_features_by_rf_importance(
    X_train: pd.DataFrame,
    y_train: Union[pd.Series, np.ndarray],
    cols: List[str],
    random_state: int = 42,
    n_jobs: int = 4,
) -> pd.DataFrame:
    """
    Train a bounded Random Forest model to compute feature importance scores.

    Uses a bounded estimator configuration (50 trees, max depth 16, 20% sample cap)
    with median imputation to rank features rapidly without overfitting or memory bloat.

    Args:
        X_train: Training feature DataFrame.
        y_train: Binary training target labels.
        cols: Subset of columns to evaluate.
        random_state: Random seed for reproducibility.
        n_jobs: Worker CPU threads for parallel execution.

    Returns:
        DataFrame sorted descending by importance with columns ['feature', 'importance'].
    """
    valid_cols = [c for c in cols if c in X_train.columns]

    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    rf = RandomForestClassifier(
        n_estimators=50,
        max_depth=16,
        max_samples=0.20,
        class_weight="balanced_subsample",
        random_state=random_state,
        n_jobs=n_jobs,
    )
    pipe = Pipeline([("imputer", imputer), ("rf", rf)])

    logger.info("Fitting ranking Random Forest on %d candidate features...", len(valid_cols))
    pipe.fit(X_train[valid_cols], y_train)

    rf_model: RandomForestClassifier = pipe.named_steps["rf"]
    importances = rf_model.feature_importances_

    importance_df = pd.DataFrame({
        "feature": valid_cols,
        "importance": importances.astype(float),
    }).sort_values("importance", ascending=False).reset_index(drop=True)

    return importance_df


def select_live_features(
    X_train: pd.DataFrame,
    y_train: Union[pd.Series, np.ndarray],
    candidate_cols: List[str],
    corr_threshold: float = 0.95,
    top_k: int = 20,
    random_state: int = 42,
    n_jobs: int = 4,
) -> Dict[str, Any]:
    """
    Perform two-stage feature selection: correlation pruning followed by top-k importance selection.

    1. Ranks all candidate features by preliminary Random Forest importance on X_train.
    2. Runs correlation filter (r >= corr_threshold), always keeping the higher-importance feature.
    3. Selects the top-k remaining features based on importance.

    Args:
        X_train: Training feature DataFrame.
        y_train: Binary training labels.
        candidate_cols: List of candidate column names.
        corr_threshold: Absolute Pearson correlation threshold for redundancy.
        top_k: Number of final features to retain (target: 18 to 25).
        random_state: Seed for reproducibility.
        n_jobs: CPU parallelism for Random Forest fitting.

    Returns:
        Dictionary with:
          - 'final_features': Ordered list of selected feature names.
          - 'dropped_correlated': List of dropped feature records with correlations.
          - 'importance_table': DataFrame of kept features sorted by importance.
          - 'all_candidate_importances': DataFrame of all candidates and their importances.
    """
    logger.info(
        "Starting live feature selection across %d candidate features (top_k=%d, corr_threshold=%.2f)...",
        len(candidate_cols),
        top_k,
        corr_threshold,
    )

    # Step 1: Initial importance ranking
    all_imp_df = rank_features_by_rf_importance(
        X_train=X_train,
        y_train=y_train,
        cols=candidate_cols,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    imp_map = dict(zip(all_imp_df["feature"], all_imp_df["importance"]))

    # Step 2: Correlation pruning using importance as tie-breaker
    kept_cols, dropped_records = compute_correlation_filter(
        X_train=X_train,
        candidate_cols=candidate_cols,
        threshold=corr_threshold,
        feature_importances=imp_map,
        random_state=random_state,
    )

    logger.info(
        "Correlation filtering pruned %d redundant features, leaving %d candidates.",
        len(dropped_records),
        len(kept_cols),
    )

    # Step 3: Top-k selection from kept columns
    kept_imp_df = all_imp_df[all_imp_df["feature"].isin(kept_cols)].copy().reset_index(drop=True)
    final_features = kept_imp_df.head(top_k)["feature"].tolist()

    logger.info("Selected %d final live-compatible features.", len(final_features))

    return {
        "final_features": final_features,
        "dropped_correlated": dropped_records,
        "importance_table": kept_imp_df.head(top_k),
        "all_candidate_importances": all_imp_df,
    }


def build_live_feature_contract(final_features: List[str]) -> Dict[str, Any]:
    """
    Construct a structured mathematical and unit contract for selected live features.

    This contract defines exact data types, units, flow direction rules, and Scapy
    packet extraction formulas to ensure Phase 5 packet capture aligns perfectly
    with the trained model's expectations.

    Args:
        final_features: List of feature names selected for the live model.

    Returns:
        Structured dictionary specifying the complete contract.
    """
    feature_contracts: Dict[str, Dict[str, str]] = {}

    for feat in final_features:
        if feat in FEATURE_CONTRACT_CATALOG:
            feature_contracts[feat] = FEATURE_CONTRACT_CATALOG[feat]
        else:
            feature_contracts[feat] = {
                "dtype": "float32",
                "unit": "unspecified",
                "direction": "bidirectional",
                "formula": f"extract_{feat.lower().replace(' ', '_')}(flow)",
                "description": f"Extracted feature {feat}",
            }

    contract: Dict[str, Any] = {
        "feature_order": list(final_features),
        "total_features": len(final_features),
        "conventions": {
            "direction_rule": (
                "The first packet observed for a given 5-tuple defines the forward direction "
                "(src -> dst). Any subsequent packet with reversed source/destination endpoints "
                "(dst -> src) belongs to the backward direction."
            ),
            "idle_timeout_seconds": 120.0,
            "active_timeout_seconds": 1800.0,
            "units": {
                "durations": "microseconds (us)",
                "inter_arrival_times": "microseconds (us)",
                "lengths": "bytes",
                "rates": "bytes/second and packets/second",
                "counts": "integer counts cast to float32",
            },
        },
        "features": feature_contracts,
    }

    return contract
