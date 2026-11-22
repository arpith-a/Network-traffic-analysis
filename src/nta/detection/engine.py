"""
src/nta/detection/engine.py
---------------------------
Unified Hybrid Attack Detection Engine fusing Supervised Random Forest,
Unsupervised Isolation Forest, and Stateful Sliding-Window Rule Detectors.

This engine coordinates multi-tiered cyber threat detection across three complementary layers:
1. Supervised Machine Learning (Live 20-Feature Random Forest): High-precision signature detection.
2. Unsupervised Anomaly Detection (Live 20-Feature Isolation Forest): Zero-day and behavioral outlier detection.
3. Stateful Sliding-Window Rule Engine: Multi-flow correlation for scans, DoS bursts, and failed handshake floods.

The resulting verdict provides unified threat severity, calibrated confidence score,
triggered detection sources, and forensic diagnostic evidence.
"""

from __future__ import annotations

import collections
import datetime
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from nta.config import get_config, get_path
from nta.detection.rules import RuleDetectorEngine, RuleMatch, extract_event_timestamp
from nta.logger import get_logger
from nta.models.anomaly import compute_anomaly_scores, load_anomaly_bundle
from nta.models.pipeline import load_model_bundle

logger = get_logger("nta.detection.engine")


@dataclass
class DetectionVerdict:
    """
    Unified threat evaluation record for an individual network flow.

    Attributes:
        flow_id: Canonical 5-tuple identifier or synthetic flow key.
        timestamp: Flow initiation timestamp (ISO string or raw formatted).
        src_ip: Source IPv4 address.
        dst_ip: Destination IPv4 address.
        src_port: Transport-layer source port.
        dst_port: Transport-layer destination port.
        protocol: Network protocol number or string representation.
        is_alert: True if any detection engine flagged this flow as anomalous or malicious.
        verdict: Threat classification category ('BENIGN', 'PORT_SCAN', 'SYN_FLOOD_DOS',
                 'SUSPICIOUS_CONNECTION', 'ML_ATTACK', 'ANOMALY_DETECTED', 'HYBRID_ATTACK').
        severity: Threat severity tier ('BENIGN', 'LOW', 'MEDIUM', 'HIGH', 'CRITICAL').
        confidence: Unified confidence score in [0.0, 1.0].
        rf_prob: Supervised Random Forest attack probability.
        rf_flag: True if rf_prob >= rf_threshold.
        iforest_score: Inverted unsupervised Isolation Forest anomaly score.
        iforest_flag: True if iforest_score >= iforest_threshold.
        rule_matches: Serialized list of triggered RuleMatch dictionaries.
        sources_triggered: List of engines that flagged the flow ('RF', 'IFOREST', 'RULE:<name>').
        detected_at: ISO-8601 UTC timestamp of verdict generation.
        detection_latency_ms: Processing latency per flow in milliseconds.
    """

    flow_id: str
    timestamp: str
    src_ip: str
    dst_ip: str
    src_port: Optional[int]
    dst_port: Optional[int]
    protocol: Any
    is_alert: bool
    verdict: str
    severity: str  # 'BENIGN' | 'LOW' | 'MEDIUM' | 'HIGH' | 'CRITICAL'
    confidence: float
    rf_prob: float
    rf_flag: bool
    iforest_score: float
    iforest_flag: bool
    rule_matches: List[Dict[str, Any]]
    sources_triggered: List[str]
    detected_at: str
    detection_latency_ms: float

    def to_dict(self) -> Dict[str, Any]:
        """Convert verdict dataclass to a plain dictionary."""
        return asdict(self)


class HybridDetectionEngine:
    """
    Multi-engine cyber threat detection pipeline orchestrating RF, Isolation Forest, and Rules.
    """

    def __init__(
        self,
        rf_pipeline: Optional[Any] = None,
        rf_metadata: Optional[Dict[str, Any]] = None,
        iforest_pipeline: Optional[Any] = None,
        iforest_metadata: Optional[Dict[str, Any]] = None,
        feature_spec: Optional[Dict[str, Any]] = None,
        rule_engine: Optional[RuleDetectorEngine] = None,
        rf_threshold: Optional[float] = None,
        iforest_threshold: Optional[float] = None,
        iforest_threshold_mode: Optional[str] = None,
    ) -> None:
        """
        Initialize the hybrid engine, loading models from disk if not injected.

        Args:
            rf_pipeline: Optional pre-loaded Random Forest scikit-learn pipeline.
            rf_metadata: Optional pre-loaded Random Forest metadata dictionary.
            iforest_pipeline: Optional pre-loaded Isolation Forest pipeline.
            iforest_metadata: Optional pre-loaded Isolation Forest metadata dictionary.
            feature_spec: Optional pre-loaded live feature specification dictionary.
            rule_engine: Optional pre-configured RuleDetectorEngine.
            rf_threshold: Optional decision threshold override for Random Forest.
            iforest_threshold: Optional decision threshold override for Isolation Forest.
            iforest_threshold_mode: Mode to select default iForest threshold ('f1_optimal' or 'fpr_calibrated').
        """
        models_dir = get_path("models_dir")
        cfg = get_config().get("detection", {})

        # 1. Feature Specification
        if feature_spec is not None:
            self.feature_spec = feature_spec
        else:
            spec_path = models_dir / "live_feature_spec.json"
            if not spec_path.exists():
                raise FileNotFoundError(f"Feature spec not found at: {spec_path}")
            with open(spec_path, "r", encoding="utf-8") as f:
                self.feature_spec = json.load(f)

        self.feature_order: List[str] = self.feature_spec.get("feature_order", [])
        if not self.feature_order:
            raise ValueError("Feature spec is missing 'feature_order' list!")

        # 2. Supervised Random Forest Pipeline
        if rf_pipeline is not None and rf_metadata is not None:
            self.rf_pipeline = rf_pipeline
            self.rf_metadata = rf_metadata
        else:
            rf_model_file = "rf_live_pipeline.joblib"
            rf_meta_file = "rf_live_metadata.json"
            logger.info("Loading Live Random Forest bundle: %s...", rf_model_file)
            self.rf_pipeline, self.rf_metadata = load_model_bundle(
                model_dir=models_dir,
                filename=rf_model_file,
                metadata_filename=rf_meta_file,
            )

        # 3. Unsupervised Isolation Forest Pipeline
        if iforest_pipeline is not None and iforest_metadata is not None:
            self.iforest_pipeline = iforest_pipeline
            self.iforest_metadata = iforest_metadata
        else:
            if_model_file = "iforest_live_pipeline.joblib"
            if_meta_file = "iforest_live_metadata.json"
            logger.info("Loading Live Isolation Forest bundle: %s...", if_model_file)
            self.iforest_pipeline, self.iforest_metadata = load_anomaly_bundle(
                model_dir=models_dir,
                filename=if_model_file,
                metadata_filename=if_meta_file,
            )

        # 4. Stateful Rule Detector Engine
        self.rule_engine = rule_engine if rule_engine is not None else RuleDetectorEngine()

        # 5. Threshold Resolution
        if rf_threshold is not None:
            self.rf_threshold = float(rf_threshold)
        else:
            self.rf_threshold = float(self.rf_metadata.get("decision_threshold", 0.50))

        mode = (
            iforest_threshold_mode
            if iforest_threshold_mode is not None
            else cfg.get("iforest_threshold_mode", "f1_optimal")
        )
        if iforest_threshold is not None:
            self.iforest_threshold = float(iforest_threshold)
        elif mode == "fpr_calibrated":
            self.iforest_threshold = float(
                self.iforest_metadata.get("fpr_calibrated_threshold", 0.4565)
            )
        else:
            self.iforest_threshold = float(
                self.iforest_metadata.get("f1_optimal_threshold", 0.5530)
            )

        logger.info(
            "HybridDetectionEngine initialized (RF Thresh=%.4f, iForest Thresh=%.4f [mode=%s])",
            self.rf_threshold,
            self.iforest_threshold,
            mode,
        )

    def evaluate_flows(self, flows: List[Dict[str, Any]]) -> List[DetectionVerdict]:
        """
        Evaluate a batch of network flow records through the multi-tier hybrid engine.

        Performs:
        1. Batch feature extraction of the 20 live features into float32 DataFrame.
        2. Vectorized Random Forest predict_proba scoring.
        3. Vectorized Isolation Forest anomaly scoring.
        4. Event-time sliding-window rule evaluation in chronological order.
        5. Fusion, severity escalation, confidence calculation, and verdict assignment.

        Args:
            flows: List of flow dictionaries (from FlowBuilder or offline dataset).

        Returns:
            List of DetectionVerdict instances in the original input flow order.
        """
        if not flows:
            return []

        t_start = time.perf_counter()
        n_flows = len(flows)

        # ---------------------------------------------------------------------
        # Step 1: Feature Extraction
        # ---------------------------------------------------------------------
        df_flows = pd.DataFrame(flows)

        # Ensure all 20 live feature columns are present and clean
        feature_data: Dict[str, np.ndarray] = {}
        for col in self.feature_order:
            if col in df_flows.columns:
                series = pd.to_numeric(df_flows[col], errors="coerce").astype(np.float32)
                # Replace +/- inf with NaN so imputer handles it
                feature_data[col] = np.where(np.isinf(series), np.nan, series)
            else:
                feature_data[col] = np.full(n_flows, np.nan, dtype=np.float32)

        X_df = pd.DataFrame(feature_data, columns=self.feature_order)

        # ---------------------------------------------------------------------
        # Step 2: Vectorized ML Model Scoring
        # ---------------------------------------------------------------------
        # Supervised Random Forest
        if hasattr(self.rf_pipeline, "predict_proba"):
            rf_probs = self.rf_pipeline.predict_proba(X_df)[:, 1]
        elif hasattr(self.rf_pipeline, "predict"):
            rf_probs = self.rf_pipeline.predict(X_df).astype(np.float32)
        else:
            rf_probs = np.zeros(n_flows, dtype=np.float32)

        rf_flags = rf_probs >= self.rf_threshold

        # Unsupervised Isolation Forest
        if self.iforest_pipeline is not None:
            iforest_scores = compute_anomaly_scores(self.iforest_pipeline, X_df)
        else:
            iforest_scores = np.zeros(n_flows, dtype=np.float32)

        iforest_flags = iforest_scores >= self.iforest_threshold

        # ---------------------------------------------------------------------
        # Step 3: Event-Time Chronological Stateful Rule Evaluation
        # ---------------------------------------------------------------------
        event_timestamps = [extract_event_timestamp(f) for f in flows]
        sorted_indices = sorted(range(n_flows), key=lambda idx: event_timestamps[idx])

        # Evaluate flows through rule engine in event-time order
        rule_matches_by_idx: Dict[int, List[RuleMatch]] = {}
        for idx in sorted_indices:
            rule_matches_by_idx[idx] = self.rule_engine.evaluate(flows[idx])

        # ---------------------------------------------------------------------
        # Step 4: Hybrid Fusion, Severity Escalation & Verdict Assignment
        # ---------------------------------------------------------------------
        t_elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        avg_latency_ms = t_elapsed_ms / n_flows if n_flows > 0 else 0.0
        now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()

        verdicts: List[DetectionVerdict] = []
        for i in range(n_flows):
            flow = flows[i]
            rf_p = float(rf_probs[i])
            rf_f = bool(rf_flags[i])
            if_s = float(iforest_scores[i])
            if_f = bool(iforest_flags[i])
            matches = rule_matches_by_idx.get(i, [])
            match_dicts = [m.to_dict() for m in matches]

            # Sources triggered tracking
            sources_triggered: List[str] = []
            if rf_f:
                sources_triggered.append("RF")
            if if_f:
                sources_triggered.append("IFOREST")
            for m in matches:
                sources_triggered.append(f"RULE:{m.rule_name}")

            is_alert = len(sources_triggered) > 0

            # Rule severity checks
            any_critical_rule = any(m.severity == "CRITICAL" for m in matches)
            any_high_rule = any(m.severity == "HIGH" for m in matches)
            any_med_rule = any(m.severity == "MEDIUM" for m in matches)
            any_low_rule = any(m.severity == "LOW" for m in matches)

            # Severity Escalation:
            # - 'CRITICAL': Any CRITICAL rule OR (rf_flag AND >= 2 sources AND rf_prob >= 0.80)
            # - 'HIGH': (rf_flag AND rf_prob >= 0.80) OR Any HIGH rule OR (rf_flag AND iforest_flag)
            # - 'MEDIUM': rf_flag OR Any MEDIUM rule OR iforest_flag
            # - 'LOW': Any LOW rule
            # - 'BENIGN': Otherwise
            if any_critical_rule or (rf_f and len(sources_triggered) >= 2 and rf_p >= 0.80):
                severity = "CRITICAL"
            elif (rf_f and rf_p >= 0.80) or any_high_rule or (rf_f and if_f):
                severity = "HIGH"
            elif rf_f or any_med_rule or if_f:
                severity = "MEDIUM"
            elif any_low_rule:
                severity = "LOW"
            else:
                severity = "BENIGN"

            # Confidence Fusion:
            # If is_alert: max of (rf_prob if rf_flag else 0), scaled iForest confidence, and max rule confidence,
            # with +0.05 consensus boost if >= 2 independent engines agree (capped at 1.0).
            # For BENIGN: confidence = round(1.0 - rf_prob, 4).
            if is_alert:
                rf_comp = rf_p if rf_f else 0.0
                if_comp = (
                    min(0.95, 0.50 + max(0.0, if_s - self.iforest_threshold) * 2.0)
                    if if_f
                    else 0.0
                )
                rule_comp = max([float(m.confidence) for m in matches], default=0.0)
                base_conf = max(rf_comp, if_comp, rule_comp)

                # Count distinct engine families (RF, iForest, Rules)
                engine_families = (1 if rf_f else 0) + (1 if if_f else 0) + (1 if matches else 0)
                if engine_families >= 2:
                    conf = min(1.0, base_conf + 0.05)
                else:
                    conf = base_conf
                confidence = round(float(conf), 4)
            else:
                confidence = round(float(1.0 - rf_p), 4)

            # Verdict Categorization:
            # - 'BENIGN' if not is_alert
            # - If multiple sources agree: primary rule name (if any) or 'HYBRID_ATTACK'
            # - If rule-only: rule_name
            # - If RF-only: 'ML_ATTACK'
            # - If iForest-only: 'ANOMALY_DETECTED'
            if not is_alert:
                verdict = "BENIGN"
            else:
                if len(sources_triggered) >= 2:
                    if matches:
                        verdict = matches[0].rule_name
                    else:
                        verdict = "HYBRID_ATTACK"
                else:
                    if matches:
                        verdict = matches[0].rule_name
                    elif rf_f:
                        verdict = "ML_ATTACK"
                    elif if_f:
                        verdict = "ANOMALY_DETECTED"
                    else:
                        verdict = "HYBRID_ATTACK"

            # Extract connection metadata cleanly
            flow_id = str(flow.get("Flow ID") or f"flow_{i}")
            ts_str = str(flow.get("Timestamp") or "")
            src_ip = str(flow.get("Source IP") or "")
            dst_ip = str(flow.get("Destination IP") or "")

            src_port = None
            if flow.get("Source Port") is not None:
                try:
                    src_port = int(float(flow["Source Port"]))
                except (ValueError, TypeError):
                    pass

            dst_port = None
            if flow.get("Destination Port") is not None:
                try:
                    dst_port = int(float(flow["Destination Port"]))
                except (ValueError, TypeError):
                    pass

            protocol = flow.get("Protocol")

            verdicts.append(
                DetectionVerdict(
                    flow_id=flow_id,
                    timestamp=ts_str,
                    src_ip=src_ip,
                    dst_ip=dst_ip,
                    src_port=src_port,
                    dst_port=dst_port,
                    protocol=protocol,
                    is_alert=is_alert,
                    verdict=verdict,
                    severity=severity,
                    confidence=confidence,
                    rf_prob=round(rf_p, 4),
                    rf_flag=rf_f,
                    iforest_score=round(if_s, 4),
                    iforest_flag=if_f,
                    rule_matches=match_dicts,
                    sources_triggered=sources_triggered,
                    detected_at=now_iso,
                    detection_latency_ms=round(avg_latency_ms, 4),
                )
            )

        return verdicts

    def evaluate_flow(self, flow: Dict[str, Any]) -> DetectionVerdict:
        """Convenience wrapper evaluating a single flow dictionary."""
        return self.evaluate_flows([flow])[0]

    def summarize_verdicts(self, verdicts: List[DetectionVerdict]) -> Dict[str, Any]:
        """
        Aggregate a collection of verdicts into executive summary metrics.

        Args:
            verdicts: List of DetectionVerdict records.

        Returns:
            Dictionary containing alert counts, severity breakdown, verdict distribution,
            source trigger metrics, and average detection latency.
        """
        total = len(verdicts)
        alerts = sum(1 for v in verdicts if v.is_alert)
        benign = total - alerts

        severity_counts = {"CRITICAL": 0, "HIGH": 0, "MEDIUM": 0, "LOW": 0, "BENIGN": 0}
        verdict_counts: Dict[str, int] = {}
        source_counts: Dict[str, int] = collections.defaultdict(int)

        latencies: List[float] = []
        for v in verdicts:
            severity_counts[v.severity] = severity_counts.get(v.severity, 0) + 1
            verdict_counts[v.verdict] = verdict_counts.get(v.verdict, 0) + 1
            for src in v.sources_triggered:
                source_counts[src] += 1
            latencies.append(v.detection_latency_ms)

        avg_lat = float(np.mean(latencies)) if latencies else 0.0

        return {
            "total_flows": total,
            "total_alerts": alerts,
            "benign_count": benign,
            "alert_percentage": round((alerts / total) * 100.0, 2) if total > 0 else 0.0,
            "severity_counts": severity_counts,
            "verdict_counts": verdict_counts,
            "source_trigger_counts": dict(source_counts),
            "avg_latency_ms": round(avg_lat, 4),
        }
