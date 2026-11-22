"""
src/nta/analysis/performance.py
--------------------------------
Comprehensive system performance evaluation, resource profiling, and generalization
benchmarking engine (Post-MVP Phase 12).

This module provides:
1. `ProcessResourceMonitor`: High-resolution context manager capturing wall-clock duration,
   CPU times (user/system), effective CPU utilization %, and RSS memory before/after/peak.
2. `benchmark_pcap_pipeline`: End-to-end multi-run profiling across all 4 stages of the
   packet capture pipeline (Flow Builder -> Hybrid Detection -> Bottlenecks -> Storage & Alerting).
   Measures packets/sec, flows/sec, stage latencies (mean/min/max/std), resource usage, and
   attack-start-to-first-alert event delay vs processing latency.
3. `benchmark_csv_batch_inference`: Multi-run profiling of CSV upload ingestion, 70-feature
   Random Forest scoring, and traffic analysis.
4. `run_unseen_friday_experiment`: Strict Monday-Thursday training split vs Friday unseen attack
   families (DDoS, PortScan, Bot) comparing Supervised Random Forest vs Unsupervised Isolation Forest.
"""

from __future__ import annotations

import gc
import json
import os
import platform
import time
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import psutil
from sklearn.ensemble import RandomForestClassifier

from nta.analysis.bottlenecks import detect_bottlenecks
from nta.analysis.traffic import analyze_traffic
from nta.capture.flow_builder import FlowBuilder
from nta.capture.sniffer import PacketCaptureEngine
from nta.config import get_path
from nta.data.loader import read_csv_robust
from nta.detection.engine import HybridDetectionEngine
from nta.logger import get_logger
from nta.models.anomaly import (
    build_iforest_pipeline,
    compute_anomaly_scores,
)
from nta.models.evaluate import (
    compute_binary_metrics,
    compute_per_attack_recall,
)
from nta.models.inference import predict_flows
from nta.models.pipeline import build_ids_pipeline
from nta.storage import AlertManager, TelemetryDatabase

logger = get_logger("nta.analysis.performance")


def get_system_hardware_info() -> Dict[str, Any]:
    """
    Query host operating system and hardware specifications via psutil and platform.

    Returns:
        Dictionary containing OS name, architecture, processor description, physical/logical
        CPU core counts, total system RAM in GB, and Python runtime version.
    """
    total_ram_gb = round(psutil.virtual_memory().total / (1024**3), 2)
    cpu_freq = psutil.cpu_freq()
    freq_mhz = round(cpu_freq.current, 1) if cpu_freq else None

    return {
        "os_name": platform.system(),
        "os_release": platform.release(),
        "os_version": platform.version(),
        "platform": platform.platform(),
        "architecture": platform.machine(),
        "processor": platform.processor(),
        "cpu_count_physical": psutil.cpu_count(logical=False) or psutil.cpu_count(logical=True),
        "cpu_count_logical": psutil.cpu_count(logical=True),
        "cpu_freq_current_mhz": freq_mhz,
        "total_memory_gb": total_ram_gb,
        "python_version": platform.python_version(),
    }


class ProcessResourceMonitor(AbstractContextManager):
    """
    Context manager that accurately records process execution metrics:
    - Wall-clock elapsed seconds (via high-resolution time.perf_counter)
    - CPU user and system times
    - Effective CPU utilization percentage: ((user_time + sys_time) / elapsed_sec) * 100
    - RSS physical memory before, after, delta, and peak working set (in MB)
    """

    def __init__(self, pid: Optional[int] = None) -> None:
        self.proc = psutil.Process(pid)
        self.start_wall: float = 0.0
        self.end_wall: float = 0.0
        self.elapsed_sec: float = 0.0

        self.start_cpu_times: Any = None
        self.end_cpu_times: Any = None
        self.cpu_time_user_sec: float = 0.0
        self.cpu_time_sys_sec: float = 0.0
        self.effective_cpu_pct: float = 0.0

        self.rss_before_mb: float = 0.0
        self.rss_after_mb: float = 0.0
        self.rss_delta_mb: float = 0.0
        self.peak_rss_mb: float = 0.0

    def __enter__(self) -> "ProcessResourceMonitor":
        gc.collect()
        self.start_wall = time.perf_counter()
        self.start_cpu_times = self.proc.cpu_times()
        mem_info = self.proc.memory_info()
        self.rss_before_mb = mem_info.rss / (1024.0 * 1024.0)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.end_wall = time.perf_counter()
        self.elapsed_sec = max(0.0, self.end_wall - self.start_wall)

        self.end_cpu_times = self.proc.cpu_times()
        user_diff = max(0.0, self.end_cpu_times.user - self.start_cpu_times.user)
        sys_diff = max(0.0, self.end_cpu_times.system - self.start_cpu_times.system)
        self.cpu_time_user_sec = user_diff
        self.cpu_time_sys_sec = sys_diff

        if self.elapsed_sec > 0:
            self.effective_cpu_pct = round(((user_diff + sys_diff) / self.elapsed_sec) * 100.0, 2)
        else:
            self.effective_cpu_pct = 0.0

        mem_info = self.proc.memory_info()
        self.rss_after_mb = mem_info.rss / (1024.0 * 1024.0)
        self.rss_delta_mb = round(self.rss_after_mb - self.rss_before_mb, 2)

        peak_bytes = getattr(mem_info, "peak_wset", mem_info.rss)
        self.peak_rss_mb = round(max(self.rss_before_mb, self.rss_after_mb, peak_bytes / (1024.0 * 1024.0)), 2)

    def to_dict(self) -> Dict[str, Any]:
        """Convert resource profile to dictionary."""
        return {
            "elapsed_sec": round(self.elapsed_sec, 4),
            "elapsed_ms": round(self.elapsed_sec * 1000.0, 2),
            "cpu_time_user_sec": round(self.cpu_time_user_sec, 4),
            "cpu_time_sys_sec": round(self.cpu_time_sys_sec, 4),
            "effective_cpu_pct": self.effective_cpu_pct,
            "rss_before_mb": round(self.rss_before_mb, 2),
            "rss_after_mb": round(self.rss_after_mb, 2),
            "rss_delta_mb": self.rss_delta_mb,
            "peak_rss_mb": self.peak_rss_mb,
        }


def benchmark_pcap_pipeline(
    pcap_path: Union[str, Path],
    n_runs: int = 3,
    db_path: Optional[Union[str, Path]] = None,
    hybrid_engine: Optional[HybridDetectionEngine] = None,
    flow_builder_kwargs: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Benchmark the end-to-end PCAP replay and processing pipeline across 4 independent stages:
    - Stage 1: Packet Capture & 5-tuple Bidirectional Flow Aggregation
    - Stage 2: Phase 7 Hybrid Intrusion Detection Engine (RF + iForest + Stateful Rules)
    - Stage 3: Phase 6 Bottleneck Detection Engine (Bandwidth, Retransmissions, Jitter, Dominance)
    - Stage 4: Phase 8 SQLite Telemetry Storage & Deduplicating Alert Manager

    Args:
        pcap_path: Path to offline .pcap file.
        n_runs: Number of repeated benchmark runs for statistical stability (default: 3).
        db_path: Optional custom SQLite database path. If None, a temporary benchmark DB is used.
        hybrid_engine: Optional pre-configured HybridDetectionEngine instance.
        flow_builder_kwargs: Optional custom parameters for FlowBuilder.

    Returns:
        Dictionary containing comprehensive throughputs, latencies, resource profiles,
        protocol distributions, alert summaries, and attack-start-to-first-alert metrics.
    """
    pcap_file = Path(pcap_path)
    if not pcap_file.exists():
        raise FileNotFoundError(f"PCAP file not found: {pcap_file}")

    temp_db_used = False
    if db_path is None:
        bench_dir = get_path("processed_data_dir")
        bench_dir.mkdir(parents=True, exist_ok=True)
        target_db_path = bench_dir / "perf_bench.db"
        temp_db_used = True
    else:
        target_db_path = Path(db_path)

    builder_opts = flow_builder_kwargs or {
        "flow_timeout": 120.0,
        "idle_timeout": 15.0,
        "finalize_on_tcp_fin_rst": True,
    }

    stage1_runs: List[Dict[str, Any]] = []
    stage2_runs: List[Dict[str, Any]] = []
    stage3_runs: List[Dict[str, Any]] = []
    stage4_runs: List[Dict[str, Any]] = []
    overall_runs: List[Dict[str, Any]] = []

    last_flows: List[Dict[str, Any]] = []
    last_verdicts: List[Any] = []
    last_bottlenecks: Optional[Dict[str, Any]] = None
    last_alert_summary: Dict[str, Any] = {}
    packets_captured = 0
    packets_parsed = 0

    h_engine = hybrid_engine or HybridDetectionEngine()

    for run_idx in range(n_runs):
        run_session_id = f"bench_run_{run_idx + 1}_{int(time.time() * 1000)}"

        # Reset temporary database file between runs to ensure identical write conditions
        if target_db_path.exists():
            try:
                target_db_path.unlink()
            except OSError:
                pass

        # Stage 1: Packet Capture & Flow Aggregation
        builder = FlowBuilder(**builder_opts)
        capture_engine = PacketCaptureEngine(flow_builder=builder)

        with ProcessResourceMonitor() as m_overall:
            with ProcessResourceMonitor() as m1:
                flow_records = capture_engine.read_pcap(pcap_file)
            packets_captured = capture_engine.packets_captured
            packets_parsed = capture_engine.packets_parsed

            # Stage 2: Hybrid Intrusion Detection Engine
            with ProcessResourceMonitor() as m2:
                verdicts = h_engine.evaluate_flows(flow_records)

            # Stage 3: Phase 6 Bottleneck Detection
            with ProcessResourceMonitor() as m3:
                bottlenecks = detect_bottlenecks(flow_records)

            # Stage 4: Phase 8 SQLite Telemetry Storage & Deduplicating Alert Manager
            with ProcessResourceMonitor() as m4:
                db = TelemetryDatabase(db_path=target_db_path)
                alert_mgr = AlertManager(db=db, session_id=run_session_id)
                db.insert_flows(verdicts, raw_flows=flow_records, session_id=run_session_id)
                alert_summary = alert_mgr.process_verdicts(verdicts)
                if bottlenecks is not None and "rolling_windows" in bottlenecks:
                    db.insert_stats(
                        bottlenecks["rolling_windows"],
                        findings=bottlenecks.get("findings", []),
                        session_id=run_session_id,
                    )
                db.close()

        stage1_runs.append(m1.to_dict())
        stage2_runs.append(m2.to_dict())
        stage3_runs.append(m3.to_dict())
        stage4_runs.append(m4.to_dict())
        overall_runs.append(m_overall.to_dict())

        last_flows = flow_records
        last_verdicts = verdicts
        last_bottlenecks = bottlenecks
        last_alert_summary = alert_summary

    # Clean up temporary database if one was created
    if temp_db_used and target_db_path.exists():
        try:
            target_db_path.unlink()
        except OSError:
            pass

    # Statistical Aggregation
    def _calc_stats(run_dicts: List[Dict[str, Any]], key: str = "elapsed_ms") -> Dict[str, float]:
        vals = [r[key] for r in run_dicts]
        return {
            "mean": round(float(np.mean(vals)), 2),
            "std": round(float(np.std(vals)), 2),
            "min": round(float(np.min(vals)), 2),
            "max": round(float(np.max(vals)), 2),
        }

    total_flows = len(last_flows)
    overall_sec_mean = float(np.mean([r["elapsed_sec"] for r in overall_runs]))

    packets_per_sec = round(packets_captured / overall_sec_mean, 2) if overall_sec_mean > 0 else 0.0
    flows_per_sec = round(total_flows / overall_sec_mean, 2) if overall_sec_mean > 0 else 0.0

    s1_sec_mean = float(np.mean([r["elapsed_sec"] for r in stage1_runs]))
    s2_sec_mean = float(np.mean([r["elapsed_sec"] for r in stage2_runs]))
    s3_sec_mean = float(np.mean([r["elapsed_sec"] for r in stage3_runs]))
    s4_sec_mean = float(np.mean([r["elapsed_sec"] for r in stage4_runs]))

    s1_pps = round(packets_captured / s1_sec_mean, 2) if s1_sec_mean > 0 else 0.0
    s2_fps = round(total_flows / s2_sec_mean, 2) if s2_sec_mean > 0 else 0.0
    s3_fps = round(total_flows / s3_sec_mean, 2) if s3_sec_mean > 0 else 0.0
    s4_fps = round(total_flows / s4_sec_mean, 2) if s4_sec_mean > 0 else 0.0

    # Resource metrics
    peak_rss_mb = round(float(np.max([r["peak_rss_mb"] for r in overall_runs])), 2)
    rss_delta_mb = round(float(np.mean([r["rss_delta_mb"] for r in overall_runs])), 2)
    effective_cpu_pct = round(float(np.mean([r["effective_cpu_pct"] for r in overall_runs])), 2)

    # Attack-start-to-first-alert metrics
    # 1. Event-time delay: Difference between the campaign start (or first attack flow) and first emitted alert
    attack_flows = [v for v in last_verdicts if getattr(v, "is_attack", False)]
    first_flow_ts = min((f.get("start_time", 0.0) for f in last_flows), default=0.0)
    first_attack_ts = min((getattr(v, "timestamp", 0.0) for v in attack_flows), default=0.0)

    emitted_records = last_alert_summary.get("emitted_records", [])
    first_alert_ts = 0.0
    if emitted_records:
        first_alert_ts = min(
            (r.get("first_seen_ts", 0.0) for r in emitted_records if r.get("first_seen_ts")),
            default=0.0,
        )

    event_time_delay_sec = 0.0
    if first_alert_ts > 0 and first_attack_ts > 0:
        event_time_delay_sec = max(0.0, round(first_alert_ts - first_attack_ts, 4))
    elif first_alert_ts > 0 and first_flow_ts > 0:
        event_time_delay_sec = max(0.0, round(first_alert_ts - first_flow_ts, 4))

    # 2. Processing detection latency: computational time to score one flow and emit verdict
    per_flow_detection_latency_ms = (
        round((s2_sec_mean * 1000.0) / max(1, total_flows), 4) if total_flows > 0 else 0.0
    )
    per_packet_latency_us = (
        round((overall_sec_mean * 1e6) / max(1, packets_captured), 2) if packets_captured > 0 else 0.0
    )

    # Protocol breakdown
    proto_counts: Dict[str, int] = {}
    for f in last_flows:
        p_name = str(f.get("protocol_name", "OTHER"))
        proto_counts[p_name] = proto_counts.get(p_name, 0) + 1

    return {
        "pcap_file": str(pcap_file.name),
        "pcap_path": str(pcap_file),
        "n_runs": n_runs,
        "counts": {
            "packets_captured": packets_captured,
            "packets_parsed": packets_parsed,
            "total_flows": total_flows,
            "attack_flows_detected": len(attack_flows),
            "benign_flows": total_flows - len(attack_flows),
        },
        "throughput": {
            "overall_packets_per_sec": packets_per_sec,
            "overall_flows_per_sec": flows_per_sec,
            "stage1_flow_builder_packets_per_sec": s1_pps,
            "stage2_hybrid_detection_flows_per_sec": s2_fps,
            "stage3_bottleneck_analysis_flows_per_sec": s3_fps,
            "stage4_storage_alerting_flows_per_sec": s4_fps,
        },
        "latency_stages_ms": {
            "stage1_flow_aggregation": _calc_stats(stage1_runs),
            "stage2_hybrid_detection": _calc_stats(stage2_runs),
            "stage3_bottleneck_analysis": _calc_stats(stage3_runs),
            "stage4_storage_alerting": _calc_stats(stage4_runs),
            "overall_pipeline": _calc_stats(overall_runs),
        },
        "resource_usage": {
            "peak_rss_mb": peak_rss_mb,
            "rss_delta_mb": rss_delta_mb,
            "effective_cpu_pct": effective_cpu_pct,
            "cpu_time_user_sec": round(float(np.mean([r["cpu_time_user_sec"] for r in overall_runs])), 4),
            "cpu_time_sys_sec": round(float(np.mean([r["cpu_time_sys_sec"] for r in overall_runs])), 4),
        },
        "attack_start_to_alert_metrics": {
            "first_packet_event_ts": round(first_flow_ts, 4),
            "first_attack_event_ts": round(first_attack_ts, 4),
            "first_alert_event_ts": round(first_alert_ts, 4),
            "event_time_detection_delay_sec": event_time_delay_sec,
            "processing_detection_latency_per_flow_ms": per_flow_detection_latency_ms,
            "processing_latency_per_packet_us": per_packet_latency_us,
        },
        "protocol_distribution": proto_counts,
        "alert_summary": {
            "alerts_evaluated": last_alert_summary.get("alerts_evaluated", 0),
            "alerts_emitted": last_alert_summary.get("alerts_emitted", 0),
            "alerts_suppressed": last_alert_summary.get("alerts_suppressed", 0),
            "alerts_escalated": last_alert_summary.get("alerts_escalated", 0),
        },
        "bottlenecks": {
            "findings_count": len(last_bottlenecks.get("findings", [])) if last_bottlenecks else 0,
            "severity_summary": last_bottlenecks.get("severity_summary", {}) if last_bottlenecks else {},
        },
    }


def benchmark_csv_batch_inference(
    csv_path: Union[str, Path],
    n_runs: int = 3,
    threshold: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Benchmark batch inference and traffic analysis performance on uploaded CSV flow datasets.

    Profiles:
    - CSV loading & schema validation
    - 70-feature Random Forest inference (`predict_flows`)
    - Traffic KPI and distribution analysis (`analyze_traffic`)

    Args:
        csv_path: Path to input flow CSV file.
        n_runs: Number of repeated runs (default: 3).
        threshold: Classification threshold override (default: 0.25).

    Returns:
        Dictionary with throughput, latency, and resource metrics.
    """
    in_path = Path(csv_path)
    if not in_path.exists():
        raise FileNotFoundError(f"Input CSV not found: {in_path}")

    load_runs: List[Dict[str, Any]] = []
    scoring_runs: List[Dict[str, Any]] = []
    analysis_runs: List[Dict[str, Any]] = []
    total_runs: List[Dict[str, Any]] = []

    last_df_len = 0
    last_summary: Dict[str, Any] = {}

    for _ in range(n_runs):
        with ProcessResourceMonitor() as m_total:
            # Step 1: Read CSV robustly
            with ProcessResourceMonitor() as m_load:
                df_raw = read_csv_robust(in_path)
            last_df_len = len(df_raw)

            # Step 2: Model prediction
            with ProcessResourceMonitor() as m_score:
                pred_result = predict_flows(df_raw, threshold=threshold)

            # Step 3: Analytical traffic processing
            with ProcessResourceMonitor() as m_anal:
                _ = analyze_traffic(pred_result.predictions_df)

        load_runs.append(m_load.to_dict())
        scoring_runs.append(m_score.to_dict())
        analysis_runs.append(m_anal.to_dict())
        total_runs.append(m_total.to_dict())
        last_summary = pred_result.summary

    def _stats(runs: List[Dict[str, Any]]) -> Dict[str, float]:
        ms = [r["elapsed_ms"] for r in runs]
        return {
            "mean": round(float(np.mean(ms)), 2),
            "std": round(float(np.std(ms)), 2),
            "min": round(float(np.min(ms)), 2),
            "max": round(float(np.max(ms)), 2),
        }

    total_sec_mean = float(np.mean([r["elapsed_sec"] for r in total_runs]))
    scoring_sec_mean = float(np.mean([r["elapsed_sec"] for r in scoring_runs]))

    flows_per_sec = round(last_df_len / total_sec_mean, 2) if total_sec_mean > 0 else 0.0
    scoring_fps = round(last_df_len / scoring_sec_mean, 2) if scoring_sec_mean > 0 else 0.0
    ms_per_flow = round((scoring_sec_mean * 1000.0) / max(1, last_df_len), 4)

    return {
        "csv_file": str(in_path.name),
        "total_flows": last_df_len,
        "n_runs": n_runs,
        "throughput": {
            "overall_flows_per_sec": flows_per_sec,
            "scoring_flows_per_sec": scoring_fps,
            "scoring_ms_per_flow": ms_per_flow,
        },
        "latency_stages_ms": {
            "csv_loading": _stats(load_runs),
            "rf_scoring": _stats(scoring_runs),
            "traffic_analysis": _stats(analysis_runs),
            "total_batch": _stats(total_runs),
        },
        "resource_usage": {
            "peak_rss_mb": round(float(np.max([r["peak_rss_mb"] for r in total_runs])), 2),
            "effective_cpu_pct": round(float(np.mean([r["effective_cpu_pct"] for r in total_runs])), 2),
        },
        "prediction_summary": {
            "attacks_detected": last_summary.get("predicted_attack_count", 0),
            "benign_flows": last_summary.get("predicted_benign_count", 0),
            "valid_flows_count": last_summary.get("valid_flows_count", 0),
            "invalid_rows_count": last_summary.get("invalid_rows_count", 0),
            "risk_level_counts": last_summary.get("risk_level_counts", {}),
        },
    }


def run_unseen_friday_experiment(
    clean_features_path: Union[str, Path],
    clean_meta_path: Union[str, Path],
    live_feature_cols: Optional[List[str]] = None,
    max_benign_iforest: int = 200000,
    rf_n_estimators: int = 150,
    rf_max_depth: int = 24,
    rf_max_samples: float = 0.25,
    iforest_n_estimators: int = 200,
    iforest_max_samples: int = 1024,
    random_state: int = 42,
    n_jobs: int = 4,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """
    Execute the deferred M2 'Unseen Attack' generalization experiment:
    - Train strictly on Monday-Thursday network flows (using the 20 live-compatible features).
    - Evaluate on Friday flows containing completely unseen attack families:
      * Friday-WorkingHours-Morning.pcap_ISCX.csv (Bot: 1,953, Benign: 174,009)
      * Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv (PortScan: 90,819, Benign: 119,493)
      * Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv (DDoS: 128,016, Benign: 90,900)
    - Directly benchmark:
      1. Supervised Random Forest (trained on Mon-Thu attacks: DoS Hulk, GoldenEye, Patator, Web, etc.)
      2. Unsupervised Isolation Forest (trained exclusively on Mon-Thu BENIGN flows)

    Args:
        clean_features_path: Path to `clean_features.joblib`.
        clean_meta_path: Path to `clean_meta.joblib`.
        live_feature_cols: List of 20 live features (loaded from live_feature_spec.json if None).
        max_benign_iforest: Max benign flows sampled for Isolation Forest training (default: 200,000).
        rf_n_estimators: Number of trees for Random Forest (default: 150).
        rf_max_depth: Max depth for Random Forest (default: 24).
        rf_max_samples: Subsample ratio per tree (default: 0.25).
        iforest_n_estimators: Number of isolation trees (default: 200).
        iforest_max_samples: Subsample size per isolation tree (default: 1024).
        random_state: Random seed for reproducibility (default: 42).
        n_jobs: Worker CPU threads (default: 4).
        dry_run: If True, executes a fast smoke-test on a 40k subsample with 20 trees.

    Returns:
        Structured evaluation dictionary containing dataset partition counts, training metrics,
        binary classification metrics, and per-class detection recall on Friday's unseen attacks.
    """
    import joblib

    feat_path = Path(clean_features_path)
    meta_path = Path(clean_meta_path)

    if not feat_path.exists() or not meta_path.exists():
        raise FileNotFoundError(f"Feature or meta joblib file missing: {feat_path}, {meta_path}")

    # Determine 20 live features
    if live_feature_cols is None:
        spec_file = get_path("models_dir") / "live_feature_spec.json"
        if spec_file.exists():
            with open(spec_file, "r", encoding="utf-8") as f:
                spec_dict = json.load(f)
            live_feature_cols = spec_dict.get("feature_order", [])
        else:
            raise FileNotFoundError(f"live_feature_spec.json not found at {spec_file}")

    logger.info("Loading clean_meta from %s...", meta_path)
    meta_df: pd.DataFrame = joblib.load(meta_path)

    # Chronological partition by source file name
    # Mon-Thu: Monday, Tuesday, Wednesday, Thursday
    # Friday: Friday-*
    is_friday = meta_df["source_file"].astype(str).str.startswith("Friday")
    train_indices = meta_df.index[~is_friday]
    test_indices = meta_df.index[is_friday]

    if dry_run:
        logger.info("Executing DRY-RUN generalization experiment (subsampled)...")
        # Subsample indices for rapid testing
        np.random.seed(random_state)
        train_indices = train_indices[np.random.choice(len(train_indices), size=min(40000, len(train_indices)), replace=False)]
        test_indices = test_indices[np.random.choice(len(test_indices), size=min(20000, len(test_indices)), replace=False)]
        rf_n_estimators = 20
        iforest_n_estimators = 20

    logger.info("Loading clean_features from %s and selecting 20 live features...", feat_path)
    # Memory-safe loading and slicing
    features_full: pd.DataFrame = joblib.load(feat_path)
    X_live = features_full[live_feature_cols].copy()
    del features_full
    gc.collect()

    X_train = X_live.loc[train_indices]
    y_train_label = meta_df.loc[train_indices, "Label"]
    y_train_binary = (y_train_label != "BENIGN").astype(int)

    X_test = X_live.loc[test_indices]
    y_test_label = meta_df.loc[test_indices, "Label"]
    y_test_binary = (y_test_label != "BENIGN").astype(int)

    del X_live
    gc.collect()

    train_counts = y_train_label.value_counts().to_dict()
    test_counts = y_test_label.value_counts().to_dict()

    logger.info(
        "Generalization split: Train (Mon-Thu) = %d flows (%d attacks), Test (Friday) = %d flows (%d attacks)",
        len(X_train),
        int(y_train_binary.sum()),
        len(X_test),
        int(y_test_binary.sum()),
    )

    # -------------------------------------------------------------------------
    # Model 1: Train Supervised Live Random Forest on Mon-Thu
    # -------------------------------------------------------------------------
    logger.info("Training Mon-Thu Supervised Live Random Forest (n_estimators=%d)...", rf_n_estimators)
    rf_clf = RandomForestClassifier(
        n_estimators=rf_n_estimators,
        max_depth=rf_max_depth,
        min_samples_split=2,
        min_samples_leaf=2,
        max_samples=rf_max_samples,
        class_weight="balanced_subsample",
        random_state=random_state,
        n_jobs=n_jobs,
    )
    rf_pipe = build_ids_pipeline(rf_clf, feature_columns=live_feature_cols)

    with ProcessResourceMonitor() as mon_rf_train:
        rf_pipe.fit(X_train, y_train_binary)

    # -------------------------------------------------------------------------
    # Model 2: Train Unsupervised Live Isolation Forest on Mon-Thu BENIGN Flows
    # -------------------------------------------------------------------------
    benign_mask = y_train_label == "BENIGN"
    X_train_benign = X_train.loc[benign_mask]
    if len(X_train_benign) > max_benign_iforest:
        X_train_benign = X_train_benign.sample(n=max_benign_iforest, random_state=random_state)

    logger.info(
        "Training Mon-Thu Unsupervised Isolation Forest on %d BENIGN flows (n_estimators=%d)...",
        len(X_train_benign),
        iforest_n_estimators,
    )
    effective_iforest_max_samples = (
        min(iforest_max_samples, len(X_train_benign))
        if isinstance(iforest_max_samples, int) and len(X_train_benign) > 0
        else iforest_max_samples
    )
    if_pipe = build_iforest_pipeline(
        n_estimators=iforest_n_estimators,
        max_samples=effective_iforest_max_samples,
        max_features=0.8,
        random_state=random_state,
        n_jobs=n_jobs,
        feature_columns=live_feature_cols,
    )

    with ProcessResourceMonitor() as mon_if_train:
        if_pipe.fit(X_train_benign)

    # Threshold calibration for Isolation Forest:
    # Score a validation subset of Mon-Thu benign flows to set 5% FPR guarantee threshold
    val_benign_sample = X_train.loc[benign_mask].sample(
        n=min(50000, int(benign_mask.sum())),
        random_state=random_state,
    )
    val_benign_scores = compute_anomaly_scores(if_pipe, val_benign_sample)
    if_threshold_fpr5 = float(np.percentile(val_benign_scores, 95.0))

    del X_train, X_train_benign, val_benign_sample
    gc.collect()

    # -------------------------------------------------------------------------
    # Evaluation on Friday Test Set
    # -------------------------------------------------------------------------
    logger.info("Evaluating Supervised Live RF on Friday unseen attacks...")
    with ProcessResourceMonitor() as mon_rf_eval:
        rf_probs = rf_pipe.predict_proba(X_test)[:, 1]
    rf_preds = (rf_probs >= 0.50).astype(int)

    rf_metrics = compute_binary_metrics(y_test_binary, rf_preds, rf_probs)
    rf_recall_df = compute_per_attack_recall(y_test_label, rf_preds)

    logger.info("Evaluating Unsupervised Isolation Forest on Friday unseen attacks...")
    with ProcessResourceMonitor() as mon_if_eval:
        if_scores = compute_anomaly_scores(if_pipe, X_test)
    if_preds = (if_scores >= if_threshold_fpr5).astype(int)

    if_metrics = compute_binary_metrics(y_test_binary, if_preds, if_scores)
    if_recall_df = compute_per_attack_recall(y_test_label, if_preds)

    del X_test
    gc.collect()

    # Per-class summary extraction
    def _format_recall_table(df: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
        out = {}
        for idx, row in df.iterrows():
            total = int(row.get("Total Flows", row.get("total_flows", 0)))
            detected = int(row.get("Detected as Attack", row.get("detected", 0)))
            missed = int(row.get("Missed / Benign", row.get("missed", 0)))
            rate = float(row.get("Detection Rate (%)", row.get("detection_rate_pct", 0.0)))
            out[str(idx)] = {
                "total_flows": total,
                "detected": detected,
                "missed": missed,
                "detection_rate_pct": rate,
            }
        return out

    rf_class_results = _format_recall_table(rf_recall_df)
    if_class_results = _format_recall_table(if_recall_df)

    return {
        "experiment_name": "Mon-Thu -> Friday Unseen Attack Generalization Benchmark",
        "dry_run": dry_run,
        "dataset_splits": {
            "train_days": "Monday-Thursday",
            "train_total_flows": int(len(train_indices)),
            "train_attack_flows": int(y_train_binary.sum()),
            "train_benign_flows": int((~y_train_binary.astype(bool)).sum()),
            "train_attack_categories": train_counts,
            "test_day": "Friday",
            "test_total_flows": int(len(test_indices)),
            "test_attack_flows": int(y_test_binary.sum()),
            "test_benign_flows": int((~y_test_binary.astype(bool)).sum()),
            "test_attack_categories": test_counts,
        },
        "models": {
            "supervised_rf": {
                "model_name": "Live Random Forest (20 features)",
                "features_used": len(live_feature_cols),
                "threshold": 0.50,
                "training_time_sec": mon_rf_train.to_dict()["elapsed_sec"],
                "eval_time_sec": mon_rf_eval.to_dict()["elapsed_sec"],
                "eval_throughput_flows_sec": round(len(test_indices) / max(0.001, mon_rf_eval.elapsed_sec), 2),
                "binary_metrics": rf_metrics,
                "per_class_results": rf_class_results,
            },
            "unsupervised_iforest": {
                "model_name": "Live Isolation Forest (20 features)",
                "features_used": len(live_feature_cols),
                "threshold_fpr5": round(if_threshold_fpr5, 4),
                "training_time_sec": mon_if_train.to_dict()["elapsed_sec"],
                "eval_time_sec": mon_if_eval.to_dict()["elapsed_sec"],
                "eval_throughput_flows_sec": round(len(test_indices) / max(0.001, mon_if_eval.elapsed_sec), 2),
                "binary_metrics": if_metrics,
                "per_class_results": if_class_results,
            },
        },
    }
