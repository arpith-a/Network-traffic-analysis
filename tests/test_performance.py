"""
tests/test_performance.py
-------------------------
Unit and integration tests for Post-MVP Phase 12 Performance Evaluation Suite.
Tests the ProcessResourceMonitor, PCAP pipeline benchmarking, CSV batch inference,
system hardware queries, and the Mon-Thu vs Friday generalization workflow.
"""

import math
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from nta.analysis.performance import (
    ProcessResourceMonitor,
    benchmark_csv_batch_inference,
    benchmark_pcap_pipeline,
    get_system_hardware_info,
    run_unseen_friday_experiment,
)


def test_process_resource_monitor():
    """Verify ProcessResourceMonitor measures wall clock, CPU times, and memory correctly."""
    with ProcessResourceMonitor() as monitor:
        # Perform mild memory and CPU work
        arr = [math.sin(i) for i in range(50000)]
        del arr
        time.sleep(0.01)

    assert monitor.elapsed_sec > 0.0
    assert monitor.elapsed_sec < 5.0
    assert monitor.cpu_time_user_sec >= 0.0
    assert monitor.cpu_time_sys_sec >= 0.0
    assert monitor.effective_cpu_pct >= 0.0
    assert monitor.rss_before_mb > 0.0
    assert monitor.rss_after_mb > 0.0
    assert monitor.peak_rss_mb >= monitor.rss_before_mb

    d = monitor.to_dict()
    assert "elapsed_sec" in d
    assert "elapsed_ms" in d
    assert "effective_cpu_pct" in d
    assert "peak_rss_mb" in d
    assert "rss_delta_mb" in d


def test_get_system_hardware_info():
    """Verify system hardware info queries return structured specifications."""
    info = get_system_hardware_info()
    assert isinstance(info, dict)
    assert "os_name" in info
    assert "cpu_count_logical" in info
    assert "total_memory_gb" in info
    assert info["cpu_count_logical"] > 0
    assert info["total_memory_gb"] > 0.0
    assert "python_version" in info


def test_benchmark_pcap_pipeline_sample(tmp_path):
    """Verify benchmark_pcap_pipeline executes 4 stages and returns structured metrics."""
    demo_pcap = Path("data/samples/demo_capture.pcap")
    if not demo_pcap.exists():
        pytest.skip("data/samples/demo_capture.pcap not found.")

    test_db = tmp_path / "test_perf.db"
    res = benchmark_pcap_pipeline(pcap_path=demo_pcap, n_runs=1, db_path=test_db)

    assert isinstance(res, dict)
    assert res["counts"]["packets_captured"] == 100
    assert res["counts"]["total_flows"] > 0
    assert res["throughput"]["overall_packets_per_sec"] > 0.0
    assert res["throughput"]["overall_flows_per_sec"] > 0.0

    stages = res["latency_stages_ms"]
    assert "stage1_flow_aggregation" in stages
    assert "stage2_hybrid_detection" in stages
    assert "stage3_bottleneck_analysis" in stages
    assert "stage4_storage_alerting" in stages
    assert "overall_pipeline" in stages
    assert stages["stage1_flow_aggregation"]["mean"] >= 0.0

    assert "resource_usage" in res
    assert res["resource_usage"]["peak_rss_mb"] > 0.0

    assert "attack_start_to_alert_metrics" in res
    assert "event_time_detection_delay_sec" in res["attack_start_to_alert_metrics"]
    assert "processing_detection_latency_per_flow_ms" in res["attack_start_to_alert_metrics"]


def test_benchmark_csv_batch_inference_sample():
    """Verify benchmark_csv_batch_inference measures scoring on sample CSV flows."""
    sample_csv = Path("data/samples/sample_unseen_flows.csv")
    if not sample_csv.exists():
        pytest.skip("data/samples/sample_unseen_flows.csv not found.")

    res = benchmark_csv_batch_inference(csv_path=sample_csv, n_runs=1)
    assert isinstance(res, dict)
    assert res["total_flows"] > 0
    assert res["throughput"]["overall_flows_per_sec"] > 0.0
    assert res["throughput"]["scoring_ms_per_flow"] > 0.0

    stages = res["latency_stages_ms"]
    assert "csv_loading" in stages
    assert "rf_scoring" in stages
    assert "traffic_analysis" in stages
    assert "total_batch" in stages

    pred_sum = res["prediction_summary"]
    total_accounted = pred_sum["attacks_detected"] + pred_sum["benign_flows"] + pred_sum.get("invalid_rows_count", 0)
    assert total_accounted == res["total_flows"]


def test_run_unseen_friday_experiment_synthetic(tmp_path):
    """Verify run_unseen_friday_experiment partitioning and model evaluation on synthetic data."""
    # Build 20 synthetic features
    features_spec_path = Path("models/live_feature_spec.json")
    if features_spec_path.exists():
        import json

        with open(features_spec_path, "r", encoding="utf-8") as f:
            feat_names = json.load(f)["feature_order"]
    else:
        feat_names = [f"feat_{i}" for i in range(20)]

    n_mon_thu = 60
    n_friday = 40

    rng = np.random.RandomState(42)
    # Mon-Thu data
    x_mt = rng.uniform(0.0, 100.0, size=(n_mon_thu, len(feat_names)))
    labels_mt = ["BENIGN"] * 45 + ["DoS Hulk"] * 10 + ["FTP-Patator"] * 5
    source_mt = ["Monday-WorkingHours.pcap_ISCX.csv"] * 30 + ["Wednesday-workingHours.pcap_ISCX.csv"] * 30

    # Friday data (with unseen attacks: DDoS, PortScan, Bot)
    x_fri = rng.uniform(0.0, 100.0, size=(n_friday, len(feat_names)))
    labels_fri = ["BENIGN"] * 25 + ["DDoS"] * 8 + ["PortScan"] * 5 + ["Bot"] * 2
    source_fri = ["Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"] * n_friday

    x_all = np.vstack([x_mt, x_fri])
    labels_all = labels_mt + labels_fri
    sources_all = source_mt + source_fri

    df_features = pd.DataFrame(x_all, columns=feat_names, dtype="float32")
    df_meta = pd.DataFrame(
        {
            "source_file": sources_all,
            "Label": labels_all,
            "is_attack": [0 if l == "BENIGN" else 1 for l in labels_all],
        }
    )

    feat_file = tmp_path / "synth_features.joblib"
    meta_file = tmp_path / "synth_meta.joblib"
    joblib.dump(df_features, feat_file)
    joblib.dump(df_meta, meta_file)

    exp_res = run_unseen_friday_experiment(
        clean_features_path=feat_file,
        clean_meta_path=meta_file,
        live_feature_cols=feat_names,
        max_benign_iforest=40,
        rf_n_estimators=5,
        rf_max_depth=6,
        iforest_n_estimators=5,
        random_state=42,
        n_jobs=1,
    )

    assert isinstance(exp_res, dict)
    assert exp_res["dataset_splits"]["train_days"] == "Monday-Thursday"
    assert exp_res["dataset_splits"]["train_total_flows"] == n_mon_thu
    assert exp_res["dataset_splits"]["test_total_flows"] == n_friday

    models = exp_res["models"]
    assert "supervised_rf" in models
    assert "unsupervised_iforest" in models

    rf_metrics = models["supervised_rf"]["binary_metrics"]
    assert "accuracy" in rf_metrics
    assert "recall" in rf_metrics
    assert "f1" in rf_metrics

    # Check per-class results for unseen attacks
    rf_per_class = models["supervised_rf"]["per_class_results"]
    assert "DDoS" in rf_per_class
    assert "PortScan" in rf_per_class
    assert "Bot" in rf_per_class
    assert "BENIGN" in rf_per_class
