"""
src/nta/models/__init__.py
--------------------------
Machine learning models, scikit-learn pipelines, and evaluation metrics
for the Network Traffic Analyzer (NTA) intrusion detection system.
"""

from nta.models.anomaly import (
    build_iforest_pipeline,
    calibrate_anomaly_threshold,
    compute_anomaly_scores,
    load_anomaly_bundle,
    save_anomaly_bundle,
)
from nta.models.evaluate import (
    compute_binary_metrics,
    compute_per_attack_recall,
    measure_inference_latency,
    tune_threshold_on_val,
)
from nta.models.inference import (
    InferenceResult,
    predict_flows,
    run_inference_on_file,
    validate_and_prepare_upload,
)
from nta.models.pipeline import (
    build_ids_pipeline,
    load_model_bundle,
    save_model_bundle,
)

__all__ = [
    "build_ids_pipeline",
    "save_model_bundle",
    "load_model_bundle",
    "build_iforest_pipeline",
    "compute_anomaly_scores",
    "calibrate_anomaly_threshold",
    "save_anomaly_bundle",
    "load_anomaly_bundle",
    "compute_binary_metrics",
    "compute_per_attack_recall",
    "measure_inference_latency",
    "tune_threshold_on_val",
    "InferenceResult",
    "validate_and_prepare_upload",
    "predict_flows",
    "run_inference_on_file",
]
