"""
src/nta/detection/__init__.py
-----------------------------
Public interface for the NTA hybrid intrusion detection and rule evaluation engine.
"""

from nta.detection.engine import DetectionVerdict, HybridDetectionEngine
from nta.detection.rules import RuleDetectorEngine, RuleMatch, extract_event_timestamp

__all__ = [
    "RuleMatch",
    "RuleDetectorEngine",
    "extract_event_timestamp",
    "DetectionVerdict",
    "HybridDetectionEngine",
]
