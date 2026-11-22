"""
src/nta/storage/alert_manager.py
--------------------------------
Stateful, event-time deduplicating Alert Manager with cooldown suppression,
severity escalation, and pluggable notification dispatch.

This module consumes raw `DetectionVerdict` objects emitted by the Hybrid Detection Engine
and collapses high-volume flood bursts (e.g. 1,000 SYN packets or 100-port sweeps) into
concise, actionable incidents with occurrence counters and timestamps.
"""

from __future__ import annotations

import datetime
import threading
from typing import Any, Dict, List, Optional, Union

from nta.config import get_config
from nta.detection.engine import DetectionVerdict
from nta.logger import get_logger
from nta.storage.database import TelemetryDatabase
from nta.storage.notifiers import (
    SEVERITY_ORDER,
    BaseNotifier,
    ConsoleNotifier,
    EmailNotifier,
    TelegramNotifier,
)

logger = get_logger("nta.storage.alert_manager")


def _parse_timestamp(ts: Union[str, float, int, None]) -> float:
    """
    Robustly convert an ISO string, epoch float, or None into an epoch timestamp in seconds.

    Args:
        ts: Input timestamp representation.

    Returns:
        Float timestamp in seconds since UNIX epoch.
    """
    if ts is None:
        return datetime.datetime.now(datetime.timezone.utc).timestamp()

    if isinstance(ts, (int, float)):
        return float(ts)

    ts_str = str(ts).strip()
    # Try parsing as float string
    try:
        return float(ts_str)
    except ValueError:
        pass

    # Try ISO format
    try:
        # Handle trailing Z or timezone offsets
        if ts_str.endswith("Z"):
            ts_str = ts_str[:-1] + "+00:00"
        dt = datetime.datetime.fromisoformat(ts_str)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=datetime.timezone.utc)
        return dt.timestamp()
    except Exception:
        return datetime.datetime.now(datetime.timezone.utc).timestamp()


def _extract_reason(verdict: DetectionVerdict) -> str:
    """Derive diagnostic explanation text from a DetectionVerdict."""
    if hasattr(verdict, "reason") and getattr(verdict, "reason", None):
        return str(getattr(verdict, "reason"))

    reasons: List[str] = []
    if getattr(verdict, "rule_matches", None):
        for rm in verdict.rule_matches:
            if isinstance(rm, dict):
                r_name = rm.get("rule_name", "")
                r_desc = rm.get("description", "")
                reasons.append(f"[{r_name}] {r_desc}" if r_desc else f"[{r_name}]")
            else:
                reasons.append(str(rm))

    if getattr(verdict, "rf_flag", False):
        reasons.append(f"[RF] Attack prob={getattr(verdict, 'rf_prob', 0.0):.4f}")

    if getattr(verdict, "iforest_flag", False):
        reasons.append(f"[iForest] Anomaly score={getattr(verdict, 'iforest_score', 0.0):.4f}")

    if not reasons and getattr(verdict, "sources_triggered", None):
        reasons.append(f"Triggered sources: {', '.join(verdict.sources_triggered)}")

    return "; ".join(reasons) if reasons else "Security incident detected"


class AlertManager:
    """
    Stateful alert manager responsible for deduplication, cooldown windows,
    severity escalation, database persistence, and notifier dispatch.
    """

    def __init__(
        self,
        db: Optional[TelemetryDatabase] = None,
        cooldown_seconds: Optional[float] = None,
        min_severity: Optional[str] = None,
        notifiers: Optional[List[BaseNotifier]] = None,
        session_id: str = "default",
    ) -> None:
        """
        Initialize the AlertManager.

        Args:
            db: Optional TelemetryDatabase instance for persisting alert records.
            cooldown_seconds: Incident suppression cooldown window in seconds.
                              If None, loaded from config ('alerting.cooldown_seconds', default 60.0).
            min_severity: Minimum severity threshold to emit ('LOW', 'MEDIUM', 'HIGH', 'CRITICAL').
                          If None, loaded from config ('alerting.min_severity', default 'LOW').
            notifiers: Optional list of BaseNotifier instances. If None, initialized from config.
            session_id: Tracking session identifier for database records.
        """
        self._lock = threading.RLock()
        self.db = db
        self.session_id = session_id

        # Resolve configuration defaults
        cfg = get_config().get("alerting", {})

        if cooldown_seconds is not None:
            self.cooldown_seconds = float(cooldown_seconds)
        else:
            self.cooldown_seconds = float(cfg.get("cooldown_seconds", 60.0))

        if min_severity is not None:
            self.min_severity = str(min_severity).upper()
        else:
            self.min_severity = str(cfg.get("min_severity", "LOW")).upper()

        if notifiers is not None:
            self.notifiers = list(notifiers)
        else:
            self.notifiers = self._build_default_notifiers(cfg)

        # In-memory incident cache: alert_key -> alert_dict
        self._active_alerts: Dict[str, Dict[str, Any]] = {}

        logger.info(
            "AlertManager initialized: cooldown=%.1fs, min_severity=%s, notifiers=%d, session=%s",
            self.cooldown_seconds,
            self.min_severity,
            len(self.notifiers),
            self.session_id,
        )

    def _build_default_notifiers(self, cfg: Dict[str, Any]) -> List[BaseNotifier]:
        """Instantiate notifiers as declared in configuration."""
        notifiers: List[BaseNotifier] = []

        # Console notifier
        if cfg.get("console_enabled", True):
            notifiers.append(ConsoleNotifier(min_severity=self.min_severity))

        # Email notifier
        if cfg.get("email_enabled", False):
            notifiers.append(
                EmailNotifier(
                    smtp_host=cfg.get("smtp_host", ""),
                    smtp_port=cfg.get("smtp_port", 587),
                    smtp_from=cfg.get("smtp_from", ""),
                    smtp_to=cfg.get("smtp_to", ""),
                    enabled=True,
                )
            )

        # Telegram notifier
        if cfg.get("telegram_enabled", False):
            notifiers.append(
                TelegramNotifier(
                    chat_id=cfg.get("telegram_chat_id", ""),
                    enabled=True,
                )
            )

        return notifiers

    def compute_alert_key(self, verdict: DetectionVerdict) -> str:
        """
        Derive the incident deduplication key.

        For PORT_SCAN, groups by source IP and verdict to collapse sweeping probes across ports.
        For all other attacks, groups by source IP, destination IP, and verdict.

        Args:
            verdict: Evaluated DetectionVerdict.

        Returns:
            Deduplication string key.
        """
        v_name = str(verdict.verdict or "UNKNOWN").upper()
        s_ip = str(verdict.src_ip or "0.0.0.0")
        d_ip = str(verdict.dst_ip or "0.0.0.0")

        if v_name == "PORT_SCAN":
            return f"{s_ip}:PORT_SCAN"
        return f"{s_ip}:{d_ip}:{v_name}"

    def process_verdict(self, verdict: DetectionVerdict) -> Optional[Dict[str, Any]]:
        """
        Process a single flow verdict through deduplication, suppression, escalation,
        database upsert, and notifier dispatch.

        Args:
            verdict: DetectionVerdict instance from HybridDetectionEngine.

        Returns:
            Dictionary with `status` ('EMITTED', 'SUPPRESSED', 'ESCALATED') and `alert` record,
            or None if the verdict is benign or below minimum severity.
        """
        # Ignore non-alerts and benign flows
        if not verdict.is_alert or verdict.verdict == "BENIGN":
            return None

        # Check severity threshold
        v_sev = str(verdict.severity or "LOW").upper()
        if SEVERITY_ORDER.get(v_sev, 0) < SEVERITY_ORDER.get(self.min_severity, 1):
            return None

        alert_key = self.compute_alert_key(verdict)
        event_ts = _parse_timestamp(verdict.timestamp or verdict.detected_at)
        event_iso = (
            verdict.timestamp
            if verdict.timestamp
            else datetime.datetime.fromtimestamp(event_ts, datetime.timezone.utc).isoformat()
        )

        with self._lock:
            existing = self._active_alerts.get(alert_key)

            if existing is not None:
                last_seen_ts = float(existing.get("last_seen_ts", 0.0))
                elapsed = event_ts - last_seen_ts

                # Check if still within cooldown window
                if elapsed <= self.cooldown_seconds:
                    existing["occurrence_count"] = int(existing.get("occurrence_count", 1)) + 1
                    existing["last_seen"] = event_iso
                    existing["last_seen_ts"] = event_ts
                    existing["confidence"] = max(
                        float(existing.get("confidence", 0.0)),
                        float(verdict.confidence),
                    )

                    # Merge sources triggered
                    existing_sources = set(existing.get("sources_triggered", []))
                    if isinstance(verdict.sources_triggered, (list, set)):
                        existing_sources.update(verdict.sources_triggered)
                    existing["sources_triggered"] = sorted(list(existing_sources))

                    # Check for severity escalation
                    old_sev = str(existing.get("severity", "LOW")).upper()
                    if SEVERITY_ORDER.get(v_sev, 0) > SEVERITY_ORDER.get(old_sev, 0):
                        reason_str = _extract_reason(verdict)
                        existing["severity"] = v_sev
                        existing["reason"] = f"ESCALATED to {v_sev}: {reason_str}"

                        # Persist updated incident in database
                        if self.db is not None:
                            self.db.upsert_alert(existing, session_id=self.session_id)

                        # Re-notify on escalation
                        self._dispatch_notifiers(existing)
                        return {"status": "ESCALATED", "alert": dict(existing)}

                    # Otherwise, suppressed within cooldown
                    if self.db is not None:
                        self.db.upsert_alert(existing, session_id=self.session_id)

                    return {"status": "SUPPRESSED", "alert": dict(existing)}

            # New alert or cooldown expired: start fresh incident
            sources = (
                list(verdict.sources_triggered)
                if isinstance(verdict.sources_triggered, (list, set))
                else [str(verdict.sources_triggered)]
            )
            reason_str = _extract_reason(verdict)
            new_record: Dict[str, Any] = {
                "session_id": self.session_id,
                "alert_key": alert_key,
                "flow_id": verdict.flow_id,
                "src_ip": verdict.src_ip,
                "dst_ip": verdict.dst_ip,
                "dst_port": verdict.dst_port,
                "verdict": verdict.verdict,
                "severity": v_sev,
                "confidence": float(verdict.confidence),
                "sources_triggered": sources,
                "reason": reason_str,
                "occurrence_count": 1,
                "first_seen": event_iso,
                "last_seen": event_iso,
                "first_seen_ts": event_ts,
                "last_seen_ts": event_ts,
                "detected_at": verdict.detected_at or event_iso,
                "status": "OPEN",
            }

            if self.db is not None:
                db_id = self.db.upsert_alert(new_record, session_id=self.session_id)
                new_record["id"] = db_id

            self._active_alerts[alert_key] = new_record
            self._dispatch_notifiers(new_record)
            return {"status": "EMITTED", "alert": dict(new_record)}

    def process_verdicts(self, verdicts: List[DetectionVerdict]) -> Dict[str, Any]:
        """
        Process a collection of detection verdicts chronologically.

        Args:
            verdicts: List of DetectionVerdict instances.

        Returns:
            Dictionary summarizing incident processing:
            - `raw_alerts_in`: Total alert verdicts submitted.
            - `alerts_emitted`: New incidents emitted.
            - `alerts_suppressed`: Subsequent flows collapsed under cooldown.
            - `alerts_escalated`: Incidents escalated to higher severity.
            - `emitted_records`: List of unique alert records emitted or escalated.
        """
        if not verdicts:
            return {
                "raw_alerts_in": 0,
                "alerts_emitted": 0,
                "alerts_suppressed": 0,
                "alerts_escalated": 0,
                "emitted_records": [],
            }

        # Chronological sort by event timestamp for reproducible event-time processing
        sorted_verdicts = sorted(
            verdicts,
            key=lambda v: _parse_timestamp(v.timestamp or v.detected_at),
        )

        raw_alerts_in = 0
        alerts_emitted = 0
        alerts_suppressed = 0
        alerts_escalated = 0
        emitted_map: Dict[str, Dict[str, Any]] = {}

        for v in sorted_verdicts:
            if v.is_alert and v.verdict != "BENIGN":
                raw_alerts_in += 1

            res = self.process_verdict(v)
            if res is None:
                continue

            status = res["status"]
            alert_rec = res["alert"]

            if status == "EMITTED":
                alerts_emitted += 1
                emitted_map[alert_rec["alert_key"]] = alert_rec
            elif status == "SUPPRESSED":
                alerts_suppressed += 1
                # Update latest counters in emitted map if present
                if alert_rec["alert_key"] in emitted_map:
                    emitted_map[alert_rec["alert_key"]] = alert_rec
            elif status == "ESCALATED":
                alerts_escalated += 1
                emitted_map[alert_rec["alert_key"]] = alert_rec

        return {
            "raw_alerts_in": raw_alerts_in,
            "alerts_emitted": alerts_emitted,
            "alerts_suppressed": alerts_suppressed,
            "alerts_escalated": alerts_escalated,
            "emitted_records": list(emitted_map.values()),
        }

    def _dispatch_notifiers(self, alert_record: Dict[str, Any]) -> None:
        """Deliver alert record to all configured notification channels."""
        for notifier in self.notifiers:
            try:
                notifier.notify(alert_record)
            except Exception as exc:
                logger.warning(
                    "Notifier %s raised unexpected error: %s",
                    type(notifier).__name__,
                    exc,
                )

    def reset(self) -> None:
        """Clear active incident deduplication cache."""
        with self._lock:
            self._active_alerts.clear()
