"""
src/nta/storage/database.py
---------------------------
Thread-safe SQLite telemetry storage engine with Write-Ahead Logging (WAL) support.

This module provides persistent relational storage for network telemetry:
1. `flows`: Per-flow features, ML scores, security classifications, and metadata.
2. `alerts`: Deduplicated security incidents with occurrence counts and cooldown states.
3. `stats`: Rolling-window bandwidth throughput, utilization, jitter, and bottleneck counts.

Designed with WAL mode (`PRAGMA journal_mode=WAL`) and reentrant thread synchronization
to support concurrent dashboard queries during live line-rate packet capture.
"""

from __future__ import annotations

import datetime
import json
import math
import sqlite3
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import pandas as pd

from nta.config import get_config, get_path
from nta.detection.engine import DetectionVerdict
from nta.logger import get_logger

logger = get_logger("nta.storage.database")


def _safe_float(val: Any, default: Optional[float] = 0.0) -> Optional[float]:
    """Convert value to float safely, mapping None, NaN, and +/- Inf to default."""
    if val is None:
        return default
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return default
        return f
    except (ValueError, TypeError):
        return default


class TelemetryDatabase:
    """
    Thread-safe SQLite database manager for NTA telemetry, alerts, and performance stats.
    """

    def __init__(self, db_path: Optional[Union[Path, str]] = None) -> None:
        """
        Initialize the SQLite database connection, enabling WAL mode and creating tables.

        Args:
            db_path: Optional custom path for the SQLite database. If None, resolves
                     from config ('storage.db_path') relative to project root.
        """
        self._lock = threading.RLock()

        if db_path is not None:
            self.db_path = Path(db_path).resolve()
        else:
            cfg = get_config().get("storage", {})
            configured_path = cfg.get("db_path", "data/processed/nta_telemetry.db")
            root_dir = get_path("processed_data_dir").parent.parent
            self.db_path = (root_dir / configured_path).resolve()

        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        logger.info("Connecting to Telemetry SQLite database at: %s", self.db_path)
        self._conn = sqlite3.connect(
            str(self.db_path),
            check_same_thread=False,
            timeout=30.0,
        )
        self._conn.row_factory = sqlite3.Row

        # Enable WAL mode for high concurrency
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("PRAGMA journal_mode = WAL;")
            cur.execute("PRAGMA synchronous = NORMAL;")
            cur.execute("PRAGMA foreign_keys = ON;")
            self._create_tables(cur)
            self._conn.commit()

    def _create_tables(self, cur: sqlite3.Cursor) -> None:
        """Initialize the 3 indexed telemetry tables and indices."""
        # 1. Flows Table
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS flows (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                flow_id TEXT,
                timestamp TEXT,
                src_ip TEXT,
                dst_ip TEXT,
                src_port INTEGER,
                dst_port INTEGER,
                protocol INTEGER,
                total_bytes REAL,
                total_packets REAL,
                rf_prob REAL,
                iforest_score REAL,
                verdict TEXT,
                severity TEXT,
                confidence REAL,
                is_alert INTEGER,
                sources_triggered TEXT,
                detected_at TEXT,
                created_at TEXT NOT NULL
            );
            """
        )
        cur.execute("CREATE INDEX IF NOT EXISTS idx_flows_session ON flows (session_id);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_flows_timestamp ON flows (timestamp);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_flows_alert_sev ON flows (is_alert, severity);")

        # 2. Alerts Table
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                alert_key TEXT NOT NULL,
                flow_id TEXT,
                src_ip TEXT,
                dst_ip TEXT,
                dst_port INTEGER,
                verdict TEXT NOT NULL,
                severity TEXT NOT NULL,
                confidence REAL NOT NULL,
                sources_triggered TEXT,
                reason TEXT,
                occurrence_count INTEGER DEFAULT 1,
                first_seen TEXT NOT NULL,
                last_seen TEXT NOT NULL,
                detected_at TEXT,
                status TEXT DEFAULT 'OPEN'
            );
            """
        )
        cur.execute("CREATE INDEX IF NOT EXISTS idx_alerts_session ON alerts (session_id);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_alerts_severity ON alerts (severity);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_alerts_last_seen ON alerts (last_seen);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_alerts_key ON alerts (alert_key);")

        # 3. Stats Table
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS stats (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                window_start TEXT,
                window_end TEXT,
                flow_count INTEGER,
                total_bytes REAL,
                total_packets REAL,
                bytes_per_sec REAL,
                utilization_pct REAL,
                avg_jitter_ms REAL,
                tcp_retransmissions INTEGER,
                retransmission_rate_pct REAL,
                top_host_ip TEXT,
                top_host_share_pct REAL,
                bottleneck_count INTEGER,
                created_at TEXT NOT NULL
            );
            """
        )
        cur.execute("CREATE INDEX IF NOT EXISTS idx_stats_session ON stats (session_id);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_stats_window ON stats (window_start);")

    def insert_flows(
        self,
        verdicts: List[DetectionVerdict],
        raw_flows: Optional[List[Dict[str, Any]]] = None,
        session_id: str = "default",
    ) -> int:
        """
        Batch insert evaluated detection verdicts into the flows table.

        Args:
            verdicts: List of DetectionVerdict records.
            raw_flows: Optional corresponding flow records for byte/packet enrichment.
            session_id: Tracking session identifier.

        Returns:
            Number of rows inserted.
        """
        if not verdicts:
            return 0

        now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
        rows_to_insert = []

        for idx, v in enumerate(verdicts):
            raw_f = raw_flows[idx] if raw_flows and idx < len(raw_flows) else {}
            # Compute bytes and packets
            fwd_b = _safe_float(raw_f.get("Total Length of Fwd Packets", 0.0), 0.0)
            bwd_b = _safe_float(raw_f.get("Total Length of Bwd Packets", 0.0), 0.0)
            tot_b = fwd_b + bwd_b

            fwd_p = _safe_float(raw_f.get("Total Fwd Packets", 0.0), 0.0)
            bwd_p = _safe_float(raw_f.get("Total Backward Packets", 0.0), 0.0)
            tot_p = fwd_p + bwd_p

            proto_num = None
            if v.protocol is not None:
                try:
                    proto_num = int(v.protocol)
                except (ValueError, TypeError):
                    proto_num = 6 if str(v.protocol).upper() == "TCP" else (17 if str(v.protocol).upper() == "UDP" else 0)

            rows_to_insert.append((
                session_id,
                v.flow_id,
                v.timestamp,
                v.src_ip,
                v.dst_ip,
                v.src_port,
                v.dst_port,
                proto_num,
                tot_b,
                tot_p,
                _safe_float(v.rf_prob, 0.0),
                _safe_float(v.iforest_score, 0.0),
                v.verdict,
                v.severity,
                _safe_float(v.confidence, 0.0),
                1 if v.is_alert else 0,
                json.dumps(v.sources_triggered),
                v.detected_at,
                now_iso,
            ))

        sql = """
            INSERT INTO flows (
                session_id, flow_id, timestamp, src_ip, dst_ip, src_port, dst_port,
                protocol, total_bytes, total_packets, rf_prob, iforest_score,
                verdict, severity, confidence, is_alert, sources_triggered,
                detected_at, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
        """
        with self._lock:
            cur = self._conn.cursor()
            cur.executemany(sql, rows_to_insert)
            self._conn.commit()
            return len(rows_to_insert)

    def upsert_alert(
        self,
        alert_record: Dict[str, Any],
        session_id: str = "default",
    ) -> int:
        """
        Insert a new alert or update an existing active alert record.

        Args:
            alert_record: Dictionary containing alert fields.
            session_id: Session identifier.

        Returns:
            Row ID of the inserted or updated alert.
        """
        now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
        alert_key = str(alert_record.get("alert_key") or "")
        alert_id = alert_record.get("id")

        with self._lock:
            cur = self._conn.cursor()

            # If alert_id is provided or an OPEN alert matching alert_key exists in this session
            target_id = alert_id
            if target_id is None and alert_key:
                cur.execute(
                    "SELECT id FROM alerts WHERE session_id = ? AND alert_key = ? AND status = 'OPEN' ORDER BY id DESC LIMIT 1;",
                    (session_id, alert_key),
                )
                row = cur.fetchone()
                if row:
                    target_id = row["id"]

            sources_json = (
                json.dumps(alert_record.get("sources_triggered", []))
                if isinstance(alert_record.get("sources_triggered"), (list, set))
                else str(alert_record.get("sources_triggered", "[]"))
            )

            if target_id is not None:
                # Update existing alert
                cur.execute(
                    """
                    UPDATE alerts
                    SET occurrence_count = ?,
                        confidence = MAX(confidence, ?),
                        severity = ?,
                        last_seen = ?,
                        sources_triggered = ?,
                        reason = ?
                    WHERE id = ?;
                    """,
                    (
                        int(alert_record.get("occurrence_count", 1)),
                        _safe_float(alert_record.get("confidence", 0.0), 0.0),
                        str(alert_record.get("severity", "MEDIUM")),
                        str(alert_record.get("last_seen") or now_iso),
                        sources_json,
                        str(alert_record.get("reason", "")),
                        target_id,
                    ),
                )
                self._conn.commit()
                return target_id
            else:
                # Insert new alert
                cur.execute(
                    """
                    INSERT INTO alerts (
                        session_id, alert_key, flow_id, src_ip, dst_ip, dst_port,
                        verdict, severity, confidence, sources_triggered, reason,
                        occurrence_count, first_seen, last_seen, detected_at, status
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        session_id,
                        alert_key,
                        str(alert_record.get("flow_id", "")),
                        str(alert_record.get("src_ip", "")),
                        str(alert_record.get("dst_ip", "")),
                        alert_record.get("dst_port"),
                        str(alert_record.get("verdict", "UNKNOWN")),
                        str(alert_record.get("severity", "MEDIUM")),
                        _safe_float(alert_record.get("confidence", 0.0), 0.0),
                        sources_json,
                        str(alert_record.get("reason", "")),
                        int(alert_record.get("occurrence_count", 1)),
                        str(alert_record.get("first_seen") or now_iso),
                        str(alert_record.get("last_seen") or now_iso),
                        str(alert_record.get("detected_at") or now_iso),
                        str(alert_record.get("status", "OPEN")),
                    ),
                )
                self._conn.commit()
                return cur.lastrowid

    def insert_stats(
        self,
        rolling_windows_df: pd.DataFrame,
        findings: Optional[List[Any]] = None,
        session_id: str = "default",
    ) -> int:
        """
        Batch insert rolling window statistics into the stats table.

        Args:
            rolling_windows_df: DataFrame generated by RollingWindowTracker.
            findings: Optional list of BottleneckFinding instances.
            session_id: Session identifier.

        Returns:
            Number of stats rows inserted.
        """
        if rolling_windows_df.empty:
            return 0

        now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
        total_findings = len(findings) if findings else 0

        rows = []
        for _, row in rolling_windows_df.iterrows():
            rows.append((
                session_id,
                str(row.get("window_start", "")),
                str(row.get("window_end", "")),
                int(row.get("flow_count", 0)),
                _safe_float(row.get("total_bytes", 0.0), 0.0),
                _safe_float(row.get("total_packets", 0.0), 0.0),
                _safe_float(row.get("bytes_per_sec", 0.0), 0.0),
                _safe_float(row.get("utilization_pct", 0.0), 0.0),
                _safe_float(row.get("avg_jitter_ms", 0.0), 0.0),
                int(row.get("tcp_retransmissions", 0)),
                _safe_float(row.get("retransmission_rate_pct", 0.0), 0.0),
                str(row.get("top_host_ip", "")),
                _safe_float(row.get("top_host_share_pct", 0.0), 0.0),
                total_findings,
                now_iso,
            ))

        sql = """
            INSERT INTO stats (
                session_id, window_start, window_end, flow_count, total_bytes,
                total_packets, bytes_per_sec, utilization_pct, avg_jitter_ms,
                tcp_retransmissions, retransmission_rate_pct, top_host_ip,
                top_host_share_pct, bottleneck_count, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
        """
        with self._lock:
            cur = self._conn.cursor()
            cur.executemany(sql, rows)
            self._conn.commit()
            return len(rows)

    def query_flows(
        self,
        limit: int = 500,
        alerts_only: bool = False,
        min_severity: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Query recorded flows with optional alert/severity/session filters.

        Args:
            limit: Maximum rows to return.
            alerts_only: If True, returns only rows where is_alert == 1.
            min_severity: Minimum severity filter ('LOW', 'MEDIUM', 'HIGH', 'CRITICAL').
            session_id: Optional session filter.

        Returns:
            Pandas DataFrame of matching flows.
        """
        clauses = []
        params: List[Any] = []

        if session_id is not None:
            clauses.append("session_id = ?")
            params.append(session_id)

        if alerts_only:
            clauses.append("is_alert = 1")

        sev_rank = {"LOW": 1, "MEDIUM": 2, "HIGH": 3, "CRITICAL": 4}
        if min_severity and min_severity in sev_rank:
            allowed = [k for k, v in sev_rank.items() if v >= sev_rank[min_severity]]
            placeholders = ",".join("?" for _ in allowed)
            clauses.append(f"severity IN ({placeholders})")
            params.extend(allowed)

        where_stmt = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        query = f"SELECT * FROM flows {where_stmt} ORDER BY id DESC LIMIT ?;"
        params.append(limit)

        with self._lock:
            return pd.read_sql_query(query, self._conn, params=params)

    def query_alerts(
        self,
        limit: int = 200,
        min_severity: Optional[str] = None,
        status: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Query deduplicated security incidents.

        Args:
            limit: Maximum alerts to return.
            min_severity: Minimum severity filter.
            status: Incident status filter ('OPEN', 'RESOLVED', etc.).
            session_id: Optional session filter.

        Returns:
            Pandas DataFrame of alerts.
        """
        clauses = []
        params: List[Any] = []

        if session_id is not None:
            clauses.append("session_id = ?")
            params.append(session_id)

        if status is not None:
            clauses.append("status = ?")
            params.append(status)

        sev_rank = {"LOW": 1, "MEDIUM": 2, "HIGH": 3, "CRITICAL": 4}
        if min_severity and min_severity in sev_rank:
            allowed = [k for k, v in sev_rank.items() if v >= sev_rank[min_severity]]
            placeholders = ",".join("?" for _ in allowed)
            clauses.append(f"severity IN ({placeholders})")
            params.extend(allowed)

        where_stmt = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        query = f"SELECT * FROM alerts {where_stmt} ORDER BY id DESC LIMIT ?;"
        params.append(limit)

        with self._lock:
            return pd.read_sql_query(query, self._conn, params=params)

    def query_stats(
        self,
        limit: int = 360,
        session_id: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Query rolling window network performance statistics.

        Args:
            limit: Maximum windows to return.
            session_id: Optional session filter.

        Returns:
            Pandas DataFrame of rolling performance stats ordered chronologically.
        """
        clauses = []
        params: List[Any] = []

        if session_id is not None:
            clauses.append("session_id = ?")
            params.append(session_id)

        where_stmt = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        query = f"SELECT * FROM stats {where_stmt} ORDER BY id ASC LIMIT ?;"
        params.append(limit)

        with self._lock:
            return pd.read_sql_query(query, self._conn, params=params)

    def get_db_summary(self, session_id: Optional[str] = None) -> Dict[str, Any]:
        """
        Retrieve high-level summary metrics across flows, alerts, and stats tables.

        Args:
            session_id: Optional session filter.

        Returns:
            Dictionary of aggregate counts and severity distribution.
        """
        with self._lock:
            cur = self._conn.cursor()

            # Flow count
            if session_id:
                cur.execute("SELECT COUNT(*) FROM flows WHERE session_id = ?;", (session_id,))
            else:
                cur.execute("SELECT COUNT(*) FROM flows;")
            total_flows = cur.fetchone()[0]

            # Alert count
            if session_id:
                cur.execute("SELECT COUNT(*) FROM alerts WHERE session_id = ?;", (session_id,))
            else:
                cur.execute("SELECT COUNT(*) FROM alerts;")
            total_alerts = cur.fetchone()[0]

            # Stats count
            if session_id:
                cur.execute("SELECT COUNT(*) FROM stats WHERE session_id = ?;", (session_id,))
            else:
                cur.execute("SELECT COUNT(*) FROM stats;")
            total_stats = cur.fetchone()[0]

            # Alerts by severity
            if session_id:
                cur.execute(
                    "SELECT severity, COUNT(*) FROM alerts WHERE session_id = ? GROUP BY severity;",
                    (session_id,),
                )
            else:
                cur.execute("SELECT severity, COUNT(*) FROM alerts GROUP BY severity;")

            sev_dict = {row[0]: row[1] for row in cur.fetchall()}

            # Distinct sessions
            cur.execute("SELECT DISTINCT session_id FROM flows ORDER BY session_id;")
            sessions = [row[0] for row in cur.fetchall()]

            return {
                "total_flows": total_flows,
                "total_alerts": total_alerts,
                "total_stats_windows": total_stats,
                "alerts_by_severity": sev_dict,
                "distinct_sessions": sessions,
                "db_path": str(self.db_path),
            }

    get_summary = get_db_summary
    get_telemetry_summary = get_db_summary

    def close(self) -> None:
        """Close the underlying SQLite database connection cleanly."""
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                except Exception:
                    pass
                finally:
                    self._conn = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self) -> TelemetryDatabase:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
