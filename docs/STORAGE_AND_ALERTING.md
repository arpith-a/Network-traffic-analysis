# Phase 8: SQLite Telemetry Storage, Deduplicating Alert Manager, and Notifications

This document describes the design, implementation, relational schema, and verification of the persistent telemetry storage layer and event-time deduplicating alert management system built in **Post-MVP Phase 8**.

---

## 1. Architectural Overview & Telemetry Pipeline

Phase 8 bridges real-time network capture and machine learning evaluation with persistent analytical storage and operations-center notification dispatch. In high-throughput network environments, attacks like SYN floods or port scans generate thousands of individual packet flows per second. Firing an individual alert or notification for each flow would overwhelm SIEM systems and operators. 

The Phase 8 pipeline introduces a stateful **AlertManager** and high-concurrency **TelemetryDatabase** with Write-Ahead Logging (WAL) to collapse bursts into actionable incidents while recording granular flow telemetry for dashboards and auditing.

```
                                      +------------------------+
                                      | Live Sniffer / PCAP    |
                                      +-----------+------------+
                                                  | Raw Packets
                                                  v
                                      +------------------------+
                                      |   5-Tuple FlowBuilder  |
                                      +-----------+------------+
                                                  | 20-Feature Flow Dicts
                                                  v
                   +--------------------------------------------------------------+
                   |                 HybridDetectionEngine                        |
                   |  - Supervised RF (Live 20f)                                  |
                   |  - Unsupervised Isolation Forest (Anomaly Score)             |
                   |  - Stateful Sliding-Window Rule Detectors                    |
                   +------------------------------+-------------------------------+
                                                  | DetectionVerdict Collection
                         +------------------------+------------------------+
                         |                                                 |
                         v                                                 v
             +-----------------------+                         +-----------------------+
             |   detect_bottlenecks  |                         |     AlertManager      |
             | (Rolling Traffic Stats|                         | - Event-Time Dedup    |
             |  & Performance Issues)|                         | - Cooldown Suppression|
             +-----------+-----------+                         | - Severity Escalation |
                         |                                     +-----------+-----------+
                         | Rolling Windows                                 |
                         | & Bottleneck Findings                           | Emitted / Escalated Incidents
                         v                                                 v
           +---------------------------------------------+     +-------------------------------+
           |              TelemetryDatabase              |     |      Notification Channels    |
           |  SQLite WAL Mode (`PRAGMA journal_mode=WAL`)|     | - ConsoleNotifier (Default)   |
           |  - Table: `flows`  (69 records per run)     |     | - EmailNotifier (STARTTLS)    |
           |  - Table: `alerts` (Deduplicated incidents) |     | - TelegramNotifier (Bot API)  |
           |  - Table: `stats`  (Window throughput/util) |     +-------------------------------+
           +---------------------------------------------+
```

---

## 2. SQLite Schema & WAL Concurrency

The SQLite database (`data/processed/nta_telemetry.db`) is configured with Write-Ahead Logging (`PRAGMA journal_mode = WAL;`) and relaxed synchronization (`PRAGMA synchronous = NORMAL;`). This allows long-running or line-rate packet aggregation engines to write continuously without blocking dashboard read queries or alerting lookups.

### Table: `flows`
Stores all evaluated network flows with their 5-tuple, protocol, byte/packet volumes, ML scores, and detection verdicts.

```sql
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

CREATE INDEX IF NOT EXISTS idx_flows_session ON flows (session_id);
CREATE INDEX IF NOT EXISTS idx_flows_timestamp ON flows (timestamp);
CREATE INDEX IF NOT EXISTS idx_flows_alert_sev ON flows (is_alert, severity);
```

### Table: `alerts`
Stores deduplicated security incidents. Each row represents a distinct attack campaign or persistent threat state rather than an isolated flow.

```sql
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

CREATE INDEX IF NOT EXISTS idx_alerts_session ON alerts (session_id);
CREATE INDEX IF NOT EXISTS idx_alerts_severity ON alerts (severity);
CREATE INDEX IF NOT EXISTS idx_alerts_last_seen ON alerts (last_seen);
CREATE INDEX IF NOT EXISTS idx_alerts_key ON alerts (alert_key);
```

### Table: `stats`
Stores rolling-window network performance metrics produced by `detect_bottlenecks()`.

```sql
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

CREATE INDEX IF NOT EXISTS idx_stats_session ON stats (session_id);
CREATE INDEX IF NOT EXISTS idx_stats_window ON stats (window_start);
```

---

## 3. Deduplication and Alert Manager Logic

The `AlertManager` (`src/nta/storage/alert_manager.py`) coordinates event-time incident suppression.

### Deduplication Key Strategy
1. **Port Scans (`PORT_SCAN`)**:
   - A single adversary sweeping 100 ports produces 100 distinct flows with varying `dst_port`.
   - Key: `f"{src_ip}:PORT_SCAN"`
   - Result: All probed ports collapse into a single unified port-scan incident.
2. **Targeted Attacks & Floods (`SYN_FLOOD_DOS`, `SUSPICIOUS_CONNECTION`, etc.)**:
   - Attacks focused on a target service or host pair.
   - Key: `f"{src_ip}:{dst_ip}:{verdict}"`
   - Result: High-rate bursts (e.g. 1,000 SYN packets in 100 ms) collapse into one incident.

### Event-Time Cooldown Windows
- Offline PCAPs may have timestamps from historical captures (e.g., year 2023). Using wall-clock time (`time.time()`) during fast replay would misjudge intervals.
- The `AlertManager` parses event-time timestamps directly from `verdict.timestamp` (with fallback to `verdict.detected_at`).
- If `(current_event_timestamp - incident_last_seen_timestamp) <= cooldown_seconds`:
  - `occurrence_count` increments by 1.
  - `last_seen` timestamp updates to the current event.
  - `confidence` is updated to `max(confidence, new_confidence)`.
  - Sources triggered are merged.
  - The alert is **suppressed** from generating duplicate outbound notifications, while the SQLite database row is updated via `upsert_alert`.
- If `(current_event_timestamp - incident_last_seen_timestamp) > cooldown_seconds`:
  - The cooldown has elapsed; a new incident is **emitted** and dispatched to notifiers.

### Severity Escalation
If a subsequent flow matching an active alert key exhibits higher threat severity (e.g., initial `MEDIUM` followed by `CRITICAL`):
1. Incident severity is upgraded to the higher tier.
2. The reason field records the escalation (`"ESCALATED to CRITICAL: ..."`).
3. The incident is immediately re-dispatched to notifiers with `status="ESCALATED"` regardless of cooldown state.

---

## 4. Notification Channels

All notifiers implement the `BaseNotifier` interface (`src/nta/storage/notifiers.py`):

1. **ConsoleNotifier (Enabled by default)**:
   - Formats threats into clean, actionable terminal warning logs.
   - Respects `min_severity` threshold.
2. **EmailNotifier (Standard library `smtplib`)**:
   - Connects to configured SMTP relay with `STARTTLS` encryption.
   - Credentials fetched exclusively via environment variable `NTA_SMTP_PASSWORD`.
   - Formats standard RFC 5322 MIME messages via `email.message.EmailMessage`.
3. **TelegramNotifier (Standard library `urllib.request`)**:
   - Dispatches formatted markdown alert cards to Telegram Bot API HTTPS endpoints.
   - Bot token fetched exclusively via environment variable `NTA_TELEGRAM_BOT_TOKEN`.

> **Security Rule**: No authentication tokens or passwords are ever stored in `config/config.yaml`. Missing environment variables cause notifiers to fail gracefully with a log warning without crashing the capture engine.

---

## 5. CLI Usage & Storage Commands

The `scripts/capture_and_score.py` CLI provides dedicated storage flags:

| Flag | Argument | Description |
|------|----------|-------------|
| `--db-path` | `PATH` | Custom SQLite database destination path (default: `data/processed/nta_telemetry.db`). |
| `--no-db` | *None* | Disables SQLite persistence for flows, alerts, and rolling stats. |
| `--session-id` | `TEXT` | Custom session tracking identifier (default: auto-generated timestamped string). |
| `--cooldown` | `FLOAT` | Incident deduplication cooldown window in seconds (default: 60.0s). |
| `--show-db-summary` | *None* | Standalone diagnostic command to inspect table row counts, severity distributions, and the 10 most recent alerts. |

### Running Hybrid Capture with Telemetry Storage
```bash
python scripts/capture_and_score.py --pcap data/samples/demo_capture.pcap --engine hybrid
```

### Inspecting Database Summary & Recent Alerts
```bash
python scripts/capture_and_score.py --show-db-summary
```

---

## 6. Empirical Verification on `demo_capture.pcap`

Executing `scripts/capture_and_score.py --pcap data/samples/demo_capture.pcap --engine hybrid` yields the following verified storage and deduplication output:

```
2026-11-22 14:34:18 | INFO     | nta.storage.database | Connecting to Telemetry SQLite database at: data\processed\nta_telemetry.db
2026-11-22 14:34:18 | INFO     | nta.storage.alert_manager | AlertManager initialized: cooldown=60.0s, min_severity=LOW, notifiers=1, session=pcap_demo_capture_20261122_090418
2026-11-22 14:34:18 | WARNING  | nta.storage.notifiers | ALERT DISPATCH: [CRITICAL] SYN_FLOOD_DOS | 10.0.0.99 -> 192.168.1.105:80 | conf=0.8500 | count=1 | sources=RULE:SYN_FLOOD_DOS
2026-11-22 14:34:18 | WARNING  | nta.storage.notifiers | ALERT DISPATCH: [MEDIUM] SUSPICIOUS_CONNECTION | 172.16.0.4 -> 192.168.1.105:23 | conf=0.7000 | count=1 | sources=RULE:SUSPICIOUS_CONNECTION
2026-11-22 14:34:18 | WARNING  | nta.storage.notifiers | ALERT DISPATCH: [HIGH] PORT_SCAN | 172.16.0.4 -> 192.168.1.105:1433 | conf=0.7500 | count=1 | sources=RULE:PORT_SCAN,RULE:SUSPICIOUS_CONNECTION

================================================================================
  NTA TELEMETRY STORAGE & ALERT DEDUPLICATION SUMMARY (PHASE 8)
================================================================================
Session Identifier        : pcap_demo_capture_20261122_090418
Database Path             : data\processed\nta_telemetry.db
Raw Flow Records Inserted : 69
Raw Alert Verdicts In     : 36
New Alerts Emitted        : 3
Suppressed Alerts (Cooldown): 33
Escalated Alerts          : 0
Rolling Stats Rows Saved  : 1
Cumulative Database Totals: flows=69, alerts=3, stats_windows=1
--------------------------------------------------------------------------------
[ Deduplicated Security Incidents (3 active) ]
Key                              | Severity | Verdict            | Count | Max Conf | Last Seen          
---------------------------------------------------------------------------------------------------------
10.0.0.99:192.168.1.105:SYN_FLOO | CRITICAL | SYN_FLOOD_DOS      |    21 |   0.9800 | 2023-11-14T22:13:20
172.16.0.4:192.168.1.105:SUSPICI | MEDIUM   | SUSPICIOUS_CONNECT |     4 |   0.7500 | 2023-11-14T22:13:21
172.16.0.4:PORT_SCAN             | HIGH     | PORT_SCAN          |    11 |   0.9100 | 2023-11-14T22:13:21
================================================================================
```

And executing `--show-db-summary`:
```
================================================================================
  NTA TELEMETRY DATABASE INSPECTION & SUMMARY
================================================================================
Database File            : data\processed\nta_telemetry.db
Total Flow Records       : 138
Total Deduplicated Alerts: 3
Total Stats Windows      : 1
Active Sessions (2) : pcap_demo_capture_20261122_090335, pcap_demo_capture_20261122_090418
--------------------------------------------------------------------------------
[ Alerts by Severity ]
  CRITICAL   : 1
  HIGH       : 1
  MEDIUM     : 1
  LOW        : 0
--------------------------------------------------------------------------------
[ Most Recent Alerts (up to 10 rows) ]
ID   | Severity | Verdict            | Source IP       | Dest                 | Count |   Conf | Status | Last Seen          
-------------------------------------------------------------------------------------------------------------------
3    | HIGH     | PORT_SCAN          | 172.16.0.4      | 192.168.1.105:1433   |    11 |   0.91 | OPEN   | 2023-11-14T22:13:21
2    | MEDIUM   | SUSPICIOUS_CONNECT | 172.16.0.4      | 192.168.1.105:23     |     4 |   0.75 | OPEN   | 2023-11-14T22:13:21
1    | CRITICAL | SYN_FLOOD_DOS      | 10.0.0.99       | 192.168.1.105:80     |    21 |   0.98 | OPEN   | 2023-11-14T22:13:20
================================================================================
```
