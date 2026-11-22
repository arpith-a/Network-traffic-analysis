# System Architecture and Design Specifications

This document provides formal architectural diagrams, data-flow models, module dependencies, and relational database schemas for the **Intelligent Network Traffic Analysis and Intrusion Detection System (NTA)**.

Both **Mermaid** graphical syntax and structured **ASCII** text representations are provided to ensure seamless rendering across web viewers (GitHub, GitLab), local IDE markdown previewers (VS Code), and plain-text/PDF export utilities.

---

## 1. High-Level System Block Diagram

The NTA architecture is partitioned into five distinct logical tiers: Ingestion, Transformation, Dual-Path Detection, Persistence & Alerting, and Presentation.

### Mermaid Diagram

```mermaid
flowchart TD
    subgraph TIER1["Tier 1: Capture & Ingestion"]
        A1["Raw Packet Stream<br/>(Live NIC Sniffer)"] --> B1["Scapy Packet Parser"]
        A2["Offline .pcap / .pcapng<br/>(Replay Engine)"] --> B1
        A3["CIC-IDS2017 Flow CSV<br/>(Historical Batches)"] --> B2["read_csv_robust<br/>(Encoding Resilient)"]
    end

    subgraph TIER2["Tier 2: Flow Aggregation & Feature Extraction"]
        B1 --> C1["FlowBuilder<br/>(Bidirectional 5-Tuple Aggregator)"]
        C1 --> D1["Live 20-Feature Extractor<br/>(live_feature_spec.json)"]
        B2 --> D2["Preprocessing Pipeline<br/>(70-Feature Specification)"]
    end

    subgraph TIER3["Tier 3: Multi-Tier Hybrid Detection & Performance Analysis"]
        D1 --> E1["Layer 1: Supervised Live RF<br/>(20 Features, P(Attack))"]
        D1 --> E2["Layer 2: Unsupervised Isolation Forest<br/>(20 Features, Anomaly Score)"]
        D1 --> E3["Layer 3: Stateful Sliding-Window Rules<br/>(Port Scan, SYN Flood, Backdoors)"]
        D1 --> E4["Performance & Bottleneck Engine<br/>(Utilization, Retx, Jitter, Dominance)"]
        D2 --> E5["Deep Offline 70f RF Classifier<br/>(predict_flows)"]
        
        E1 --> F1["Hybrid Threat Fusion Engine<br/>(Severity Escalation & Consensus Boost)"]
        E2 --> F1
        E3 --> F1
    end

    subgraph TIER4["Tier 4: Telemetry Storage & Deduplicated Alerting"]
        F1 --> G1["AlertManager<br/>(Event-Time Deduplication & Cooldown)"]
        F1 --> G2["TelemetryDatabase<br/>(SQLite Write-Ahead Logging - WAL)"]
        E4 --> G2
        G1 --> G2
        G1 --> G3["Pluggable Notifiers<br/>(Console, Email SMTP, Telegram)"]
    end

    subgraph TIER5["Tier 5: User Presentation & Export Layer"]
        G2 --> H1["Interactive Streamlit Dashboard<br/>(6-Tab SOC Operations UI)"]
        E5 --> H1
        G2 --> H2["Zero-Dependency Report Engine<br/>(HTML5, 5-Page PDF, CSV Exports)"]
        E5 --> H2
    end

    style TIER1 fill:#f8f9fa,stroke:#6c757d,stroke-width:1px
    style TIER2 fill:#e9ecef,stroke:#495057,stroke-width:1px
    style TIER3 fill:#e8f4f8,stroke:#0d6efd,stroke-width:1.5px
    style TIER4 fill:#fdf8e2,stroke:#ffc107,stroke-width:1.5px
    style TIER5 fill:#eafaf1,stroke:#198754,stroke-width:1.5px
```

### ASCII Block Diagram

```text
===========================================================================================================
                                     HIGH-LEVEL SYSTEM BLOCK DIAGRAM
===========================================================================================================

 [ CAPTURE & INGESTION ]
   +-----------------------+     +-----------------------+     +-----------------------+
   |   Live NIC Sniffer    |     |   Offline PCAP Replay |     |   Batch Flow CSVs     |
   | (Scapy Packet Capture)|     | (.pcap / .pcapng files|     | (CIC-IDS2017 Format)  |
   +-----------+-----------+     +-----------+-----------+     +-----------+-----------+
               |                             |                             |
               +--------------+--------------+                             |
                              |                                            v
                              v                               +-------------------------+
                 +-------------------------+                  |     read_csv_robust     |
                 |       FlowBuilder       |                  | (latin-1 / UTF-8 parse) |
                 | (Bidirectional 5-Tuple) |                  +------------+------------+
                 +------------+------------+                               |
                              |                                            |
 [ FEATURE EXTRACTION ]       v                                            v
                 +-------------------------+                  +-------------------------+
                 | 20 Live Features Extract|                  | Preprocessing Pipeline  |
                 | (live_feature_spec.json)|                  | (70-Feature Clean/Spec) |
                 +------------+------------+                  +------------+------------+
                              |                                            |
 [ HYBRID DETECTION &         |                                            |
   ANALYSIS ENGINE ]          +-----------------------+                    |
                              |                       |                    |
             +----------------+----------------+      |                    |
             |                |                |      |                    |
             v                v                v      v                    v
      +--------------+ +--------------+ +---------------+ +-------------+  +------------+
      |  Layer 1:    | |  Layer 2:    | |  Layer 3:     | | Performance |  | Offline    |
      |  Live RF     | |  Live iForest| |  Stateful     | | & Bottleneck|  | 70f RF     |
      |  Supervised  | |  Unsupervised| |  Rules Engine | | Engine      |  | Scoring    |
      |  (20 Feats)  | |  (20 Feats)  | |  (60s Window) | | (10s Window)|  | Pipeline   |
      +-------+------+ +-------+------+ +-------+-------+ +------+------+  +-----+------+
              |                |                |                |               |
              +----------------+----------------+                |               |
                               |                                 |               |
                               v                                 |               |
               +-------------------------------+                 |               |
               |  Hybrid Threat Fusion Engine  |                 |               |
               | - Multi-source correlation    |                 |               |
               | - Severity tier escalation    |                 |               |
               | - Confidence consensus boost  |                 |               |
               +---------------+---------------+                 |               |
                               |                                 |               |
 [ STORAGE & ALERTING ]        |                                 |               |
                               +----------------+                |               |
                               |                |                |               |
                               v                v                v               |
                     +-------------------+  +------------------------+           |
                     |   AlertManager    |  |   TelemetryDatabase    |           |
                     | - Dedup by Key    |  |   SQLite (WAL Mode)    |           |
                     | - 60s Cooldown    |  | - Table: flows         |           |
                     | - Escalations     |  | - Table: alerts        |           |
                     +---------+---------+  | - Table: stats         |           |
                               |            +-----------+------------+           |
                               v                        |                        |
                     +-------------------+              |                        |
                     | Pluggable Alerts  |              |                        |
                     | Console/Email/Tele|              |                        |
                     +-------------------+              |                        |
                                                        |                        |
 [ PRESENTATION & REPORTING ]                           +-----------+------------+
                                                                    |
                                     +------------------------------+------------------------------+
                                     |                                                             |
                                     v                                                             v
                     +-------------------------------+             +-------------------------------+
                     |  Streamlit Operations UI      |             |  Zero-Dependency Reports      |
                     |  (6-Tab Interactive Dashboard)|             |  (HTML5, 5-Page PDF, CSV)     |
                     +-------------------------------+             +-------------------------------+
===========================================================================================================
```

---

## 2. Data-Flow Diagrams (DFD)

### Level 0: System Context Diagram

```mermaid
flowchart LR
    NetworkTraffic["Live Network Traffic<br/>& PCAP Files"] -->|Raw Packet Stream| NTA["NTA Intrusion Detection<br/>& Telemetry System"]
    SecurityAnalyst["Security Analyst /<br/>SOC Operator"] -->|CSV Uploads & Filter Config| NTA
    NTA -->|Deduplicated Security Incidents| AlertNotifiers["SOC Alerts<br/>(Console, Email, Telegram)"]
    NTA -->|Visual KPIs, Charts & Tables| DashboardUI["Streamlit Dashboard UI<br/>(6-Tab Web Interface)"]
    NTA -->|Compliance Reports| GeneratedReports["Exported Reports<br/>(HTML, PDF, CSV)"]
```

### Level 1: Subsystem Data Transformations

```mermaid
flowchart TD
    P1["1. Packet Capture / Ingestion"] -->|Raw Bytes / Ether Frames| D1[("Raw Ingestion Queue")]
    D1 --> P2["2. 5-Tuple Flow Aggregation"]
    P2 -->|Bidirectional Flow Records<br/>start_ts, 5-tuple, counts, flags| D2[("Aggregated Flow Stream")]
    
    D2 --> P3["3. Feature Vector Computation"]
    P3 -->|20-Dimensional Float32 Array| D3[("Normalized Feature Tensors")]
    
    D3 --> P4A["4a. Supervised Random Forest"]
    D3 --> P4B["4b. Unsupervised Isolation Forest"]
    D2 --> P4C["4c. Stateful Sliding-Window Rules"]
    D2 --> P4D["4d. Bottleneck Rolling Tracker"]
    
    P4A -->|P(Attack) in 0.0..1.0| P5["5. Threat Fusion Engine"]
    P4B -->|Anomaly Score in 0.0..1.0| P5
    P4C -->|Matched Rules & Confidences| P5
    
    P5 -->|DetectionVerdict Record<br/>verdict, severity, confidence, sources| D4[("Raw Verdict Stream")]
    P4D -->|RollingWindowStats Record<br/>utilization, retx, jitter, dominance| D5[("Performance Stats Stream")]
    
    D4 --> P6["6. Incident Deduplication<br/>(AlertManager)"]
    P6 -->|Suppression Decision / Escalation| D6[("Deduplicated Incidents")]
    
    D4 --> P7["7. Telemetry Ingestion<br/>(TelemetryDatabase)"]
    D5 --> P7
    D6 --> P7
    
    P7 -->|WAL Block Writes| D7[("SQLite Database<br/>nta_telemetry.db")]
    
    D7 --> P8["8. Streamlit Dashboard Rendering"]
    D7 --> P9["9. Report Generation Engine"]
    D6 --> P10["10. Outbound Notification Dispatch"]
```

---

## 3. Module Dependency Diagram (`src/nta/`)

The codebase enforces strict, acyclic, layered separation of concerns. Low-level configuration and logging utilities have zero dependencies on analytical modules, while dashboard and reporting modules consume downstream database abstractions.

```mermaid
graph TD
    config["nta.config<br/>(Paths & YAML Settings)"]
    logger["nta.logger<br/>(Rotating File & Console)"]
    
    data["nta.data<br/>(Encoding Resilient Loader)"]
    preprocess["nta.preprocess<br/>(Cleaning, Anti-Leakage Split, Spec)"]
    features["nta.features<br/>(Selection & Contract Builder)"]
    
    capture["nta.capture<br/>(Scapy Sniffer, FlowBuilder, Simulator)"]
    models["nta.models<br/>(Pipeline, Anomaly, Inference, Evaluate)"]
    
    detection["nta.detection<br/>(Engine, Rules, Fusion)"]
    analysis["nta.analysis<br/>(Traffic, Bottlenecks, Performance)"]
    
    storage["nta.storage<br/>(Database, AlertManager, Notifiers)"]
    
    dashboard["nta.dashboard<br/>(Streamlit Web App)"]
    reports["nta.reports<br/>(HTML, PDF, CSV Generator)"]

    config --> logger
    config --> data
    config --> preprocess
    config --> features
    config --> capture
    config --> models
    config --> detection
    config --> analysis
    config --> storage
    config --> dashboard
    config --> reports

    logger --> data
    logger --> preprocess
    logger --> features
    logger --> capture
    logger --> models
    logger --> detection
    logger --> analysis
    logger --> storage
    logger --> reports

    data --> preprocess
    preprocess --> features
    preprocess --> models
    features --> capture
    features --> models

    capture --> detection
    capture --> analysis
    models --> detection
    models --> analysis
    
    detection --> storage
    analysis --> storage
    
    storage --> dashboard
    storage --> reports
    analysis --> dashboard
    analysis --> reports
    models --> dashboard
    models --> reports

    style config fill:#f1f3f5,stroke:#495057,stroke-width:1px
    style logger fill:#f1f3f5,stroke:#495057,stroke-width:1px
    style storage fill:#fff3bf,stroke:#fab005,stroke-width:1.5px
    style detection fill:#d0ebff,stroke:#1c7ed6,stroke-width:1.5px
    style dashboard fill:#d3f9d8,stroke:#2b8a3e,stroke-width:1.5px
    style reports fill:#d3f9d8,stroke:#2b8a3e,stroke-width:1.5px
```

### Module Responsibilities Matrix

| Package Name | Physical Location | Core Responsibilities | Key Dependencies |
| :--- | :--- | :--- | :--- |
| `nta.config` | `src/nta/config.py` | Cross-platform path resolution, YAML configuration loading, environment overrides. | `pathlib`, `yaml`, `os` |
| `nta.logger` | `src/nta/logger.py` | Standardized rotating file logging (1 MB bounds) and colored terminal logging. | `logging`, `logging.handlers` |
| `nta.data` | `src/nta/data/loader.py` | Robust chunked CSV streaming, latin-1 byte 0x96 fallback, column name normalization. | `pandas`, `numpy` |
| `nta.preprocess` | `src/nta/preprocess/` | NaN/Inf coercion, 120s split purge, chronological train/val/test partitioning. | `pandas`, `sklearn` |
| `nta.features` | `src/nta/features/` | Correlation pruning ($r \ge 0.95$), RF importance ranking, live contract definitions. | `pandas`, `scipy`, `sklearn` |
| `nta.capture` | `src/nta/capture/` | Real-time Scapy sniffing, offline PCAP replay, bidirectional 5-tuple aggregation, lab simulation. | `scapy`, `threading`, `time` |
| `nta.models` | `src/nta/models/` | Scikit-learn Random Forest pipelines, Isolation Forest anomaly scoring, threshold calibration. | `sklearn`, `joblib`, `numpy` |
| `nta.detection` | `src/nta/detection/` | Multi-tier threat fusion, sliding-window rules (`PORT_SCAN`, `SYN_FLOOD_DOS`), confidence boost. | `collections.deque`, `models` |
| `nta.analysis` | `src/nta/analysis/` | Overview KPIs, protocol breakdown, 4-indicator bottleneck engine, resource profiling (`psutil`). | `pandas`, `numpy`, `psutil` |
| `nta.storage` | `src/nta/storage/` | SQLite WAL persistence, incident deduplication, cooldown suppression, alert notifiers. | `sqlite3`, `smtplib`, `urllib` |
| `nta.dashboard` | `src/nta/dashboard/` | 6-tab Streamlit SOC interface, interactive Plotly charts, live replay controls. | `streamlit`, `plotly` |
| `nta.reports` | `src/nta/reports/` | Self-contained HTML5 reports, 5-page landscape PDF reports (`PdfPages`), CSV exports. | `matplotlib`, `base64` |

---

## 4. SQLite Entity-Relationship Diagram (WAL Storage)

The relational schema persistence model is housed in `data/processed/nta_telemetry.db` operating in Write-Ahead Logging mode (`PRAGMA journal_mode = WAL`). Three normalized tables correlate granular flow events, deduplicated incident summaries, and rolling link health statistics via `session_id`.

```mermaid
erDiagram
    SESSIONS ||--o{ FLOWS : contains
    SESSIONS ||--o{ ALERTS : generates
    SESSIONS ||--o{ STATS : tracks

    FLOWS {
        integer id PK "Auto-increment primary key"
        text session_id FK "Session grouping identifier"
        text flow_id "5-tuple string (src:sport-dst:dport-proto)"
        text timestamp "Event timestamp (ISO 8601 string)"
        text src_ip "Source IPv4 address"
        text dst_ip "Destination IPv4 address"
        integer src_port "Source transport port"
        integer dst_port "Destination transport port"
        integer protocol "Transport protocol (6=TCP, 17=UDP, 1=ICMP)"
        real total_bytes "Total flow volume in bytes"
        real total_packets "Total packet count"
        real rf_prob "Random Forest P(Attack) in 0.0..1.0"
        real iforest_score "Isolation Forest Anomaly Score in 0.0..1.0"
        text verdict "Classification verdict string"
        text severity "Threat severity: CRITICAL, HIGH, MEDIUM, LOW, BENIGN"
        real confidence "Fused confidence score in 0.0..1.0"
        integer is_alert "Binary alert flag: 1 if threat, 0 if benign"
        text sources_triggered "Comma-delimited detectors: RF, IFOREST, RULE"
        text detected_at "System wall-clock timestamp"
        text created_at "Database insertion timestamp"
    }

    ALERTS {
        integer id PK "Auto-increment primary key"
        text session_id FK "Session grouping identifier"
        text alert_key "Deduplication key (e.g., src:PORT_SCAN)"
        text flow_id "Representative flow identifier"
        text src_ip "Adversary / Initiator IPv4 address"
        text dst_ip "Target IPv4 address"
        integer dst_port "Target port (or null for multi-port)"
        text verdict "Threat classification string"
        text severity "Highest escalated severity"
        real confidence "Maximum observed confidence"
        text sources_triggered "All component detectors confirming threat"
        text reason "Audit narrative and escalation history"
        integer occurrence_count "Suppressed incident count within window"
        text first_seen "Incident start timestamp"
        text last_seen "Most recent burst timestamp"
        text detected_at "Initial detection timestamp"
        text status "Operational state: OPEN, ACKNOWLEDGED, RESOLVED"
    }

    STATS {
        integer id PK "Auto-increment primary key"
        text session_id FK "Session grouping identifier"
        text window_start "Window starting timestamp (ISO 8601)"
        text window_end "Window closing timestamp (ISO 8601)"
        integer flow_count "Number of active flows in window"
        real total_bytes "Cumulative bytes transferred in window"
        real total_packets "Cumulative packets transferred in window"
        real bytes_per_sec "Throughput rate in Bytes / second"
        real utilization_pct "Link utilization percentage (0.0 to 100.0)"
        real avg_jitter_ms "Mean inter-arrival jitter in milliseconds"
        integer tcp_retransmissions "Cumulative TCP duplicate packets"
        real retransmission_rate_pct "TCP loss rate percentage"
        text top_host_ip "Bandwidth dominating Source IP"
        real top_host_share_pct "Bandwidth share of top host"
        integer bottleneck_count "Number of active bottleneck findings"
        text created_at "Database insertion timestamp"
    }
```

### Relational Schema DDL & Indexing Strategy

```sql
-- 1. Fine-grained Flow Telemetry Table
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

-- High-speed lookup indices for dashboard queries and time filtering
CREATE INDEX IF NOT EXISTS idx_flows_session ON flows (session_id);
CREATE INDEX IF NOT EXISTS idx_flows_timestamp ON flows (timestamp);
CREATE INDEX IF NOT EXISTS idx_flows_alert_sev ON flows (is_alert, severity);

-- 2. Deduplicated Security Incidents Table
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

-- Indices for incident deduplication, cooldown lookups, and SOC triage
CREATE INDEX IF NOT EXISTS idx_alerts_session ON alerts (session_id);
CREATE INDEX IF NOT EXISTS idx_alerts_severity ON alerts (severity);
CREATE INDEX IF NOT EXISTS idx_alerts_last_seen ON alerts (last_seen);
CREATE INDEX IF NOT EXISTS idx_alerts_key ON alerts (alert_key);

-- 3. Rolling Network Performance Statistics Table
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

-- Indices for time-series trend visualization and health aggregation
CREATE INDEX IF NOT EXISTS idx_stats_session ON stats (session_id);
CREATE INDEX IF NOT EXISTS idx_stats_window ON stats (window_start);
```
