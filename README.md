# Intelligent Network Traffic Analysis and Intrusion Detection System

A beginner-friendly, fully open-source project that trains a **Random Forest** classifier
on the [CIC-IDS2017](https://www.unb.ca/cic/datasets/ids-2017.html) dataset and surfaces
the results through an interactive **Streamlit** dashboard.

---

## What the MVP Does

1. You upload a CSV of network flows (CIC-IDS2017 format) through the web UI.
2. The system cleans the data and passes each flow through a pre-trained Random Forest model.
3. A Streamlit dashboard shows traffic statistics and detected attacks — computed entirely
   from the uploaded data and real model output. **Nothing is hardcoded.**

All tools used are free and open-source. No paid APIs or cloud services are required.

---

## Prerequisites

| Requirement | Minimum version | Notes |
|-------------|----------------|-------|
| Python | 3.10 | 3.11+ recommended |
| Git | any recent | For version control |

---

## Setup Instructions

### Windows

```powershell
# 1. Clone or download the repository
cd "C:\path\to\your\projects"
git clone <repo-url>
cd network-traffic-analyzer

# 2. Create the virtual environment
python -m venv .venv

# 3. Activate the virtual environment
.venv\Scripts\activate

# 4. Upgrade pip
python -m pip install --upgrade pip

# 5. Install all dependencies
pip install -r requirements-dev.txt

# 6. Install the nta package in editable mode
pip install -e .

# 7. Verify your environment
python scripts/check_env.py
```

### Linux / macOS

```bash
# 1. Clone or download the repository
cd ~/projects
git clone <repo-url>
cd network-traffic-analyzer

# 2. Create the virtual environment
python3 -m venv .venv

# 3. Activate the virtual environment
source .venv/bin/activate

# 4. Upgrade pip
pip install --upgrade pip

# 5. Install all dependencies
pip install -r requirements-dev.txt

# 6. Install the nta package in editable mode
pip install -e .

# 7. Verify your environment
python scripts/check_env.py
```

---

## Folder Structure

```
network-traffic-analyzer/
├── config/
│   └── config.yaml          # All project settings in one place
├── data/
│   ├── raw/                 # CIC-IDS2017 CSV files (not committed to git)
│   ├── processed/           # Cleaned and split datasets
│   └── samples/             # Small samples for quick tests
├── docs/
│   ├── ROADMAP.md           # MVP milestones + full 14-phase roadmap
│   └── DATASET_NOTES.md     # Dataset facts, known issues, leakage rules
├── logs/                    # Rotating application log files
├── models/                  # Trained model binaries (.joblib)
├── scripts/
│   └── check_env.py         # Environment sanity-checker
├── src/
│   └── nta/                 # The installable Python package
│       ├── __init__.py
│       ├── config.py        # Config loader and path helper
│       └── logger.py        # Centralised logging setup
├── tests/
│   └── test_smoke.py        # Smoke tests (run with: pytest -v)
├── .gitignore
├── pyproject.toml           # Package metadata and build config
├── requirements.txt         # Runtime dependencies
└── requirements-dev.txt     # Runtime + dev/test dependencies
```

---

## Launching the Streamlit Dashboard (Phase 9)

To start the interactive web dashboard:

```bash
# Windows
.\.venv\Scripts\streamlit.exe run src/nta/dashboard/app.py

# Linux / macOS
.venv/bin/streamlit run src/nta/dashboard/app.py
```

The web dashboard opens automatically in your browser at `http://localhost:8501`.

### 3 Workspace Operating Modes:
1. **CSV Flow Analysis (MVP)**:
   - Evaluates offline network flow CSVs against the 70-feature production Random Forest pipeline.
   - Defaults to the built-in unseen held-out sample (`data/samples/sample_unseen_flows.csv`).
   - Dynamic decision threshold slider (0.05 - 0.95, default `0.25`), time-series aggregation intervals (`1min`, `5min`, `15min`, `1h`), and top-N entity filters.
2. **PCAP Replay & Hybrid IDS (Phase 5/7)**:
   - Replays offline `.pcap` / `.pcapng` packet captures using Scapy and aggregates packets into bidirectional 5-tuple flows computing the exact 20 live features.
   - Evaluates flows through the multi-tier **HybridDetectionEngine** (Supervised RF + Unsupervised Isolation Forest + Sliding-Window Rule Detectors).
   - Defaults to `data/samples/demo_capture.pcap` (SYN flood + horizontal port scan) with zero administrative privileges required.
   - Option to persist evaluated flows, deduplicated alerts, and rolling stats directly to SQLite.
3. **Live Capture & SQLite Monitor (Phase 8)**:
   - Sniffs raw network packets live from selected network adapters with configurable BPF filters and duration.
   - Directly monitors the persistent Write-Ahead Logged (WAL) SQLite telemetry database (`data/processed/nta_telemetry.db`).
   - Real-time session filtering, severity thresholds (`CRITICAL`, `HIGH`, `MEDIUM`, `LOW`), and manual or auto-refresh capabilities.

### 6 Dashboard Analytical Tabs:
1. **📊 Overview**: High-level execution KPIs (Total Flows, Detected Attacks, Normal/Benign, High-Risk Counts, Data Volume) alongside session summaries and threat severity distribution pie charts.
2. **🌐 Traffic Analysis**: Flow volume chronology, transport protocol distribution donut charts (`create_protocol_pie_figure`), Phase 6 packet size histograms (`create_packet_size_figure`), and Top Talkers (Source/Dest IPs and targeted destination ports).
3. **⚡ Bottlenecks**: Rolling-window link utilization with 70% threshold markers (`create_utilization_threshold_figure`), inter-arrival jitter with 50 ms latency threshold markers (`create_jitter_threshold_figure`), TCP retransmission counts, and detected performance findings.
4. **🚨 Security Feed**: Deduplicated security incidents table, attack verdict breakdown chart (`create_attack_distribution_figure`), alert timeline by severity (`create_alert_timeline_figure`), interactive flow explorer with IP/port substring search, and one-click filtered/full CSV exports.
5. **🧠 Model Performance**: Master 4-model benchmark matrix (DT Baseline 70f, Full RF 70f, Live RF 20f, Live Isolation Forest 20f), embedded multi-model ROC curve figure, top 20 Gini feature importances, and ground-truth confusion matrix / per-attack recall charts on labeled data.
6. **🗄️ Controls & Telemetry DB**: Operational diagnostic panel displaying SQLite database path, row counts (`flows`, `alerts`, `stats`, active sessions), recent deduplicated incident table, and Scapy network interface readiness status.

---

## Live Capture, PCAP Replay & Hybrid Attack Detection (Phase 5 & 7)

Phase 5 introduced a Scapy-powered packet dissection engine and bidirectional 5-tuple flow aggregator measuring the exact 20 live features defined in `models/live_feature_spec.json`.

Phase 7 introduces the **Hybrid Attack Detection Engine** under `src/nta/detection/`, which unifies:
1. **Supervised Random Forest (`rf_live_pipeline.joblib`)**: High-precision signature classification.
2. **Unsupervised Isolation Forest (`iforest_live_pipeline.joblib`)**: Zero-day / statistical anomaly scoring.
3. **Stateful Event-Time Sliding-Window Rules (`RuleDetectorEngine`)**: Multi-flow correlation catching horizontal port scans, TCP SYN floods, and abnormal reset bursts that stateless single-flow ML misses.

### 1. List Available Network Interfaces
```bash
python scripts/capture_and_score.py --list-interfaces
```

### 2. Generate and Replay Synthetic Demo PCAP (No Admin / No Npcap Required)
```bash
# Synthesize a realistic multi-flow capture (normal HTTP/DNS/TLS + SYN flood + PortScan)
python scripts/capture_and_score.py --generate-demo-pcap data/samples/demo_capture.pcap

# Replay and evaluate flows with the Phase 7 Hybrid Detection Engine and persist to SQLite (Phase 8)
python scripts/capture_and_score.py --pcap data/samples/demo_capture.pcap --engine hybrid --output data/processed/demo_pcap_hybrid.csv

# Inspect SQLite telemetry database summary and the 10 most recent deduplicated alerts
python scripts/capture_and_score.py --show-db-summary

# Compare against legacy RF-only scoring (demonstrating why single-flow ML needs hybrid rules)
python scripts/capture_and_score.py --pcap data/samples/demo_capture.pcap --engine rf_only
```

---

## Persistent Telemetry Storage & Alert Management (Phase 8)

Phase 8 provides persistent relational telemetry storage in SQLite and an event-time deduplicating **AlertManager**:
1. **Thread-Safe SQLite Storage (`src/nta/storage/database.py`)**: Tables `flows`, `alerts`, `stats` operating in WAL mode (`PRAGMA journal_mode=WAL`) for concurrent dashboard access without write locking.
2. **Event-Time Alert Deduplication (`src/nta/storage/alert_manager.py`)**: Collapses high-frequency attack bursts (e.g. 21 SYN flood flows into 1 incident with `count=21`, 11 port-scan flows into 1 incident with `count=11`). Supports cooldown windows, occurrence counting, and severity escalation.
3. **Pluggable Notifiers (`src/nta/storage/notifiers.py`)**: Standard library-only alerting via `ConsoleNotifier` (default), `EmailNotifier` (SMTP STARTTLS via `NTA_SMTP_PASSWORD`), and `TelegramNotifier` (HTTPS Bot API via `NTA_TELEGRAM_BOT_TOKEN`).

### Useful Storage & Alerting Commands:
```bash
# Replay PCAP and save to custom database path with a custom cooldown window
python scripts/capture_and_score.py --pcap data/samples/demo_capture.pcap --engine hybrid --cooldown 30.0 --db-path data/processed/custom_telemetry.db

# Inspect SQLite database tables, row counts, severity distributions, and active sessions
python scripts/capture_and_score.py --show-db-summary
```

### 3. Live Network Sniffing with Hybrid Detection
```bash
# Capture and score live traffic with the Hybrid Engine for 15 seconds
python scripts/capture_and_score.py --live --interface "Wi-Fi" --duration 15.0 --engine hybrid
```

> **Note on Live Sniffing Requirements:**
> - **Windows:** Requires [Npcap](https://npcap.com/) installed with *"Install Npcap in WinPcap API-compatible Mode"*, and your terminal must be run as Administrator to capture raw packets.
> - **Linux / macOS:** Requires `sudo` (e.g., `sudo .venv/bin/python scripts/capture_and_score.py --live`) or granting `CAP_NET_RAW` / `CAP_NET_ADMIN` capabilities to the Python binary.
> - Offline `.pcap` / `.pcapng` replay (`--pcap`) runs anywhere with standard user permissions and zero drivers required.

---

## Automated Report Generation (Phase 10)

Phase 10 introduces a zero-new-dependency report generation engine under `src/nta/reports/` producing:
1. **Self-Contained HTML5 Reports**: Printable, styled reports with embedded Base64 Matplotlib charts, executive KPI summaries, bottleneck diagnostics, and security incident audit logs.
2. **5-Page Landscape PDF Reports**: Rendered purely via standard library & `matplotlib.backends.backend_pdf.PdfPages` (no WeasyPrint/GTK/Cairo dependencies):
   - **Page 1**: Executive KPI grid and Bottleneck findings table.
   - **Page 2**: Protocol Donut chart and Packet size distribution histogram.
   - **Page 3**: Rolling link utilization (70% threshold) and Inter-arrival jitter (50ms threshold).
   - **Page 4**: Threat verdict breakdown bar chart and Top 15 security alerts audit log.
   - **Page 5**: Master 4-model evaluation benchmark matrix and deployment findings.
3. **CSV Incident Exports**: Structured CSV export of filtered security incidents and alerts.
4. **Dashboard Integration**: Direct on-demand "Download Report" controls (HTML, PDF, CSV) across all 3 modes of the Streamlit dashboard.

### CLI Report Generation Commands:

```bash
# 1. Generate HTML, PDF, and CSV reports from offline PCAP replay
python scripts/generate_report.py --source pcap --input data/samples/demo_capture.pcap --output-dir data/processed/reports

# 2. Generate reports from CSV batch flow dataset
python scripts/generate_report.py --source csv --input data/samples/sample_unseen_flows.csv --output-dir data/processed/reports

# 3. Generate reports from historical SQLite telemetry database
python scripts/generate_report.py --source db --output-dir data/processed/reports
```

---

## Safe Lab Attack Simulation & PCAP Synthesis (Phase 11)

Phase 11 introduces a deterministic offline packet and attack synthesizer (`src/nta/capture/simulator.py`) and CLI utility (`scripts/simulate_attacks.py`) enabling reproducible testing across private RFC 1918 subnets with zero live packet transmission:
1. **Scenario 1 (Normal)**: HTTP/HTTPS TCP handshakes + teardowns, DNS query/responses, ICMP ping request/replies (0 alerts).
2. **Scenario 2 (Port Scan)**: Horizontal reconnaissance across 30 ports within 2.4s, closed ports return `RST-ACK` (`PORT_SCAN`, `HIGH`).
3. **Scenario 3 (SYN Flood)**: High-rate unacknowledged TCP SYN burst from 45 ephemeral ports to port 80 (`SYN_FLOOD_DOS`, `CRITICAL`).
4. **Scenario 4 (Bandwidth Hog)**: 4 consecutive 10s windows transferring bulk 1400B frames (>70% link capacity), 40 duplicate sequence retransmissions (>5% loss), and 57.4ms alternating latency jitter (`SUSTAINED_HIGH_UTILIZATION`, `TCP_RETRANSMISSIONS`, `HIGH_JITTER`, `HOST_BANDWIDTH_DOMINANCE`).
5. **Scenario 5 (Suspicious)**: C2/backdoor probes to flagged port 4444 with resets (`SUSPICIOUS_CONNECTION`, `MEDIUM`).
6. **Combined Suite**: Chronologically orchestrates all 5 scenarios into a single 50-second capture (`data/samples/lab_simulation.pcap`, ~3.8 MB).

```bash
# 1. Generate combined PCAP, run hybrid detection pipeline, and export multi-format reports
python scripts/simulate_attacks.py --scenario combined --output-pcap data/samples/lab_simulation.pcap --report-dir data/processed/reports --save-to-db

# 2. Generate an individual scenario (e.g. port scan only)
python scripts/simulate_attacks.py --scenario port_scan --output-pcap data/samples/lab_port_scan.pcap

# 3. Fast PCAP generation only (skip pipeline execution)
python scripts/simulate_attacks.py --scenario bandwidth_hog --output-pcap data/samples/lab_congestion.pcap --generate-only
```

See [docs/ATTACK_SIMULATION.md](docs/ATTACK_SIMULATION.md) for detailed mathematical formulas, threshold configurations, empirical verification matrices, and safe real-tool (nmap/hping3/iperf3) isolated VM setup instructions.

---

## Performance Evaluation & Generalization Benchmarking (Phase 12)

Phase 12 provides a reproducible system resource profiler and generalization benchmark engine (`src/nta/analysis/performance.py`, CLI `scripts/evaluate_performance.py`):
1. **End-to-End Pipeline Profiling**: Measures packets/sec, flows/sec, stage latencies (mean $\pm$ std ms), CPU %, peak physical memory (RSS), and attack-start-to-first-alert delay across all 4 stages of the PCAP replay pipeline.
2. **CSV Batch Inference Profiling**: High-throughput batch inference (2,868 flows/sec scoring rate, 0.35 ms/flow).
3. **M2 Generalization Benchmark (Monday-Thursday $\to$ Friday)**: Evaluates Supervised Live RF vs Unsupervised Isolation Forest trained strictly on **1,894,244** Mon-Thu flows and tested on **605,190** Friday flows with 100% unseen zero-day attacks (DDoS: 63.35% recall, PortScan: 0.38% flow recall -> mitigated by Phase 7 stateful rules, Bot: 2.30% iForest recall, Benign Specificity: 99.72%).
4. **Publication Benchmark Figures**: 3 clean 300 DPI figures in `docs/figures/` (`phase12_pipeline_latency.png`, `phase12_unseen_friday_experiment.png`, `phase12_system_results_summary.png`).

```bash
# Quick dry-run test (n_runs=1, fast subsample):
python scripts/evaluate_performance.py --dry-run

# Full benchmark evaluation (n_runs=3, full 2.5M rows):
python scripts/evaluate_performance.py
```

See [docs/PERFORMANCE_EVALUATION.md](docs/PERFORMANCE_EVALUATION.md) for full empirical tables, testbed specs, and engineering analysis.

---

## Running the Tests

```bash
pytest -v
```

---

## Ethical Use

> **Important:** This tool is intended for educational and research purposes only.
> Only analyse network traffic data that you own or have explicit written permission
> to analyse. Capturing or inspecting traffic on networks without authorisation may
> be illegal in your jurisdiction. The authors accept no liability for misuse.
