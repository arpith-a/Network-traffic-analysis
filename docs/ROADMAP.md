# Roadmap — Intelligent Network Traffic Analysis and Intrusion Detection System

## MVP Milestones

These milestones build the minimum viable product end-to-end before the full 14-phase roadmap resumes.

| ID | Milestone | Status |
|----|-----------|--------|
| M0 | Project setup: virtual environment, package scaffold, config, logger, env checker | **Done** |
| M1 | Download and inspect the CIC-IDS2017 dataset; verify column names and label distribution | **Done** |
| M2 | Data cleaning and leakage-safe chronological train/validation/test split | **Done** |
| M3 | Train and evaluate Random Forest (+ Decision Tree baseline); save model with joblib | **Done** |
| M4 | Inference module: load saved model and classify flows from an uploaded CSV | **Done** |
| M5 | Traffic analysis functions: per-protocol counts, top talkers, attack breakdown | **Done** |
| M6 | Streamlit dashboard: file upload, traffic statistics, detected-attack visualisations | **Done** |
| M7 | End-to-end integration test on a held-out, unseen day of CIC-IDS2017 data | **Done** |

> **Note:** M0 is marked **Done** only after all five verification commands in the M0 spec passed without any FAIL lines.

---

## Full 14-Phase Roadmap

The MVP covers Phase 0 through the first part of Phase 1. The full roadmap resumes after the MVP is complete and verified (M7).

| Phase | Title | Status |
|-------|-------|--------|
| 0 | Setup — virtual environment, project scaffold, config, logging | **Done** (M0) |
| 1 | Dataset — download, inspect, understand CIC-IDS2017 | **Done** (M1 & docs/DATASET_NOTES.md) |
| 2 | Preprocessing — cleaning, normalisation, encoding, leakage-safe splitting | **Done** (M2 & leakage-safe chronological pipeline) |
| 3 | Feature extraction — selecting and engineering informative flow features | **Done** (20-feature live contract & benchmark) |
| 4 | Models — Random Forest, Decision Tree, hyperparameter tuning, model persistence | **Done** (Isolation Forest anomaly detector & 4-model ROC benchmark) |
| 5 | Live capture and flow building — Scapy packet capture, CICFlowMeter-style aggregation | **Done** (bidirectional flow builder, PCAP replay & live sniffer) |
| 6 | Traffic analysis and bottlenecks — throughput, top talkers, protocol breakdown | **Done** (Packet size distribution, rolling windows & bottleneck detection) |
| 7 | Attack detection engine — real-time scoring pipeline, threshold calibration | **Done** (Hybrid engine: RF + Isolation Forest + sliding-window rules) |
| 8 | Storage and alerting — SQLite/CSV event log, threshold-based alert system | **Done** (SQLite WAL telemetry storage, deduplicating Alert Manager & notifiers) |
| 9 | Dashboard — full Streamlit UI with live data, charts, alerts, and export | **Done** (Full 6-tab UI: PCAP/live controls, bottleneck charts, hybrid security feed, SQLite monitor) |
| 10 | Report generation — PDF/HTML report with ReportLab or WeasyPrint | **Done** (Self-contained HTML5, 5-page landscape PDF via PdfPages, alerts CSV & dashboard integration) |
| 11 | Attack simulation and testing — replay attack traffic with public PCAP samples | **Done** (Deterministic Scapy simulator, 5 lab scenarios, CLI & automated verification matrix) |
| 12 | Performance evaluation — latency profiling, throughput benchmarks, ROC/PR curves | **Done** (psutil resource profiling, Mon-Thu -> Friday unseen generalization benchmark & 3 publication figures) |
| 13 | Documentation — API docs with Sphinx/MkDocs, user guide, architecture diagrams | **Done** (11-chapter academic report docs/FINAL_PROJECT_REPORT.md, docs/ARCHITECTURE.md, and polished README) |
| 14 | Final polish and demo — end-to-end demo script, packaging, presentation | **Done** (One-command demo runner scripts/run_demo.py, docs/VIVA_AND_DEMO_GUIDE.md, zero-warning release) |

> The MVP is **milestone 1** in the team's delivery plan. The full 14-phase roadmap resumes after M7 is verified and signed off.
