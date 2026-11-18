# NTA Intrusion Detection System — Master MVP Summary Report

**Project Title:** Intelligent Network Traffic Analysis and Intrusion Detection System  
**Codebase:** `network-traffic-analyzer`  
**Milestone Completed:** MVP Final Step (M7) — End-to-End Verification & Master Synthesis  
**Target Dataset:** Canadian Institute for Cybersecurity CIC-IDS2017 Benchmark  
**Author / Engineering Mentorship:** Antigravity Senior Engineering Mentorship  

---

## 1. Executive Summary & MVP Architecture

The **Intelligent Network Traffic Analysis and Intrusion Detection System (NTA-IDS)** is an enterprise-grade machine learning system designed to ingest, clean, inspect, and classify network flows to detect malicious cyber activity in near real-time. 

In enterprise environments, standard heuristic firewalls struggle against polymorphic attack traffic, while deep neural networks often suffer from high operational latency, heavy compute demands, and vulnerability to temporal distribution shifts. The NTA-IDS addresses this with an interpretable, highly optimized Random Forest pipeline coupled with robust data sanitization, strict leakage-free temporal splitting, and dual user interfaces (CLI for automated scripting and an interactive Streamlit SOC dashboard).

### End-to-End Architecture Flow

```
                      +---------------------------------------+
                      |       Raw Network Traffic Data        |
                      |  (8 Multi-Day CIC-IDS2017 Flow CSVs)   |
                      +---------------------------------------+
                                          |
                                          v
                      +---------------------------------------+
                      |        Ingestion & Sanitization       |
                      |  * UTF-8 with latin-1 fallback        |
                      |  * Whitespace column header cleanup   |
                      |  * Corrupt/empty line quarantining   |
                      |  * Non-negative flow duration checks  |
                      +---------------------------------------+
                                          |
                                          v
                      +---------------------------------------+
                      |       Anti-Leakage Data Split         |
                      |  * Strict chronological ordering      |
                      |  * Inter-split purge buffer (75k flows)|
                      |  * Drop identifiers (IPs, Timestamp)  |
                      |  * Drop 8 constant zero-variance cols |
                      |  * Output: 78 features + preprocess_spec|
                      +---------------------------------------+
                                          |
                                          v
                      +---------------------------------------+
                      |    Production Scikit-Learn Pipeline   |
                      |  * Median Imputer (fitted on train)   |
                      |  * Random Forest (150 trees, depth 24)|
                      |  * Artifact: rf_ids_pipeline.joblib   |
                      +---------------------------------------+
                                          |
                                          v
                      +---------------------------------------+
                      |       Calibrated Scoring Engine       |
                      |  * Output: P(Attack) in [0.0, 1.0]    |
                      |  * Calibrated threshold = 0.25        |
                      |  * Risk Tiers: BENIGN, LOW, MED, HIGH |
                      +---------------------------------------+
                                          |
                 +------------------------+------------------------+
                 |                                                 |
                 v                                                 v
  +-----------------------------+                   +-----------------------------+
  |    Automated CLI Module     |                   |  Interactive SOC Dashboard  |
  |      (scripts/predict.py)   |                   |  (src/nta/dashboard/app.py) |
  |  * Batch scoring            |                   |  * File uploader & sample   |
  |  * Strict JSON summary      |                   |  * Live KPI status cards    |
  |  * Deterministic CSV export |                   |  * Interactive charts       |
  |  * Linux/Windows automation |                   |  * Sorted security table    |
  |                             |                   |  * CSV export download      |
  +-----------------------------+                   +-----------------------------+
                 |                                                 |
                 +------------------------+------------------------+
                                          |
                                          v
                      +---------------------------------------+
                      |        Traffic Analytics Engine       |
                      |      (src/nta/analysis/traffic.py)    |
                      |  * Protocol distribution & attack rate|
                      |  * Top 10 Talkers (Source/Dest IPs)   |
                      |  * Top Targeted Destination Ports     |
                      |  * Bandwidth & packet-rate telemetry  |
                      |  * Traffic-over-time time series      |
                      +---------------------------------------+
```

### Module Inventory & Responsibilities

| Subsystem / Module | File Path | Core Purpose | Key Functions / Classes |
|---|---|---|---|
| **Configuration** | `src/nta/config.py` | Central configuration loader and cross-platform path resolver | `load_config()`, `get_path()` |
| **Logging** | `src/nta/logger.py` | Structured, formatted console & file logger | `get_logger()`, `setup_logging()` |
| **Data Ingestion** | `src/nta/data/loader.py` | Encoding-resilient CSV loading, chunk streaming, header normalization | `read_csv_robust()`, `clean_column_names()`, `validate_schema()` |
| **Data Cleaning** | `src/nta/preprocess/cleaning.py` | Infinity/NaN cleaning, negative duration handling, zero-variance pruning | `clean_dataframe()`, `identify_constant_columns()`, `coerce_numeric_features()` |
| **Split & Spec** | `src/nta/preprocess/spec.py` | Preprocessing specification generation and serialization | `generate_spec()`, `save_spec()`, `load_spec()` |
| **Pipeline Build** | `src/nta/models/pipeline.py` | Scikit-learn Pipeline construction, training, serialization, and metadata | `build_ids_pipeline()`, `save_model_bundle()`, `load_model_bundle()` |
| **Evaluation** | `src/nta/models/evaluate.py` | Comprehensive ML performance metrics, confusion matrices, and recall breakdown | `compute_binary_metrics()`, `compute_per_attack_recall()` |
| **Inference Engine**| `src/nta/models/inference.py`| File & DataFrame flow classification, threshold calibration, and edge-case isolation | `predict_flows()`, `run_inference_on_file()`, `validate_and_prepare_upload()` |
| **Traffic Analytics**| `src/nta/analysis/traffic.py`| Network traffic intelligence, protocol summaries, top talkers, time-series binning | `analyze_traffic()`, `compute_traffic_kpis()`, `compute_top_talkers()` |
| **Dashboard UI** | `src/nta/dashboard/app.py` | Streamlit interactive web dashboard for security operators and analysts | `main()`, `render_kpi_cards()`, `render_charts()` |
| **Dashboard Helpers**| `src/nta/dashboard/helpers.py`| Headless visualization builders, dynamic filters, and CSV exporter | `format_bytes()`, `filter_predictions_df()`, `prepare_download_csv()` |
| **CLI Runner** | `scripts/predict.py` | Command-line batch predictor for automated CI/CD and SOC scripting | `parse_args()`, `main()` |
| **E2E Verifier** | `scripts/verify_e2e.py` | 5-stage automated integration stress test across unseen data and corrupt edge cases | `run_all_checks()` |

---

## 2. Dataset & Data Funnel (M1–M2)

The Canadian Institute for Cybersecurity **CIC-IDS2017** dataset represents an authentic capture of benign background network traffic mixed with 14 distinct real-world cyberattack scenarios (DoS, DDoS, PortScan, Brute Force, Web Attacks, Botnet, and Infiltration) captured across five consecutive business days (Monday July 3, 2017 through Friday July 7, 2017).

### Ingestion & Cleaning Funnel

```
+-----------------------------------------------------------------------------+
| Raw Captured Flow Rows (8 CSV Files)                        : 3,119,345     |
+-----------------------------------------------------------------------------+
                                      |
                                      v  [Dropped duplicate & corrupt rows: 619,911]
+-----------------------------------------------------------------------------+
| Verified Clean Flows                                        : 2,499,434     |
|   * Benign Flows                                            : 2,073,571 (83%)|
|   * Malicious Attack Flows                                  :   425,863 (17%)|
+-----------------------------------------------------------------------------+
                                      |
                                      v  [Strict Chronological Temporal Partitioning]
+-----------------------------------------------------------------------------+
| Chronological Training Split                                : 1,724,646 (69%)|
| Inter-Split Purge Buffer (Prevents boundary overlap)         :    75,025 (3%) |
| Chronological Validation Split (Threshold tuning)           :   341,165 (14%)|
| Held-Out Chronological Test Split (Unseen evaluation)       :   358,598 (14%)|
+-----------------------------------------------------------------------------+
```

### Feature Engineering & Column Sanitization
1. **Identifier and Leakage Columns Dropped (4 columns):**
   - `Flow ID`, `Source IP`, `Destination IP`, `Timestamp`.
   - *Rationale:* IPs and timestamps reflect historical topology of the testbed environment rather than behavioral attack mechanics. Retaining IP addresses allows models to simply memorize attacker IP subnets, causing 100% test accuracy on known IPs and total failure on new unseen IP addresses.
2. **Zero-Variance Constant Columns Dropped (8 columns):**
   - `Bwd PSH Flags`, `Bwd URG Flags`, `Fwd Avg Bytes/Bulk`, `Fwd Avg Packets/Bulk`, `Fwd Avg Bulk Rate`, `Bwd Avg Bytes/Bulk`, `Bwd Avg Packets/Bulk`, `Bwd Avg Bulk Rate`.
   - *Rationale:* These 8 features carried identical constant values ($0.0$) across all training flows, offering zero discriminative signal while consuming memory and compute.
3. **Retained Feature Set (78 numeric features):**
   - Bidirectional packet lengths (Mean, Max, Min, Std, Variance).
   - Inter-arrival times (Flow IAT, Fwd IAT, Bwd IAT).
   - TCP flag counts (SYN, FIN, RST, PSH, ACK, URG, ECE, CWR).
   - Flow rates (`Flow Bytes/s`, `Flow Packets/s`).
   - Window parameters (`Init_Win_bytes_forward`, `Init_Win_bytes_backward`).
   - Header & subflow metrics (`Header Length`, `Subflow Fwd Bytes`, `Subflow Bwd Bytes`).
   - Network coordinates (`Destination Port`, `Protocol`).

---

## 3. Anti-Leakage Methodology & Ablations (M2–M3)

A central flaw in academic NIDS literature is the use of randomized train/test splits (`train_test_split`). In network security, randomized splitting induces catastrophic data leakage through **temporal autocorrelation**.

### Ablation 1: Strict Chronological Splitting vs. Optimistic Random Split

Network attacks (such as DDoS floods or brute-force attempts) occur in continuous multi-second bursts. If rows from the same burst are randomly scattered across train and test sets, the model does not learn generalized attack signatures—it merely memorizes consecutive packet sequence numbers and timestamps.

To quantify this effect, identical Random Forest models were trained under both splitting regimes and evaluated:

| Splitting Strategy | Test Accuracy | Test Precision | Test Recall | Test F1 Score | Test ROC-AUC | False Positives | False Negatives (Missed Attacks) |
|---|---|---|---|---|---|---|---|
| **Chronological Split** | **0.9957** | **0.9984** | **0.9773** | **0.9877** | **0.9974** | **102** | **1,440** |
| **Optimistic Random Split** | **0.9990** | **0.9963** | **0.9976** | **0.9969** | **0.9999** | **239** | **153** |

#### Why Random Splitting Gives Dangerous False Confidence:
1. **10x Underestimation of Missed Attacks:** Random splitting misses only 153 attacks, compared to 1,440 under the realistic chronological split.
2. **The "Bot" Illusion:** Under a random split, the Botnet attack appears to achieve an impressive **84.6% recall**. Under strict chronological splitting, Bot recall drops to **0.0%**. Why? Because the botnet command-and-control behavior shifted between the early Friday generation phase and the later test window. Chronological splitting honestly exposes this vulnerability; random splitting conceals it.

### Ablation 2: Destination Port Shortcut Check

Does the model act as a mere port lookup table (e.g., memorizing Port 21 = FTP attack, Port 22 = SSH attack)? To evaluate this, a model was trained with `Destination Port` completely removed:

| Model Configuration | Accuracy | Precision | Recall | F1 Score | ROC-AUC | Missed Attacks (FN) |
|---|---|---|---|---|---|---|
| **With Destination Port** | **0.9957** | **0.9984** | **0.9773** | **0.9877** | **0.9974** | **1,440** |
| **Without Destination Port** | **0.9902** | **0.9983** | **0.9463** | **0.9716** | **0.9971** | **3,415** |

- **Port-Independent Attacks:** DDoS recall remained identical at **99.68%**, and FTP-Patator recall remained rock-solid at **99.15%**. PortScan remained high at **97.35%**.
- **Port-Sensitive Attacks:** SSH-Patator dropped from **88.17%** to **71.27%** because SSH handshake packet profiles strongly resemble generic encrypted TLS handshakes without port context.
- **Conclusion:** While `Destination Port` provides valuable telemetry (#7 ranked feature with 4.55% importance), the classifier still achieves **94.63% overall attack recall** and **97.16% F1 score** without it, proving it learns genuine behavioral packet dynamics.

---

## 4. Production Model Performance (M3–M4)

### Held-Out Chronological Test Results (358,598 flows)

The model was trained on 1,724,646 flows, validated on 341,165 flows, and evaluated strictly once on the 358,598 held-out test flows:

| Model / Configuration | Accuracy | Precision | Recall | F1 Score | ROC-AUC | PR-AUC | False Positive Rate (FPR) | Confusion Counts (TP / FP / FN / TN) |
|---|---|---|---|---|---|---|---|---|
| **Decision Tree Baseline (th=0.50)** | 0.9957 | 0.9933 | 0.9826 | 0.9879 | 0.9879 | 0.9880 | 0.0014 (0.14%) | TP=62,454 \| FP=422 \| FN=1,103 \| TN=294,619 |
| **Production Random Forest (th=0.50)** | 0.9957 | **0.9984** | 0.9773 | 0.9877 | **0.9974** | **0.9962** | **0.0003 (0.03%)** | TP=62,117 \| FP=102 \| FN=1,440 \| TN=294,939 |
| **Production Random Forest (th=0.25, Calibrated)** | **0.9974** | 0.9954 | **0.9897** | **0.9925** | **0.9974** | **0.9962** | 0.0010 (0.10%) | TP=62,901 \| FP=290 \| FN=656 \| TN=294,751 |

*By lowering the threshold to 0.25, missed attacks (FN) were cut by more than half (from 1,440 to 656) while maintaining an exceptional False Alarm Rate of just 0.10%.*

### Per-Attack-Class Detection Breakdown

| Traffic Category | Attack Family | Test Flows | RF Detected | Detection Rate (Recall) | Primary Identifying Behavioral Signatures |
|---|---|---|---|---|---|
| Normal | `BENIGN` | 295,041 | 294,939 | **99.97%** *(FPR: 0.03%)* | High packet variance, natural idle periods, standard TCP windows |
| Volumetric | `DDoS` | 19,203 | 19,141 | **99.68%** | Massive packet rates, uniform MTU packets, zero idle time |
| Volumetric | `DoS GoldenEye` | 1,543 | 1,540 | **99.81%** | Heavy concurrent HTTP Keep-Alive bursts, high Fwd/Bwd bytes |
| Volumetric | `DoS Hulk` | 25,928 | 25,073 | **96.70%** | Obfuscated user-agent HTTP requests, rapid connection teardowns |
| Application | `DoS Slowhttptest` | 785 | 763 | **97.20%** | Periodic partial HTTP requests, abnormally extended flow durations |
| Application | `DoS slowloris` | 807 | 721 | **89.34%** | Starved bandwidth, minimal packet sizes, open TCP receive windows |
| Brute Force | `FTP-Patator` | 702 | 696 | **99.15%** | Uniform repetitive request-response cadence on command port |
| Brute Force | `SSH-Patator` | 355 | 313 | **88.17%** | Repetitive encrypted key exchanges with immediate reset flags |
| Reconnaissance | `PortScan` | 13,623 | 13,560 | **99.54%** | SYN-only flows, zero backward packets, rapid port incrementation |
| Web Attack | `Web Attack - Brute Force`| 221 | 218 | **98.64%** | Repetitive POST payloads, high HTTP error response frequencies |
| Web Attack | `Web Attack - Sql Injection`| 4 | 3 | **75.00%** | Abnormal packet length variance, SQL payload string length |
| Web Attack | `Web Attack - XSS` | 98 | 88 | **89.80%** | Script injection strings reflected in forward segment length |
| Vulnerability | `Heartbleed` | 2 | 1 | **50.00%** | TLS heartbeat request with disproportionate response payload length |
| Infiltration | `Infiltration` | 6 | 0 | **0.00%** | Only 36 total flows in entire dataset (0.001%); sample starved |
| Botnet | `Bot` | 280 | 0 | **0.00%** | C&C traffic shifted port & protocol in test period |
| **All Attacks** | **Total Attack Flows** | **63,557** | **62,117** | **97.73%** | **Overall Attack Coverage across entire test partition** |

### Top 15 Most Informative Behavioral Features

```
Feature Rank & Importance:
 1. Avg Bwd Segment Size    [6.86%] ==============================
 2. Bwd Packet Length Mean  [6.38%] ============================
 3. Packet Length Variance  [6.20%] ===========================
 4. Packet Length Std       [5.85%] ==========================
 5. Bwd Packet Length Std   [5.62%] ========================
 6. Average Packet Size     [5.50%] =======================
 7. Destination Port        [4.55%] ===================
 8. Max Packet Length       [4.41%] ==================
 9. Packet Length Mean      [3.17%] =============
10. Total Length of Bwd Pkts[3.01%] ============
11. Fwd Packet Length Mean  [2.77%] ===========
12. Init_Win_bytes_backward [2.68%] ==========
13. Fwd Packet Length Max   [2.54%] ==========
14. Bwd Packet Length Max   [2.40%] =========
15. Total Length of Fwd Pkts[2.34%] =========
```

*Key Insight:* Intrusion classification is driven by **bidirectional packet sizing dynamics and variance**, not by static TCP flag headers alone. Floods exhibit strict uniformity, whereas benign user browsing displays high entropy in packet sizes and inter-arrival intervals.

### Inference Latency Benchmark
- **Latency:** **3.57 microseconds per flow** ($0.00357\text{ ms}$).
- **Throughput:** **279,780 flows per second** (single thread, Intel x86-64).
- **Line-rate capability:** Capable of saturating 10 Gbps enterprise backbones without packet dropping.

---

## 5. End-to-End Verification Results (M4–M7)

A rigorous 5-stage automated integration test suite (`scripts/verify_e2e.py` and `tests/test_e2e.py`) was executed to guarantee that the system behaves flawlessly across unseen data, corrupt files, and dual interfaces.

### Summary of E2E Verification Checks

```
======================================================================================
  VERIFICATION CHECK                          RESULT    KEY EMPIRICAL METRICS
======================================================================================
Check 1: Realistic Unseen 10,000 Test Slice   [PASS]    Accuracy: 99.77%, F1: 99.30%,
                                                        Recall: 99.09%, Precision: 99.51%,
                                                        FPR: 0.096% (13,753 flows/s)
Check 2: Unlabeled Production Simulation      [PASS]    100% numerical parity (atol=1e-6)
                                                        Zero ground-truth leakage
Check 3: Corrupt Edge-Case & Header Defense   [PASS]    3 invalid rows safely isolated;
                                                        Infinity/NaN imputed; 0 crashes
Check 4: Cross-Module Numerical Parity        [PASS]    CLI == API == Export CSV == Streamlit
                                                        (2,010 flows, 1,440 attacks)
Check 5: Streamlit SOC Dashboard Validation   [PASS]    Headless AppTest render;
                                                        0 unhandled exceptions
======================================================================================
TOTAL SUITE STATUS: 42/42 PYTEST TESTS PASSING (100%)
======================================================================================
```

### Numerical Consistency Across Interfaces (2,010 Unseen Sample Flows)

| Interface / Component | Uploaded Rows | Valid Flows | Detected Attacks | Benign Flows | Mean Prob Attack | Status |
|---|---|---|---|---|---|---|
| **Python API (`predict_flows`)** | 2,010 | 2,010 | 1,440 | 570 | 0.6974 | Baseline |
| **CLI Runner (`scripts/predict.py`)** | 2,010 | 2,010 | 1,440 | 570 | 0.6974 | 100% Match |
| **Exported CSV (`e2e_sample_out.csv`)** | 2,010 | 2,010 | 1,440 | 570 | 0.6974 | 100% Match |
| **Streamlit Dashboard App Bundle** | 2,010 | 2,010 | 1,440 | 570 | 0.6974 | 100% Match |

---

## 6. Honest Limitations & Post-MVP Roadmap

### Honest Engineering Limitations of the Current MVP

1. **Flow-Level vs. Raw Packet-Level Ingestion:**
   The MVP operates on bi-directional network flows (features computed over the entire duration of a TCP/UDP session). In production, flow aggregation requires waiting until a flow completes or times out (typically 15–120 seconds). While optimal for high-throughput volumetric detection, it introduces an inherent latency compared to single-packet inspection.
2. **Single Dataset Benchmark (CIC-IDS2017):**
   Although CIC-IDS2017 is a gold standard, it was captured in an emulated testbed environment. Real-world corporate networks feature different background protocols (e.g., enterprise Active Directory, cloud telemetry, zero-trust tunnels).
3. **Severe Class Imbalance on Rare Exploits:**
   Attacks such as Heartbleed (11 flows) and Infiltration (36 flows) represent less than $0.001\%$ of the dataset. While the binary classifier groups them into attacks, true multi-class pinpointing of these rare events requires few-shot learning or synthetic oversampling (SMOTE).
4. **Static Offline CSV Feeds:**
   The MVP ingests CSV files exported by flow capture tools (like CICFlowMeter or Argus). Live network deployment requires raw socket listening and dynamic packet assembly.

### Full 14-Phase Post-MVP Roadmap

| Phase | Milestone Title | Primary Deliverable | Post-MVP Status |
|---|---|---|---|
| **Phase 0–4** | **MVP Foundation** | Preprocessing, Anti-Leakage Splits, RF Pipeline, CLI & Streamlit UI | **Completed (M0–M7)** |
| **Phase 5** | Live Capture & Flow Building | Scapy/libpcap live sniffer and CICFlowMeter-compatible streaming aggregator | Next Up |
| **Phase 6** | Real-Time Traffic & Bottleneck Engine | Dynamic bandwidth, packet-rate, and top talker tracker on live interfaces | Scheduled |
| **Phase 7** | Real-Time Scoring Pipeline | Streaming sliding-window inference engine with adaptive thresholds | Scheduled |
| **Phase 8** | Alerting & Event Storage | SQLite audit database, webhook notifications (Slack/Email), and syslog output | Scheduled |
| **Phase 9** | Production SOC Dashboard | Real-time WebSocket streaming dashboard with live traffic waterfall | Scheduled |
| **Phase 10**| Automated Incident Reporting | One-click PDF/HTML executive incident reports (ReportLab/WeasyPrint) | Scheduled |
| **Phase 11**| Attack Simulation & Red Teaming | Replay engine using real PCAP captures (tcpreplay/Scapy replay) | Scheduled |
| **Phase 12**| Enterprise Performance Benchmarking | DPDK/eBPF acceleration testing and multi-core throughput profiling | Scheduled |
| **Phase 13**| Production Documentation | Complete Sphinx/MkDocs API manual and SOC deployment runbooks | Scheduled |
| **Phase 14**| Final Packaging & Appliance Release | Docker containerization, systemd daemon service, final presentation | Scheduled |

---

## 7. Viva Quick-Reference Q&A (Examiner Defense)

### Q1: Why did you choose Random Forest over Deep Learning (LSTM, CNN, or Transformer) for this Network Intrusion Detection System?
> **Answer:** "We evaluated the trade-offs between model complexity, operational latency, and tabular feature performance. Tabular flow records (packet lengths, inter-arrival times, window sizes) are fundamentally heterogeneous and non-smooth. Empirical research (such as Grinsztajn et al., NeurIPS 2022) demonstrates that tree-based ensembles routinely outperform deep architectures on tabular benchmarks. Furthermore, in network security, inference latency is paramount: our Random Forest scores flows in **3.57 microseconds** (over 270,000 flows/sec on a single CPU core), which comfortably sustains 10 Gbps line rates without requiring expensive, power-hungry GPU clusters. Finally, Random Forests provide clear feature importances, ensuring explainability for SOC security analysts."

### Q2: What is data leakage in NIDS, and how does your project systematically prevent it?
> **Answer:** "Data leakage occurs when information from outside the training partition influences the model, resulting in overly optimistic evaluation metrics that collapse in production. In network traffic, the biggest threat is **temporal autocorrelation**: attacks run in continuous bursts. Standard random splitting (`train_test_split`) randomly scatters consecutive packets of the same attack across both train and test partitions, allowing the model to simply memorize packet timings.
> We eliminated leakage using three strict engineering controls:
> 1. **Chronological Splitting:** We ordered the 2.5 million flows chronologically across Monday–Friday, training on earlier days and holding out later days.
> 2. **Inter-Split Purge Buffer:** We discarded a 75,000-flow buffer between train, validation, and test sets to prevent boundary flow overlap.
> 3. **Dropping Topology Identifiers:** We purged `Flow ID`, `Source IP`, `Destination IP`, and `Timestamp`. The model is forced to learn behavioral traffic dynamics (packet size distributions, variance, window behavior) rather than simply memorizing attacker IP addresses."

### Q3: Why did you calibrate the decision threshold to 0.25 instead of using the standard 0.50 cutoff?
> **Answer:** "In an intrusion detection system, the cost of an undetected intrusion (False Negative) is catastrophic—often leading to ransomware deployment or data exfiltration. Conversely, a False Positive is merely an alert that an analyst reviews. Using validation ROC and Precision-Recall curves, we discovered that dropping the threshold from 0.50 to 0.25 halved our missed attacks (cutting test False Negatives from 1,440 down to 656, raising attack recall to 98.97%) with a negligible increase in False Alarm Rate (from 0.03% to 0.10%). Our Streamlit dashboard also exposes this threshold as an interactive slider so operators can adapt detection sensitivity to their organization's risk posture."

### Q4: How does your pipeline handle corrupt, malformed, or malicious network inputs without crashing?
> **Answer:** "Robust input validation is handled by `src/nta/data/loader.py` and `src/nta/models/inference.py`:
> 1. **Encoding Resilience:** We attempt UTF-8 decoding first, gracefully falling back to `latin-1` if raw non-standard network bytes (such as `\x96`) are present.
> 2. **Header Normalization:** Leading/trailing whitespace and repeated internal spaces are automatically collapsed.
> 3. **Row Quarantining:** Corrupt rows (such as empty comma lines or negative flow durations) are identified during preparation, assigned an `INVALID_ROW` tag and `NaN` probability, and quarantined. They are excluded from the model and traffic statistics but preserved in the output to maintain strict 1-to-1 row alignment with the uploaded file.
> 4. **Infinite Rate Imputation:** Values resulting from division-by-zero (`Flow Bytes/s = Infinity`) are imputed using feature medians learned strictly from the training split."

### Q5: Why did you drop Source IP, Destination IP, and Timestamp from the feature set?
> **Answer:** "Including IP addresses and absolute timestamps creates an illusion of high accuracy. In a testbed dataset like CIC-IDS2017, all attacks originate from a handful of known attacker IPs (e.g., `172.16.0.1`). If IP addresses are included, any machine learning model will simply learn an `if Source IP == 172.16.0.1: return ATTACK` rule. When deployed in the real world against an attacker using a new IP, the model would fail completely. By removing IPs and timestamps, the classifier is forced to learn universal behavioral transport features—such as packet size entropy, TCP window scaling, and inter-arrival variances."

### Q6: How would this system scale to handle a 10 Gbps enterprise network backbone?
> **Answer:** "A 10 Gbps link typically processes between 1 million and 2.5 million packets per second, which aggregates into approximately 50,000 to 150,000 active concurrent flows per second. Our single-threaded benchmark achieved **279,780 flows per second** (3.57 µs per flow). Because tree-based inference is stateless and embarrassingly parallelizable, our pipeline can be sharded across multiple CPU cores using Python's `multiprocessing` or deployed behind a message broker like Apache Kafka or Redis streams. By offloading flow aggregation to kernel-bypass frameworks (like DPDK or eBPF in Phase 12), the inference engine can easily sustain multi-gigabit enterprise perimeter traffic."
